"""SQLite storage for sessions, their messages, saved system prompts, tools and random
messages.

One connection, used from worker threads via ``asyncio.to_thread`` so queries never
block the event loop; a lock serialises access to it. Schema changes are numbered
migrations tracked in SQLite's ``user_version`` and applied when the database opens.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from voicedm.config import (
    DEFAULT_COMPACTION,
    DEFAULT_COMPACTION_KEEP,
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_NOISE_FILTER,
    DEFAULT_REASONING,
    DEFAULT_SILENCE_TIMEOUT,
    DEFAULT_STT_ENGINE,
    DEFAULT_VAD_LEVEL,
    DEFAULT_VAD_STOP_MS,
)
from voicedm.photos import shown
from voicedm.random_messages import Group
from voicedm.tools import Parameter, Tool

T = TypeVar("T")

DB_NAME = "voicedm.db"
TITLE_LENGTH = 60  # characters of the last message shown as a session title

# Each entry upgrades the schema by one version; append new ones, never edit old ones.
MIGRATIONS: list[str] = [
    """
    CREATE TABLE sessions (
      id            INTEGER PRIMARY KEY,
      title         TEXT,
      created_at    TEXT NOT NULL,
      updated_at    TEXT NOT NULL,
      model         TEXT NOT NULL,
      voice         TEXT NOT NULL,
      system_prompt TEXT NOT NULL,
      summary       TEXT NOT NULL DEFAULT '',
      summary_upto  INTEGER
    );
    CREATE TABLE messages (
      id          INTEGER PRIMARY KEY,
      session_id  INTEGER NOT NULL REFERENCES sessions(id),
      role        TEXT NOT NULL,
      content     TEXT NOT NULL,
      model       TEXT,
      interrupted INTEGER NOT NULL DEFAULT 0,
      created_at  TEXT NOT NULL
    );
    CREATE INDEX messages_session ON messages(session_id, id);
    """,
    # Sessions can be deleted, so their ids must never be handed out again: a page
    # still open on a deleted session has to get "not found", not someone else's
    # session. SQLite only takes AUTOINCREMENT at table creation, hence the rebuild.
    """
    CREATE TABLE sessions_new (
      id            INTEGER PRIMARY KEY AUTOINCREMENT,
      title         TEXT,
      created_at    TEXT NOT NULL,
      updated_at    TEXT NOT NULL,
      model         TEXT NOT NULL,
      voice         TEXT NOT NULL,
      system_prompt TEXT NOT NULL,
      summary       TEXT NOT NULL DEFAULT '',
      summary_upto  INTEGER
    );
    INSERT INTO sessions_new
      (id, title, created_at, updated_at, model, voice, system_prompt, summary, summary_upto)
      SELECT id, title, created_at, updated_at, model, voice, system_prompt, summary,
             summary_upto
      FROM sessions;
    DROP TABLE sessions;
    ALTER TABLE sessions_new RENAME TO sessions;
    """,
    # Whether actions such as *laughs* are voiced as sounds (see ``expressions``).
    """
    ALTER TABLE sessions ADD COLUMN expressions INTEGER NOT NULL DEFAULT 0;
    """,
    # Whether the other actions are left out of the speech.
    """
    ALTER TABLE sessions ADD COLUMN silent_actions INTEGER NOT NULL DEFAULT 0;
    """,
    # That setting was removed again.
    """
    ALTER TABLE sessions DROP COLUMN silent_actions;
    """,
    # A session's title is its last message, worked out when it is read.
    """
    ALTER TABLE sessions DROP COLUMN title;
    """,
    # The Ollama server the session's model is on (its name, host:port), now that
    # several can be configured. Null for older sessions: the server is then found
    # when it is needed.
    """
    ALTER TABLE sessions ADD COLUMN ollama_server TEXT;
    """,
    # Named system prompts to pick from. A session copies the text it uses, so these
    # outlive the sessions and are never pruned. Names differ in more than letter case.
    """
    CREATE TABLE prompts (
      id         INTEGER PRIMARY KEY AUTOINCREMENT,
      name       TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (name <> ''),
      text       TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    """,
    # The context size (tokens) Ollama loads the session's model with. Sessions from
    # before ran with 4096, Ollama's default where they were used.
    """
    ALTER TABLE sessions ADD COLUMN context_size INTEGER NOT NULL DEFAULT 4096;
    """,
    # The saved prompt the session's text was last picked from or saved as, so the page
    # can offer to save over it however much the text was changed since. Null when there
    # is none, and again when that saved prompt is deleted.
    """
    ALTER TABLE sessions ADD COLUMN prompt_id INTEGER REFERENCES prompts(id) ON DELETE SET NULL;
    """,
    # How long (seconds, -1 for no limit) Ollama keeps the session's model loaded after
    # the last request. Older sessions get the default, two hours.
    """
    ALTER TABLE sessions ADD COLUMN keep_alive INTEGER NOT NULL DEFAULT 7200;
    """,
    # How long (milliseconds) the user must be silent before voice detection ends a
    # piece of speech. Older sessions get 200, the pause they ran with.
    """
    ALTER TABLE sessions ADD COLUMN vad_stop_ms INTEGER NOT NULL DEFAULT 200;
    """,
    # The speech recogniser the session's calls use. Older sessions get Whisper, the
    # one they ran with.
    """
    ALTER TABLE sessions ADD COLUMN stt_engine TEXT NOT NULL DEFAULT 'whisper';
    """,
    # How long (seconds) the user may say nothing after a reply before the model is
    # told so; 0 is off, as for older sessions.
    """
    ALTER TABLE sessions ADD COLUMN silence_timeout INTEGER NOT NULL DEFAULT 0;
    """,
    # What a message stands for when it is not what was said: null for speech and
    # replies, 'silence' for the message that told the model the user said nothing.
    """
    ALTER TABLE messages ADD COLUMN kind TEXT;
    """,
    # Whether the session's model is asked to reason before it answers: 'default'
    # (not asked either way), 'on' or 'off'. Older sessions get the default, which is
    # how they ran.
    """
    ALTER TABLE sessions ADD COLUMN reasoning TEXT NOT NULL DEFAULT 'default';
    """,
    # Whether the model is asked for Chatterbox's sound tags (see ``sound_tags``), off
    # as for older sessions, and the session's own instruction for them; null for the
    # built-in one, so that a better one reaches the sessions that never changed it.
    """
    ALTER TABLE sessions ADD COLUMN sound_tags INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE sessions ADD COLUMN sound_tag_prompt TEXT;
    """,
    # The session's own text the model gets when the user says nothing for a while
    # (see ``silence``); null for the built-in one, as for older sessions.
    """
    ALTER TABLE sessions ADD COLUMN silence_message TEXT;
    """,
    # The model that describes the photos sent in a call, for every session: its
    # Ollama server and name (null: none chosen, so photos cannot be sent), and the
    # owner's prompt for it (null: the built-in one; see ``photos``). One row.
    """
    CREATE TABLE photo_settings (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        server TEXT,
        model TEXT,
        prompt TEXT
    );
    INSERT INTO photo_settings (id) VALUES (1);
    """,
    # The text a call's context held for a message, where it is not the text shown: a
    # reply as the model wrote it, speech as the speech recogniser gave it (see
    # ``memory.build_context``). Null when it is the same, and for older messages.
    """
    ALTER TABLE messages ADD COLUMN context_text TEXT;
    """,
    # Seconds the photo model stays loaded after a description when it is not the
    # call's own model (``photos.PHOTO_KEEP_ALIVES``; 0: unloaded at once), as it was.
    """
    ALTER TABLE photo_settings ADD COLUMN keep_alive INTEGER NOT NULL DEFAULT 300;
    """,
    # How the session's summary is written ('separate' or 'chat', see
    # ``memory``), how many of the newest messages a compaction keeps word for word
    # (-1: about the newer half), and the session's own instruction for a summary in
    # the chat (null for the built-in one). Older sessions get what they ran with.
    """
    ALTER TABLE sessions ADD COLUMN compaction TEXT NOT NULL DEFAULT 'separate';
    ALTER TABLE sessions ADD COLUMN compaction_keep INTEGER NOT NULL DEFAULT -1;
    ALTER TABLE sessions ADD COLUMN compaction_prompt TEXT;
    """,
    # The session's name: one its model gave it after a call, or one the person typed;
    # null until it has one, and the title is then its last message.
    """
    ALTER TABLE sessions ADD COLUMN name TEXT;
    """,
    # Settings of the app as a whole, set in the page: whether the model names
    # sessions after a call (see ``naming``). One row.
    """
    CREATE TABLE app_settings (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        name_sessions INTEGER NOT NULL DEFAULT 1
    );
    INSERT INTO app_settings (id) VALUES (1);
    """,
    # Whether the photo model reasons before it describes a photo ('default', 'on' or
    # 'off', as a session's ``reasoning``; see ``photos.describe``): off, as it was.
    """
    ALTER TABLE photo_settings ADD COLUMN reasoning TEXT NOT NULL DEFAULT 'off';
    """,
    # Whether the session's calls take noise out of the caller's audio on the server
    # (see ``noise``). Off for older sessions, as they ran.
    """
    ALTER TABLE sessions ADD COLUMN noise_filter INTEGER NOT NULL DEFAULT 0;
    """,
    # How easily voice detection takes a sound for speech (``config.VAD_LEVELS``).
    # Older sessions get 'normal', the settings they ran with.
    """
    ALTER TABLE sessions ADD COLUMN vad_level TEXT NOT NULL DEFAULT 'normal';
    """,
    # The Chatterbox server the session speaks with (its name, host:port), now that
    # several can be configured; its voice is one of that server's. Null for older
    # sessions: they speak with the first configured server, as they did.
    """
    ALTER TABLE sessions ADD COLUMN chatterbox_server TEXT;
    """,
    # The owner's wording of what the chat model gets with a photo's description, for
    # a photo sent and for one taken by itself in continuous mode (see
    # ``photos.wrap``); null for the built-in one, as before.
    """
    ALTER TABLE photo_settings ADD COLUMN wording TEXT;
    ALTER TABLE photo_settings ADD COLUMN camera_wording TEXT;
    """,
    # Tools the chat model can call, the same for every session (see ``tools``): one
    # HTTP request each. ``parameters`` and ``headers`` are JSON lists; the headers
    # hold their values, which the API never gives back. ``app_settings.tools`` stops
    # them all without changing each one's ``enabled``.
    """
    CREATE TABLE tools (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
        description TEXT NOT NULL DEFAULT '',
        method      TEXT NOT NULL DEFAULT 'GET',
        url         TEXT NOT NULL,
        parameters  TEXT NOT NULL DEFAULT '[]',
        headers     TEXT NOT NULL DEFAULT '[]',
        enabled     INTEGER NOT NULL DEFAULT 1,
        created_at  TEXT NOT NULL,
        updated_at  TEXT NOT NULL
    );
    ALTER TABLE app_settings ADD COLUMN tools INTEGER NOT NULL DEFAULT 1;
    """,
    # A reply that called tools: the calls as Ollama sent them (JSON, as they go back
    # to it), and on a message of the role 'tool', a call's result in ``content`` and
    # what else is known of it (JSON: the tool's name, the call's id and arguments,
    # how it went; see ``tools.result_meta``).
    """
    ALTER TABLE messages ADD COLUMN tool_calls TEXT;
    ALTER TABLE messages ADD COLUMN tool TEXT;
    """,
    # Random messages (see ``random_messages``), the same for every session: groups of
    # lines (``messages``, a JSON list), each with a chance in percent; whether the
    # feature is on (off, as before) and where the message goes; and on a message that
    # was one, the name its group had then.
    """
    CREATE TABLE random_groups (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
        chance     INTEGER NOT NULL,
        messages   TEXT NOT NULL DEFAULT '[]',
        enabled    INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    ALTER TABLE app_settings ADD COLUMN random_messages INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE app_settings ADD COLUMN random_placement TEXT NOT NULL DEFAULT 'before';
    ALTER TABLE messages ADD COLUMN random_group TEXT;
    """,
    # How much of its context the session's last finished reply took, as Ollama counted
    # it (JSON: the fields of ``ollama_llm.Counted``, ``summary_upto``, the last
    # message in the summary that request sent, and ``at``, when it was). Null before
    # the first reply, and for older sessions until their next one.
    """
    ALTER TABLE sessions ADD COLUMN context_usage TEXT;
    """,
]

SESSION_FIELDS = (
    "model",
    "ollama_server",
    "voice",
    "chatterbox_server",
    "system_prompt",
    "expressions",
    "context_size",
    "keep_alive",
    "vad_stop_ms",
    "vad_level",
    "stt_engine",
    "noise_filter",
    "silence_timeout",
    "silence_message",
    "reasoning",
    "sound_tags",
    "sound_tag_prompt",
    "prompt_id",
    "compaction",
    "compaction_keep",
    "compaction_prompt",
    "name",
)

# The kinds a message can have besides plain speech or reply (``kind`` null): a user
# message that told the model the user said nothing (see ``silence``), one that holds
# the description of a photo the user sent (see ``photos``), and a line the owner wrote
# in advance that went with a message of the user (see ``random_messages``).
SILENCE = "silence"
PHOTO = "photo"
RANDOM = "random"
MESSAGE_KINDS = (SILENCE, PHOTO, RANDOM)
# Those that are not something said: the server put them in by itself.
UNSAID_KINDS = (SILENCE, RANDOM)

# The columns of ``photo_settings``.
PHOTO_SETTINGS = (
    "server",
    "model",
    "prompt",
    "keep_alive",
    "reasoning",
    "wording",
    "camera_wording",
)

# The columns of ``app_settings``. On/off: whether the model names sessions, and
# whether tools and random messages are used at all; and where a random message goes
# (one of ``random_messages.PLACEMENTS``).
APP_SWITCHES = ("name_sessions", "tools", "random_messages")
APP_SETTINGS = (*APP_SWITCHES, "random_placement")

# A session's columns (``s``) with its last message, from which its title is made.
# Worked out on each read rather than stored, so it never goes stale. A silence or a
# random message is not something said, so it is neither a title nor counted as a
# message; nor is a tool's result, or a reply that only called tools.
SPOKEN = (
    f"m.session_id = s.id AND ifnull(m.kind, '') NOT IN {UNSAID_KINDS}"
    " AND m.role IN ('user', 'assistant') AND m.content <> ''"
)
SESSION_COLUMNS = (
    f"s.*, (SELECT m.content FROM messages m WHERE {SPOKEN}"
    " ORDER BY m.id DESC LIMIT 1) AS last_message"
)


class NameTaken(Exception):
    """Another saved prompt already has this name."""

    def __init__(self, name: str) -> None:
        super().__init__(f"a saved prompt is already called {name!r}")
        self.name = name


def name_taken(error: sqlite3.IntegrityError, name: str) -> Exception:
    """NameTaken for a clash of prompt names; any other broken rule as it was."""
    return NameTaken(name) if "UNIQUE" in str(error) else error


class ToolNameTaken(Exception):
    """Another tool already has this name (in any letter case)."""

    def __init__(self, name: str) -> None:
        super().__init__(f"a tool is already called {name!r}")
        self.name = name


class GroupNameTaken(Exception):
    """Another group of random messages already has this name (in any letter case)."""

    def __init__(self, name: str) -> None:
        super().__init__(f"a group is already called {name!r}")
        self.name = name


def group_from(row: sqlite3.Row) -> Group:
    return Group(
        id=row["id"],
        name=row["name"],
        chance=row["chance"],
        messages=tuple(json.loads(row["messages"])),
        enabled=bool(row["enabled"]),
    )


def group_columns(group: Group) -> dict[str, Any]:
    return {
        "name": group.name,
        "chance": group.chance,
        "messages": json.dumps(list(group.messages), ensure_ascii=False),
        "enabled": int(group.enabled),
    }


def tool_from(row: sqlite3.Row) -> Tool:
    return Tool(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        method=row["method"],
        url=row["url"],
        parameters=tuple(Parameter(**p) for p in json.loads(row["parameters"])),
        headers=tuple((h["name"], h["value"]) for h in json.loads(row["headers"])),
        enabled=bool(row["enabled"]),
    )


def tool_columns(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "method": tool.method,
        "url": tool.url,
        "parameters": json.dumps([p.as_dict() for p in tool.parameters], ensure_ascii=False),
        "headers": json.dumps(
            [{"name": name, "value": value} for name, value in tool.headers], ensure_ascii=False
        ),
        "enabled": int(tool.enabled),
    }


def timestamp(moment: datetime) -> str:
    """A UTC timestamp in a fixed-width ISO 8601 form, so text order is time order."""
    return moment.astimezone(UTC).isoformat(timespec="milliseconds")


def now() -> str:
    return timestamp(datetime.now(UTC))


def auto_title(text: str) -> str:
    """A session title from a message: its start, cut at a word. A photo in it is
    "Photo:" and its description."""
    text = " ".join(shown(text).split())
    if len(text) <= TITLE_LENGTH:
        return text
    return text[: TITLE_LENGTH - 1].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def other_text(context_text: str | None, content: str) -> str | None:
    """What to store as a message's context text: None when it is its content."""
    return None if context_text == content else context_text


# The roles a message can have: the user's, the model's, and a tool's result.
ROLES = ("user", "assistant", "tool")


def message_from(row: sqlite3.Row) -> dict:
    message = dict(row)
    message["interrupted"] = bool(message["interrupted"])
    for name in ("tool_calls", "tool"):
        if message[name] is not None:
            message[name] = json.loads(message[name])
    return message


def as_json(value: Any) -> str | None:
    """A message's tool calls or a result's details as stored: JSON with its keys in
    the order they came and nothing escaped that need not be, so the calls go back to
    the model as they came."""
    return None if value is None else json.dumps(value, ensure_ascii=False)


def session_from(row: sqlite3.Row) -> dict:
    """A session as read: its ``title`` is its name, or else its last message."""
    session = dict(row)
    if session["context_usage"] is not None:
        session["context_usage"] = json.loads(session["context_usage"])
    last = auto_title(session.pop("last_message") or "") or None
    title = session["name"] or last
    flags = {name: bool(row[name]) for name in ("expressions", "sound_tags", "noise_filter")}
    return {**session, "title": title, **flags}


def migrate(conn: sqlite3.Connection) -> int:
    """Apply the migrations the database has not seen yet; return the schema version.

    Runs with foreign key enforcement off (SQLite's default for a new connection), which
    migrations that rebuild a table rely on.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise RuntimeError(
            f"database schema version {version} is newer than this program "
            f"({len(MIGRATIONS)}); refusing to open it"
        )
    for number in range(version + 1, len(MIGRATIONS) + 1):
        # executescript commits first; wrap each migration and its version bump in a
        # transaction of its own so a failure leaves the previous version intact.
        conn.executescript(
            f"BEGIN; {MIGRATIONS[number - 1]}; PRAGMA user_version = {number}; COMMIT;"
        )
    return len(MIGRATIONS)


class Storage:
    """Sessions, their messages and saved prompts in one SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.execute("PRAGMA journal_mode = WAL")
        self.version = migrate(self._conn)  # before foreign keys are enforced
        self._conn.execute("PRAGMA foreign_keys = ON")

    @classmethod
    def in_dir(cls, data_dir: Path) -> Storage:
        return cls(data_dir / DB_NAME)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    async def _run(self, fn: Callable[..., T], *args: Any) -> T:
        def locked() -> T:
            with self._lock:
                return fn(*args)

        return await asyncio.to_thread(locked)

    # -- sessions --

    def _get_session(self, session_id: int) -> dict | None:
        row = self._conn.execute(
            f"SELECT {SESSION_COLUMNS} FROM sessions s WHERE s.id = ?", (session_id,)
        ).fetchone()
        return session_from(row) if row else None

    def _create_session(
        self,
        model: str,
        voice: str,
        system_prompt: str,
        expressions: bool,
        ollama_server: str | None,
        context_size: int,
        keep_alive: int,
        vad_stop_ms: int,
        vad_level: str,
        stt_engine: str,
        noise_filter: bool,
        silence_timeout: int,
        silence_message: str | None,
        reasoning: str,
        sound_tags: bool,
        sound_tag_prompt: str | None,
        prompt_id: int | None,
        compaction: str,
        compaction_keep: int,
        compaction_prompt: str | None,
        chatterbox_server: str | None,
    ) -> dict:
        stamp = now()
        cursor = self._conn.execute(
            "INSERT INTO sessions (created_at, updated_at, model, ollama_server, voice,"
            " chatterbox_server, system_prompt, expressions, context_size, keep_alive,"
            " vad_stop_ms, vad_level, stt_engine, noise_filter, silence_timeout,"
            " silence_message, reasoning, sound_tags, sound_tag_prompt, prompt_id,"
            " compaction, compaction_keep, compaction_prompt)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                stamp,
                stamp,
                model,
                ollama_server,
                voice,
                chatterbox_server,
                system_prompt,
                int(expressions),
                context_size,
                keep_alive,
                vad_stop_ms,
                vad_level,
                stt_engine,
                int(noise_filter),
                silence_timeout,
                silence_message,
                reasoning,
                int(sound_tags),
                sound_tag_prompt,
                prompt_id,
                compaction,
                compaction_keep,
                compaction_prompt,
            ),
        )
        return self._get_session(cursor.lastrowid)

    def _update_session(self, session_id: int, changes: dict[str, Any]) -> dict | None:
        unknown = set(changes) - set(SESSION_FIELDS)
        if unknown:
            raise ValueError(f"unknown session fields: {sorted(unknown)}")
        if changes:
            assignments = ", ".join(f"{name} = ?" for name in changes)
            self._conn.execute(
                f"UPDATE sessions SET {assignments}, updated_at = ? WHERE id = ?",
                (*changes.values(), now(), session_id),
            )
        return self._get_session(session_id)

    def _delete_session(self, session_id: int) -> bool:
        with self._conn:  # one transaction: the session goes with all its messages
            self._conn.execute("BEGIN")
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cursor.rowcount > 0

    def _list_sessions(self) -> list[dict]:
        rows = self._conn.execute(
            f"SELECT {SESSION_COLUMNS}, (SELECT count(*) FROM messages m"
            f" WHERE {SPOKEN}) AS message_count"
            " FROM sessions s ORDER BY s.updated_at DESC, s.id DESC"
        )
        return [session_from(row) for row in rows]

    async def get_session(self, session_id: int) -> dict | None:
        return await self._run(self._get_session, session_id)

    async def latest_session(self) -> dict | None:
        """The most recently used session, if any."""

        def latest() -> dict | None:
            row = self._conn.execute(
                f"SELECT {SESSION_COLUMNS} FROM sessions s"
                " ORDER BY s.updated_at DESC, s.id DESC LIMIT 1"
            ).fetchone()
            return session_from(row) if row else None

        return await self._run(latest)

    async def create_session(
        self,
        model: str,
        voice: str,
        system_prompt: str,
        *,
        expressions: bool = False,
        ollama_server: str | None = None,
        context_size: int = DEFAULT_CONTEXT_SIZE,
        keep_alive: int = DEFAULT_KEEP_ALIVE,
        vad_stop_ms: int = DEFAULT_VAD_STOP_MS,
        vad_level: str = DEFAULT_VAD_LEVEL,
        stt_engine: str = DEFAULT_STT_ENGINE,
        noise_filter: bool = DEFAULT_NOISE_FILTER,
        silence_timeout: int = DEFAULT_SILENCE_TIMEOUT,
        silence_message: str | None = None,
        reasoning: str = DEFAULT_REASONING,
        sound_tags: bool = False,
        sound_tag_prompt: str | None = None,
        prompt_id: int | None = None,
        compaction: str = DEFAULT_COMPACTION,
        compaction_keep: int = DEFAULT_COMPACTION_KEEP,
        compaction_prompt: str | None = None,
        chatterbox_server: str | None = None,
    ) -> dict:
        return await self._run(
            self._create_session,
            model,
            voice,
            system_prompt,
            expressions,
            ollama_server,
            context_size,
            keep_alive,
            vad_stop_ms,
            vad_level,
            stt_engine,
            noise_filter,
            silence_timeout,
            silence_message,
            reasoning,
            sound_tags,
            sound_tag_prompt,
            prompt_id,
            compaction,
            compaction_keep,
            compaction_prompt,
            chatterbox_server,
        )

    async def update_session(self, session_id: int, **changes: Any) -> dict | None:
        """Change some of model, Ollama server, voice, Chatterbox server, system
        prompt, expressions,
        context size, keep-alive time, speech pause and detection level, speech
        recogniser, noise suppression, silence timer (how long, and the text the model
        gets), reasoning, sound tags (whether, and the instruction), saved prompt id,
        compaction (how, how many messages it keeps, and the instruction in the chat)
        and name. None if no such session;
        IntegrityError for the id of a saved prompt that does not exist."""
        return await self._run(self._update_session, session_id, changes)

    async def name_session(self, session_id: int, name: str) -> bool:
        """Give a session that has no name yet ``name``; whether it took it. A name it
        has already (one the person typed, say) stays. Naming does not count as using
        the session."""

        def update() -> bool:
            cursor = self._conn.execute(
                "UPDATE sessions SET name = ? WHERE id = ? AND name IS NULL", (name, session_id)
            )
            return cursor.rowcount > 0

        return await self._run(update)

    async def delete_session(self, session_id: int) -> bool:
        """Delete a session and its messages for good. False if no such session."""
        return await self._run(self._delete_session, session_id)

    async def unused_sessions(self, since: datetime, keep_messages: int = 0) -> list[int]:
        """The ids of the sessions last used before ``since``, leaving out those with at
        least ``keep_messages`` messages (counted as the session list counts them,
        silences and random messages left out); 0 leaves none out."""

        def unused() -> list[int]:
            rows = self._conn.execute(
                "SELECT s.id FROM sessions s WHERE s.updated_at < ?"
                f" AND (? = 0 OR (SELECT count(*) FROM messages m WHERE {SPOKEN}) < ?)"
                " ORDER BY s.id",
                (timestamp(since), keep_messages, keep_messages),
            )
            return [row[0] for row in rows]

        return await self._run(unused)

    async def list_sessions(self) -> list[dict]:
        """All sessions, most recently used first, with their message counts."""
        return await self._run(self._list_sessions)

    # -- messages --

    def _messages(self, session_id: int, after: int | None) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id",
            (session_id, after or 0),
        )
        return [message_from(row) for row in rows]

    def _insert_message(self, session_id: int, stamp: str, message: dict[str, Any]) -> int:
        role, kind = message["role"], message.get("kind")
        if role not in ROLES:
            raise ValueError(f"invalid role {role!r}")
        if kind is not None and kind not in MESSAGE_KINDS:
            raise ValueError(f"invalid message kind {kind!r}")
        content = message["content"]
        cursor = self._conn.execute(
            "INSERT INTO messages"
            " (session_id, role, content, model, interrupted, kind, created_at,"
            " context_text, tool_calls, tool, random_group)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                content,
                message.get("model"),
                int(message.get("interrupted", False)),
                kind,
                stamp,
                other_text(message.get("context_text"), content),
                as_json(message.get("tool_calls")),
                as_json(message.get("tool")),
                message.get("random_group"),
            ),
        )
        return cursor.lastrowid

    def _add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        model: str | None,
        interrupted: bool,
        kind: str | None,
        context_text: str | None,
    ) -> dict:
        message = {
            "role": role,
            "content": content,
            "model": model,
            "interrupted": interrupted,
            "kind": kind,
            "context_text": context_text,
        }
        return self._add_messages(session_id, [message])[0]

    def _add_messages(
        self, session_id: int, messages: list[dict[str, Any]], update: dict | None = None
    ) -> list[dict]:
        stamp = now()
        with self._conn:  # one transaction: the messages and the session timestamp
            self._conn.execute("BEGIN")
            if update is not None:
                self._conn.execute(
                    "UPDATE messages SET content = ?, interrupted = ?, context_text = ?,"
                    " tool_calls = ? WHERE id = ?",
                    (
                        update["content"],
                        int(update["interrupted"]),
                        other_text(update.get("context_text"), update["content"]),
                        as_json(update.get("tool_calls")),
                        update["id"],
                    ),
                )
            ids = [self._insert_message(session_id, stamp, m) for m in messages]
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (stamp, session_id)
            )
        if not ids:
            return []
        rows = self._conn.execute(
            f"SELECT * FROM messages WHERE id IN ({', '.join('?' * len(ids))}) ORDER BY id", ids
        )
        return [message_from(row) for row in rows]

    async def messages(self, session_id: int, after: int | None = None) -> list[dict]:
        """A session's messages, oldest first; only those with an id above ``after`` if
        given (e.g. the ones not folded into the summary yet)."""
        return await self._run(self._messages, session_id, after)

    async def set_summary(self, session_id: int, summary: str, upto: int) -> None:
        """Store a session's summary of its messages up to and including id ``upto``.

        The messages themselves stay; the summary does not count as using the session.
        """

        def update() -> None:
            self._conn.execute(
                "UPDATE sessions SET summary = ?, summary_upto = ? WHERE id = ?",
                (summary, upto, session_id),
            )

        await self._run(update)

    async def set_context_usage(self, session_id: int, usage: dict[str, Any]) -> None:
        """Store how much of its context the session's last reply took (see the
        column's migration). It does not count as using the session."""

        def update() -> None:
            self._conn.execute(
                "UPDATE sessions SET context_usage = ? WHERE id = ?",
                (as_json(usage), session_id),
            )

        await self._run(update)

    async def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        *,
        model: str | None = None,
        interrupted: bool = False,
        kind: str | None = None,
        context_text: str | None = None,
    ) -> dict:
        """Append a message and mark the session as used; it is now the session's
        title, unless it is a silence or a random message (``kind``, one of
        ``MESSAGE_KINDS``).
        ``context_text`` is the text the call's context holds for it, if not
        ``content``."""
        return await self._run(
            self._add_message, session_id, role, content, model, interrupted, kind, context_text
        )

    async def add_messages(
        self, session_id: int, messages: list[dict[str, Any]], *, update: dict | None = None
    ) -> list[dict]:
        """Append several messages in one transaction, as ``add_message`` takes them
        (``role``, ``content``, and ``model``, ``interrupted``, ``kind``,
        ``context_text``, ``tool_calls``, ``tool`` and ``random_group`` where they
        apply), after
        changing the stored message ``update`` names by its ``id`` (its ``content``,
        ``interrupted``, ``context_text`` and ``tool_calls``), if given: a reply that
        called tools is stored whole or not at all, so no call is ever stored
        without its result, and a random message is stored with the message of the
        user it went with."""
        return await self._run(self._add_messages, session_id, messages, update)

    async def update_message(
        self,
        message_id: int,
        content: str,
        *,
        interrupted: bool,
        context_text: str | None = None,
    ) -> None:
        """Change a message's text (and the text the call's context holds for it, if
        not ``content``) and whether it was interrupted (a reply that went on after it
        was cut off), and mark its session as used."""

        def update() -> None:
            stamp = now()
            with self._conn:
                self._conn.execute("BEGIN")
                self._conn.execute(
                    "UPDATE messages SET content = ?, interrupted = ?, context_text = ?"
                    " WHERE id = ?",
                    (content, int(interrupted), other_text(context_text, content), message_id),
                )
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id ="
                    " (SELECT session_id FROM messages WHERE id = ?)",
                    (stamp, message_id),
                )

        await self._run(update)

    # -- the photo model, for every session --

    async def photo_settings(self) -> dict[str, Any]:
        """The photo model's ``server`` and ``model``, the owner's ``prompt`` and
        ``wording`` and ``camera_wording``, each None when not set, its ``keep_alive``
        (seconds) and its ``reasoning``."""

        def read() -> dict[str, Any]:
            row = self._conn.execute("SELECT * FROM photo_settings WHERE id = 1").fetchone()
            return {key: row[key] for key in PHOTO_SETTINGS}

        return await self._run(read)

    async def set_photo_settings(self, **values: str | int | None) -> None:
        """Change some of the photo settings (``PHOTO_SETTINGS``); None clears one."""
        unknown = set(values) - set(PHOTO_SETTINGS)
        if unknown:
            raise ValueError(f"unknown photo settings: {sorted(unknown)}")

        def write() -> None:
            if values:
                assignments = ", ".join(f"{name} = ?" for name in values)
                self._conn.execute(
                    f"UPDATE photo_settings SET {assignments} WHERE id = 1",
                    tuple(values.values()),
                )

        await self._run(write)

    # -- the app as a whole --

    def _app_settings(self) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM app_settings WHERE id = 1").fetchone()
        return {key: bool(row[key]) if key in APP_SWITCHES else row[key] for key in APP_SETTINGS}

    async def app_settings(self) -> dict[str, Any]:
        """The settings of the app as a whole (``APP_SETTINGS``)."""
        return await self._run(self._app_settings)

    async def set_app_settings(self, **values: bool | str) -> None:
        """Change some of the settings of the app as a whole (``APP_SETTINGS``)."""
        unknown = set(values) - set(APP_SETTINGS)
        if unknown:
            raise ValueError(f"unknown app settings: {sorted(unknown)}")

        def write() -> None:
            if values:
                assignments = ", ".join(f"{name} = ?" for name in values)
                self._conn.execute(
                    f"UPDATE app_settings SET {assignments} WHERE id = 1",
                    tuple(values.values()),
                )

        await self._run(write)

    # -- tools, for every session --

    def _get_tool(self, tool_id: int) -> Tool | None:
        row = self._conn.execute("SELECT * FROM tools WHERE id = ?", (tool_id,)).fetchone()
        return tool_from(row) if row else None

    async def list_tools(self) -> list[Tool]:
        """All tools, by name regardless of letter case, header values included."""

        def listing() -> list[Tool]:
            rows = self._conn.execute("SELECT * FROM tools ORDER BY name COLLATE NOCASE, id")
            return [tool_from(row) for row in rows]

        return await self._run(listing)

    async def get_tool(self, tool_id: int) -> Tool | None:
        return await self._run(self._get_tool, tool_id)

    async def create_tool(self, tool: Tool, limit: int | None = None) -> Tool | None:
        """Save a new tool; ToolNameTaken if another has its name, None if there are
        ``limit`` tools already."""

        def create() -> Tool | None:
            with self._conn:
                self._conn.execute("BEGIN")
                if limit is not None:
                    (count,) = self._conn.execute("SELECT count(*) FROM tools").fetchone()
                    if count >= limit:
                        return None
                columns = tool_columns(tool)
                stamp = now()
                try:
                    cursor = self._conn.execute(
                        f"INSERT INTO tools ({', '.join(columns)}, created_at, updated_at)"
                        f" VALUES ({', '.join('?' * (len(columns) + 2))})",
                        (*columns.values(), stamp, stamp),
                    )
                except sqlite3.IntegrityError as e:
                    raise (ToolNameTaken(tool.name) if "UNIQUE" in str(e) else e) from e
            return self._get_tool(cursor.lastrowid)

        return await self._run(create)

    async def update_tool(self, tool: Tool) -> Tool | None:
        """Store ``tool`` (by its id) as it is now; None if there is no such tool,
        ToolNameTaken if another has its name."""

        def update() -> Tool | None:
            columns = tool_columns(tool)
            assignments = ", ".join(f"{name} = ?" for name in columns)
            try:
                cursor = self._conn.execute(
                    f"UPDATE tools SET {assignments}, updated_at = ? WHERE id = ?",
                    (*columns.values(), now(), tool.id),
                )
            except sqlite3.IntegrityError as e:
                raise (ToolNameTaken(tool.name) if "UNIQUE" in str(e) else e) from e
            return self._get_tool(tool.id) if cursor.rowcount else None

        return await self._run(update)

    async def delete_tool(self, tool_id: int) -> bool:
        """Delete a tool for good; False if there is no such tool."""

        def delete() -> bool:
            return self._conn.execute("DELETE FROM tools WHERE id = ?", (tool_id,)).rowcount > 0

        return await self._run(delete)

    # -- random messages, for every session --

    def _get_random_group(self, group_id: int) -> Group | None:
        row = self._conn.execute("SELECT * FROM random_groups WHERE id = ?", (group_id,)).fetchone()
        return group_from(row) if row else None

    def _list_random_groups(self) -> list[Group]:
        rows = self._conn.execute("SELECT * FROM random_groups ORDER BY name COLLATE NOCASE, id")
        return [group_from(row) for row in rows]

    async def random_messages(self) -> tuple[str, list[Group]] | None:
        """What a message of the user draws from: where a random message goes and the
        groups, read together; None while the feature is off."""

        def read() -> tuple[str, list[Group]] | None:
            settings = self._app_settings()
            if not settings["random_messages"]:
                return None
            return settings["random_placement"], self._list_random_groups()

        return await self._run(read)

    async def list_random_groups(self) -> list[Group]:
        """All groups of random messages, by name regardless of letter case."""
        return await self._run(self._list_random_groups)

    async def get_random_group(self, group_id: int) -> Group | None:
        return await self._run(self._get_random_group, group_id)

    async def create_random_group(self, group: Group, limit: int | None = None) -> Group | None:
        """Save a new group; GroupNameTaken if another has its name, None if there are
        ``limit`` groups already."""

        def create() -> Group | None:
            with self._conn:
                self._conn.execute("BEGIN")
                if limit is not None:
                    (count,) = self._conn.execute("SELECT count(*) FROM random_groups").fetchone()
                    if count >= limit:
                        return None
                columns = group_columns(group)
                stamp = now()
                try:
                    cursor = self._conn.execute(
                        f"INSERT INTO random_groups ({', '.join(columns)}, created_at, updated_at)"
                        f" VALUES ({', '.join('?' * (len(columns) + 2))})",
                        (*columns.values(), stamp, stamp),
                    )
                except sqlite3.IntegrityError as e:
                    raise (GroupNameTaken(group.name) if "UNIQUE" in str(e) else e) from e
            return self._get_random_group(cursor.lastrowid)

        return await self._run(create)

    async def update_random_group(self, group: Group) -> Group | None:
        """Store ``group`` (by its id) as it is now; None if there is no such group,
        GroupNameTaken if another has its name. Messages already sent stay as they
        were sent."""

        def update() -> Group | None:
            columns = group_columns(group)
            assignments = ", ".join(f"{name} = ?" for name in columns)
            try:
                cursor = self._conn.execute(
                    f"UPDATE random_groups SET {assignments}, updated_at = ? WHERE id = ?",
                    (*columns.values(), now(), group.id),
                )
            except sqlite3.IntegrityError as e:
                raise (GroupNameTaken(group.name) if "UNIQUE" in str(e) else e) from e
            return self._get_random_group(group.id) if cursor.rowcount else None

        return await self._run(update)

    async def delete_random_group(self, group_id: int) -> bool:
        """Delete a group for good; False if there is no such group."""

        def delete() -> bool:
            cursor = self._conn.execute("DELETE FROM random_groups WHERE id = ?", (group_id,))
            return cursor.rowcount > 0

        return await self._run(delete)

    # -- saved prompts --

    def _get_prompt(self, prompt_id: int) -> dict | None:
        row = self._conn.execute("SELECT * FROM prompts WHERE id = ?", (prompt_id,)).fetchone()
        return dict(row) if row else None

    def _create_prompt(self, name: str, text: str) -> dict:
        stamp = now()
        try:
            cursor = self._conn.execute(
                "INSERT INTO prompts (name, text, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, text, stamp, stamp),
            )
        except sqlite3.IntegrityError as e:
            raise name_taken(e, name) from e
        return self._get_prompt(cursor.lastrowid)

    def _update_prompt(self, prompt_id: int, changes: dict[str, str]) -> dict | None:
        unknown = set(changes) - {"name", "text"}
        if unknown:
            raise ValueError(f"unknown prompt fields: {sorted(unknown)}")
        if changes:
            assignments = ", ".join(f"{name} = ?" for name in changes)
            try:
                self._conn.execute(
                    f"UPDATE prompts SET {assignments}, updated_at = ? WHERE id = ?",
                    (*changes.values(), now(), prompt_id),
                )
            except sqlite3.IntegrityError as e:
                raise name_taken(e, changes.get("name", "")) from e
        return self._get_prompt(prompt_id)

    async def list_prompts(self) -> list[dict]:
        """All saved prompts, by name regardless of letter case."""

        def listing() -> list[dict]:
            rows = self._conn.execute("SELECT * FROM prompts ORDER BY name COLLATE NOCASE, id")
            return [dict(row) for row in rows]

        return await self._run(listing)

    async def get_prompt(self, prompt_id: int) -> dict | None:
        return await self._run(self._get_prompt, prompt_id)

    async def create_prompt(self, name: str, text: str) -> dict:
        """Save a prompt under a new name; NameTaken if the name is in use."""
        return await self._run(self._create_prompt, name, text)

    async def update_prompt(self, prompt_id: int, **changes: str) -> dict | None:
        """Change a saved prompt's name and/or text. None if there is no such prompt;
        NameTaken if another one has the name."""
        return await self._run(self._update_prompt, prompt_id, changes)

    async def delete_prompt(self, prompt_id: int) -> bool:
        """Delete a saved prompt; sessions that came from it no longer name it (their
        text stays). False if there is no such prompt."""

        def delete() -> bool:
            return self._conn.execute("DELETE FROM prompts WHERE id = ?", (prompt_id,)).rowcount > 0

        return await self._run(delete)
