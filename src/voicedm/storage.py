"""SQLite storage for sessions, their messages, and saved system prompts.

One connection, used from worker threads via ``asyncio.to_thread`` so queries never
block the event loop; a lock serialises access to it. Schema changes are numbered
migrations tracked in SQLite's ``user_version`` and applied when the database opens.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from voicedm.config import (
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_FAST_PROVIDER,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_REASONING,
    DEFAULT_SILENCE_TIMEOUT,
    DEFAULT_STT_ENGINE,
    DEFAULT_VAD_STOP_MS,
)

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
    # The server the session's model is on may now be any LLM server, not only an
    # Ollama one, so its column is named for that. The names stored stay as they are.
    """
    ALTER TABLE sessions RENAME COLUMN ollama_server TO llm_server;
    """,
    # 20: "Prefer the fastest provider" (OpenRouter's ``provider.sort: "latency"``), on
    # unless turned off.
    """
    ALTER TABLE sessions ADD COLUMN fast_provider INTEGER NOT NULL DEFAULT 1;
    """,
    # 21: the OpenRouter models saved for the model screen, with enough of each that
    # the screen works without the catalogue; ``offered`` is whether the catalogue
    # last read lists it (NULL: not read since it was saved). And small facts about
    # the server's own state, such as whether the configured models were saved once.
    """
    CREATE TABLE saved_models (
        id               TEXT PRIMARY KEY,
        name             TEXT NOT NULL,
        context_length   INTEGER,
        prompt_price     TEXT,
        completion_price TEXT,
        reasoning        TEXT,
        created          INTEGER,
        offered          INTEGER,
        saved_at         TEXT NOT NULL
    );
    CREATE TABLE app_state (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    """,
]

# The ``app_state`` key that says the configured OpenRouter models were saved once.
SEEDED = "openrouter_models_seeded"
SAVED_MODEL_DETAILS = (
    "name",
    "context_length",
    "prompt_price",
    "completion_price",
    "reasoning",
    "created",
)

SESSION_FIELDS = (
    "model",
    "llm_server",
    "voice",
    "system_prompt",
    "expressions",
    "context_size",
    "keep_alive",
    "vad_stop_ms",
    "stt_engine",
    "silence_timeout",
    "silence_message",
    "reasoning",
    "fast_provider",
    "sound_tags",
    "sound_tag_prompt",
    "prompt_id",
)

# The kinds a message can have besides plain speech or reply (``kind`` null): a user
# message that told the model the user said nothing (see ``silence``).
SILENCE = "silence"
MESSAGE_KINDS = (SILENCE,)

# A session's columns (``s``) with its last message, from which its title is made.
# Worked out on each read rather than stored, so it never goes stale. A silence is
# not something said, so it is neither a title nor counted as a message.
SPOKEN = f"m.session_id = s.id AND m.kind IS NOT '{SILENCE}'"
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


def timestamp(moment: datetime) -> str:
    """A UTC timestamp in a fixed-width ISO 8601 form, so text order is time order."""
    return moment.astimezone(UTC).isoformat(timespec="milliseconds")


def now() -> str:
    return timestamp(datetime.now(UTC))


def auto_title(text: str) -> str:
    """A session title from a message: its start, cut at a word."""
    text = " ".join(text.split())
    if len(text) <= TITLE_LENGTH:
        return text
    return text[: TITLE_LENGTH - 1].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def session_from(row: sqlite3.Row) -> dict:
    session = dict(row)
    title = auto_title(session.pop("last_message") or "") or None
    flags = {name: bool(row[name]) for name in ("expressions", "sound_tags", "fast_provider")}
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
        llm_server: str | None,
        context_size: int,
        keep_alive: int,
        vad_stop_ms: int,
        stt_engine: str,
        silence_timeout: int,
        silence_message: str | None,
        reasoning: str,
        fast_provider: bool,
        sound_tags: bool,
        sound_tag_prompt: str | None,
        prompt_id: int | None,
    ) -> dict:
        stamp = now()
        cursor = self._conn.execute(
            "INSERT INTO sessions (created_at, updated_at, model, llm_server, voice,"
            " system_prompt, expressions, context_size, keep_alive, vad_stop_ms,"
            " stt_engine, silence_timeout, silence_message, reasoning, fast_provider,"
            " sound_tags, sound_tag_prompt, prompt_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                stamp,
                stamp,
                model,
                llm_server,
                voice,
                system_prompt,
                int(expressions),
                context_size,
                keep_alive,
                vad_stop_ms,
                stt_engine,
                silence_timeout,
                silence_message,
                reasoning,
                int(fast_provider),
                int(sound_tags),
                sound_tag_prompt,
                prompt_id,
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
        llm_server: str | None = None,
        context_size: int = DEFAULT_CONTEXT_SIZE,
        keep_alive: int = DEFAULT_KEEP_ALIVE,
        vad_stop_ms: int = DEFAULT_VAD_STOP_MS,
        stt_engine: str = DEFAULT_STT_ENGINE,
        silence_timeout: int = DEFAULT_SILENCE_TIMEOUT,
        silence_message: str | None = None,
        reasoning: str = DEFAULT_REASONING,
        fast_provider: bool = DEFAULT_FAST_PROVIDER,
        sound_tags: bool = False,
        sound_tag_prompt: str | None = None,
        prompt_id: int | None = None,
    ) -> dict:
        return await self._run(
            self._create_session,
            model,
            voice,
            system_prompt,
            expressions,
            llm_server,
            context_size,
            keep_alive,
            vad_stop_ms,
            stt_engine,
            silence_timeout,
            silence_message,
            reasoning,
            fast_provider,
            sound_tags,
            sound_tag_prompt,
            prompt_id,
        )

    async def update_session(self, session_id: int, **changes: Any) -> dict | None:
        """Change some of model, LLM server, voice, system prompt, expressions,
        context size, keep-alive time, speech pause, speech recogniser, silence timer
        (how long, and the text the model gets), reasoning, fastest provider, sound
        tags (whether, and the instruction) and saved prompt id. None if no such
        session; IntegrityError for the id of a saved prompt that does not exist."""
        return await self._run(self._update_session, session_id, changes)

    async def delete_session(self, session_id: int) -> bool:
        """Delete a session and its messages for good. False if no such session."""
        return await self._run(self._delete_session, session_id)

    async def unused_sessions(self, since: datetime) -> list[int]:
        """The ids of the sessions last used before ``since``."""

        def unused() -> list[int]:
            rows = self._conn.execute(
                "SELECT id FROM sessions WHERE updated_at < ? ORDER BY id", (timestamp(since),)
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
        return [{**dict(row), "interrupted": bool(row["interrupted"])} for row in rows]

    def _add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        model: str | None,
        interrupted: bool,
        kind: str | None,
    ) -> dict:
        if role not in ("user", "assistant"):
            raise ValueError(f"invalid role {role!r}")
        if kind is not None and kind not in MESSAGE_KINDS:
            raise ValueError(f"invalid message kind {kind!r}")
        stamp = now()
        with self._conn:  # one transaction: the message and the session timestamp
            self._conn.execute("BEGIN")
            cursor = self._conn.execute(
                "INSERT INTO messages"
                " (session_id, role, content, model, interrupted, kind, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, role, content, model, int(interrupted), kind, stamp),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (stamp, session_id)
            )
        row = self._conn.execute("SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,))
        message = dict(row.fetchone())
        return {**message, "interrupted": bool(message["interrupted"])}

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

    async def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        *,
        model: str | None = None,
        interrupted: bool = False,
        kind: str | None = None,
    ) -> dict:
        """Append a message and mark the session as used; it is now the session's
        title, unless it is a silence (``kind``, one of ``MESSAGE_KINDS``)."""
        return await self._run(
            self._add_message, session_id, role, content, model, interrupted, kind
        )

    async def update_message(self, message_id: int, content: str, *, interrupted: bool) -> None:
        """Change a message's text and whether it was interrupted (a reply that went
        on after it was cut off), and mark its session as used."""

        def update() -> None:
            stamp = now()
            with self._conn:
                self._conn.execute("BEGIN")
                self._conn.execute(
                    "UPDATE messages SET content = ?, interrupted = ? WHERE id = ?",
                    (content, int(interrupted), message_id),
                )
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id ="
                    " (SELECT session_id FROM messages WHERE id = ?)",
                    (stamp, message_id),
                )

        await self._run(update)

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

    # -- saved OpenRouter models (see ``openrouter.SavedModels``) --

    async def saved_models(self) -> list[dict]:
        """The saved OpenRouter models, in the order they were saved."""

        def listing() -> list[dict]:
            rows = self._conn.execute("SELECT * FROM saved_models ORDER BY saved_at, rowid")
            return [{**dict(row), "offered": _flag(row["offered"])} for row in rows]

        return await self._run(listing)

    async def save_model(self, row: dict[str, Any]) -> bool:
        """Save an OpenRouter model (``ModelInfo.row``), or bring the details of one
        saved already up to date. True if it was not saved before."""

        def save() -> bool:
            details = {name: row.get(name) for name in SAVED_MODEL_DETAILS}
            details["name"] = details["name"] or row["id"]
            known = self._conn.execute(
                "SELECT 1 FROM saved_models WHERE id = ?", (row["id"],)
            ).fetchone()
            if known:
                assignments = ", ".join(f"{name} = ?" for name in details)
                self._conn.execute(
                    f"UPDATE saved_models SET {assignments} WHERE id = ?",
                    (*details.values(), row["id"]),
                )
                return False
            names = ", ".join(details)
            self._conn.execute(
                f"INSERT INTO saved_models (id, {names}, offered, saved_at)"
                f" VALUES (?, {', '.join('?' for _ in details)}, ?, ?)",
                (row["id"], *details.values(), _stored_flag(row.get("offered")), now()),
            )
            return True

        return await self._run(save)

    async def remove_model(self, model: str) -> bool:
        """Take an OpenRouter model off the saved list. False if it was not on it."""

        def remove() -> bool:
            cursor = self._conn.execute("DELETE FROM saved_models WHERE id = ?", (model,))
            return cursor.rowcount > 0

        return await self._run(remove)

    async def refresh_saved_models(self, models: dict[str, dict[str, Any]]) -> None:
        """Bring the saved models up to date with a catalogue just read (id -> row):
        the details of each one it lists, and whether it lists it (``offered``)."""

        def refresh() -> None:
            with self._conn:
                self._conn.execute("BEGIN")
                saved = [r["id"] for r in self._conn.execute("SELECT id FROM saved_models")]
                for model in saved:
                    row = models.get(model)
                    if row is None:
                        self._conn.execute(
                            "UPDATE saved_models SET offered = 0 WHERE id = ?", (model,)
                        )
                        continue
                    details = {name: row.get(name) for name in SAVED_MODEL_DETAILS}
                    details["name"] = details["name"] or model
                    assignments = ", ".join(f"{name} = ?" for name in details)
                    self._conn.execute(
                        f"UPDATE saved_models SET {assignments}, offered = 1 WHERE id = ?",
                        (*details.values(), model),
                    )

        await self._run(refresh)

    async def seed_models(self, models: tuple[str, ...]) -> list[str]:
        """Save ``models`` (ids, with no details yet) if this has never been done for
        this database, and note that it was, so that models the owner removes later
        do not come back. The ids saved now; none after the first time."""

        def seed() -> list[str]:
            with self._conn:
                self._conn.execute("BEGIN")
                if self._conn.execute(
                    "SELECT 1 FROM app_state WHERE key = ?", (SEEDED,)
                ).fetchone():
                    return []
                added = []
                for model in models:
                    cursor = self._conn.execute(
                        "INSERT OR IGNORE INTO saved_models (id, name, saved_at) VALUES (?, ?, ?)",
                        (model, model, now()),
                    )
                    if cursor.rowcount:
                        added.append(model)
                self._conn.execute(
                    "INSERT INTO app_state (key, value) VALUES (?, ?)", (SEEDED, now())
                )
                return added

        return await self._run(seed)


def _flag(value: int | None) -> bool | None:
    return None if value is None else bool(value)


def _stored_flag(value: bool | None) -> int | None:
    return None if value is None else int(value)
