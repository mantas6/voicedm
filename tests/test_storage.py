import sqlite3

import pytest

from voicedm import storage
from voicedm.memory import build_context
from voicedm.photos import wrap
from voicedm.storage import MIGRATIONS, Storage, auto_title, migrate


@pytest.fixture
def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


def test_fresh_database_gets_the_schema(tmp_path):
    s = Storage(tmp_path / "sub" / "fresh.db")
    assert s.version == len(MIGRATIONS)
    conn = sqlite3.connect(tmp_path / "sub" / "fresh.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
    assert columns == {
        "id", "created_at", "updated_at", "model", "ollama_server", "voice", "chatterbox_server",
        "system_prompt", "summary", "summary_upto", "expressions", "context_size",
        "prompt_id", "keep_alive", "vad_stop_ms", "vad_level", "stt_engine", "noise_filter",
        "silence_timeout",
        "reasoning", "sound_tags", "sound_tag_prompt", "silence_message",
        "compaction", "compaction_keep", "compaction_prompt", "name", "context_usage",
    }  # fmt: skip
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    assert columns == {
        "id", "session_id", "role", "content", "model", "interrupted", "kind", "created_at",
        "context_text", "tool_calls", "tool", "random_group",
    }  # fmt: skip
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prompts)")}
    assert columns == {"id", "name", "text", "created_at", "updated_at"}
    columns = {row[1] for row in conn.execute("PRAGMA table_info(photo_settings)")}
    assert columns == {
        "id", "server", "model", "prompt", "keep_alive", "reasoning", "wording",
        "camera_wording",
    }  # fmt: skip
    assert conn.execute("SELECT * FROM photo_settings").fetchall() == [
        (1, None, None, None, 300, "off", None, None)
    ]
    assert conn.execute("SELECT * FROM app_settings").fetchall() == [(1, 1, 1, 0, "before")]
    columns = {row[1] for row in conn.execute("PRAGMA table_info(random_groups)")}
    assert columns == {
        "id", "name", "chance", "messages", "enabled", "created_at", "updated_at",
    }  # fmt: skip
    columns = {row[1] for row in conn.execute("PRAGMA table_info(tools)")}
    assert columns == {
        "id", "name", "description", "method", "url", "parameters", "headers", "enabled",
        "created_at", "updated_at",
    }  # fmt: skip
    conn.close()
    s.close()


async def test_data_survives_reopening(tmp_path):
    path = tmp_path / "test.db"
    s = Storage(path)
    session = await s.create_session("m", "v.wav", "be brief")
    await s.add_message(session["id"], "user", "hello")
    s.close()

    s = Storage(path)
    assert (await s.get_session(session["id"]))["system_prompt"] == "be brief"
    assert [m["content"] for m in await s.messages(session["id"])] == ["hello"]
    s.close()


def test_migrations_are_idempotent(tmp_path):
    conn = sqlite3.connect(tmp_path / "test.db", isolation_level=None)
    assert migrate(conn) == len(MIGRATIONS)
    assert migrate(conn) == len(MIGRATIONS)  # nothing left to apply, no error
    conn.close()


def test_new_migrations_apply_on_top_of_existing_data(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    migrate(conn)
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('t', 't', 'm', 'v', 'p')"
    )
    extra = "ALTER TABLE sessions ADD COLUMN extra TEXT NOT NULL DEFAULT 'x'"
    monkeypatch.setattr(storage, "MIGRATIONS", [*MIGRATIONS, extra])
    assert migrate(conn) == len(MIGRATIONS) + 1
    assert conn.execute("SELECT model, extra FROM sessions").fetchall() == [("m", "x")]
    conn.close()


def test_failed_migration_leaves_previous_version(tmp_path, monkeypatch):
    conn = sqlite3.connect(tmp_path / "test.db", isolation_level=None)
    migrate(conn)
    broken = "CREATE TABLE half (x INTEGER); INSERT INTO no_such_table VALUES (1)"
    monkeypatch.setattr(storage, "MIGRATIONS", [*MIGRATIONS, broken])
    with pytest.raises(sqlite3.OperationalError):
        migrate(conn)
    if conn.in_transaction:
        conn.execute("ROLLBACK")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert "half" not in tables
    conn.close()


def test_newer_database_is_refused(tmp_path):
    conn = sqlite3.connect(tmp_path / "test.db")
    conn.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="newer"):
        Storage(tmp_path / "test.db")


async def test_messages_keep_order_role_model_and_interruption(store):
    session = await store.create_session("m1", "v.wav", "")
    sid = session["id"]
    await store.add_message(sid, "user", "What is two plus two?")
    await store.add_message(sid, "assistant", "Four.", model="m1")
    await store.add_message(sid, "user", "And three?")
    await store.add_message(sid, "assistant", "Three plus", model="m2", interrupted=True)
    messages = await store.messages(sid)
    assert [(m["role"], m["content"], m["model"], m["interrupted"]) for m in messages] == [
        ("user", "What is two plus two?", None, False),
        ("assistant", "Four.", "m1", False),
        ("user", "And three?", None, False),
        ("assistant", "Three plus", "m2", True),
    ]
    with pytest.raises(ValueError):
        await store.add_message(sid, "system", "nope")


async def test_a_reply_that_went_on_is_updated_in_place(store):
    session = await store.create_session("m1", "v.wav", "")
    sid = session["id"]
    await store.add_message(sid, "user", "Tell me a story.")
    cut = await store.add_message(sid, "assistant", "Once upon", model="m1", interrupted=True)
    before = (await store.get_session(sid))["updated_at"]
    await store.update_message(cut["id"], "Once upon a time. The end.", interrupted=False)
    messages = await store.messages(sid)
    assert [(m["id"], m["content"], m["model"], m["interrupted"]) for m in messages[1:]] == [
        (cut["id"], "Once upon a time. The end.", "m1", False)
    ]
    stored = await store.get_session(sid)
    assert stored["title"] == "Once upon a time. The end."
    assert stored["updated_at"] >= before


async def test_a_message_keeps_the_text_the_context_held_where_it_differs(store):
    session = await store.create_session("m1", "v.wav", "")
    sid = session["id"]
    await store.add_message(sid, "user", "Hi there.", context_text=" Hi  there.")
    await store.add_message(sid, "assistant", "Same.", model="m1", context_text="Same.")
    await store.add_message(sid, "user", "Older.")
    cut = await store.add_message(
        sid, "assistant", "Once upon", model="m1", interrupted=True, context_text="Once\nupon"
    )
    messages = await store.messages(sid)
    assert [m["context_text"] for m in messages] == [" Hi  there.", None, None, "Once\nupon"]
    await store.update_message(
        cut["id"], "Once upon a time.", interrupted=False, context_text="Once\nupon a time."
    )
    assert (await store.messages(sid))[-1]["context_text"] == "Once\nupon a time."
    await store.update_message(cut["id"], "The end.", interrupted=False, context_text="The end.")
    assert (await store.messages(sid))[-1]["context_text"] is None


def test_messages_from_before_have_no_context_text(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    added = next(i for i, m in enumerate(MIGRATIONS) if "context_text" in m)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:added])
    conn = sqlite3.connect(path, isolation_level=None)
    migrate(conn)
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('t', 't', 'm', 'v', 'p')"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at)"
        " VALUES (1, 'assistant', 'Hello there.', 't')"
    )
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS)
    assert migrate(conn) == len(MIGRATIONS)
    assert conn.execute("SELECT content, context_text FROM messages").fetchall() == [
        ("Hello there.", None)
    ]
    conn.close()


async def test_the_last_message_is_the_title(store):
    session = await store.create_session("m", "v", "p")
    other = await store.create_session("m", "v", "p")
    assert session["title"] is None
    await store.add_message(session["id"], "user", "Tell me  about\nthe moon")
    assert (await store.get_session(session["id"]))["title"] == "Tell me about the moon"
    await store.add_message(session["id"], "assistant", "It is " + "very " * 20, model="m")
    title = (await store.get_session(session["id"]))["title"]
    assert title.startswith("It is very") and title.endswith("very…")
    assert (await store.latest_session())["title"] == title
    listed = {s["id"]: s["title"] for s in await store.list_sessions()}
    assert listed == {session["id"]: title, other["id"]: None}


async def test_title_cannot_be_set(store):
    session = await store.create_session("m", "v", "p")
    with pytest.raises(ValueError):
        await store.update_session(session["id"], title="Mine")


def test_auto_title_truncates_at_a_word():
    title = auto_title("word " * 30)
    assert len(title) <= storage.TITLE_LENGTH
    assert title.endswith("word…")


async def test_sessions_list_most_recently_used_first(store):
    a = await store.create_session("m", "v", "p")
    b = await store.create_session("m", "v", "p")
    assert [s["id"] for s in await store.list_sessions()] == [b["id"], a["id"]]
    assert (await store.latest_session())["id"] == b["id"]
    await store.add_message(a["id"], "user", "hello")
    listed = await store.list_sessions()
    assert [(s["id"], s["message_count"]) for s in listed] == [(a["id"], 1), (b["id"], 0)]


async def test_update_session(store):
    session = await store.create_session("m", "v", "p")
    updated = await store.update_session(session["id"], model="m2", system_prompt="")
    assert (updated["model"], updated["voice"], updated["system_prompt"]) == ("m2", "v", "")
    assert updated["updated_at"] >= session["updated_at"]
    assert await store.update_session(999, model="x") is None
    with pytest.raises(ValueError):
        await store.update_session(session["id"], summary="no")


async def test_expressions_are_off_unless_set_and_read_back_as_a_flag(store):
    plain = await store.create_session("m", "v", "p")
    assert plain["expressions"] is False
    assert (await store.create_session("m", "v", "p", expressions=True))["expressions"] is True
    assert (await store.update_session(plain["id"], expressions=True))["expressions"] is True
    assert (await store.get_session(plain["id"]))["expressions"] is True
    assert (await store.latest_session())["expressions"] is True
    assert {s["expressions"] for s in await store.list_sessions()} == {True}
    assert (await store.update_session(plain["id"], expressions=False))["expressions"] is False


async def test_summary_and_messages_after_it(store):
    session = await store.create_session("m", "v", "p")
    sid = session["id"]
    assert (session["summary"], session["summary_upto"]) == ("", None)
    ids = [(await store.add_message(sid, "user", f"m{i}"))["id"] for i in range(4)]
    before = (await store.get_session(sid))["updated_at"]
    await store.set_summary(sid, "Talked about m0 and m1.", ids[1])
    stored = await store.get_session(sid)
    assert (stored["summary"], stored["summary_upto"]) == ("Talked about m0 and m1.", ids[1])
    assert stored["updated_at"] == before  # summarising is not using the session
    assert [m["content"] for m in await store.messages(sid, after=ids[1])] == ["m2", "m3"]
    assert len(await store.messages(sid)) == 4  # folded messages stay
    assert len(await store.messages(sid, after=None)) == 4


async def test_delete_session_removes_it_with_its_messages(store):
    keep = await store.create_session("m", "v", "p")
    gone = await store.create_session("m", "v", "p")
    await store.add_message(keep["id"], "user", "stays")
    await store.add_message(gone["id"], "user", "goes")
    await store.add_message(gone["id"], "assistant", "goes too", model="m")
    assert await store.delete_session(gone["id"]) is True
    assert await store.get_session(gone["id"]) is None
    assert await store.messages(gone["id"]) == []
    assert [s["id"] for s in await store.list_sessions()] == [keep["id"]]
    assert [m["content"] for m in await store.messages(keep["id"])] == ["stays"]
    assert await store.delete_session(gone["id"]) is False  # already gone
    assert await store.delete_session(999) is False


async def test_session_ids_are_never_reused(store):
    first = await store.create_session("m", "v", "p")
    last = await store.create_session("m", "v", "p")
    await store.delete_session(last["id"])
    new = await store.create_session("m", "v", "p")
    assert new["id"] > last["id"]
    await store.delete_session(first["id"])
    await store.delete_session(new["id"])
    assert (await store.create_session("m", "v", "p"))["id"] > new["id"]  # even when empty


def test_version_1_database_is_rebuilt_with_its_data(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:1])
    assert migrate(conn) == 1
    for sid, title in ((1, "one"), (2, None), (5, "five")):
        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at, model, voice,"
            " system_prompt, summary, summary_upto) VALUES (?, ?, 'c', 'u', 'm', 'v', '', 's', 3)",
            (sid, title),
        )
    for mid, sid in ((1, 1), (2, 5), (3, 5)):
        conn.execute(
            "INSERT INTO messages (id, session_id, role, content, created_at)"
            " VALUES (?, ?, 'user', 'hi', 't')",
            (mid, sid),
        )
    # All but the title, which a later migration drops.
    columns = "id, created_at, updated_at, model, voice, system_prompt, summary, summary_upto"
    before = conn.execute(f"SELECT {columns} FROM sessions ORDER BY id").fetchall()
    conn.close()
    monkeypatch.undo()

    s = Storage(path)  # migrates to the current version
    assert s.version == len(MIGRATIONS)
    conn = sqlite3.connect(path)
    assert conn.execute(f"SELECT {columns} FROM sessions ORDER BY id").fetchall() == before
    assert conn.execute("SELECT DISTINCT expressions FROM sessions").fetchall() == [(0,)]
    assert conn.execute("SELECT id, session_id FROM messages ORDER BY id").fetchall() == [
        (1, 1),
        (2, 5),
        (3, 5),
    ]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert "sessions_new" not in tables
    assert "messages_session" in tables  # the index survived
    conn.close()
    # Foreign keys are enforced again, and new ids continue after the highest old one.
    with pytest.raises(sqlite3.IntegrityError):
        s._conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at)"
            " VALUES (999, 'user', 'orphan', 't')"
        )
    new_id = s._conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', '')"
    ).lastrowid
    assert new_id == 6
    s.close()


async def test_version_4_database_loses_the_silent_actions_setting(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:4])
    assert migrate(conn) == 4
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " expressions, silent_actions) VALUES ('c', 'u', 'm', 'v', 'p', 1, 1)"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'hi', 't')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert "silent_actions" not in session
    assert (session["model"], session["expressions"]) == ("m", True)
    assert [m["content"] for m in await s.messages(1)] == ["hi"]
    s.close()


async def test_version_5_database_loses_its_stored_titles(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:5])
    assert migrate(conn) == 5
    for title in ("Set by hand", None):
        conn.execute(
            "INSERT INTO sessions (title, created_at, updated_at, model, voice, system_prompt)"
            " VALUES (?, 'c', 'u', 'm', 'v', 'p')",
            (title,),
        )
    for content in ("First", "Last"):
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at)"
            " VALUES (1, 'user', ?, 't')",
            (content,),
        )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    assert [(x["id"], x["title"]) for x in await s.list_sessions()] == [(2, None), (1, "Last")]
    assert [m["content"] for m in await s.messages(1)] == ["First", "Last"]
    s.close()


async def test_version_6_database_gets_sessions_without_a_server(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:6])
    assert migrate(conn) == 6
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " summary, summary_upto, expressions) VALUES ('c', 'u', 'm', 'v', 'p', 'S', 1, 1)"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'hi', 't')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    # Its server is found when it is used.
    assert session["ollama_server"] is None
    assert (session["model"], session["summary"], session["expressions"]) == ("m", "S", True)
    assert [m["content"] for m in await s.messages(1)] == ["hi"]
    s.close()


async def test_a_session_stores_its_ollama_server(store):
    session = await store.create_session("m", "v", "p", ollama_server="gpu.example.lan:11434")
    assert session["ollama_server"] == "gpu.example.lan:11434"
    assert (await store.create_session("m", "v", "p"))["ollama_server"] is None
    moved = await store.update_session(session["id"], model="n", ollama_server="cpu.example.lan")
    assert (moved["model"], moved["ollama_server"]) == ("n", "cpu.example.lan")


async def test_version_7_database_gets_an_empty_prompt_library(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:7])
    assert migrate(conn) == 7
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, ollama_server, voice,"
        " system_prompt, summary, summary_upto, expressions)"
        " VALUES ('c', 'u', 'm', 'gpu.example.lan:11434', 'v', 'Be brief.', 'S', 1, 1)"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'hi', 't')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["system_prompt"], session["ollama_server"], session["summary"]) == (
        "Be brief.",
        "gpu.example.lan:11434",
        "S",
    )
    assert [m["content"] for m in await s.messages(1)] == ["hi"]
    assert await s.list_prompts() == []
    assert (await s.create_prompt("Brief", "Be brief."))["id"] == 1
    s.close()


async def test_version_8_database_gets_the_context_size_it_ran_with(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:8])
    assert migrate(conn) == 8
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, ollama_server, voice,"
        " system_prompt, summary, summary_upto, expressions)"
        " VALUES ('c', 'u', 'm', 'gpu.example.lan:11434', 'v', 'Be brief.', 'S', 1, 1)"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'hi', 't')"
    )
    conn.execute(
        "INSERT INTO prompts (name, text, created_at, updated_at) VALUES ('P', 'T', 'c', 'u')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert session["context_size"] == 4096
    assert (session["model"], session["system_prompt"], session["summary"]) == (
        "m",
        "Be brief.",
        "S",
    )
    assert session["updated_at"] == "u"  # not counted as a use
    assert [m["content"] for m in await s.messages(1)] == ["hi"]
    assert [p["name"] for p in await s.list_prompts()] == ["P"]
    s.close()


async def test_version_9_database_gets_sessions_from_no_saved_prompt(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:9])
    assert migrate(conn) == 9
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " context_size) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 8192)"
    )
    conn.execute(
        "INSERT INTO prompts (name, text, created_at, updated_at)"
        " VALUES ('Brief', 'Be brief.', 'c', 'u')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["prompt_id"], session["system_prompt"], session["context_size"]) == (
        None,
        "Be brief.",
        8192,
    )
    assert session["updated_at"] == "u"
    s.close()


async def test_version_10_database_keeps_models_loaded_for_two_hours(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:10])
    assert migrate(conn) == 10
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " context_size) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 8192)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["keep_alive"], session["context_size"]) == (7200, 8192)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_keep_alive_time(store):
    session = await store.create_session("m", "v", "p")
    assert session["keep_alive"] == 7200
    forever = await store.create_session("m", "v", "p", keep_alive=-1)
    assert forever["keep_alive"] == -1
    changed = await store.update_session(session["id"], keep_alive=300)
    assert changed["keep_alive"] == 300
    assert (await store.get_session(session["id"]))["keep_alive"] == 300


async def test_a_session_names_its_saved_prompt_until_that_is_deleted(store):
    brief = await store.create_prompt("Brief", "Be brief.")
    session = await store.create_session("m", "v", "Be brief.", prompt_id=brief["id"])
    assert session["prompt_id"] == brief["id"]
    other = await store.create_session("m", "v", "p")
    assert other["prompt_id"] is None
    assert (await store.update_session(other["id"], prompt_id=brief["id"]))["prompt_id"] == brief[
        "id"
    ]
    with pytest.raises(sqlite3.IntegrityError):
        await store.update_session(other["id"], prompt_id=brief["id"] + 1)
    assert await store.delete_prompt(brief["id"])
    for s in await store.list_sessions():
        assert (s["prompt_id"], s["system_prompt"]) in ((None, "Be brief."), (None, "p"))


async def test_a_session_stores_its_context_size(store):
    session = await store.create_session("m", "v", "p")
    assert session["context_size"] == 4096
    bigger = await store.create_session("m", "v", "p", context_size=16384)
    assert bigger["context_size"] == 16384
    changed = await store.update_session(session["id"], context_size=8192)
    assert changed["context_size"] == 8192
    assert (await store.get_session(session["id"]))["context_size"] == 8192
    assert {s["context_size"] for s in await store.list_sessions()} == {8192, 16384}


async def test_saved_prompts_are_listed_by_name(store):
    pirate = await store.create_prompt("pirate", "Talk like a pirate.")
    brief = await store.create_prompt("Brief", "Be brief.")
    empty = await store.create_prompt("No prompt", "")
    assert pirate["created_at"] == pirate["updated_at"]
    listed = await store.list_prompts()
    assert [(p["id"], p["name"], p["text"]) for p in listed] == [
        (brief["id"], "Brief", "Be brief."),
        (empty["id"], "No prompt", ""),
        (pirate["id"], "pirate", "Talk like a pirate."),
    ]
    assert await store.get_prompt(pirate["id"]) == pirate
    assert await store.get_prompt(999) is None


async def test_saved_prompt_names_are_unique_whatever_the_case(store):
    await store.create_prompt("Brief", "Be brief.")
    other = await store.create_prompt("Long", "Go on at length.")
    with pytest.raises(storage.NameTaken):
        await store.create_prompt("brief", "Something else.")
    with pytest.raises(storage.NameTaken):
        await store.update_prompt(other["id"], name="BRIEF")
    with pytest.raises(sqlite3.IntegrityError):  # an empty name is not a clash
        await store.create_prompt("", "x")
    assert [p["name"] for p in await store.list_prompts()] == ["Brief", "Long"]


async def test_update_and_delete_a_saved_prompt(store):
    prompt = await store.create_prompt("Brief", "Be brief.")
    renamed = await store.update_prompt(prompt["id"], name="Short")
    assert (renamed["name"], renamed["text"]) == ("Short", "Be brief.")
    changed = await store.update_prompt(prompt["id"], text="Be very brief.")
    assert (changed["name"], changed["text"]) == ("Short", "Be very brief.")
    assert changed["updated_at"] >= prompt["updated_at"]
    assert changed["created_at"] == prompt["created_at"]
    assert await store.update_prompt(prompt["id"]) == changed  # nothing to change
    with pytest.raises(ValueError):
        await store.update_prompt(prompt["id"], created_at="x")
    assert await store.update_prompt(999, name="x") is None
    assert await store.delete_prompt(prompt["id"]) is True
    assert await store.delete_prompt(prompt["id"]) is False
    assert await store.list_prompts() == []


async def test_saved_prompts_outlive_the_sessions(store):
    session = await store.create_session("m", "v", "Be brief.")
    prompt = await store.create_prompt("Brief", "Be brief.")
    await store.delete_session(session["id"])
    assert await store.get_prompt(prompt["id"]) == prompt


async def test_a_session_from_before_compacts_as_before(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    added = next(i for i, m in enumerate(MIGRATIONS) if "compaction" in m)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:added])
    assert migrate(conn) == added
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', 'p')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["compaction"], session["compaction_keep"]) == ("separate", -1)
    assert session["compaction_prompt"] is None and session["updated_at"] == "u"
    s.close()


async def test_photos_sent_before_the_wording_was_a_setting_stay_as_they_were(
    tmp_path, monkeypatch
):
    """The photo settings get the built-in wordings; a photo stored before keeps its
    text, is still a photo in its title, and goes to the model as it went."""
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    added = next(i for i, m in enumerate(MIGRATIONS) if "camera_wording" in m)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:added])
    assert migrate(conn) == added
    conn.execute("UPDATE photo_settings SET model = 'eyes:4b', server = 'a:1', prompt = 'Look.'")
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', 'p')"
    )
    sent = wrap("A sign reads STOP.")
    conn.execute(
        "INSERT INTO messages (session_id, role, content, kind, created_at)"
        " VALUES (1, 'user', ?, 'photo', 'c')",
        (sent,),
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    settings = await s.photo_settings()
    assert (settings["model"], settings["prompt"]) == ("eyes:4b", "Look.")
    assert (settings["wording"], settings["camera_wording"]) == (None, None)
    (message,) = await s.messages(1)
    assert (message["content"], message["context_text"]) == (sent, None)
    assert build_context(await s.get_session(1), [message]) == [{"role": "user", "content": sent}]
    assert (await s.get_session(1))["title"] == "Photo: A sign reads STOP."
    s.close()


async def test_a_session_stores_how_it_compacts(store):
    session = await store.create_session("m", "v", "p")
    assert (session["compaction"], session["compaction_keep"]) == ("separate", -1)
    assert session["compaction_prompt"] is None
    other = await store.create_session(
        "m", "v", "p", compaction="chat", compaction_keep=4, compaction_prompt="Sum up."
    )
    assert (other["compaction"], other["compaction_keep"]) == ("chat", 4)
    assert other["compaction_prompt"] == "Sum up."
    updated = await store.update_session(
        session["id"], compaction="chat", compaction_keep=0, compaction_prompt="Briefly."
    )
    assert (updated["compaction"], updated["compaction_keep"]) == ("chat", 0)
    assert updated["compaction_prompt"] == "Briefly."
