"""Tools: checking them, the requests they make, what the model gets of the answers,
their storage and their API."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from fakes import FakeBot, fake_upstreams
from fastapi.testclient import TestClient

from voicedm import tools
from voicedm.app import create_app
from voicedm.config import Config
from voicedm.storage import Storage, ToolNameTaken
from voicedm.tools import (
    CUT_OFF,
    ERROR,
    FAILED,
    NOT_RUN,
    OK,
    REFUSED,
    RESULT_CHARS,
    USER_AGENT,
    Parameter,
    Tool,
    ToolInvalid,
    ToolSet,
    build_request,
    call_tool,
    check_tool,
    public,
)

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))

WEATHER = {
    "name": "weather",
    "description": "The weather now in a city.",
    "method": "GET",
    "url": "http://tools.test/weather/{city}?units=metric",
    "parameters": [
        {"name": "city", "type": "text", "description": "The city.", "required": True},
        {"name": "days", "type": "number", "description": "", "required": False},
    ],
    "headers": [{"name": "X-Api-Key", "value": "secret-1"}],
}


def tool(id: int | None = None, **fields) -> Tool:
    return replace(check_tool({**WEATHER, **fields}), id=id)


# -- checking a tool --


def test_a_tool_is_checked_and_trimmed():
    checked = check_tool({**WEATHER, "name": "  weather ", "description": " Now. "})
    assert checked.name == "weather"
    assert checked.description == "Now."
    assert checked.method == "GET"
    assert checked.parameters[0] == Parameter("city", "text", "The city.", True)
    assert checked.headers == (("X-Api-Key", "secret-1"),)
    assert checked.enabled is True


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": ""}, "The name is needed."),
        ({"name": "get weather"}, "only letters, digits and underscores"),
        ({"name": "wetter-jetzt"}, "only letters, digits and underscores"),
        ({"name": "x" * 65}, "too long"),
        ({"method": "HEAD"}, "The method must be one of"),
        ({"url": ""}, "The URL is needed."),
        ({"url": "ftp://tools.test/{city}"}, "must start with http:// or https://"),
        ({"url": "tools.test/{city}"}, "must start with http:// or https://"),
        ({"url": "http:///weather/{city}"}, "needs a host"),
        ({"url": "http://{city}.test/"}, "not in its host"),
        ({"url": "http://me:pw@tools.test/{city}"}, "in a header, not in the URL"),
        ({"url": "http://tools.test:99999/{city}"}, "not a valid address"),
        ({"url": "http://tools.test/{city} now"}, "may not have spaces"),
        ({"url": "http://tools.test/{town}"}, "names {town}, which is not one of the parameters"),
        ({"url": "http://tools.test/{city}/{"}, "must enclose a parameter's name"),
        ({"url": "http://tools.test/{city}/}"}, "must enclose a parameter's name"),
        ({"url": "http://tools.test/{days}/{city}"}, "days is in the URL, so it must be required"),
        ({"parameters": {"city": "text"}}, "must be a list"),
        ({"parameters": [{"name": "city", "type": "date"}]}, "text, a number or yes/no"),
        ({"parameters": [{"name": "city"}, {"name": "city"}]}, "Two parameters are called city"),
        ({"parameters": [{"name": "city", "required": "yes"}]}, "must be true or false"),
        ({"parameters": [{"name": "city", "default": 1}]}, "unknown fields: default"),
        ({"headers": [{"name": "X-Key"}]}, "The header X-Key needs a value."),
        ({"headers": [{"name": "Host", "value": "x"}]}, "set by the server itself"),
        ({"headers": [{"name": "User-Agent", "value": "x"}]}, "set by the server itself"),
        ({"headers": [{"name": "X Key", "value": "x"}]}, "is not a header name"),
        ({"headers": [{"name": "X-Key", "value": "a\r\nB: c"}]}, "may not have line breaks"),
        (
            {"headers": [{"name": "X-Key", "value": "a"}, {"name": "x-key", "value": "b"}]},
            "is there twice",
        ),
        ({"enabled": "yes"}, "must be true or false"),
    ],
)
def test_a_tool_that_cannot_be_saved_is_refused_in_plain_words(fields, message):
    with pytest.raises(ToolInvalid, match=message.replace("{", r"\{").replace("(", r"\(")):
        check_tool({**WEATHER, **fields})


def test_a_tool_without_parameters_is_fine():
    checked = check_tool({"name": "time_now", "url": "https://clock.test/now"})
    assert checked.parameters == ()
    assert checked.definition() == {
        "type": "function",
        "function": {
            "name": "time_now",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }


def test_a_change_keeps_what_it_does_not_name_and_blank_header_values():
    stored = tool(id=7)
    changed = check_tool(
        {
            "description": "Weather.",
            "headers": [{"name": "x-api-key", "value": ""}, {"name": "Accept", "value": "a/b"}],
        },
        stored,
    )
    assert changed.id == 7
    assert changed.url == stored.url
    assert changed.headers == (("x-api-key", "secret-1"), ("Accept", "a/b"))
    replaced = check_tool({"headers": [{"name": "X-Api-Key", "value": "secret-2"}]}, stored)
    assert replaced.headers == (("X-Api-Key", "secret-2"),)
    assert check_tool({"headers": []}, stored).headers == ()


def test_the_api_never_gives_a_header_value_back():
    shown = public(tool(id=3))
    assert shown["headers"] == [{"name": "X-Api-Key", "set": True}]
    assert "secret-1" not in json.dumps(shown)


def test_definitions_are_the_same_bytes_whatever_the_order_tools_come_in():
    a = check_tool({"name": "b_tool", "url": "http://tools.test/b"})
    b = tool()
    c = check_tool({"name": "A_tool", "url": "http://tools.test/a", "enabled": True})
    off = check_tool({"name": "off", "url": "http://tools.test/off", "enabled": False})
    one = ToolSet.of([a, b, c, off])
    other = ToolSet.of([off, c, b, a])
    assert [t.name for t in one.tools] == ["A_tool", "b_tool", "weather"]
    assert json.dumps(one.definitions) == json.dumps(other.definitions)
    assert one.definitions[2] == {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The weather now in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city."},
                    "days": {"type": "number"},
                },
                "required": ["city"],
            },
        },
    }
    assert ToolSet.of([off]) is None
    assert ToolSet.of([]) is None


# -- the request --


def test_a_placeholder_is_url_encoded_and_the_rest_goes_in_the_query():
    prepared = build_request(tool(), {"city": "São Paulo/Centro?", "days": 2, "other": "x"})
    assert prepared.method == "GET"
    assert (
        prepared.url == "http://tools.test/weather/S%C3%A3o%20Paulo%2FCentro%3F?units=metric&days=2"
    )
    assert prepared.body is None
    assert prepared.headers == (("User-Agent", USER_AGENT), ("X-Api-Key", "secret-1"))


def test_a_query_without_one_of_its_own_and_a_fragment_dropped():
    t = check_tool(
        {
            "name": "find",
            "method": "DELETE",
            "url": "http://tools.test/items#top",
            "parameters": [{"name": "q"}, {"name": "all", "type": "boolean"}],
        }
    )
    prepared = build_request(t, {"q": "a&b=c", "all": True})
    assert prepared.url == "http://tools.test/items?q=a%26b%3Dc&all=true"
    assert prepared.body is None


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH"])
def test_other_methods_send_a_json_body_in_the_tools_order(method):
    t = check_tool(
        {
            "name": "note",
            "method": method,
            "url": "http://tools.test/notes/{book}",
            "parameters": [
                {"name": "book", "required": True},
                {"name": "text"},
                {"name": "stars", "type": "number"},
                {"name": "done", "type": "boolean"},
            ],
        }
    )
    prepared = build_request(t, {"done": "yes", "stars": "4.0", "text": "Ünï", "book": "a b"})
    assert prepared.method == method
    assert prepared.url == "http://tools.test/notes/a%20b"
    assert prepared.body == '{"text":"Ünï","stars":4.0,"done":true}'.encode()
    assert dict(prepared.headers)["Content-Type"] == "application/json"


def test_a_content_type_of_the_tools_own_replaces_json():
    t = check_tool(
        {
            "name": "note",
            "method": "POST",
            "url": "http://tools.test/notes",
            "parameters": [{"name": "text"}],
            "headers": [{"name": "Content-Type", "value": "application/vnd.notes+json"}],
        }
    )
    headers = build_request(t, {"text": "x"}).headers
    assert [v for n, v in headers if n.lower() == "content-type"] == ["application/vnd.notes+json"]


def test_no_body_without_arguments_for_it():
    t = check_tool({"name": "ping", "method": "POST", "url": "http://tools.test/ping"})
    prepared = build_request(t, {})
    assert prepared.body is None
    assert dict(prepared.headers) == {"User-Agent": USER_AGENT}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "Not run: the parameter city is required."),
        ({"city": "  "}, "Not run: the parameter city is required."),
        ({"city": "Oslo", "days": "many"}, "days must be a number, not “many”"),
        ({"city": "Oslo", "days": True}, "days must be a number"),
    ],
)
def test_arguments_that_do_not_fit_are_not_sent(arguments, message):
    with pytest.raises(tools.ArgumentProblem, match=message):
        build_request(tool(), arguments)


def test_numbers_keep_their_value_in_the_url():
    assert build_request(tool(), {"city": 7, "days": 3.0}).url.endswith("/7?units=metric&days=3")


# -- the answer --


def mock(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


async def test_the_answers_text_is_what_the_model_gets(caplog):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"temp": 21, "sky": "clear"})

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(handler))
    assert (result.outcome, result.status, result.cut) == (OK, 200, False)
    assert result.text == '{"temp":21,"sky":"clear"}'
    assert result.method == "GET"
    assert result.url == "http://tools.test/weather/Oslo?units=metric"
    (request,) = seen
    assert request.headers["user-agent"] == USER_AGENT
    assert request.headers["x-api-key"] == "secret-1"
    assert "cookie" not in request.headers


async def test_pretty_json_is_made_compact_and_other_text_left_as_it_is():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/json"):
            return httpx.Response(
                200,
                text='{\n  "a": [1, 2],\n  "b": "ü"\n}',
                headers={"content-type": "application/json"},
            )
        return httpx.Response(200, text="  line one\n  line two\n")

    t = check_tool(
        {
            "name": "t",
            "url": "http://tools.test/{p}",
            "parameters": [{"name": "p", "required": True}],
        }
    )
    assert (
        await call_tool(t, {"p": "json"}, transport=mock(handler))
    ).text == '{"a":[1,2],"b":"ü"}'
    assert (
        await call_tool(t, {"p": "text"}, transport=mock(handler))
    ).text == "  line one\n  line two\n"


async def test_a_long_answer_is_cut_and_the_model_told():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="é" * 50_000, headers={"content-type": "text/plain"})

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(handler))
    assert result.cut
    assert result.outcome == OK
    assert result.size == tools.READ_BYTES
    assert result.text == "é" * RESULT_CHARS + (
        f"\n[Cut here: the answer was longer than {RESULT_CHARS} characters.]"
    )


async def test_an_answer_just_under_the_limit_is_whole():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="x" * RESULT_CHARS, headers={"content-type": "text/plain"})

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(handler))
    assert (result.cut, result.text) == (False, "x" * RESULT_CHARS)


@pytest.mark.parametrize(
    ("response", "outcome", "text"),
    [
        (
            httpx.Response(200, content=b"\x89PNG\0", headers={"content-type": "image/png"}),
            REFUSED,
            "The tool answered with image/png, which is not text, so it was not read.",
        ),
        (
            httpx.Response(200, content=b"\x89PNG\0\0"),
            REFUSED,
            "The tool answered with something that is not text, so it was not read.",
        ),
        (
            httpx.Response(
                404, text="<h1>  No such\n city </h1>", headers={"content-type": "text/html"}
            ),
            ERROR,
            "The tool answered with an error: HTTP 404 Not Found: <h1> No such city </h1>",
        ),
        (
            httpx.Response(500, content=b""),
            ERROR,
            "The tool answered with an error: HTTP 500 Internal Server Error.",
        ),
        (httpx.Response(204), OK, "The tool answered with no text (HTTP 204)."),
        (httpx.Response(200, content=b"plain bytes"), OK, "plain bytes"),
        (
            httpx.Response(
                200,
                content="Grüße".encode("latin-1"),
                headers={"content-type": "text/plain; charset=latin-1"},
            ),
            OK,
            "Grüße",
        ),
    ],
)
async def test_what_the_model_gets_of_other_answers(response, outcome, text):
    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(lambda request: response))
    assert (result.outcome, result.text) == (outcome, text)
    assert result.status == response.status_code


async def test_an_unreachable_tool_is_a_plain_result():
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 111] Connection refused")

    def unknown(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno -2] Name or service not known")

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(refused))
    assert (result.outcome, result.status) == (FAILED, None)
    assert result.text == "The tool could not be reached: the connection was refused."
    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(unknown))
    assert result.text == "The tool could not be reached: its host name could not be found."


async def test_a_slow_tool_is_given_up_on():
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, text="late")

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(slow), limit=0.05)
    assert result.outcome == FAILED
    assert result.text == "The tool did not answer within 0.05 seconds."
    assert result.seconds < 1


async def test_arguments_that_do_not_fit_are_a_result_and_nothing_is_sent():
    sent = []
    result = await call_tool(tool(), {}, transport=mock(lambda r: sent.append(r)))
    assert (result.outcome, result.text) == (NOT_RUN, "Not run: the parameter city is required.")
    assert sent == []


async def test_redirects_are_followed_on_the_same_host_only():
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/weather/Oslo":
            return httpx.Response(302, headers={"location": "/v2/weather/Oslo"})
        if path == "/v2/weather/Oslo":
            return httpx.Response(301, headers={"location": "http://elsewhere.test/weather"})
        return httpx.Response(200, text="should not be reached")

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(handler))
    assert result.outcome == ERROR
    assert result.text == (
        "The tool's address redirected to another host (elsewhere.test), which is not followed."
    )

    def same(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/weather/Oslo":
            return httpx.Response(307, headers={"location": "/v2/Oslo"})
        assert request.headers["x-api-key"] == "secret-1"
        return httpx.Response(200, text="sunny")

    assert (await call_tool(tool(), {"city": "Oslo"}, transport=mock(same))).text == "sunny"

    def loop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": request.url.path + "x"})

    looped = await call_tool(tool(), {"city": "Oslo"}, transport=mock(loop))
    assert (looped.outcome, looped.text) == (ERROR, "The tool's address redirected too many times.")


async def test_a_redirect_to_another_scheme_or_port_is_not_followed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://tools.test/weather"})

    result = await call_tool(tool(), {"city": "Oslo"}, transport=mock(handler))
    assert result.outcome == ERROR


async def test_a_post_redirected_with_303_becomes_a_get_without_body():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.content, request.headers.get("content-type")))
        if request.url.path == "/notes":
            return httpx.Response(303, headers={"location": "/notes/1"})
        return httpx.Response(200, text="saved")

    t = check_tool(
        {
            "name": "note",
            "method": "POST",
            "url": "http://tools.test/notes",
            "parameters": [{"name": "text"}],
        }
    )
    assert (await call_tool(t, {"text": "hi"}, transport=mock(handler))).text == "saved"
    assert seen == [("POST", b'{"text":"hi"}', "application/json"), ("GET", b"", None)]


async def test_nothing_secret_is_logged(caplog):
    logged = []
    from loguru import logger

    sink = logger.add(lambda message: logged.append(str(message)), level="DEBUG")
    try:

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="the private answer")

        await call_tool(tool(), {"city": "Secretville"}, transport=mock(handler))
    finally:
        logger.remove(sink)
    text = "".join(logged)
    assert "Tool weather: GET → HTTP 200" in text
    for secret in ("secret-1", "Secretville", "the private answer"):
        assert secret not in text


def test_outcomes_have_distinct_names():
    assert len({OK, ERROR, FAILED, REFUSED, NOT_RUN, CUT_OFF}) == 6


# -- storage --


async def test_tools_are_stored_listed_by_name_changed_and_deleted(tmp_path):
    store = Storage(tmp_path / "test.db")
    try:
        weather = await store.create_tool(tool())
        clock = await store.create_tool(check_tool({"name": "Clock", "url": "http://tools.test/"}))
        assert [t.name for t in await store.list_tools()] == ["Clock", "weather"]
        assert weather.id is not None
        assert await store.get_tool(weather.id) == weather
        with pytest.raises(ToolNameTaken):
            await store.create_tool(check_tool({"name": "CLOCK", "url": "http://tools.test/"}))
        with pytest.raises(ToolNameTaken):
            await store.update_tool(check_tool({"name": "clock"}, weather))
        off = await store.update_tool(check_tool({"enabled": False}, weather))
        assert off == replace(weather, enabled=False)
        assert await store.delete_tool(clock.id)
        assert not await store.delete_tool(clock.id)
        assert await store.update_tool(check_tool({}, clock)) is None
        assert await store.create_tool(check_tool({"name": "c", "url": "http://t.test/"}), limit=2)
        assert (
            await store.create_tool(check_tool({"name": "d", "url": "http://t.test/"}), limit=2)
            is None
        )
    finally:
        store.close()
    reopened = Storage(tmp_path / "test.db")
    try:
        (_, stored) = await reopened.list_tools()  # c, weather
        assert stored.headers == (("X-Api-Key", "secret-1"),)
        assert stored.parameters == tool().parameters
        assert await reopened.app_settings() == {"name_sessions": True, "tools": True}
    finally:
        reopened.close()


# -- the API --


def tool_server(request: httpx.Request) -> httpx.Response:
    if request.url.host == "tools.test":
        return httpx.Response(
            200,
            json={
                "city": request.url.path.rsplit("/", 1)[-1],
                "key": request.headers.get("x-api-key"),
            },
        )
    return fake_upstreams(request)


def client_for(config: Config = CONFIG) -> TestClient:
    return TestClient(create_app(config, transport=mock(tool_server), bot=FakeBot()))


def test_tools_are_added_listed_changed_and_removed_through_the_api():
    with client_for() as client:
        assert client.get("/api/tools").json() == []
        created = client.post("/api/tools", json=WEATHER)
        assert created.status_code == 201
        weather = created.json()
        assert weather["headers"] == [{"name": "X-Api-Key", "set": True}]
        assert weather["enabled"] is True
        assert "secret-1" not in created.text
        listed = client.get("/api/tools")
        assert listed.json() == [weather]
        assert "secret-1" not in listed.text

        changed = client.patch(
            f"/api/tools/{weather['id']}",
            json={"enabled": False, "headers": [{"name": "X-Api-Key", "value": ""}]},
        )
        assert changed.status_code == 200
        assert changed.json() == {**weather, "enabled": False}

        assert client.post("/api/tools", json={**WEATHER, "name": "WEATHER"}).status_code == 409
        bad = client.post("/api/tools", json={**WEATHER, "name": "two words"})
        assert bad.status_code == 422
        assert bad.json()["detail"].startswith("The name may have only letters")
        assert client.post("/api/tools", json={**WEATHER, "colour": "red"}).status_code == 422
        assert client.post("/api/tools", json=[1]).status_code == 422
        assert client.patch("/api/tools/999", json={"enabled": True}).status_code == 404

        assert client.delete(f"/api/tools/{weather['id']}").status_code == 204
        assert client.delete(f"/api/tools/{weather['id']}").status_code == 404
        assert client.get("/api/tools").json() == []


def test_try_it_makes_the_request_with_the_saved_header_values():
    with client_for() as client:
        weather = client.post("/api/tools", json=WEATHER).json()
        draft = {**WEATHER, "headers": [{"name": "X-Api-Key", "value": ""}]}
        tried = client.post(
            "/api/tools/try",
            json={"tool": draft, "id": weather["id"], "arguments": {"city": "Oslo"}},
        )
        assert tried.status_code == 200
        body = tried.json()
        assert body["outcome"] == OK
        assert body["status"] == 200
        assert json.loads(body["result"]) == {"city": "Oslo", "key": "secret-1"}
        assert body["method"] == "GET"
        assert body["url"] == "http://tools.test/weather/Oslo?units=metric"
        assert body["cut"] is False
        assert isinstance(body["ms"], int)

        # Unsaved, with no name yet and no value for a header: refused in plain words.
        unsaved = {**WEATHER, "name": "", "headers": [{"name": "X-Api-Key", "value": ""}]}
        refused = client.post("/api/tools/try", json={"tool": unsaved, "arguments": {"city": "x"}})
        assert refused.status_code == 422
        assert refused.json()["detail"] == "The header X-Api-Key needs a value."
        unsaved["headers"] = []
        tried = client.post("/api/tools/try", json={"tool": unsaved, "arguments": {}})
        assert tried.json()["outcome"] == NOT_RUN
        assert tried.json()["result"] == "Not run: the parameter city is required."
        missing = client.post("/api/tools/try", json={"tool": WEATHER, "id": 999})
        assert missing.status_code == 404


def test_the_global_switch_is_an_app_setting():
    with client_for() as client:
        assert client.get("/api/app-settings").json()["tools"] is True
        assert client.patch("/api/app-settings", json={"tools": False}).json()["tools"] is False
        assert client.get("/api/app-settings").json()["tools"] is False


def test_tools_turned_off_on_the_server_have_no_api():
    off = Config(
        ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",), tools=False
    )
    with client_for(off) as client:
        assert client.get("/api/health").json()["tools"] is False
        for response in (
            client.get("/api/tools"),
            client.post("/api/tools", json=WEATHER),
            client.patch("/api/tools/1", json={}),
            client.delete("/api/tools/1"),
            client.post("/api/tools/try", json={"tool": WEATHER}),
        ):
            assert response.status_code == 404
            assert "turned off on this server" in response.json()["detail"]
