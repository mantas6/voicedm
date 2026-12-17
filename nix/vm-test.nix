# NixOS VM test: the module on a server with its firewall on, fake Ollama, OpenRouter
# and Chatterbox next to it (two Ollama servers with a model each, the second of which
# gives its model at most 8192 tokens of context, and a third configured one that is
# down), and a client machine that checks the API and makes two real WebRTC calls:
# one with a spoken question (Silero VAD and Whisper run on the server, so the
# hardened unit is shown to run inference, not just to start) and a typed message
# after it, and one that moves between OpenRouter and Ollama models once an
# OpenRouter key is stored through the API.
{
  pkgs,
  module,
  callClientPython,
}:
let
  # A pinned faster-whisper model, so the sandboxed test needs no network (about 75 MB).
  whisperTinyEn =
    let
      rev = "0d3d19a32d3338f10357c0889762bd8d64bbdeba";
      file =
        name: hash:
        pkgs.fetchurl {
          url = "https://huggingface.co/Systran/faster-whisper-tiny.en/resolve/${rev}/${name}";
          inherit hash;
        };
    in
    pkgs.linkFarm "faster-whisper-tiny.en" {
      "config.json" = file "config.json" "sha256-FLG0IakDSbxVG4gUYUJrVhqHQEnLnkxIZPLKOE9qfMU=";
      "model.bin" = file "model.bin" "sha256-Glr64GpNuRyXXJqdeL5cwRDuTqAirVfVVJLkVQ6Tayo=";
      "tokenizer.json" = file "tokenizer.json" "sha256-kpxSUkCUNtzhs4p10au8teEy0XDY4yTk4E7ZFfotIt8=";
      "vocabulary.txt" = file "vocabulary.txt" "sha256-/3dYh0bTolldMqtbaf/XuVziRBrFdTPLZvw+tXWhFc8=";
    };

  # The question the client speaks, synthesised at build time.
  question = pkgs.runCommand "question.wav" { nativeBuildInputs = [ pkgs.espeak-ng ]; } ''
    espeak-ng -s 140 -w $out "What is the capital of France?"
  '';

  # The key the fake OpenRouter takes. Not a real key, and not shaped like one.
  openrouterKey = "vm-test-key-0123456789abcdef";

  stub = name: port: args: {
    description = "Fake ${name} for the VM test";
    wantedBy = [ "multi-user.target" ];
    before = [ "voicedm.service" ];
    serviceConfig.ExecStart = "${pkgs.python3}/bin/python3 ${./upstream_stub.py} ${name} ${toString port} ${args}";
  };
in
pkgs.testers.runNixOSTest {
  name = "voicedm";

  nodes.server = {
    imports = [ module ];
    services.voicedm = {
      enable = true;
      openFirewall = true;
      ollamaUrls = [
        "http://127.0.0.1:11434"
        "http://127.0.0.1:11435/"
        "http://127.0.0.1:11439" # nothing listens here
      ];
      chatterboxUrl = "http://127.0.0.1:8004";
      whisperModelPath = whisperTinyEn;
      openrouter.models = [ "stub/plain-model" ];
      environment.VOICEDM_TTS_TIMEOUT = 30;
      environment.VOICEDM_OPENROUTER_URL = "http://127.0.0.1:8090/api/v1";
    };
    systemd.services.fake-ollama = stub "ollama" 11434 "";
    systemd.services.fake-ollama-2 = stub "ollama" 11435 "second-model:latest 8192";
    systemd.services.fake-chatterbox = stub "chatterbox" 8004 "";
    systemd.services.fake-openrouter = stub "openrouter" 8090 openrouterKey;
    networking.firewall.enable = true;
    virtualisation.memorySize = 2048;
    virtualisation.cores = 2;
  };

  nodes.client = {
    environment.systemPackages = [ pkgs.curl ];
    virtualisation.memorySize = 1024;
  };

  testScript = ''
    import json

    KEY = "${openrouterKey}"

    def get(path):
        return json.loads(client.succeed(f"curl -sf 'http://server:8780{path}'"))

    def send(method, path, body):
        return json.loads(client.succeed(
            f"curl -sf -X {method} -H 'content-type: application/json' "
            f"-d '{json.dumps(body)}' http://server:8780{path}"
        ))

    def status(method, path, body=None):
        """The HTTP status and the body of a request that may fail."""
        data = f"-H 'content-type: application/json' -d '{json.dumps(body)}' " if body else ""
        out = client.succeed(
            f"curl -s -o /tmp/answer -w '%{{http_code}}' -X {method} {data}"
            f"http://server:8780{path}; echo; cat /tmp/answer"
        )
        code, _, answer = out.partition("\n")
        return int(code), answer

    def key_file():
        """The key file's mode, checking that it belongs to the service as the database
        does. systemd keeps a DynamicUser's state directory owned by "nobody" on disk
        and maps it to the service's own user inside the service; what keeps others
        out is /var/lib/private, which only root may enter."""
        print(server.succeed("stat -c '%n %a %U' /var/lib/private /var/lib/private/voicedm/*"))
        mode, owner = server.succeed(
            "stat -c '%a %u' /var/lib/private/voicedm/openrouter-key"
        ).split()
        database = server.succeed("stat -c %u /var/lib/private/voicedm/voicedm.db").strip()
        assert owner == database, (owner, database)
        server.succeed("stat -c '%a %U' /var/lib/private | grep -qx '700 root'")
        return mode

    start_all()
    server.wait_for_unit("voicedm.service")
    server.wait_for_open_port(8780)
    client.wait_for_unit("multi-user.target")

    with subtest("health reports the upstreams and each Ollama server"):
        # The voice server is only asked when asked for: the page polls the health.
        assert get("/api/health")["upstreams"] == {"ollama": True, "chatterbox": None}
        health = get("/api/health?chatterbox=true")
        assert health == {
            "status": "ok",
            "upstreams": {"ollama": True, "chatterbox": True},
            "ollama_servers": {
                "127.0.0.1:11434": True, "127.0.0.1:11435": True, "127.0.0.1:11439": False
            },
            # Every LLM server offered: no OpenRouter, as no key is stored.
            "llm_servers": {
                "127.0.0.1:11434": True, "127.0.0.1:11435": True, "127.0.0.1:11439": False
            },
            "openrouter_key": False,
            "call": None,
            # Parakeet is offered (as by default), though nothing of it is loaded yet.
            "stt_engines": ["whisper", "parakeet"],
        }, health

    with subtest("the configured OpenRouter model is saved, and OpenRouter is not asked"):
        saved = get("/api/openrouter/saved")
        assert [(m["name"], m["known"]) for m in saved] == [("stub/plain-model", False)], saved
        assert get("/api/openrouter/key") == {"set": False, "hint": None, "check": None}
        # Without a key OpenRouter is not offered as a server.
        assert [m["server"] for m in get("/api/models")][-1] == "127.0.0.1:11439"
        # Nothing went to OpenRouter by itself: not at start, not for the health or
        # the model list.
        server.fail("journalctl -u fake-openrouter | grep -qE 'openrouter (GET|POST)'")

    with subtest("models of every server and voices come through the proxy"):
        models = get("/api/models")
        assert [(m["server"], [x["name"] for x in m["models"]]) for m in models] == [
            ("127.0.0.1:11434", ["stub-model:latest"]),
            ("127.0.0.1:11435", ["second-model:latest"]),
            ("127.0.0.1:11439", []),
        ], models
        # The details of each model come through; nothing is loaded yet.
        assert models[0]["models"][0] == {
            "name": "stub-model:latest",
            "size": 2500000000,
            "parameter_size": "1B",
            "quantization_level": "Q4_K_M",
            "family": "stub",
            "capabilities": ["completion"],
            "loaded": False,
            "reasoning_choices": ["default", "on", "off"],
            "reasoning_default": None,
            "reasoned": False,
        }, models
        assert [(m["kind"], m["can"]) for m in models[:1]] == [
            ("ollama", ["health", "loaded_context", "memory", "unload", "warm_up"])
        ], models
        assert [m["error"] for m in models[:2]] == [None, None], models
        assert "Cannot reach" in models[2]["error"], models
        assert get("/api/voices") == ["stub-voice.wav"], get("/api/voices")

    with subtest("sessions are stored in the state directory"):
        created = send("POST", "/api/sessions", {})
        assert created["model"] == "stub-model:latest", created
        assert created["llm_server"] == "127.0.0.1:11434", created
        assert created["voice"] == "stub-voice.wav", created
        assert created["context_size"] == 4096, created
        assert created["keep_alive"] == 7200, created
        assert created["title"] is None, created  # no messages yet
        send("PATCH", f"/api/sessions/{created['id']}", {"system_prompt": "VM test"})
        assert get(f"/api/sessions/{created['id']}")["system_prompt"] == "VM test"
        server.succeed("test -s /var/lib/voicedm/voicedm.db")

    with subtest("a model is picked on the second server"):
        moved = send(
            "PATCH",
            f"/api/sessions/{created['id']}",
            {"model": "second-model:latest", "llm_server": "127.0.0.1:11435"},
        )
        assert (moved["model"], moved["llm_server"]) == (
            "second-model:latest", "127.0.0.1:11435"
        ), moved
        # The model the session left is unloaded from its server at once.
        server.succeed(
            "journalctl -u fake-ollama | grep -q "
            "'/api/generate model=stub-model:latest num_ctx=None keep_alive=0'"
        )

    with subtest("a context size is picked"):
        resized = send("PATCH", f"/api/sessions/{created['id']}", {"context_size": 16384})
        assert resized["context_size"] == 16384, resized
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"context_size\": 5000}}' http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("a time to keep the model loaded is picked"):
        kept = send("PATCH", f"/api/sessions/{created['id']}", {"keep_alive": 28800})
        assert kept["keep_alive"] == 28800, kept
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"keep_alive\": 60}}' http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("a speech pause is picked"):
        assert created["vad_stop_ms"] == 200, created
        paused = send("PATCH", f"/api/sessions/{created['id']}", {"vad_stop_ms": 800})
        assert paused["vad_stop_ms"] == 800, paused
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"vad_stop_ms\": 300}}' http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("a speech recogniser is picked, and Parakeet is not loaded before a call"):
        assert created["stt_engine"] == "whisper", created
        picked = send("PATCH", f"/api/sessions/{created['id']}", {"stt_engine": "parakeet"})
        assert picked["stt_engine"] == "parakeet", picked
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"stt_engine\": \"vosk\"}}' http://server:8780/api/sessions/{created['id']}"
        )
        # The call below runs on Whisper: there is no network for Parakeet here.
        back = send("PATCH", f"/api/sessions/{created['id']}", {"stt_engine": "whisper"})
        assert back["stt_engine"] == "whisper", back
        server.fail("ls -d /var/lib/voicedm/models/*parakeet*")
        server.fail("journalctl -u voicedm | grep -i parakeet")

    with subtest("a silence timer is picked, with the session's own message"):
        assert created["silence_timeout"] == 0, created
        timed = send("PATCH", f"/api/sessions/{created['id']}", {"silence_timeout": 15})
        assert timed["silence_timeout"] == 15, timed
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"silence_timeout\": 10}}' http://server:8780/api/sessions/{created['id']}"
        )
        assert created["silence_message"] is None, created
        assert created["silence_message_effective"] == created["silence_message_default"]
        own = send(
            "PATCH", f"/api/sessions/{created['id']}", {"silence_message": "Go on with the story."}
        )
        assert own["silence_message_effective"] == "Go on with the story.", own
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"silence_message\": \"{'a' * 2001}\"}}' "
            f"http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("a reasoning setting is picked"):
        assert created["reasoning"] == "default", created
        # The fake Ollama refuses to let its model reason, as a real one does for a
        # model it does not list as able to: the call below must answer all the same.
        asked = send("PATCH", f"/api/sessions/{created['id']}", {"reasoning": "on"})
        assert asked["reasoning"] == "on", asked
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"reasoning\": \"maybe\"}}' http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("the model is asked for sound tags, with the session's own text"):
        assert (created["sound_tags"], created["sound_tag_prompt"]) == (False, None), created
        default = created["sound_tag_prompt_default"]
        assert "[clear throat]" in default and created["sound_tag_prompt_effective"] == default
        tagged = send(
            "PATCH", f"/api/sessions/{created['id']}",
            {"sound_tags": True, "sound_tag_prompt": "Laugh with [laugh]."},
        )
        assert (tagged["sound_tags"], tagged["sound_tag_prompt_effective"]) == (
            True, "Laugh with [laugh]."
        ), tagged
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"sound_tag_prompt\": \"{'a' * 2001}\"}}' "
            f"http://server:8780/api/sessions/{created['id']}"
        )

    with subtest("the page is served"):
        page = client.succeed("curl -sf http://server:8780/")
        assert "<html" in page.lower(), page[:200]
        client.succeed("curl -sf http://server:8780/app.js > /dev/null")

    with subtest("a call is heard, transcribed and answered, so is a typed message, and a silence"):
        heard = client.succeed(
            "${callClientPython} ${../scripts/call_client.py} --url http://server:8780 "
            f"--session {created['id']} --say ${question} --wait-reply --quiet 2 "
            "--type 'And of Germany?' --duration 50 2>&1"
        )
        print(heard)
        messages = get(f"/api/sessions/{created['id']}")["messages"]
        print(messages)
        user = [m["content"] for m in messages if m["role"] == "user" and not m["kind"]]
        silent = [m for m in messages if m["kind"] == "silence"]
        bot = [m["content"] for m in messages if m["role"] == "assistant"]
        assert any("france" in text.lower() for text in user), messages
        assert user[-1] == "And of Germany?", messages
        assert len(user) == 2, messages
        # 15 s after the answer to the typed message, the model was told of the
        # silence, and answered.
        assert 1 <= len(silent) <= 2, messages
        assert all(m["role"] == "user" for m in silent), messages
        assert messages[4]["kind"] == "silence", messages
        assert {m["content"] for m in silent} == {"Go on with the story."}, messages
        assert set(bot) == {"Paris is the capital of France."}, messages
        # The model reasons by default (Reasoning "On" is refused): the page is sent
        # how many words it reasoned, the first at once and the last before the
        # answer, but never the reasoning, which is neither spoken nor stored.
        assert "server-message: {'type': 'reasoning', 'words': 1}" in heard, heard
        assert "server-message: {'type': 'reasoning', 'words': 11}" in heard, heard
        assert "so I name it" not in heard, heard
        assert len(bot) >= 3, messages
        server.succeed("journalctl -u voicedm | grep -q 'a typed message of 15 characters'")
        server.succeed("journalctl -u voicedm | grep -q 'silence timer 15s'")
        server.succeed("journalctl -u voicedm | grep -q 'The user said nothing for 15s'")
        server.succeed("journalctl -u voicedm | grep -q 'Turn timing (session'")
        # The call ran with the session's speech pause.
        server.succeed("journalctl -u voicedm | grep -q 'speech pause 800 ms'")
        server.succeed("journalctl -u voicedm | grep -q 'speech recognition whisper'")
        server.succeed("journalctl -u voicedm | grep -q 'reasoning on'")
        server.succeed("journalctl -u voicedm | grep -q 'sound tags on'")
        # The fake servers refuse models they do not have, so the answer came from
        # the second one.
        server.succeed(
            "journalctl -u voicedm | grep -q 'model second-model:latest on 127.0.0.1:11435'"
        )

    with subtest("every request to Ollama carries the session's context size and time"):
        requests = server.succeed("journalctl -u fake-ollama-2 | grep 'ollama /api/'")
        print(requests)
        assert (
            "/api/generate model=second-model:latest num_ctx=16384 keep_alive=28800" in requests
        ), requests
        assert (
            "/api/chat model=second-model:latest num_ctx=16384 keep_alive=28800" in requests
        ), requests
        assert "num_ctx=None" not in requests, requests
        assert "keep_alive=None" not in requests, requests
        # Asked to reason, the model refused once; the request went again without
        # the option, and so did every later one of the call. A warm-up never asks.
        chats = [line for line in requests.splitlines() if "/api/chat" in line]
        assert [line.split("think=")[1].split()[0] for line in chats[:2]] == ["True", "None"], chats
        assert sum("think=True" in line for line in requests.splitlines()) == 1, requests
        # The silence went to the model with the session's own text.
        assert 'last="Go on with the story."' in requests, requests
        server.succeed("journalctl -u voicedm | grep -q 'Ollama refused think=True'")
        # That Ollama gives the model only 8192, and the server notices.
        server.succeed(
            "journalctl -u voicedm | grep -q 'loaded with 8192 tokens of context, not the 16384'"
        )

    with subtest("memory in use: loaded models, the machine and the sandboxed service"):
        memory = get("/api/memory")
        print(memory)
        servers = memory["servers"]
        assert [(s["server"], s["error"]) for s in servers[:2]] == [
            ("127.0.0.1:11434", None), ("127.0.0.1:11435", None)
        ], servers
        assert "Cannot reach" in servers[2]["error"], servers
        (model,) = servers[1]["models"]
        assert (model["name"], model["size"], model["vram"], model["context"]) == (
            "second-model:latest", 2500000000, 1000000000, 8192
        ), model
        assert 28000 < model["expires_in"] <= 28800, model  # the session's 8 hours
        # The model list marks it as loaded there.
        listed = [(x["name"], x["loaded"]) for m in get("/api/models") for x in m["models"]]
        assert listed == [("stub-model:latest", False), ("second-model:latest", True)], listed
        # /proc/meminfo and the service's own /proc entry are readable in its sandbox.
        host = memory["host"]
        total = int(server.succeed("awk '/^MemTotal:/ {print $2}' /proc/meminfo")) * 1024
        assert host["total"] == total, (host, total)
        assert 0 < host["available"] < total, host
        pid = server.succeed("systemctl show voicedm -p MainPID --value").strip()
        rss = int(server.succeed(f"awk '/^VmRSS:/ {{print $2}}' /proc/{pid}/status")) * 1024
        assert 100 * 2**20 < host["process"] < total, host  # Python, Torch and Whisper
        assert abs(host["process"] - rss) < 200 * 2**20, (host, rss)

    with subtest("every loaded model is unloaded on request"):
        server.succeed("curl -sf http://127.0.0.1:11435/api/ps | grep -q second-model")
        results = send("POST", "/api/models/unload", {})
        print(results)
        assert [(r["server"], r["unloaded"]) for r in results] == [
            ("127.0.0.1:11434", []),
            ("127.0.0.1:11435", ["second-model:latest"]),
            ("127.0.0.1:11439", []),
        ], results
        assert [r["error"] for r in results[:2]] == [None, None], results
        assert "Cannot reach" in results[2]["error"], results
        loaded = json.loads(server.succeed("curl -sf http://127.0.0.1:11435/api/ps"))
        assert loaded == {"models": []}, loaded
        assert [s["models"] for s in get("/api/memory")["servers"]] == [[], [], []]

    with subtest("an OpenRouter key OpenRouter refuses is not stored; a good one is, privately"):
        code, answer = status("PUT", "/api/openrouter/key", {"key": "vm-wrong-key-0123456789abcd"})
        assert code == 422 and "does not accept this key" in answer, (code, answer)
        server.fail("test -e /var/lib/voicedm/openrouter-key")
        code, answer = status("PUT", "/api/openrouter/key", {"key": "two words"})
        assert code == 422 and "has no spaces" in answer, (code, answer)
        stored = send("PUT", "/api/openrouter/key", {"key": f"  {KEY}\n"})
        assert stored == {
            "set": True,
            "hint": "\u2026cdef",
            "check": {
                "checked": True, "valid": True, "error": None, "limit": 5.0,
                "limit_remaining": 4.75, "limit_reset": None, "usage": 0.25,
                "is_free_tier": False, "expires_at": "2027-06-30T00:00:00Z",
            },
        }, stored
        # Kept in the state directory, readable only by the service's own user.
        assert key_file() == "600"
        server.succeed("stat -c '%a' /var/lib/private/voicedm | grep -qx 700")
        server.succeed(f"grep -qx '{KEY}' /var/lib/voicedm/openrouter-key")
        health = get("/api/health")
        assert health["openrouter_key"] is True, health
        assert health["llm_servers"]["openrouter"] is True, health
        assert get("/api/openrouter/key") == {"set": True, "hint": "\u2026cdef", "check": None}

    with subtest("OpenRouter models are saved from its catalogue and listed with the key"):
        catalogue = get("/api/openrouter/catalogue")
        # Not the batch-only model.
        assert [m["id"] for m in catalogue["models"]] == [
            "stub/plain-model", "stub/thinking-model", "stub/always-thinking-model",
            "stub/free-model:free",
        ], catalogue
        saved = send("PUT", "/api/openrouter/saved/stub/thinking-model", {})
        assert (saved["added"], saved["reasoning_choices"]) == (
            True, ["default", "high", "low", "off"]
        ), saved
        code, answer = status("PUT", "/api/openrouter/saved/stub/plain-model:batch", {})
        assert code == 404, (code, answer)
        (listed,) = [m for m in get("/api/models") if m["server"] == "openrouter"]
        assert (listed["kind"], listed["can"]) == ("openrouter", []), listed
        assert [(m["name"], m["known"]) for m in listed["models"]] == [
            ("stub/plain-model", True), ("stub/thinking-model", True)
        ], listed

    with subtest("a call moves between OpenRouter and Ollama models"):
        # A new session copies the last one's settings; Reasoning "On" is not one the
        # OpenRouter model offers, so it goes back to the model's default.
        session = send("POST", "/api/sessions", {})["id"]
        moved = send("PATCH", f"/api/sessions/{session}", {
            "model": "stub/thinking-model", "llm_server": "openrouter",
            "silence_timeout": 0, "sound_tags": False,
        })
        assert (moved["llm_server"], moved["reasoning"], moved["notice"]["key"]) == (
            "openrouter", "default", "think"
        ), moved
        assert moved["fast_provider"] is True, moved
        heard = client.succeed(
            "${callClientPython} ${../scripts/call_client.py} --url http://server:8780 "
            f"--session {session} --wait-reply --quiet 2 --type 'And of Germany?' "
            "--patch '{\"model\": \"stub-model:latest\", \"llm_server\": \"127.0.0.1:11434\"}' "
            "--type 'And of Italy?' "
            "--patch '{\"model\": \"stub/plain-model\", \"llm_server\": \"openrouter\"}' "
            "--type 'And of Spain?' --duration 20 2>&1"
        )
        print(heard)
        messages = get(f"/api/sessions/{session}")["messages"]
        print(messages)
        assert [(m["role"], m["content"], m["model"]) for m in messages] == [
            ("user", "And of Germany?", None),
            ("assistant", "Berlin is the capital of Germany.", "stub/thinking-model"),
            ("user", "And of Italy?", None),
            ("assistant", "Paris is the capital of France.", "stub-model:latest"),
            ("user", "And of Spain?", None),
            ("assistant", "Berlin is the capital of Germany.", "stub/plain-model"),
        ], messages
        # The OpenRouter model reasoned; the page got the count, never the text, and
        # the cost of each OpenRouter reply, none for Ollama's.
        assert "server-message: {'type': 'reasoning', 'words': 10}" in heard, heard
        assert "another capital" not in heard, heard
        usage = [line for line in heard.splitlines() if "'type': 'usage'" in line]
        assert len(usage) == 2, usage
        assert "'reasoning_tokens': 10" in usage[0], usage
        assert "'reasoning_tokens': 0" in usage[1], usage
        assert all("'cost': " in line for line in usage), usage
        requests = server.succeed("journalctl -u fake-openrouter | grep 'openrouter POST'")
        print(requests)
        chats = requests.strip().splitlines()
        assert len(chats) == 2, chats
        assert all("key=ok" in line and "stream=True" in line for line in chats), chats
        assert all(
            'provider={"data_collection": "deny", "sort": "latency"}' in line for line in chats
        ), chats
        assert all("reasoning=null" in line for line in chats), chats
        assert "model=stub/thinking-model" in chats[0] and 'last="And of Germany?"' in chats[0]
        assert "model=stub/plain-model" in chats[1] and 'last="And of Spain?"' in chats[1]
        server.succeed(
            "journalctl -u fake-ollama | grep -q "
            "'/api/chat model=stub-model:latest .* last=\"And of Italy?\"'"
        )
        server.succeed("journalctl -u voicedm | grep -q 'from StubProvider'")

    with subtest("the key is removed, and OpenRouter goes with it"):
        code, _ = status("DELETE", "/api/openrouter/key")
        assert code == 204, code
        server.fail("test -e /var/lib/voicedm/openrouter-key")
        health = get("/api/health")
        assert health["openrouter_key"] is False, health
        assert "openrouter" not in health["llm_servers"], health
        assert "openrouter" not in [m["server"] for m in get("/api/models")]
        code, answer = status(
            "PATCH", f"/api/sessions/{session}",
            {"model": "stub/thinking-model", "llm_server": "openrouter"},
        )
        assert code == 422 and "no OpenRouter key is stored" in answer, (code, answer)
        # Stored again, for the restart below.
        assert send("PUT", "/api/openrouter/key", {"key": KEY})["set"] is True

    with subtest("the service ran hardened, without network access to Hugging Face"):
        print(server.succeed("systemd-analyze security voicedm.service"))
        server.succeed("systemctl show voicedm -p NRestarts --value | grep -qx 0")
        server.fail("journalctl -u voicedm | grep -E 'Traceback|huggingface.co'")
        server.succeed("systemctl restart voicedm")
        server.wait_for_open_port(8780)
        stored = get(f"/api/sessions/{created['id']}")
        assert stored["system_prompt"] == "VM test", stored
        assert stored["title"] == "Paris is the capital of France.", stored  # last message
        # The key is still stored, still private, and was never written anywhere else:
        # not to the log of any unit, not to the database.
        assert get("/api/openrouter/key") == {"set": True, "hint": "\u2026cdef", "check": None}
        assert get("/api/health")["openrouter_key"] is True
        assert key_file() == "600"
        server.fail(f"journalctl -b | grep -qF '{KEY}'")
        files = server.succeed(f"grep -rlF '{KEY}' /var/lib/private/voicedm").split()
        assert files == ["/var/lib/private/voicedm/openrouter-key"], files
  '';
}
