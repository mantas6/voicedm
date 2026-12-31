# NixOS VM test: the module on a server with its firewall on, fake Ollama and
# Chatterbox next to it (two Ollama servers with a model each, the second of which
# gives its model at most 8192 tokens of context, and a third configured one that is
# down; two Chatterbox servers with a voice each, the session moved to the second),
# and a client machine that checks the API and makes one real
# WebRTC call (Silero VAD and Whisper run on the server, so the hardened unit is
# shown to run inference, not just to start), with a typed message after the spoken
# question; then a tool is set up, tried, and called by the model in a second call, in
# which a random message goes with the question.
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
      chatterboxUrls = [
        "http://127.0.0.1:8004"
        "http://127.0.0.1:8005"
      ];
      whisperModelPath = whisperTinyEn;
      environment.VOICEDM_TTS_TIMEOUT = 30;
    };
    systemd.services.fake-ollama = stub "ollama" 11434 "";
    systemd.services.fake-ollama-2 = stub "ollama" 11435 "second-model:latest 8192";
    systemd.services.fake-chatterbox = stub "chatterbox" 8004 "";
    systemd.services.fake-chatterbox-2 = stub "chatterbox" 8005 "second-voice.wav";
    systemd.services.fake-tool = stub "tool" 8090 "";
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

    def get(path):
        return json.loads(client.succeed(f"curl -sf 'http://server:8780{path}'"))

    def send(method, path, body):
        return json.loads(client.succeed(
            f"curl -sf -X {method} -H 'content-type: application/json' "
            f"-d '{json.dumps(body)}' http://server:8780{path}"
        ))

    start_all()
    server.wait_for_unit("voicedm.service")
    server.wait_for_open_port(8780)
    client.wait_for_unit("multi-user.target")

    with subtest("health reports the upstreams and each Ollama server"):
        # The voice server is only asked when asked for: the page polls the health.
        polled = get("/api/health")
        assert polled["upstreams"] == {"ollama": True, "chatterbox": None}, polled
        assert polled["chatterbox_servers"] == {
            "127.0.0.1:8004": None, "127.0.0.1:8005": None
        }, polled
        health = get("/api/health?chatterbox=true")
        assert health == {
            "status": "ok",
            "upstreams": {"ollama": True, "chatterbox": True},
            "ollama_servers": {
                "127.0.0.1:11434": True, "127.0.0.1:11435": True, "127.0.0.1:11439": False
            },
            "chatterbox_servers": {"127.0.0.1:8004": True, "127.0.0.1:8005": True},
            "call": None,
            "naming": None,
            # Parakeet is offered (as by default), though nothing of it is loaded yet.
            "stt_engines": ["whisper", "parakeet"],
            # RNNoise is installed with the package.
            "noise_filter": True,
            # Tools are on, as by default.
            "tools": True,
        }, health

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
            "capabilities": ["completion", "tools"],
            "loaded": False,
            "reasoned": False,
        }, models
        assert [m["error"] for m in models[:2]] == [None, None], models
        assert "Cannot reach" in models[2]["error"], models
        assert get("/api/voices") == ["stub-voice.wav"], get("/api/voices")
        second = get("/api/voices?server=127.0.0.1:8005")
        assert second == ["second-voice.wav"], second

    with subtest("sessions are stored in the state directory"):
        created = send("POST", "/api/sessions", {})
        assert created["model"] == "stub-model:latest", created
        assert created["ollama_server"] == "127.0.0.1:11434", created
        assert created["voice"] == "stub-voice.wav", created
        assert created["chatterbox_server"] == "127.0.0.1:8004", created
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
            {"model": "second-model:latest", "ollama_server": "127.0.0.1:11435"},
        )
        assert (moved["model"], moved["ollama_server"]) == (
            "second-model:latest", "127.0.0.1:11435"
        ), moved
        # The model the session left is unloaded from its server at once.
        server.succeed(
            "journalctl -u fake-ollama | grep -q "
            "'/api/generate model=stub-model:latest num_ctx=None keep_alive=0'"
        )

    with subtest("the session is moved to the second voice server"):
        # That server does not offer the session's voice, so it gets that server's.
        spoken = send(
            "PATCH", f"/api/sessions/{created['id']}", {"chatterbox_server": "127.0.0.1:8005"}
        )
        assert (spoken["chatterbox_server"], spoken["voice"]) == (
            "127.0.0.1:8005", "second-voice.wav"
        ), spoken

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

    with subtest("a speech detection level is picked"):
        assert created["vad_level"] == "normal", created
        picked = send("PATCH", f"/api/sessions/{created['id']}", {"vad_level": "lower"})
        assert picked["vad_level"] == "lower", picked
        client.fail(
            "curl -sf -X PATCH -H 'content-type: application/json' "
            f"-d '{{\"vad_level\": \"high\"}}' http://server:8780/api/sessions/{created['id']}"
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

    with subtest("noise suppression is turned on (off by default)"):
        assert created["noise_filter"] is False, created
        cleaned = send("PATCH", f"/api/sessions/{created['id']}", {"noise_filter": True})
        assert cleaned["noise_filter"] is True, cleaned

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
        # and its detection level, at which the question was still heard (above).
        server.succeed("journalctl -u voicedm | grep -q 'speech detection lower'")
        server.succeed("journalctl -u voicedm | grep -q 'speech recognition whisper'")
        # RNNoise cleaned the audio in the hardened service, and the question was
        # still understood (above).
        server.succeed("journalctl -u voicedm | grep -q 'noise suppression on'")
        server.succeed("journalctl -u voicedm | grep -q 'RNNoise filter enabling resampling'")
        server.fail("journalctl -u voicedm | grep -q 'Failed to initialize RNNoise'")
        server.succeed("journalctl -u voicedm | grep -q 'reasoning on'")
        server.succeed("journalctl -u voicedm | grep -q 'sound tags on'")
        # The fake servers refuse models they do not have, so the answer came from
        # the second one.
        server.succeed(
            "journalctl -u voicedm | grep -q 'model second-model:latest on 127.0.0.1:11435'"
        )
        # It spoke with the second voice server, and its voice, only.
        server.succeed(
            "journalctl -u voicedm | grep -q 'voice second-voice.wav on 127.0.0.1:8005'"
        )
        server.succeed(
            "journalctl -u fake-chatterbox-2 | grep -q 'speech voice=second-voice.wav'"
        )
        server.fail("journalctl -u fake-chatterbox | grep -q 'audio/speech'")

    with subtest("after the call the session's model names it, at the end of the chat"):
        # The fake model answers every request that is not streamed with its one reply;
        # the title is that, cleaned of its full stop.
        server.wait_until_succeeds(
            f"curl -sf http://localhost:8780/api/sessions/{created['id']} "
            "| grep -q '\"name\":\"Paris is the capital of France\"'",
            timeout=60,
        )
        requests = server.succeed("journalctl -u fake-ollama-2 | grep 'ollama /api/chat'")
        assert "last=user:\"[Not from the user] Pause the conversation here." in requests, requests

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
        assert 'last=user:"Go on with the story."' in requests, requests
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

    with subtest("Max takes the largest context the model reports"):
        # The second fake Ollama says its model was made for 8192 tokens.
        maxed = send("PATCH", f"/api/sessions/{created['id']}", {"context_size": -1})
        assert maxed["context_size"] == -1, maxed
        context = get(f"/api/sessions/{created['id']}/context")
        usage = context.pop("usage")
        assert context == {
            "context_size": -1, "tokens": 8192, "limit": 8192, "problem": None, "window": 8192
        }, context
        server.succeed("journalctl -u fake-ollama-2 | grep -q 'ollama /api/show model=second-model'")
        # Asking loads nothing.
        loaded = json.loads(server.succeed("curl -sf http://127.0.0.1:11435/api/ps"))
        assert loaded == {"models": []}, loaded

    with subtest("how full the context is, as the call's last reply left it"):
        # The page was told during the call; the counts are the fake Ollama's, and
        # the context is what its model was loaded with, not what was asked for.
        assert "'type': 'context-usage'" in heard, heard
        assert (usage["prompt"], usage["reply"]) == (30, 8), usage
        assert (usage["asked"], usage["window"]) == (16384, 8192), usage
        assert (usage["model"], usage["server"]) == (
            "second-model:latest", "127.0.0.1:11435"
        ), usage
        assert usage["reasoned"] is True and usage["compacted"] is False, usage

    with subtest("a voice server that is down is named"):
        server.succeed("systemctl stop fake-chatterbox-2")
        health = get("/api/health?chatterbox=true")
        assert health["chatterbox_servers"] == {
            "127.0.0.1:8004": True, "127.0.0.1:8005": False
        }, health
        down = json.loads(client.succeed(
            "curl -s 'http://server:8780/api/voices?server=127.0.0.1:8005'"
        ))
        assert down == {
            "detail": "Cannot reach the voice server (Chatterbox) at 127.0.0.1:8005."
        }, down

    with subtest("the service ran hardened, without network access to Hugging Face"):
        print(server.succeed("systemd-analyze security voicedm.service"))
        server.succeed("systemctl show voicedm -p NRestarts --value | grep -qx 0")
        server.fail("journalctl -u voicedm | grep -E 'Traceback|huggingface.co'")
        server.succeed("systemctl restart voicedm")
        server.wait_for_open_port(8780)
        stored = get("/api/sessions")[0]
        assert stored["system_prompt"] == "VM test", stored
        assert stored["name"] == "Paris is the capital of France", stored
        assert stored["title"] == stored["name"], stored

    with subtest("a tool is set up, its header kept secret, and tried"):
        weather = {
            "name": "weather",
            "description": "The weather now in a city.",
            "url": "http://127.0.0.1:8090/weather/{city}",
            "parameters": [{"name": "city", "type": "text", "required": True}],
            "headers": [{"name": "X-Api-Key", "value": "vm-secret"}],
        }
        tool = send("POST", "/api/tools", weather)
        assert tool["headers"] == [{"name": "X-Api-Key", "set": True}], tool
        listed = client.succeed("curl -sf http://server:8780/api/tools")
        assert "vm-secret" not in listed, listed
        draft = {**weather, "headers": [{"name": "X-Api-Key", "value": ""}]}
        tried = send(
            "POST", "/api/tools/try",
            {"tool": draft, "id": tool["id"], "arguments": {"city": "Oslo"}},
        )
        print(tried)
        assert (tried["outcome"], tried["status"]) == ("ok", 200), tried
        assert tried["result"] == '{"city":"Oslo","sky":"sunny"}', tried
        server.succeed(
            "journalctl -u fake-tool | grep -q 'GET /weather/Oslo key=vm-secret "
            "agent=voicedm/'"
        )

    with subtest("in a call the model calls the tool and answers with its result"):
        server.succeed("systemctl start fake-chatterbox-2")
        server.wait_for_open_port(8005)
        # No silence timer: the call's last messages are the tool's exchange.
        send("PATCH", f"/api/sessions/{created['id']}", {"silence_timeout": 0})
        # A random message that always comes up goes before the question, once.
        event = "[Something unexpected happens.]"
        group = send(
            "POST", "/api/random-groups",
            {"name": "Surprises", "chance": 100, "messages": [event]},
        )
        assert (group["messages"], group["enabled"]) == ([event], True), group
        settings = send("PATCH", "/api/app-settings", {"random_messages": True})
        assert settings["random_placement"] == "before", settings
        heard = client.succeed(
            "${callClientPython} ${../scripts/call_client.py} --url http://server:8780 "
            f"--session {created['id']} --type 'What is the weather in Paris?' "
            "--duration 25 2>&1"
        )
        print(heard)
        messages = get(f"/api/sessions/{created['id']}")["messages"]
        print(messages[-5:])
        random, asked, called, result, answer = messages[-5:]
        assert (random["content"], random["kind"]) == (event, "random"), messages
        assert random["random_group"] == "Surprises", random
        assert "'type': 'random-message'" in heard, heard
        server.succeed(
            "journalctl -u voicedm | grep -q "
            f"'a random message of {len(event)} characters goes before'"
        )
        assert asked["content"] == "What is the weather in Paris?", messages
        assert called["content"] == "Let me look that up.", called
        assert called["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}, called
        assert result["role"] == "tool", result
        assert result["content"] == '{"city":"Paris","sky":"sunny"}', result
        assert (result["tool"]["name"], result["tool"]["outcome"]) == ("weather", "ok"), result
        assert answer["content"] == "It is sunny in Paris.", answer
        assert "'type': 'tool', 'state': 'running'" in heard, heard
        assert "'type': 'tool', 'state': 'done'" in heard, heard
        server.succeed("journalctl -u fake-tool | grep -q 'GET /weather/Paris key=vm-secret'")
        server.succeed("journalctl -u voicedm | grep -q 'Tool weather: GET → HTTP 200'")
        requests = server.succeed("journalctl -u fake-ollama-2 | grep 'ollama /api/chat'")
        assert "tools=1 last=tool:" in requests, requests
        pair = f'last=user:"What is the weather in Paris?" before=user:"{event}"'
        assert pair in requests, requests
        # The header's value, the arguments and the answer are never logged.
        server.fail("journalctl -u voicedm | grep -q 'vm-secret'")
        server.fail("journalctl -u voicedm | grep -q 'sunny'")
  '';
}
