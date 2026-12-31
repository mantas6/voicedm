"""Fake Ollama and Chatterbox for the NixOS VM test: just enough of each API.

Usage: upstream_stub.py ollama PORT [MODEL [MAX_CONTEXT]]
       upstream_stub.py chatterbox PORT [VOICE...]
       upstream_stub.py tool PORT

A fake Ollama lists one model (``MODEL``, by default ``stub-model:latest``, with the
details a recent Ollama gives) and answers requests for no other, so a request sent
to the wrong server fails. It also refuses a chat or generate request without a
context size (``options.num_ctx``), which on a real Ollama would reload the model,
or without a time to keep the model loaded (``keep_alive``), and "loads" the model
with at most ``MAX_CONTEXT`` tokens of context (by default as many as asked for), as
its list of loaded models (``/api/ps``) then says, holding ``SIZE`` bytes of memory,
``VRAM`` of them on a graphics card, until ``keep_alive`` runs out. Its model
information (``/api/show``) gives ``MAX_CONTEXT`` (by default ``SHOWN_CONTEXT``) as
the largest context the model was made for. A generate
request without a prompt and with ``keep_alive`` 0 unloads the model, as on a real
Ollama. Like a real Ollama for a model it does not list as able to reason, it
refuses a request with ``think: true``; like one whose template reasons by default,
a streamed chat without ``think`` reasons first (``message.thinking``). Each request
is logged with its context size, ``keep_alive`` and ``think``, and a chat request
also with its last message, the one before it and the number of tools it sent. Its
model can use tools: asked about the weather with tools sent, it says a few words and
calls the first tool for Paris; given a tool's result, it answers with what the result
says.

A fake Chatterbox lists its voices (``VOICE...``, by default ``stub-voice.wav``) and
speaks with no other, so speech sent to the wrong server fails; it logs each speech
request with its voice.

A tool endpoint answers ``GET /weather/CITY`` with the weather there as JSON, and
logs each request with its API key header and User-Agent.
"""

import io
import json
import math
import struct
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "stub-model:latest"
VOICE = "stub-voice.wav"
REPLY = "Paris is the capital of France."
REASONING = "The user asks for a capital city, so I name it."  # 11 words
SIZE, VRAM = 2_500_000_000, 1_000_000_000
SHOWN_CONTEXT = 32768


def tone_wav(seconds: float = 1.0, rate: int = 24000) -> bytes:
    """A 440 Hz tone, loud enough to count as speech for the call client."""
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(int(seconds * rate))
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)
    return buffer.getvalue()


TOOL_WORDS = "Let me look that up."


def piece(
    model: str, content: str, done: bool = False, thinking: str = "", tool_calls=None
) -> bytes:
    """One line of a streamed native chat answer."""
    message = {"role": "assistant", "content": content}
    if thinking:
        message["thinking"] = thinking
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {"model": model, "message": message, "done": done}
    if done:
        body.update(prompt_eval_count=30, eval_count=8, load_duration=1000)
    return json.dumps(body).encode() + b"\n"


class Handler(BaseHTTPRequestHandler):
    service = ""
    model = MODEL
    voices = [VOICE]
    max_context: int | None = None
    loaded: int | None = None  # the context size the model was last "loaded" with
    expires = 0.0  # when the model is unloaded, as a Unix time

    def send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value: object) -> None:
        self.send(200, json.dumps(value).encode())

    def load(self, size: int, keep_alive: int) -> None:
        Handler.loaded = min(size, self.max_context or size)
        # Ollama keeps a model asked to stay for no limit until centuries from now.
        Handler.expires = time.time() + (keep_alive if keep_alive >= 0 else 300 * 365 * 86400)

    def do_GET(self) -> None:
        if self.service == "ollama" and self.path == "/api/tags":
            details = {"family": "stub", "parameter_size": "1B", "quantization_level": "Q4_K_M"}
            listed = {"name": self.model, "size": SIZE, "details": details}
            self.send_json({"models": [{**listed, "capabilities": ["completion", "tools"]}]})
        elif self.service == "ollama" and self.path == "/api/ps":
            loaded = Handler.loaded
            models = [
                {
                    "name": self.model,
                    "model": self.model,
                    "size": SIZE,
                    "size_vram": VRAM,
                    "context_length": loaded,
                    "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Handler.expires)),
                }
            ]
            self.send_json({"models": models if loaded else []})
        elif self.service == "chatterbox" and self.path == "/v1/audio/voices":
            self.send_json({"voices": self.voices})
        elif self.service == "tool" and self.path.startswith("/weather/"):
            city = self.path.removeprefix("/weather/")
            print(
                f"tool GET {self.path} key={self.headers.get('X-Api-Key')} "
                f"agent={self.headers.get('User-Agent')}",
                flush=True,
            )
            # Pretty-printed, as many APIs answer.
            self.send(200, json.dumps({"city": city, "sky": "sunny"}, indent=2).encode())
        else:
            self.send(404, b'{"error": "not found"}')

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        size = (request.get("options") or {}).get("num_ctx")
        keep_alive = request.get("keep_alive")
        if self.service == "ollama" and self.path == "/api/show":
            print(f"ollama /api/show model={request.get('model')}", flush=True)
        elif self.service == "ollama":
            last = ""
            if self.path == "/api/chat":
                messages = [{}, {}, *(request.get("messages") or [])]
                before, last = (
                    f"{m.get('role')}:{json.dumps(m.get('content'))}" for m in messages[-2:]
                )
                last = f" tools={len(request.get('tools') or [])} last={last} before={before}"
            print(
                f"ollama {self.path} model={request.get('model')} num_ctx={size} "
                f"keep_alive={keep_alive} think={request.get('think')}{last}",
                flush=True,
            )
        if self.service == "ollama" and request.get("model") != self.model:
            self.send(
                404, json.dumps({"error": f"model '{request.get('model')}' not found"}).encode()
            )
        elif self.service == "ollama" and self.path == "/api/show":
            shown = self.max_context or SHOWN_CONTEXT
            self.send_json(
                {
                    "model_info": {"stub.context_length": shown},
                    "capabilities": ["completion", "tools"],
                }
            )
        elif (
            self.service == "ollama"
            and self.path == "/api/generate"
            and keep_alive == 0
            and not request.get("prompt")
        ):
            Handler.loaded = None
            self.send_json(
                {"model": self.model, "response": "", "done": True, "done_reason": "unload"}
            )
        elif self.service == "ollama" and not isinstance(size, int):
            self.send(400, b'{"error": "no num_ctx: the model would be reloaded"}')
        elif self.service == "ollama" and not isinstance(keep_alive, int):
            self.send(400, b'{"error": "no keep_alive: the model would keep the last time"}')
        elif self.service == "ollama" and request.get("think") is True:
            error = f'"{self.model}" does not support thinking'
            self.send(400, json.dumps({"error": error}).encode())
        elif self.service == "ollama" and self.path == "/api/generate":
            self.load(size, keep_alive)
            self.send_json(
                {"model": self.model, "response": "", "done": True, "done_reason": "load"}
            )
        elif (
            self.service == "ollama"
            and self.path == "/api/chat"
            and not request.get("stream", True)
        ):
            self.load(size, keep_alive)
            self.send_json(
                {"model": self.model, "message": {"role": "assistant", "content": REPLY}}
            )
        elif self.service == "ollama" and self.path == "/api/chat":
            self.load(size, keep_alive)
            # Streamed reply; HTTP/1.0 without a length, so the body ends at close.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            if "think" not in request:
                for i, word in enumerate(REASONING.split(" ")):
                    self.wfile.write(piece(self.model, "", thinking=f" {word}" if i else word))
            last = (request.get("messages") or [{}])[-1]
            tools = request.get("tools") or []
            if tools and last.get("role") == "user" and "weather" in last.get("content", ""):
                name = tools[0]["function"]["name"]
                found = {"index": 0, "name": name, "arguments": {"city": "Paris"}}
                self.wfile.write(piece(self.model, TOOL_WORDS))
                self.wfile.write(
                    piece(self.model, "", tool_calls=[{"id": "call_vm", "function": found}])
                )
                self.wfile.write(piece(self.model, "", done=True))
                return
            if last.get("role") == "tool":
                answer = json.loads(last["content"])
                reply = f"It is {answer['sky']} in {answer['city']}."
                self.wfile.write(piece(self.model, reply))
                self.wfile.write(piece(self.model, "", done=True))
                return
            words = REPLY.split(" ")
            for i, word in enumerate(words):
                self.wfile.write(piece(self.model, word if i == len(words) - 1 else f"{word} "))
            self.wfile.write(piece(self.model, "", done=True))
        elif self.service == "chatterbox" and self.path == "/v1/audio/speech":
            print(f"chatterbox /v1/audio/speech voice={request.get('voice')}", flush=True)
            if request.get("voice") not in self.voices:
                self.send(404, b'{"detail": "voice not found"}')
            else:
                self.send(200, tone_wav(), "audio/wav")
        else:
            self.send(404, b'{"error": "not found"}')


def main() -> None:
    Handler.service, port = sys.argv[1], int(sys.argv[2])
    if Handler.service == "chatterbox":
        Handler.voices = sys.argv[3:] or [VOICE]
    else:
        if len(sys.argv) > 3:
            Handler.model = sys.argv[3]
        if len(sys.argv) > 4:
            Handler.max_context = int(sys.argv[4])
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
