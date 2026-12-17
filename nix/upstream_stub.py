"""Fake Ollama, OpenRouter and Chatterbox for the NixOS VM test: just enough of each API.

Usage: upstream_stub.py ollama PORT [MODEL [MAX_CONTEXT]] | upstream_stub.py chatterbox PORT
       | upstream_stub.py openrouter PORT KEY

A fake Ollama lists one model (``MODEL``, by default ``stub-model:latest``, with the
details a recent Ollama gives) and answers requests for no other, so a request sent
to the wrong server fails. It also refuses a chat or generate request without a
context size (``options.num_ctx``), which on a real Ollama would reload the model,
or without a time to keep the model loaded (``keep_alive``), and "loads" the model
with at most ``MAX_CONTEXT`` tokens of context (by default as many as asked for), as
its list of loaded models (``/api/ps``) then says, holding ``SIZE`` bytes of memory,
``VRAM`` of them on a graphics card, until ``keep_alive`` runs out. A generate
request without a prompt and with ``keep_alive`` 0 unloads the model, as on a real
Ollama. Like a real Ollama for a model it does not list as able to reason, it
refuses a request with ``think: true``; like one whose template reasons by default,
a streamed chat without ``think`` reasons first (``message.thinking``). Each request
is logged with its context size, ``keep_alive`` and ``think``, and a chat request
also with its last message.

A fake OpenRouter speaks the wire format of the real one, as seen in real calls (see
"Facts checked" in ``docs/plan.md``): under ``/api/v1`` the public model list
(``/models``, with a model that does not reason, one with effort levels that can be
turned off, one that always reasons, a free one that no provider serves without
keeping the conversation, and a batch-only one), the key's status (``/key``) and chat
completions, streamed as server-sent events or not. Only ``KEY`` is accepted (401
"User not found." for another, as for no key at all its own wording). A streamed
reply starts with a comment line, reasons first (``delta.reasoning``, with
``reasoning_details`` repeating it) unless reasoning is turned off or the model does
not reason, and ends with two chunks with ``finish_reason: "stop"``, the second with
the usage and its cost, then ``[DONE]``. It answers as OpenRouter does: 400 for a model
it does not list, 404 for the free model while the request asks providers not to keep
it (``provider.data_collection: "deny"``), 400 for reasoning turned off on the model
that always reasons. Each request is logged with whether it had the key (never the
key itself), its model, ``provider``, ``reasoning`` and last message.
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

# The fake OpenRouter's models and replies.
OR_PLAIN = "stub/plain-model"  # does not reason
OR_LEVELS = "stub/thinking-model"  # high and low, can be turned off, high by default
OR_MANDATORY = "stub/always-thinking-model"  # always reasons, high and low
OR_FREE = "stub/free-model:free"  # no provider takes it without keeping it
OR_BATCH = "stub/plain-model:batch"  # batch only: not for a chat
OR_REPLY = "Berlin is the capital of Germany."
OR_REASONING = "The user asks for another capital, so I name it."  # 10 words
OR_PRICE = 0.000002  # US dollars per token, in and out
CHAT = "/api/v1/chat/completions"


def or_model(model: str, reasoning: dict | None = None, price: str = "0.000002") -> dict:
    """One entry of OpenRouter's model list, with the fields voicedm reads."""
    entry = {
        "id": model,
        "name": f"Stub: {model.split('/', 1)[1]}",
        "created": 1797000000,
        "context_length": 131072,
        "architecture": {
            "modality": "text->text",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        "pricing": {"prompt": price, "completion": price},
        "top_provider": {"context_length": 131072, "max_completion_tokens": 16384},
        "supported_parameters": ["reasoning"] if reasoning else [],
        "endpoints": ["/api/v1/batches"] if model.endswith(":batch") else [CHAT],
        "expiration_date": None,
    }
    if reasoning is not None:
        entry["reasoning"] = {"supports_max_tokens": False, **reasoning}
    return entry


OR_MODELS = {
    OR_PLAIN: or_model(OR_PLAIN),
    OR_LEVELS: or_model(
        OR_LEVELS,
        {
            "mandatory": False,
            "supported_efforts": ["high", "low", "none"],
            "default_effort": "high",
            "default_enabled": True,
        },
    ),
    OR_MANDATORY: or_model(
        OR_MANDATORY,
        {"mandatory": True, "supported_efforts": ["high", "low"], "default_effort": "high"},
    ),
    OR_FREE: or_model(OR_FREE, price="0"),
    OR_BATCH: or_model(OR_BATCH),
}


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


def piece(model: str, content: str, done: bool = False, thinking: str = "") -> bytes:
    """One line of a streamed native chat answer."""
    message = {"role": "assistant", "content": content}
    if thinking:
        message["thinking"] = thinking
    body = {"model": model, "message": message, "done": done}
    if done:
        body.update(prompt_eval_count=30, eval_count=8, load_duration=1000)
    return json.dumps(body).encode() + b"\n"


def or_error(status: int, message: str, extra: dict | None = None, **metadata) -> bytes:
    """An OpenRouter error answer: the HTTP status again as ``error.code``."""
    error: dict = {"message": message, "code": status}
    if metadata:
        error["metadata"] = metadata
    return json.dumps({"error": error, **(extra or {})}).encode()


def or_chunk(model: str, delta: dict, finish: str | None = None, **extra) -> bytes:
    """One server-sent event of a streamed reply."""
    body = {
        "id": "gen-1797000000-stub",
        "provider": "StubProvider",
        "model": model,
        "object": "chat.completion.chunk",
        "created": 1797000000,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", **delta},
                "finish_reason": finish,
                "native_finish_reason": finish,
            }
        ],
        **extra,
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def or_usage(prompt: int, reply: int, reasoning: int, price: float) -> dict:
    """The usage OpenRouter sends with every reply, unasked, with its cost."""
    completion = reply + reasoning
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "cost": round((prompt + completion) * price, 9),
        "is_byok": False,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "cost_details": {"upstream_inference_cost": None},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


class Handler(BaseHTTPRequestHandler):
    service = ""
    key = ""  # the one key the fake OpenRouter accepts
    model = MODEL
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
            self.send_json({"models": [{**listed, "capabilities": ["completion"]}]})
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
        elif self.service == "openrouter" and self.path == "/api/v1/models":
            print("openrouter GET /api/v1/models", flush=True)
            self.send_json({"data": list(OR_MODELS.values())})
        elif self.service == "openrouter" and self.path == "/api/v1/key":
            print(f"openrouter GET /api/v1/key key={self.key_state()}", flush=True)
            if self.key_state() != "ok":
                self.or_unauthorised()
            else:
                data = {
                    "label": "stub-key-...",
                    "limit": 5,
                    "limit_remaining": 4.75,
                    "limit_reset": None,
                    "usage": 0.25,
                    "usage_daily": 0.25,
                    "usage_weekly": 0.25,
                    "usage_monthly": 0.25,
                    "is_free_tier": False,
                    "is_management_key": False,
                    "expires_at": "2027-06-30T00:00:00Z",
                    "rate_limit": {"requests": -1, "interval": "10s"},
                }
                self.send_json({"data": data})
        elif self.service == "chatterbox" and self.path == "/v1/audio/voices":
            self.send_json({"voices": [VOICE]})
        else:
            self.send(404, b'{"error": "not found"}')

    def key_state(self) -> str:
        """Whether the request carried the key: ok, wrong or none (never the key)."""
        auth = self.headers.get("Authorization")
        if not auth:
            return "none"
        return "ok" if auth == f"Bearer {self.key}" else "wrong"

    def or_unauthorised(self) -> None:
        if self.key_state() == "none":
            self.send(401, or_error(401, "No cookie auth credentials found"))
        else:
            self.send(401, or_error(401, "User not found."))

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.service == "openrouter":
            self.openrouter_chat(request)
            return
        size = (request.get("options") or {}).get("num_ctx")
        keep_alive = request.get("keep_alive")
        if self.service == "ollama":
            last = ""
            if self.path == "/api/chat":
                messages = request.get("messages") or [{}]
                last = f" last={json.dumps(messages[-1].get('content'))}"
            print(
                f"ollama {self.path} model={request.get('model')} num_ctx={size} "
                f"keep_alive={keep_alive} think={request.get('think')}{last}",
                flush=True,
            )
        if self.service == "ollama" and request.get("model") != self.model:
            self.send(
                404, json.dumps({"error": f"model '{request.get('model')}' not found"}).encode()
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
            words = REPLY.split(" ")
            for i, word in enumerate(words):
                self.wfile.write(piece(self.model, word if i == len(words) - 1 else f"{word} "))
            self.wfile.write(piece(self.model, "", done=True))
        elif self.service == "chatterbox" and self.path == "/v1/audio/speech":
            if request.get("voice") != VOICE:
                self.send(404, b'{"detail": "voice not found"}')
            else:
                self.send(200, tone_wav(), "audio/wav")
        else:
            self.send(404, b'{"error": "not found"}')

    def openrouter_chat(self, request: dict) -> None:
        """``POST /api/v1/chat/completions`` as OpenRouter answers it."""
        model = request.get("model")
        messages = request.get("messages") or [{}]
        reasoning = request.get("reasoning")
        print(
            f"openrouter POST {self.path} key={self.key_state()} model={model} "
            f"stream={request.get('stream')} provider={json.dumps(request.get('provider'))} "
            f"reasoning={json.dumps(reasoning)} last={json.dumps(messages[-1].get('content'))}",
            flush=True,
        )
        deny = (request.get("provider") or {}).get("data_collection") == "deny"
        off = reasoning in ({"enabled": False}, {"effort": "none"})
        entry = OR_MODELS.get(model)
        if self.path != CHAT:
            self.send(404, or_error(404, "Not Found"))
        elif self.key_state() != "ok":
            self.or_unauthorised()
        elif entry is None or CHAT not in entry["endpoints"]:
            # The answer names the account, as a real one does.
            self.send(
                400, or_error(400, f"{model} is not a valid model ID", {"user_id": "user_stub"})
            )
        elif model == OR_FREE and deny:
            self.send(
                404,
                or_error(
                    404,
                    "No endpoints found matching your data policy (Free model training). "
                    "Configure: https://openrouter.ai/settings/privacy",
                    failed_routing_step="Filter by Data Policy",
                ),
            )
        elif off and entry.get("reasoning", {}).get("mandatory"):
            self.send(
                400,
                or_error(
                    400,
                    "Reasoning is mandatory for this endpoint and cannot be disabled.",
                    provider_name=None,
                ),
            )
        else:
            reasons = "reasoning" in entry and not off
            price = float(entry["pricing"]["completion"])
            prompt = sum(len(str(m.get("content", "")).split()) for m in messages)
            reasoned = len(OR_REASONING.split()) if reasons else 0
            usage = or_usage(prompt, len(OR_REPLY.split()), reasoned, price)
            if not request.get("stream"):
                message = {"role": "assistant", "content": OR_REPLY, "refusal": None}
                message["reasoning"] = OR_REASONING if reasons else None
                choice = {"index": 0, "finish_reason": "stop", "native_finish_reason": "stop"}
                answer = {
                    "id": "gen-1797000000-stub",
                    "provider": "StubProvider",
                    "model": model,
                    "object": "chat.completion",
                    "created": 1797000000,
                    "choices": [{**choice, "message": message}],
                    "usage": usage,
                }
                self.send_json(answer)
                return
            # Streamed; HTTP/1.0 without a length, so the body ends at close.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": OPENROUTER PROCESSING\n\n")
            if reasons:
                for i, word in enumerate(OR_REASONING.split(" ")):
                    text = f" {word}" if i else word
                    details = [{"type": "reasoning.text", "text": text, "format": "unknown"}]
                    delta = {"content": "", "reasoning": text, "reasoning_details": details}
                    self.wfile.write(or_chunk(model, delta))
            words = OR_REPLY.split(" ")
            for i, word in enumerate(words):
                delta = {"content": word if i == len(words) - 1 else f"{word} "}
                if reasons and not i:
                    delta["reasoning"] = None
                self.wfile.write(or_chunk(model, delta))
            self.wfile.write(or_chunk(model, {"content": ""}, "stop"))
            self.wfile.write(
                or_chunk(model, {"content": ""}, "stop", service_tier=None, usage=usage)
            )
            self.wfile.write(b"data: [DONE]\n\n")


def main() -> None:
    Handler.service, port = sys.argv[1], int(sys.argv[2])
    if Handler.service == "openrouter":
        Handler.key = sys.argv[3]
    elif len(sys.argv) > 3:
        Handler.model = sys.argv[3]
    if Handler.service != "openrouter" and len(sys.argv) > 4:
        Handler.max_context = int(sys.argv[4])
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
