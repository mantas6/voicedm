"""The memory in use, as the Settings dialog shows it: what each Ollama server has
loaded, and the memory of the machine voicedm runs on and of voicedm itself."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fakes import FakeBot, fake_upstreams
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import Config
from voicedm.host_memory import host_memory

CONFIG = Config(
    ollama_urls=("http://gpu.test:11434", "http://cpu.test:11434", "http://down.test:11434"),
    chatterbox_urls=("http://tts.test",),
)
GB = 1024**3


def soon(seconds: int) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()


def get_memory(ps: dict[str, object]) -> dict:
    """``/api/memory`` with each host answering ``/api/ps`` with ``ps[host]``; a host
    not in ``ps`` cannot be reached."""

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path == "/api/ps" and host in ps:
            return httpx.Response(200, json=ps[host])
        if host not in ps:
            raise httpx.ConnectError("connection refused", request=request)
        return fake_upstreams(request)

    app = create_app(CONFIG, transport=httpx.MockTransport(handler), bot=FakeBot())
    with TestClient(app) as client:
        response = client.get("/api/memory")
    assert response.status_code == 200
    return response.json()


def test_loaded_models_of_each_server_and_one_down():
    body = get_memory(
        {
            "gpu.test": {
                "models": [
                    {
                        "name": "big:70b",
                        "model": "big:70b",
                        "size": 40 * GB,
                        "size_vram": 24 * GB,
                        "context_length": 16384,
                        "expires_at": soon(3600),
                    },
                    {
                        # Kept with no limit: Ollama gives a time centuries away.
                        "model": "small:1b",
                        "size": 2 * GB,
                        "size_vram": 2 * GB,
                        "context_length": 4096,
                        "expires_at": "2318-04-11T12:00:00.123456789+02:00",
                    },
                ]
            },
            "cpu.test": {"models": []},
        }
    )
    gpu, cpu, down = body["servers"]
    assert gpu["server"] == "gpu.test:11434" and gpu["error"] is None
    big, small = gpu["models"]
    assert {k: v for k, v in big.items() if k != "expires_in"} == {
        "name": "big:70b",
        "size": 40 * GB,
        "vram": 24 * GB,
        "context": 16384,
    }
    assert 3590 <= big["expires_in"] <= 3600
    assert small == {
        "name": "small:1b",
        "size": 2 * GB,
        "vram": 2 * GB,
        "context": 4096,
        "expires_in": -1,
    }
    assert cpu == {"server": "cpu.test:11434", "models": [], "error": None}
    assert down["server"] == "down.test:11434" and down["models"] == []
    assert down["error"] == "Cannot reach the language model server (Ollama) at down.test:11434."


def test_nothing_loaded_and_missing_values():
    body = get_memory(
        {
            "gpu.test": {"models": [{"name": "odd:1b", "expires_at": "not a time"}]},
            "cpu.test": {"models": []},
            "down.test": {"models": []},
        }
    )
    assert [s["error"] for s in body["servers"]] == [None, None, None]
    assert body["servers"][0]["models"] == [
        {"name": "odd:1b", "size": None, "vram": None, "context": None, "expires_in": None}
    ]
    assert [s["models"] for s in body["servers"][1:]] == [[], []]


def test_an_unusable_answer_is_that_server_s_error_only():
    body = get_memory({"gpu.test": {"nothing": []}, "cpu.test": {"models": []}})
    assert "could not be used" in body["servers"][0]["error"]
    assert body["servers"][1]["error"] is None


def test_the_machine_and_the_process_memory_are_read():
    host = get_memory({})["host"]
    assert host["total"] > host["available"] > 0
    assert 0 < host["process"] < host["total"]


def test_host_memory_from_proc_files(tmp_path: Path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16303436 kB\nMemFree:         1023400 kB\n"
        "MemAvailable:    9876544 kB\nBuffers:          123 kB\n"
    )
    status = tmp_path / "status"
    status.write_text("Name:\tpython3\nVmPeak:\t 9000000 kB\nVmRSS:\t 2621440 kB\n")
    assert host_memory(meminfo, status) == {
        "total": 16303436 * 1024,
        "available": 9876544 * 1024,
        "process": 2621440 * 1024,
    }


def test_host_memory_that_cannot_be_read_is_none(tmp_path: Path):
    assert host_memory(tmp_path / "missing", tmp_path / "missing") == {
        "total": None,
        "available": None,
        "process": None,
    }
