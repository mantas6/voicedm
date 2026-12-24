from pathlib import Path

import pytest

from voicedm.config import DEFAULT_SUMMARY_PROMPT, Config


def test_defaults():
    config = Config.from_env({})
    assert config.host == "0.0.0.0"
    assert config.port == 8780
    assert config.data_dir == Path("./data")
    assert config.ollama_urls == ("http://localhost:11434",)
    assert config.ollama_servers == {"localhost:11434": "http://localhost:11434"}
    assert config.chatterbox_urls == ("http://localhost:8004",)
    assert config.chatterbox_servers == {"localhost:8004": "http://localhost:8004"}
    assert config.whisper_model == "base.en"
    assert config.default_model is None
    assert config.default_voice is None
    assert config.stun_url is None
    assert config.tts_timeout == 120.0
    assert config.summary_prompt == DEFAULT_SUMMARY_PROMPT
    assert config.summary_timeout == 300.0
    assert config.session_max_age_days == 14
    assert config.session_keep_messages == 100
    assert config.tools is True


def test_overrides():
    config = Config.from_env(
        {
            "VOICEDM_HOST": "127.0.0.1",
            "VOICEDM_PORT": "9000",
            "VOICEDM_DATA_DIR": "/srv/voicedm",
            "VOICEDM_OLLAMA_URL": "http://ollama.example:11434/",
            "VOICEDM_CHATTERBOX_URL": "http://tts.example:8004/",
            "VOICEDM_WHISPER_MODEL": "small.en",
            "VOICEDM_DEFAULT_MODEL": "example-model",
            "VOICEDM_DEFAULT_VOICE": "example-voice.wav",
            "VOICEDM_STUN_URL": "stun:stun.example:3478",
            "VOICEDM_TTS_TIMEOUT": "30.5",
            "VOICEDM_SUMMARY_PROMPT": "Summarise.",
            "VOICEDM_SUMMARY_TIMEOUT": "60",
            "VOICEDM_SESSION_MAX_AGE_DAYS": "30",
            "VOICEDM_SESSION_KEEP_MESSAGES": "50",
        }
    )
    assert config.host == "127.0.0.1"
    assert config.port == 9000
    assert config.data_dir == Path("/srv/voicedm")
    assert config.ollama_urls == ("http://ollama.example:11434",)
    assert config.chatterbox_urls == ("http://tts.example:8004",)
    assert config.whisper_model == "small.en"
    assert config.default_model == "example-model"
    assert config.default_voice == "example-voice.wav"
    assert config.stun_url == "stun:stun.example:3478"
    assert config.tts_timeout == 30.5
    assert config.summary_prompt == "Summarise."
    assert config.summary_timeout == 60.0
    assert config.session_max_age_days == 30
    assert config.session_keep_messages == 50


@pytest.mark.parametrize(("value", "on"), [("on", True), ("OFF", False), ("", True)])
def test_tools_can_be_turned_off_for_the_whole_server(value, on):
    assert Config.from_env({"VOICEDM_TOOLS": value}).tools is on


def test_tools_take_only_on_or_off():
    with pytest.raises(ValueError, match="VOICEDM_TOOLS"):
        Config.from_env({"VOICEDM_TOOLS": "yes"})


def test_empty_values_fall_back_to_defaults():
    config = Config.from_env({"VOICEDM_PORT": "", "VOICEDM_STUN_URL": "  "})
    assert config.port == 8780
    assert config.stun_url is None


def test_session_max_age_can_be_off_but_not_negative():
    assert Config.from_env({"VOICEDM_SESSION_MAX_AGE_DAYS": "0"}).session_max_age_days == 0
    with pytest.raises(ValueError):
        Config.from_env({"VOICEDM_SESSION_MAX_AGE_DAYS": "-1"})


def test_keeping_long_sessions_can_be_off_but_not_negative():
    assert Config.from_env({"VOICEDM_SESSION_KEEP_MESSAGES": "0"}).session_keep_messages == 0
    with pytest.raises(ValueError):
        Config.from_env({"VOICEDM_SESSION_KEEP_MESSAGES": "-1"})


def test_several_ollama_servers_in_order_without_repeats():
    config = Config.from_env(
        {
            "VOICEDM_OLLAMA_URL": " http://gpu.example.lan:11434/ , http://cpu.example.lan:11434,"
            "http://gpu.example.lan:11434, https://ollama.example.lan"
        }
    )
    assert config.ollama_urls == (
        "http://gpu.example.lan:11434",
        "http://cpu.example.lan:11434",
        "https://ollama.example.lan",
    )
    assert config.ollama_servers == {
        "gpu.example.lan:11434": "http://gpu.example.lan:11434",
        "cpu.example.lan:11434": "http://cpu.example.lan:11434",
        "ollama.example.lan": "https://ollama.example.lan",
    }


def test_server_names_leave_out_credentials():
    config = Config(ollama_urls=("http://user:secret@gpu.example.lan:11434/ollama",))
    assert list(config.ollama_servers) == ["gpu.example.lan:11434"]


@pytest.mark.parametrize("value", [",", " , ,"])
def test_an_empty_list_of_ollama_servers_is_refused(value):
    with pytest.raises(ValueError, match="at least one Ollama server"):
        Config.from_env({"VOICEDM_OLLAMA_URL": value})
    with pytest.raises(ValueError, match="at least one Ollama server"):
        Config(ollama_urls=())


def test_two_urls_with_the_same_name_are_refused():
    urls = "http://gpu.example.lan:11434,https://gpu.example.lan:11434/v2"
    with pytest.raises(ValueError, match="both called 'gpu.example.lan:11434'"):
        Config.from_env({"VOICEDM_OLLAMA_URL": urls})


def test_an_ollama_url_must_be_http():
    with pytest.raises(ValueError, match="not an http"):
        Config.from_env({"VOICEDM_OLLAMA_URL": "gpu.example.lan:11434"})


def test_several_chatterbox_servers_in_order_without_repeats():
    config = Config.from_env(
        {
            "VOICEDM_CHATTERBOX_URL": " http://tts-a.example.lan:8004/ , http://tts-b.example.lan,"
            "http://tts-a.example.lan:8004, https://user:secret@tts.example.lan:8443/tts"
        }
    )
    assert config.chatterbox_urls == (
        "http://tts-a.example.lan:8004",
        "http://tts-b.example.lan",
        "https://user:secret@tts.example.lan:8443/tts",
    )
    assert config.chatterbox_servers == {
        "tts-a.example.lan:8004": "http://tts-a.example.lan:8004",
        "tts-b.example.lan": "http://tts-b.example.lan",
        "tts.example.lan:8443": "https://user:secret@tts.example.lan:8443/tts",
    }


@pytest.mark.parametrize("value", [",", " , ,"])
def test_an_empty_list_of_chatterbox_servers_is_refused(value):
    with pytest.raises(
        ValueError, match="VOICEDM_CHATTERBOX_URL must name at least one Chatterbox"
    ):
        Config.from_env({"VOICEDM_CHATTERBOX_URL": value})
    with pytest.raises(ValueError, match="at least one Chatterbox server"):
        Config(chatterbox_urls=())


def test_two_chatterbox_urls_with_the_same_name_are_refused():
    urls = "http://tts.example.lan:8004,https://tts.example.lan:8004/v2"
    with pytest.raises(ValueError, match="VOICEDM_CHATTERBOX_URL: .* both called") as refused:
        Config.from_env({"VOICEDM_CHATTERBOX_URL": urls})
    assert "each Chatterbox server needs its own host and port" in str(refused.value)


def test_a_chatterbox_url_must_be_http():
    with pytest.raises(ValueError, match="VOICEDM_CHATTERBOX_URL: .* not an http"):
        Config.from_env({"VOICEDM_CHATTERBOX_URL": "tts.example.lan:8004"})


def test_ollama_and_chatterbox_servers_are_named_apart():
    """The same host may run both: each list is checked on its own."""
    config = Config.from_env(
        {
            "VOICEDM_OLLAMA_URL": "http://box.example.lan:8004",
            "VOICEDM_CHATTERBOX_URL": "http://box.example.lan:8004",
        }
    )
    assert list(config.ollama_servers) == list(config.chatterbox_servers)
