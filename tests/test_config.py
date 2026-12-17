from pathlib import Path

import pytest

from voicedm.config import DEFAULT_SUMMARY_PROMPT, Config, Secret


def test_defaults():
    config = Config.from_env({})
    assert config.host == "0.0.0.0"
    assert config.port == 8780
    assert config.data_dir == Path("./data")
    assert config.ollama_urls == ("http://localhost:11434",)
    assert config.ollama_servers == {"localhost:11434": "http://localhost:11434"}
    assert config.chatterbox_url == "http://localhost:8004"
    assert config.whisper_model == "base.en"
    assert config.default_model is None
    assert config.default_voice is None
    assert config.stun_url is None
    assert config.tts_timeout == 120.0
    assert config.summary_prompt == DEFAULT_SUMMARY_PROMPT
    assert config.summary_timeout == 300.0
    assert config.session_max_age_days == 14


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
        }
    )
    assert config.host == "127.0.0.1"
    assert config.port == 9000
    assert config.data_dir == Path("/srv/voicedm")
    assert config.ollama_urls == ("http://ollama.example:11434",)
    assert config.chatterbox_url == "http://tts.example:8004"
    assert config.whisper_model == "small.en"
    assert config.default_model == "example-model"
    assert config.default_voice == "example-voice.wav"
    assert config.stun_url == "stun:stun.example:3478"
    assert config.tts_timeout == 30.5
    assert config.summary_prompt == "Summarise."
    assert config.summary_timeout == 60.0
    assert config.session_max_age_days == 30


def test_empty_values_fall_back_to_defaults():
    config = Config.from_env({"VOICEDM_PORT": "", "VOICEDM_STUN_URL": "  "})
    assert config.port == 8780
    assert config.stun_url is None


def test_session_max_age_can_be_off_but_not_negative():
    assert Config.from_env({"VOICEDM_SESSION_MAX_AGE_DAYS": "0"}).session_max_age_days == 0
    with pytest.raises(ValueError):
        Config.from_env({"VOICEDM_SESSION_MAX_AGE_DAYS": "-1"})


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


def test_two_urls_with_the_same_name_are_refused():
    urls = "http://gpu.example.lan:11434,https://gpu.example.lan:11434/v2"
    with pytest.raises(ValueError, match="both called 'gpu.example.lan:11434'"):
        Config.from_env({"VOICEDM_OLLAMA_URL": urls})


def test_an_ollama_url_must_be_http():
    with pytest.raises(ValueError, match="not an http"):
        Config.from_env({"VOICEDM_OLLAMA_URL": "gpu.example.lan:11434"})


# -- OpenRouter --

KEY = "sk-or-v1-test-key-that-must-stay-hidden"


def test_the_openrouter_defaults():
    config = Config.from_env({})
    assert config.openrouter_url == "https://openrouter.ai/api/v1"
    assert config.openrouter_allow_data_collection is False
    assert config.openrouter_models == ()


def test_the_key_is_no_setting():
    """The key is pasted into the page; a variable that once held it does nothing."""
    config = Config.from_env(
        {"VOICEDM_OPENROUTER_API_KEY": KEY, "VOICEDM_OPENROUTER_API_KEY_FILE": "/nowhere"}
    )
    assert KEY not in repr(config)
    assert not hasattr(config, "openrouter_key")


def test_a_secret_hides_its_value():
    secret = Secret(KEY)
    assert secret.reveal() == KEY
    for shown in (repr(secret), str(secret), f"{secret}", repr([secret])):
        assert KEY not in shown


def test_the_other_openrouter_settings():
    config = Config.from_env(
        {
            "VOICEDM_OPENROUTER_URL": "http://openrouter.test:9000/api/v1/",
            "VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION": "true",
            "VOICEDM_OPENROUTER_MODELS": " vendor/a:free, ~vendor/b-latest ,,vendor/a:free",
        }
    )
    assert config.openrouter_url == "http://openrouter.test:9000/api/v1"
    assert config.openrouter_allow_data_collection is True
    assert config.openrouter_models == ("vendor/a:free", "~vendor/b-latest")


@pytest.mark.parametrize(
    "value, allowed", [("false", False), ("0", False), ("yes", True), ("On", True)]
)
def test_allowing_data_collection_takes_yes_or_no(value, allowed):
    env = {"VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION": value}
    assert Config.from_env(env).openrouter_allow_data_collection is allowed


def test_allowing_data_collection_refuses_anything_else():
    with pytest.raises(ValueError, match="true or false"):
        Config.from_env({"VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION": "maybe"})


def test_no_ollama_at_all_leaves_openrouter():
    config = Config.from_env({"VOICEDM_OLLAMA_URL": "off"})
    assert config.ollama_urls == ()
    assert config.ollama_servers == {}


def test_an_ollama_server_cannot_take_the_name_of_openrouter():
    with pytest.raises(ValueError, match="cannot be called 'openrouter'"):
        Config.from_env({"VOICEDM_OLLAMA_URL": "http://openrouter/"})
    # Another port is another name.
    assert Config.from_env({"VOICEDM_OLLAMA_URL": "http://openrouter:11434"}).ollama_urls


def test_a_secret_is_not_pickled():
    import pickle

    with pytest.raises(TypeError):
        pickle.dumps(Secret(KEY))
