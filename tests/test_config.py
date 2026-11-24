from pathlib import Path

import pytest

from src.config import load_settings, parse_keywords

BASE_ENV = {
    "DISCORD_BOT_TOKEN": "tok",
    "OPENROUTER_API_KEY": "key",
    "OPENROUTER_MODEL": "vendor/model",
}


def test_minimal_env_uses_defaults():
    s = load_settings(BASE_ENV)
    assert s.prefix == "!"
    assert s.owner_id is None
    assert s.keywords == ()
    assert s.persona == "kurisu"
    assert s.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert s.openrouter_summary_model is None
    assert s.data_dir == Path("data")


def test_missing_required_lists_all_names():
    with pytest.raises(ValueError) as exc:
        load_settings({"DISCORD_BOT_TOKEN": "tok"})
    assert "OPENROUTER_API_KEY" in str(exc.value)
    assert "OPENROUTER_MODEL" in str(exc.value)
    assert "DISCORD_BOT_TOKEN" not in str(exc.value)


def test_parse_keywords_strips_whitespace_and_empties():
    assert parse_keywords(" kurisu , waifu,, ") == ("kurisu", "waifu")
    assert parse_keywords("") == ()


@pytest.mark.parametrize("raw", ["", "   "])
def test_owner_id_blank_is_none(raw):
    assert load_settings({**BASE_ENV, "OWNER_ID": raw}).owner_id is None


def test_owner_id_numeric():
    assert load_settings({**BASE_ENV, "OWNER_ID": " 12345 "}).owner_id == 12345


def test_owner_id_invalid_has_clear_error():
    with pytest.raises(ValueError, match="OWNER_ID"):
        load_settings({**BASE_ENV, "OWNER_ID": "abc"})


def test_debug_flag_parsing():
    assert load_settings({**BASE_ENV, "DEBUG": "True"}).debug is True
    assert load_settings({**BASE_ENV, "DEBUG": "no"}).debug is False


def test_redacted_hides_secrets():
    env = {**BASE_ENV, "DISCORD_BOT_TOKEN": "s3cret-discord", "OPENROUTER_API_KEY": "s3cret-router"}
    data = load_settings(env).redacted()
    assert data["discord_token"] == "[REDACTED]"
    assert data["openrouter_api_key"] == "[REDACTED]"
    assert "s3cret" not in str(data)
