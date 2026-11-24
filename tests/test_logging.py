import logging
from types import SimpleNamespace as NS

from src.utils.logging_config import preview, where, who

from .test_agent_chat import make_cog, make_message


def test_who_and_where_format():
    user = NS(id=7, display_name="Fian")
    guild = NS(id=1, name="Lab")
    channel = NS(id=2, name="umum")
    assert who(user) == "Fian(7)"
    assert where(guild, channel) == "server=Lab(1) channel=#umum(2)"
    assert where(None, NS(id=9)) == "DM channel=9"


def test_preview_flattens_and_truncates():
    assert preview("a\n  b") == "a b"
    assert len(preview("x" * 500, 50)) == 50


async def test_chat_logs_who_where_and_reason_but_not_content_at_info(persona, caplog):
    cog, _ = make_cog(persona)
    msg = make_message("hai kurisu rahasia")
    msg.guild = NS(id=1, name="Lab")
    msg.channel.id, msg.channel.name, msg.channel.display_name = 42, "umum", None
    with caplog.at_level(logging.INFO, logger="waifu"):
        await cog.on_message(msg)
    text = caplog.text
    assert "[keyword]" in text and "Fian(1)" in text and "server=Lab(1) channel=#umum(42)" in text
    assert "Balasan terkirim" in text
    assert "rahasia" not in text  # isi pesan hanya di level DEBUG


async def test_chat_logs_content_at_debug(persona, caplog):
    cog, _ = make_cog(persona)
    with caplog.at_level(logging.DEBUG, logger="waifu"):
        await cog.on_message(make_message("hai kurisu rahasia"))
    assert "rahasia" in caplog.text


async def test_cooldown_skip_is_logged(persona, caplog):
    cog, _ = make_cog(persona)
    await cog.on_message(make_message())
    with caplog.at_level(logging.INFO, logger="waifu"):
        await cog.on_message(make_message())
    assert "Dilewati (cooldown)" in caplog.text


def test_voice_recv_crypto_spam_is_filtered_but_real_errors_are_not():
    from src.utils.logging_config import _DropVoiceRecvCryptoSpam

    f = _DropVoiceRecvCryptoSpam()
    make = lambda msg: logging.LogRecord("discord.ext.voice_recv.reader", logging.ERROR, "x", 1, msg, None, None)
    assert not f.filter(make("CryptoError decoding packet data"))
    assert f.filter(make("Error unpacking packet"))
