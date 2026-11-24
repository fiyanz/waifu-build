import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("log")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

logger = logging.getLogger("waifu")


class _DropVoiceRecvCryptoSpam(logging.Filter):
    """voice_recv mencatat ERROR untuk SETIAP paket yang kita buang (sengaja, lewat CryptoError di
    DaveDecryptor). Jumlahnya sudah dihitung dan diringkas di DaveDecryptor, jadi baris ini hanya bising."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage() != "CryptoError decoding packet data"


def setup_logging(debug: bool = False) -> None:
    """Pasang handler log. Aman dipanggil berulang (tidak menggandakan handler)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)

    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(LOG_FORMAT)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            LOG_DIR / "bot.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        ),
        logging.StreamHandler(),
    ]
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)

    logging.getLogger("discord.ext.voice_recv.reader").addFilter(_DropVoiceRecvCryptoSpam())


# ---- pemformat untuk log aktivitas: siapa dan di mana --------------------------------------
def _label(obj, prefix: str = "") -> str:
    if obj is None:
        return "?"
    name = getattr(obj, "display_name", None) or getattr(obj, "name", None) or "?"
    return f"{prefix}{name}({getattr(obj, 'id', '?')})"


def who(user) -> str:
    """'Nama(123)' untuk pengguna."""
    return _label(user)


def where(guild, channel) -> str:
    """'server=Nama(1) channel=#nama(2)', atau 'DM' bila bukan di server."""
    if guild is None:
        return f"DM channel={getattr(channel, 'id', '?')}"
    return f"server={_label(guild)} channel={_label(channel, '#')}"


def preview(text: str, limit: int = 100) -> str:
    """Satu baris ringkas dari teks (untuk log DEBUG; isi pesan tidak dicatat di level INFO)."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
