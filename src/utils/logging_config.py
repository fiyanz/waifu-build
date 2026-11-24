import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("log")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

logger = logging.getLogger("waifu")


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
