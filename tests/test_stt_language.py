from pathlib import Path
from types import SimpleNamespace as NS

from src.voice.stt import WhisperSTT


def stt(default="en"):
    return WhisperSTT("base", Path("models"), default_language=default)


def info(language, probs):
    return NS(language=language, all_language_probs=list(probs.items()))


def test_picks_indonesian_over_top_non_target_language():
    # Whisper menaruh Melayu di puncak; yang dipilih tetap id/en yang lebih mungkin.
    lang, confident = stt()._pick_language(info("ms", {"ms": 0.5, "id": 0.3, "en": 0.05}))
    assert lang == "id" and confident


def test_close_call_between_id_and_en_is_not_confident():
    lang, confident = stt()._pick_language(info("en", {"en": 0.42, "id": 0.35}))
    assert lang == "en" and not confident


def test_clear_english_is_confident():
    lang, confident = stt()._pick_language(info("en", {"en": 0.9, "id": 0.02}))
    assert lang == "en" and confident


def test_no_probabilities_falls_back_to_default_unconfident():
    lang, confident = stt("id")._pick_language(NS(language="fr", all_language_probs=None))
    assert lang == "id" and not confident
