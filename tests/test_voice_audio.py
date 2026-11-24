import numpy as np
import pytest

from src.voice.audio import (
    DISCORD_FRAME_BYTES,
    DISCORD_RATE,
    STT_FRAME_BYTES,
    clean_for_speech,
    detect_language,
    downmix_to_stt,
    pcm16_to_float32,
    rms,
    to_discord_pcm,
)


def sine(freq: float, seconds: float, rate: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class TestResample:
    @pytest.mark.parametrize("rate", [22050, 24000, 16000])
    def test_length_and_format(self, rate):
        pcm = to_discord_pcm(sine(440, 1.0, rate), rate)
        samples = len(pcm) // 2 // 2  # 16-bit, stereo
        assert abs(samples - DISCORD_RATE) < DISCORD_RATE * 0.02  # ~1 detik, toleransi 2%

    def test_stereo_channels_identical(self):
        pcm = np.frombuffer(to_discord_pcm(sine(440, 0.2, 24000), 24000), dtype=np.int16).reshape(-1, 2)
        assert np.array_equal(pcm[:, 0], pcm[:, 1])

    def test_preserves_frequency(self):
        pcm = np.frombuffer(to_discord_pcm(sine(1000, 1.0, 22050), 22050), dtype=np.int16).reshape(-1, 2)[:, 0]
        spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64)))
        peak_hz = np.argmax(spectrum) * DISCORD_RATE / len(pcm)
        assert abs(peak_hz - 1000) < 20

    def test_empty_input(self):
        assert to_discord_pcm(np.array([], dtype=np.float32), 24000) == b""

    def test_accepts_int16_and_clips_float(self):
        assert to_discord_pcm(np.array([2.0, -2.0] * 500, dtype=np.float32), 24000)
        assert to_discord_pcm(np.zeros(500, dtype=np.int16), 24000)


class TestDownmix:
    def test_one_second_becomes_16k_mono(self):
        stereo = np.zeros((DISCORD_RATE, 2), dtype=np.int16)
        out = downmix_to_stt(stereo.tobytes())
        assert len(out) == 16000 * 2

    def test_frame_size_matches_20ms(self):
        assert len(downmix_to_stt(bytes(DISCORD_FRAME_BYTES))) == STT_FRAME_BYTES

    def test_averages_channels(self):
        stereo = np.tile(np.array([[1000, 3000]], dtype=np.int16), (300, 1))
        assert set(np.frombuffer(downmix_to_stt(stereo.tobytes()), dtype=np.int16)) == {2000}

    def test_short_input_returns_empty(self):
        assert downmix_to_stt(b"\x00\x01") == b""

    def test_speech_band_tone_survives(self):
        # amplitudo puncak 10000 -> RMS teoretis ~7071; 500 Hz harus nyaris tidak teredam.
        tone = (sine(500, 1.0, DISCORD_RATE) * 20000).astype(np.int16)
        out = np.frombuffer(downmix_to_stt(np.column_stack([tone, tone]).tobytes()), dtype=np.int16)
        assert 6500 < rms(out.tobytes()) < 7200


def test_pcm16_to_float32_range():
    out = pcm16_to_float32(np.array([0, 32767, -32768], dtype=np.int16).tobytes())
    assert out.dtype == np.float32 and out[0] == 0 and -1.0 <= out.min() and out.max() < 1.0


class TestCleanForSpeech:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("**Halo** dunia", "Halo dunia"),
            ("__miring__ dan **tebal** sekaligus", "miring dan tebal sekaligus"),
            ("lihat https://contoh.com/a?b=1 ya", "lihat ya"),
            ("*tersenyum* aku senang", "aku senang"),
            ("halo 😀🔥 semua", "halo semua"),
            ("hai <@12345> apa kabar", "hai apa kabar"),
            ("pakai <:kucing:98765> deh", "pakai deh"),
            ("`kode` inline", "kode inline"),
            ("sebelum ```print(1)``` sesudah", "sebelum sesudah"),
            ("# Judul\n> kutipan", "Judul\nkutipan"),
        ],
    )
    def test_cases(self, raw, expected):
        assert clean_for_speech(raw) == expected

    def test_plain_text_untouched(self):
        assert clean_for_speech("Aku Kurisu. Senang bertemu denganmu!") == "Aku Kurisu. Senang bertemu denganmu!"

    def test_only_noise_becomes_empty(self):
        assert clean_for_speech("😀 *senyum* https://x.co") == ""


class TestDetectLanguage:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Aku tidak tahu apa yang kamu maksud dengan itu", "id"),
            ("Kenapa kamu bisa bilang begitu, ya?", "id"),
            ("I do not know what you mean by that", "en"),
            ("Hello, how are you doing today?", "en"),
        ],
    )
    def test_clear_cases(self, text, expected):
        assert detect_language(text) == expected

    def test_tie_uses_default(self):
        assert detect_language("xyz qwerty", default="en") == "en"
        assert detect_language("xyz qwerty", default="id") == "id"

    def test_empty_uses_default(self):
        assert detect_language("") == "id"
