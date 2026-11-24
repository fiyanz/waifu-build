import numpy as np

from src.voice.audio import STT_FRAME_BYTES
from src.voice.vad import UtteranceSegmenter, WebRtcVad

SPEECH = (np.ones(STT_FRAME_BYTES // 2, dtype=np.int16) * 1000).tobytes()
SILENCE = bytes(STT_FRAME_BYTES)


def fake_vad(frame: bytes) -> bool:
    return frame[:2] != b"\x00\x00"  # frame non-nol = ucapan


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make(**kw):
    clock = kw.pop("clock", Clock())
    kw.setdefault("silence_ms", 100)  # 5 frame
    kw.setdefault("min_speech_ms", 60)  # 3 frame
    kw.setdefault("start_frames", 3)
    kw.setdefault("preroll_ms", 40)  # 2 frame
    return UtteranceSegmenter(fake_vad, clock=clock, **kw), clock


def frames(n_speech: int, n_silence: int) -> bytes:
    return SPEECH * n_speech + SILENCE * n_silence


def test_single_utterance_is_emitted_after_silence():
    seg, _ = make()
    out = seg.feed(frames(10, 5))
    assert len(out) == 1
    assert len(out[0]) == 10 * STT_FRAME_BYTES  # ekor hening dipotong


def test_no_output_while_still_speaking():
    seg, _ = make()
    assert seg.feed(frames(20, 0)) == []
    assert seg.speaking


def test_short_blip_is_discarded():
    seg, _ = make(start_frames=1, min_speech_ms=100)
    assert seg.feed(frames(2, 10)) == []
    assert not seg.speaking


def test_isolated_noise_below_start_threshold_does_not_start():
    seg, _ = make(start_frames=3)
    assert seg.feed(SPEECH * 2 + SILENCE * 3) == []
    assert not seg.speaking


def test_start_callback_fires_once_per_utterance():
    started = []
    seg, _ = make(on_speech_start=lambda: started.append(1))
    seg.feed(frames(10, 5) + frames(10, 5))
    assert len(started) == 2


def test_preroll_is_included():
    seg, _ = make(preroll_ms=40, start_frames=3)
    out = seg.feed(SILENCE * 4 + frames(6, 5))
    assert len(out[0]) == (2 + 6) * STT_FRAME_BYTES  # 2 frame pre-roll + 6 frame ucapan


def test_two_utterances_in_one_feed():
    seg, _ = make()
    out = seg.feed(frames(8, 6) + frames(9, 6))
    # Hening ke-6 setelah ujaran pertama (5 frame menutupnya) menjadi pre-roll ujaran kedua: 1 + 9.
    assert [len(u) // STT_FRAME_BYTES for u in out] == [8, 10]


def test_max_length_forces_cut():
    seg, _ = make(max_utterance_ms=400)  # 20 frame
    out = seg.feed(frames(50, 0))
    assert len(out) >= 2
    assert all(len(u) <= 20 * STT_FRAME_BYTES for u in out)


def test_handles_arbitrary_chunk_sizes():
    seg, _ = make()
    data = frames(10, 5)
    out: list[bytes] = []
    for i in range(0, len(data), 333):  # tidak sejajar dengan batas frame
        out += seg.feed(data[i : i + 333])
    assert len(out) == 1 and len(out[0]) == 10 * STT_FRAME_BYTES


def test_poll_closes_utterance_when_packets_stop():
    """Discord berhenti mengirim paket saat hening; ujaran harus tetap tertutup."""
    seg, clock = make(silence_ms=700)
    seg.feed(frames(10, 0))
    assert seg.speaking

    clock.now += 0.3
    assert seg.poll() is None  # belum cukup lama
    clock.now += 0.5
    utterance = seg.poll()
    assert utterance is not None and len(utterance) == 10 * STT_FRAME_BYTES
    assert not seg.speaking


def test_poll_when_idle_does_nothing():
    seg, clock = make()
    clock.now += 100
    assert seg.poll() is None


def test_state_resets_between_utterances():
    seg, clock = make()
    seg.feed(frames(10, 0))
    clock.now += 1
    seg.poll()
    out = seg.feed(frames(7, 5))
    assert len(out) == 1 and len(out[0]) == 7 * STT_FRAME_BYTES


class TestWebRtcVad:
    def test_silence_is_not_speech(self):
        assert WebRtcVad(2)(SILENCE) is False

    def test_loud_tone_is_detected(self):
        t = np.arange(STT_FRAME_BYTES // 2) / 16000
        # campuran harmonik berenergi tinggi pada pita suara
        tone = sum(np.sin(2 * np.pi * f * t) for f in (200, 400, 800, 1600)) * 4000
        vad = WebRtcVad(0)
        assert any(vad(tone.astype(np.int16).tobytes()) for _ in range(5))
