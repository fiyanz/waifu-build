from unittest.mock import MagicMock

import discord
import pytest

from src.voice.audio import DISCORD_FRAME_BYTES
from src.voice.player import QueuedPCMSource, SpeechPlayer

F = DISCORD_FRAME_BYTES


def frame(value: int) -> bytes:
    return bytes([value]) * F


class TestQueuedPCMSource:
    def test_streams_frames_in_order(self):
        src = QueuedPCMSource(grace_ms=0)
        src.push(frame(1) + frame(2))
        assert src.read() == frame(1)
        assert src.read() == frame(2)

    def test_partial_frame_is_padded_not_dropped(self):
        src = QueuedPCMSource(grace_ms=0)
        src.push(b"\x07" * 100)
        assert src.read() == b"\x07" * 100 + b"\x00" * (F - 100)

    def test_joins_chunks_across_frame_boundary(self):
        src = QueuedPCMSource(grace_ms=0)
        src.push(b"\x01" * (F - 10))
        src.push(b"\x02" * 30)
        assert src.read() == b"\x01" * (F - 10) + b"\x02" * 10

    def test_grace_period_sends_silence_then_stops(self):
        src = QueuedPCMSource(grace_ms=60)  # 3 frame
        assert src.read() == bytes(F)
        assert src.read() == bytes(F)
        assert src.read() == bytes(F)
        assert src.read() == b""

    def test_new_audio_during_grace_resumes(self):
        src = QueuedPCMSource(grace_ms=100)
        src.read()
        assert src.push(frame(9)) is True
        assert src.read() == frame(9)

    def test_push_after_end_is_rejected(self):
        src = QueuedPCMSource(grace_ms=0)
        assert src.read() == b""
        assert src.push(frame(1)) is False

    def test_cancel_discards_queue_and_stops(self):
        src = QueuedPCMSource(grace_ms=1000)
        src.push(frame(1) * 5)
        src.cancel()
        assert src.read() == b""
        assert not src.has_audio

    def test_not_opus(self):
        assert QueuedPCMSource().is_opus() is False

    def test_empty_push_is_noop(self):
        src = QueuedPCMSource()
        assert src.push(b"") is True and not src.has_audio


@pytest.fixture
def vc():
    mock = MagicMock(spec=discord.VoiceClient)
    mock.is_playing.return_value = False
    return mock


class TestSpeechPlayer:
    def test_first_enqueue_starts_playback(self, vc):
        player = SpeechPlayer(vc)
        player.enqueue(frame(1))
        vc.play.assert_called_once()

    def test_enqueue_while_playing_reuses_source(self, vc):
        player = SpeechPlayer(vc)
        player.enqueue(frame(1))
        vc.is_playing.return_value = True
        player.enqueue(frame(2))
        vc.play.assert_called_once()
        source = vc.play.call_args.args[0]
        assert source.read() == frame(1) and source.read() == frame(2)

    def test_enqueue_after_source_ended_starts_new_one(self, vc):
        player = SpeechPlayer(vc, grace_ms=0)
        player.enqueue(frame(1))
        first = vc.play.call_args.args[0]
        first.read()
        first.read()  # b"" -> sumber berakhir, tapi VoiceClient belum sempat berhenti
        vc.is_playing.return_value = True

        player.enqueue(frame(2))
        assert vc.play.call_count == 2
        assert vc.play.call_args.args[0] is not first

    def test_already_playing_error_is_recovered(self, vc):
        vc.play.side_effect = [discord.ClientException("Already playing audio."), None]
        SpeechPlayer(vc).enqueue(frame(1))
        vc.stop.assert_called_once()
        assert vc.play.call_count == 2

    def test_stop_cancels_source_and_voice_client(self, vc):
        player = SpeechPlayer(vc)
        player.enqueue(frame(1))
        source = vc.play.call_args.args[0]
        vc.is_playing.return_value = True
        player.stop()
        assert source.read() == b""
        vc.stop.assert_called_once()

    def test_stop_without_audio_is_safe(self, vc):
        SpeechPlayer(vc).stop()
        vc.stop.assert_not_called()
