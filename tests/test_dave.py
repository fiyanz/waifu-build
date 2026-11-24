from types import SimpleNamespace as NS

import pytest
from nacl.exceptions import CryptoError

from src.voice.dave import DaveDecryptor

OPUS_SILENCE = b"\xf8\xff\xfe"


class FakeInner:
    def __init__(self, payload=b"transport-decrypted"):
        self.payload = payload
        self.key = None

    def decrypt_rtp(self, packet):
        return self.payload

    def decrypt_rtcp(self, data):
        return b"rtcp:" + data

    def update_secret_key(self, key):
        self.key = key


class FakeSession:
    def __init__(self, ready=True, fail=False, passthrough=False):
        self.ready = ready
        self.fail = fail
        self.passthrough = passthrough
        self.calls = []

    def decrypt(self, user_id, media_type, data):
        self.calls.append((user_id, media_type, data))
        if self.fail:
            raise RuntimeError("bad frame")
        return b"opus:" + data

    def can_passthrough(self, user_id):
        return self.passthrough


def make(version=1, session=None, ssrc_map=None, payload=b"transport-decrypted"):
    vc = NS(
        _connection=NS(dave_protocol_version=version, dave_session=session),
        _ssrc_to_id={1234: 42} if ssrc_map is None else ssrc_map,
    )
    return DaveDecryptor(FakeInner(payload), vc), NS(ssrc=1234)


def test_decrypts_with_dave_when_session_ready():
    session = FakeSession()
    dec, packet = make(session=session)
    assert dec.decrypt_rtp(packet) == b"opus:transport-decrypted"
    assert session.calls[0][0] == 42  # user id dari ssrc
    assert dec.decrypted == 1


def test_silence_frame_skips_dave():
    session = FakeSession()
    dec, packet = make(session=session, payload=OPUS_SILENCE)
    assert dec.decrypt_rtp(packet) == OPUS_SILENCE
    assert session.calls == []


def test_protocol_version_zero_is_plain_passthrough():
    dec, packet = make(version=0, session=None)
    assert dec.decrypt_rtp(packet) == b"transport-decrypted"
    assert dec.passthrough == 1


@pytest.mark.parametrize("session", [None, FakeSession(ready=False)])
def test_drops_packets_while_session_not_ready(session):
    dec, packet = make(session=session)
    with pytest.raises(CryptoError):
        dec.decrypt_rtp(packet)
    assert dec.dropped == 1


def test_unknown_ssrc_is_dropped_not_decoded_as_noise():
    dec, packet = make(session=FakeSession(), ssrc_map={})
    with pytest.raises(CryptoError):
        dec.decrypt_rtp(packet)


def test_decrypt_failure_is_dropped():
    dec, packet = make(session=FakeSession(fail=True))
    with pytest.raises(CryptoError):
        dec.decrypt_rtp(packet)
    assert dec.dropped == 1 and dec.decrypted == 0


def test_decrypt_failure_during_transition_passes_through():
    dec, packet = make(session=FakeSession(fail=True, passthrough=True))
    assert dec.decrypt_rtp(packet) == b"transport-decrypted"
    assert dec.passthrough == 1


def test_delegates_rtcp_and_key_updates():
    dec, _ = make(session=FakeSession())
    assert dec.decrypt_rtcp(b"x") == b"rtcp:x"
    dec.update_secret_key(b"newkey")
    assert dec._inner.key == b"newkey"


def test_rtp_padding_is_stripped_before_dave_decrypt():
    """Frame DAVE yang dibungkus padding RTP (`...fafa01`) gagal dibuka bila padding tidak dibuang."""
    session = FakeSession()
    dec, packet = make(session=session, payload=b"frame" + b"\xfa\xfa" + b"\x01")
    packet.padding = True
    dec.decrypt_rtp(packet)
    assert session.calls[0][2] == b"frame\xfa\xfa"


def test_padding_bit_off_leaves_payload_untouched():
    session = FakeSession()
    dec, packet = make(session=session, payload=b"frame\xfa\xfa\x01")
    packet.padding = False
    dec.decrypt_rtp(packet)
    assert session.calls[0][2] == b"frame\xfa\xfa\x01"
