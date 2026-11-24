"""Penerimaan audio dengan DAVE (E2EE Discord) untuk discord-ext-voice-recv.

`discord-ext-voice-recv` (0.5.2a179) hanya membuka enkripsi *transport* lalu langsung
mendekode Opus. Sejak Maret 2026 isi paketnya masih terenkripsi DAVE, sehingga hasilnya noise.
Modul ini menyisipkan langkah dekripsi DAVE (davey) di antara keduanya.

PERINGATAN: belum diverifikasi terhadap Discord sungguhan. Jalankan `spikes/voice_recv_spike.py`
dan dengarkan hasilnya sebelum mengandalkan jalur ini.
"""

from __future__ import annotations

from typing import Optional

import discord
from discord.ext import voice_recv
from discord.ext.voice_recv.reader import AudioReader
from discord.ext.voice_recv.rtp import OPUS_SILENCE
from nacl.exceptions import CryptoError

from src.utils.logging_config import logger


class DaveDecryptor:
    """Membungkus PacketDecryptor bawaan: transport dulu, lalu DAVE bila sesi aktif."""

    def __init__(self, inner, voice_client: "DaveVoiceRecvClient"):
        self._inner = inner
        self._vc = voice_client
        self.decrypted = 0
        self.passthrough = 0
        self.dropped = 0

    def update_secret_key(self, secret_key: bytes) -> None:
        self._inner.update_secret_key(secret_key)

    def decrypt_rtcp(self, data: bytes) -> bytes:
        return self._inner.decrypt_rtcp(data)

    @staticmethod
    def _strip_padding(packet, data: bytes) -> bytes:
        """Buang padding RTP. Discord memakainya (terbukti: frame DAVE berakhir `...fafa01`), tetapi
        discord-ext-voice-recv tidak membuangnya, sehingga penanda DAVE (0xFAFA) tidak di ujung frame."""
        if getattr(packet, "padding", False) and data:
            pad = data[-1]
            if 0 < pad <= len(data):
                return data[:-pad]
        return data

    def decrypt_rtp(self, packet) -> bytes:
        data = self._strip_padding(packet, self._inner.decrypt_rtp(packet))
        if data == OPUS_SILENCE:
            return data  # frame hening Opus tidak dienkripsi

        connection = self._vc._connection
        if connection.dave_protocol_version == 0:
            self.passthrough += 1
            return data  # kanal tanpa E2EE

        session = connection.dave_session
        if session is None or not session.ready:
            self._drop("sesi DAVE belum siap")
        user_id = self._vc._ssrc_to_id.get(packet.ssrc)
        if user_id is None:
            self._drop(f"ssrc {packet.ssrc} belum dikenal")

        import davey

        try:
            result = session.decrypt(user_id, davey.MediaType.audio, data)
        except Exception as exc:
            if session.can_passthrough(user_id):
                self.passthrough += 1
                return data  # masa transisi: user belum mengenkripsi
            # Penanda DAVE: frame terenkripsi berakhir dengan 0xFAFA. Tanpa penanda berarti frame ini
            # memang tidak dienkripsi pengirimnya; dengan penanda berarti kunci/epoch tidak cocok.
            marker = data.endswith(b"\xfa\xfa")
            self._drop(
                f"dekripsi DAVE gagal: {type(exc).__name__}: {exc} | len={len(data)} "
                f"penanda_dave={marker} epoch={getattr(session, 'epoch', '?')} ujung={data[-4:].hex()}"
            )
        self.decrypted += 1
        return result

    def _drop(self, reason: str):
        """Buang paket: CryptoError ditangani reader dengan membuang paket tanpa mengirim noise ke sink."""
        self.dropped += 1
        if self.dropped in (1, 10, 100) or self.dropped % 1000 == 0:
            logger.warning("Paket audio dibuang (%s) — total dibuang: %d", reason, self.dropped)
        raise CryptoError(reason)


class DaveVoiceRecvClient(voice_recv.VoiceRecvClient):
    """VoiceRecvClient yang mendekripsi DAVE. Pakai: `await channel.connect(cls=DaveVoiceRecvClient)`."""

    dave_decryptor: Optional[DaveDecryptor] = None

    def listen(self, sink, *, after=None) -> None:
        if not self.is_connected():
            raise discord.ClientException("Not connected to voice.")
        if self.is_listening():
            raise discord.ClientException("Already receiving audio.")

        # Sama dengan VoiceRecvClient.listen(), tetapi dekriptor disuntik SEBELUM thread pembaca jalan.
        reader = AudioReader(sink, self, after=after)
        self.dave_decryptor = DaveDecryptor(reader.decryptor, self)
        reader.decryptor = self.dave_decryptor
        self._reader = reader
        reader.start()
