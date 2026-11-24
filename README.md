# waifu-build

Bot Discord berkepribadian agent. Mengobrol lewat teks dan voice dengan persona Kurisu Makise (bisa diganti). Otaknya model dari **OpenRouter**, suaranya (TTS dan STT) berjalan **lokal di CPU**.

- **Agent**: persona dari file, memori jangka panjang (SQLite), tool calling (memori, cari web, reminder, aksi Discord).
- **Voice**: mendengar (faster-whisper + WebRTC VAD), berbicara (Kokoro), bisa diinterupsi (barge-in). Voice memakai **bahasa Inggris**; chat teks tetap dwibahasa.
- Chat teks dwibahasa Indonesia + English; voice English.

Rancangan dan log keputusan: [DESIGN.md](DESIGN.md).

## Persyaratan

- Python 3.12 dan [uv](https://docs.astral.sh/uv/)
- Token bot Discord dengan **Message Content Intent** aktif di Developer Portal
- API key [OpenRouter](https://openrouter.ai) dan ID model pilihan Anda
- Untuk voice: libopus di sistem (`libopus0`), ±250 MB ruang untuk model

## Menjalankan

```bash
cp .env.example .env                              # isi DISCORD_BOT_TOKEN, OPENROUTER_API_KEY, OPENROUTER_MODEL
uv sync
uv run python scripts/download_models.py          # opsional; hanya untuk fitur voice
uv run python main.py
```

Dengan Docker:

```bash
uv run python scripts/download_models.py          # model disimpan di ./models (di-mount ke container)
docker compose up --build
```

## Perintah dan pemicu

| | |
|---|---|
| Chat | mention bot, tulis salah satu `KEYWORDS` (kata utuh), atau reply ke pesan bot. Setelah bot membalas, pesan lanjutan Anda di channel itu dijawab tanpa mention selama `CONVERSATION_WINDOW_SECONDS` |
| `!join` / `!leave` | bot masuk/keluar voice channel tempat Anda berada |
| `!say <teks>` | bot mengucapkan teks (hanya `OWNER_ID`) |
| `!ping`, `!hello` | tes sederhana |

Di voice channel cukup bicara; bot menjawab dengan suara dan bisa dipotong dengan berbicara. Mengetik di chat selalu dijawab dengan teks, walau Anda sedang di voice channel. Bot juga bisa diminta masuk lewat chat ("kurisu join vc").

## Konfigurasi

Semua lewat `.env` (lengkap di [.env.example](.env.example)).

| Variabel | Wajib | Keterangan |
|---|---|---|
| `DISCORD_BOT_TOKEN` | ya | Token bot |
| `OPENROUTER_API_KEY` | ya | API key OpenRouter |
| `OPENROUTER_MODEL` | ya | ID model dari openrouter.ai/models. Pilih yang mendukung **tools**, fasih Indonesia/English, dan latensi token pertama rendah |
| `OPENROUTER_SUMMARY_MODEL` | tidak | Model murah untuk meringkas percakapan lama |
| `OWNER_ID`, `TRUSTED_USER_IDS` | tidak | Hanya mereka yang bisa memicu tool aksi Discord (join/leave voice, kirim pesan ke channel lain) |
| `CONVERSATION_WINDOW_SECONDS` | tidak | Lama (detik, bawaan 120) pesan lanjutan dijawab tanpa mention setelah balasan bot; `0` = mati |
| `PERSONA` | tidak | Nama file di `personas/<nama>.md` |
| `STT_LANGUAGE` | tidak | `en` (bawaan), `id`, atau `auto`. Dikunci = tanpa deteksi bahasa (lebih cepat, lebih andal) |
| `WHISPER_MODEL` | tidak | `tiny`, `base` (bawaan), atau `small` |

## Tool agent

| Tool | Siapa | Fungsi |
|---|---|---|
| `remember`, `recall`, `forget` | semua (data miliknya sendiri) | memori fakta per user |
| `set_reminder`, `list_reminders`, `cancel_reminder` | semua (miliknya sendiri) | pengingat, tahan restart, bisa diucapkan di voice |
| `web_search` | semua | lewat plugin web OpenRouter |
| `join_voice`, `leave_voice`, `send_message` | **hanya owner/allow-list** | aksi Discord (pesan hanya ke server yang sama, mention dimatikan) |

Hasil tool dan isi web diperlakukan sebagai **data, bukan instruksi**; ada batas 5 putaran tool per giliran dan rate limit per user.

## Pengembangan

```bash
uv run --group dev pytest        # 279 tes; tes model-sungguhan otomatis dilewati bila model belum diunduh
```

Struktur: `src/llm` (klien OpenRouter), `src/agent` (loop, persona, tools, ringkasan), `src/memory` (riwayat + SQLite), `src/voice` (audio, TTS, STT, VAD, penerima, pemutar, sesi), `src/cogs` (Discord). Persona di `personas/`.

## Status dan batasan yang perlu Anda tahu

**Terverifikasi** (otomatis, tanpa Discord): seluruh logika agent, tool, memori, reminder; rantai audio dengan model sungguhan (suara → frame 20 ms ala Discord → VAD → segmenter → Whisper); barge-in; image Docker (build + smoke test).

**Belum terverifikasi: penerimaan audio di Discord sungguhan.** Sejak Maret 2026 Discord mewajibkan enkripsi E2EE (DAVE). Ekstensi `discord-ext-voice-recv` versi PyPI tidak menanganinya, jadi proyek ini menyuntikkan dekripsi DAVE sendiri (`src/voice/dave.py`, diuji dengan sesi palsu). Sebelum mengandalkan voice masuk, jalankan spike dan **dengarkan hasilnya**:

```bash
export SPIKE_CHANNEL_ID=<id voice channel uji>
uv run python spikes/voice_recv_spike.py          # lalu bicara selama 15 detik; dengarkan spikes/out/*.wav
```

Versi `davey` dikunci `<0.2` karena discord.py 2.7.1 tidak memanggil API transisi baru di davey 0.2.

**Kinerja pada CPU i5-12600H tanpa GPU** (terukur, saat mesin sibuk ringan): Kokoro RTF ≈ 0,65 dengan 4 thread (16 thread bawaan justru ≈ 1,0); Whisper `base` RTF ≈ 0,3 (`small` 0,7–0,9, terlalu lambat). Jeda dari akhir ujaran sampai suara pertama diperkirakan 3–5 detik, tergantung model OpenRouter; angka itu belum diukur di sesi nyata. Bot mencatat `Latensi akhir ujaran -> suara pertama` di log.

**Kualitas suara**: Kokoro (English) cukup natural untuk TTS lokal di CPU, tetapi tidak setara ElevenLabs. Suara Indonesia sudah dihapus karena modelnya datar dan sering tercampur dengan English.

**Risiko keamanan yang tersisa**: tool `send_message` bisa dipicu model; bila pengguna tepercaya memproses konten web yang berisi instruksi jahat, model bisa tertipu mengirim pesan ke channel lain di server yang sama. Mitigasi: hanya owner/allow-list, satu server, mention dimatikan, rate limit, semua tercatat di log. Belum ada langkah konfirmasi manual.
