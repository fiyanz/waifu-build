# waifu-build: Dokumen Desain

Bot Discord berkepribadian agent: mengobrol lewat teks dan voice, otaknya model dari OpenRouter, suaranya lokal.

> Status: **dalam refactor**. Dokumen ini adalah target desain. Bagian "Status implementasi" di bawah menunjukkan apa yang sudah ada.

## 1. Tujuan dan batasan

**Tujuan**
- Mengganti otak dari Gemini ke **OpenRouter** (model diatur lewat `.env`).
- Bisa **mendengar dan berbicara** di voice channel dengan terasa manusiawi.
- Berkepribadian **agent penuh**: persona konsisten, memori jangka panjang, dan tools.

**Bukan tujuan (saat ini)**
- Layanan publik multi-tenant. Bot dipakai di guild pribadi, dengan satu pemilik.
- GPU atau inferensi cloud untuk suara. STT dan TTS berjalan lokal di CPU.
- Speech-to-speech native (ditolak, lihat log keputusan).

**Lingkungan acuan**: Python 3.12, uv, i5-12600H, 23GB RAM, tanpa GPU NVIDIA.

## 2. Keputusan (log)

| # | Keputusan | Alternatif | Alasan |
|---|---|---|---|
| 1 | Voice berbentuk cascaded STT → LLM → TTS | Speech-to-speech native; hybrid bertahap | Bisa memakai model chat OpenRouter apa saja, persona dan tools mudah dikontrol, tiap bagian bisa diganti. Latensi ~2,5–4 dtk (perlu diukur). |
| 2 | Dwibahasa Indonesia + English | Indonesia saja | English membuka TTS lokal yang jauh lebih natural. |
| 3 | TTS lokal: **Kokoro** (en). Piper/Indonesia dihapus (suara datar dan tercampur) | OpenRouter TTS; Edge-TTS | Kokoro tidak mendukung Indonesia, Piper mendukung. Tanpa GPU, tidak ada TTS lokal yang setara ElevenLabs untuk Indonesia. Lisensi suara Piper Indonesia non-komersial (aman untuk pemakaian pribadi). |
| 4 | STT lokal: **faster-whisper** (base/small, int8) | OpenRouter STT | Gratis dan privat. Risiko: CPU terpakai dan latensi naik. |
| 5 | Agent penuh dengan tools: memori, cari web, reminder, aksi Discord + kontrol voice | Persona saja; persona + memori | Pilihan pemilik proyek. Konsekuensinya, keamanan tool wajib dirancang (bagian 6). |
| 6 | Satu proses (modular monolith) | Worker voice terpisah | Paling sederhana. Interface STT/TTS dibuat bersih supaya bisa dipisah nanti bila event-loop lag terbukti. |
| 7 | SQLite untuk memori, riwayat, dan reminder | Postgres; file JSON | Satu file, tanpa server, cukup untuk skala pribadi. |
| 8 | ID model OpenRouter tidak di-hardcode | Model tetap di kode | Kualitas tool-calling dan bahasa Indonesia berbeda tiap model. Ganti lewat `.env`. |
| 9 | Whisper **base** sebagai bawaan STT | small (akurasi terbaik) | Terukur di CPU ini: small RTF 0,7–0,9 (~4 dtk untuk 5,8 dtk audio), base ~0,3, tiny ~0,2 tapi salah dengar. Deteksi bahasa otomatis menggandakan waktu, jadi bahasa dibuat "lengket" per user dan dideteksi ulang tiap 4 ujaran. |
| 10 | Kokoro dibatasi **4 thread** | thread bawaan onnx (16) | Terukur: 16 thread RTF ≈ 1,0 (oversubscription di CPU hybrid P/E-core), 4 thread ≈ 0,65. |
| 11 | Dekripsi **DAVE disuntik sendiri** (`src/voice/dave.py`) | fork pihak ketiga; pindah library | `discord-ext-voice-recv` 0.5.2a179 hanya membuka enkripsi transport lalu langsung mendekode Opus (`opus.py:154`); dengan DAVE hasilnya noise. Shim kecil (±70 baris) disisipkan sebelum thread pembaca berjalan, dan paket yang tak bisa didekripsi dibuang, bukan dikirim ke STT. |
| 12 | `davey` dikunci `>=0.1.6,<0.2` | davey 0.2.0 | discord.py 2.7.1 hanya mengurus versi protokol di `_execute_transition` dan tidak memanggil `prepare/execute_transition` yang ada di davey 0.2.0 (terbaca langsung dari kode). Belum dibuktikan merusak audio; pin adalah pilihan aman. |
| 13 | Izin tool: `is_trusted` (owner + `TRUSTED_USER_IDS`) | hanya owner | Sesuai rencana "owner atau allow-list". Tool aksi disembunyikan dari skema yang ditawarkan ke model untuk non-trusted, dan tetap ditolak di `execute()` bila dipanggil. |

## 3. Arsitektur

```
Discord ──► cogs/ (chat, voice, general)
              │
              ▼
          agent/loop ──► llm/openrouter  (streaming + tool calls)
              │   ▲
              │   └── agent/persona  (personas/*.md, mode teks vs suara)
              ├──► agent/tools/*     (registry + izin)
              └──► memory/store      (SQLite)

Voice masuk:  voice/receiver → vad → stt ──► agent/loop
Voice keluar: agent/loop ──► kalimat ──► voice/tts (Kokoro en) ──► player
```

Struktur target:

```
src/
  config.py            # satu Settings dari env
  llm/openrouter.py    # AsyncOpenAI(base_url=OpenRouter), protocol LLMProvider
  agent/               # loop.py, persona.py, tools/{registry,web,memory,reminders,discord_actions}.py
  memory/              # store.py (SQLite), history.py (inti immutable)
  voice/               # session, receiver, vad, stt, tts, player
  cogs/                # chat.py, voice.py, general.py
personas/kurisu.md
tests/
spikes/                # eksperimen sekali pakai, tidak dipakai bot
```

### Alur teks
`on_message` → cek trigger (mention atau kata kunci utuh) → cooldown → `agent.loop.run` dalam `typing()` → balas dengan `message.reply`, dipecah per 2000 karakter. Error dicatat di log. Ke channel hanya dikirim pesan in-character yang aman, tanpa teks exception.

### Alur voice
1. Receiver menerima 48kHz stereo → 16kHz mono → VAD memotong per ujaran (jeda ~600ms).
2. faster-whisper dengan deteksi bahasa otomatis (id/en) → teks → `agent.loop` dalam **mode suara**: kalimat pendek, tanpa markdown dan emoji, angka dieja.
3. **Streaming per kalimat**: token LLM di-stream, dipecah per kalimat, tiap kalimat langsung disintesis dan dimainkan sambil kalimat berikutnya dibuat. Ini pemotong latensi terbesar.
4. **Barge-in**: bila user mulai bicara saat bot berbicara, playback dihentikan dan antrean dibatalkan.
5. Filler singkat ("hmm...") bila tool call memakan waktu.

**TTS English saja (Kokoro)**: versi awal memakai router per bahasa (English → Kokoro, Indonesia → Piper), tetapi suara Indonesia datar dan berganti-ganti dengan English dalam satu jawaban, sehingga dihapus. Voice selalu English; chat teks tetap dwibahasa. Interface `TTSEngine` memudahkan ganti mesin.

Kualitas yang realistis: Indonesia terdengar lebih datar daripada English. Rasa manusiawi dikejar lewat latensi rendah, kalimat pendek, barge-in, dan persona.

### Persona dan memori
- Persona di `personas/*.md`, dipilih lewat `PERSONA`. Default: Kurisu Makise.
- Konteks tiap giliran: system prompt + ringkasan channel + fakta relevan tentang user + riwayat terbaru dalam format role-tagged messages (bukan string datar).
- Memori ditulis lewat tool `remember` dan ringkasan berkala dengan model murah. Semua disimpan di SQLite, jadi tahan restart.

## 4. Tools agent

| Tool | Fungsi | Izin |
|---|---|---|
| `remember` / `recall` / `forget` | Fakta jangka panjang per user | Semua user (data miliknya sendiri) |
| `web_search` | Info terkini lewat fitur web OpenRouter | Semua user, dengan rate limit |
| `set_reminder` / `list_reminders` / `cancel_reminder` | Pengingat, tahan restart | Semua user (pengingat miliknya sendiri) |
| `join_voice` / `leave_voice` / `send_message`, dan sejenisnya | Aksi Discord | **Hanya `OWNER_ID` atau allow-list** |

## 5. Risiko

1. **Voice receive + DAVE** (E2EE Discord, wajib sejak 1 Maret 2026). Risiko terbesar. Dukungan di `discord-ext-voice-recv` belum jelas, dan ada laporan ketidakcocokan `davey` 0.2.x dengan discord.py 2.7.1 (belum terverifikasi dari sumber utama). Diuji dulu lewat `spikes/voice_recv_spike.py` sebelum Fase 4.
2. **Kualitas suara**: Kokoro dan Piper perlu didengarkan langsung sebelum dikunci.
3. **Beban CPU vs heartbeat gateway**: diukur lewat event-loop lag di Fase 4. Eskalasi ke worker terpisah hanya bila terbukti.
4. **Prompt injection lewat tool**: lihat bagian 6.
5. **Pemilihan model OpenRouter**: evaluasi singkat 2–3 kandidat untuk tool-calling dan bahasa Indonesia.

## 6. Keamanan agent

Input user dan hasil web adalah data tak tepercaya.
- Tool dibagi tingkat izin. Aksi Discord hanya untuk `OWNER_ID` atau allow-list.
- Hasil tool dan konten web diberi label sebagai data, bukan instruksi.
- Maksimum 5 iterasi tool per giliran, dengan rate limit per user.
- Tool destruktif butuh konfirmasi.
- Error mentah tidak pernah dikirim ke Discord. Rahasia tidak pernah masuk log.
- Tes khusus untuk kasus prompt injection yang mencoba memicu tool aksi.

## 7. Fase pembangunan

| Fase | Isi | Selesai bila |
|---|---|---|
| 0 | Spike voice receive + DAVE. Bersihkan skrip mati, perbaiki bug fondasi, scaffolding pytest. | Spike merekam audio jelas. Bot lama tetap jalan. |
| 1 | `llm/openrouter.py`, persona, satu `Settings`, cog chat async dengan role-tagged messages, streaming, `reply`, pemecahan pesan. | Chat teks penuh di OpenRouter, Gemini dihapus. |
| 2 | Memori SQLite, `agent/loop.py`, tools memori, cari web, reminder. | Bot ingat user setelah restart. Reminder terkirim. |
| 3 | Voice keluar: `/join`, router TTS, player, antrean per kalimat. | Bot berbicara di voice dalam dua bahasa. |
| 4 | Voice masuk: receiver, VAD, faster-whisper, giliran bicara, barge-in. | Percakapan suara dua arah. Latensi diukur dan dicatat. |
| 5 | Tool aksi Discord + allow-list, Docker, README. | `docker compose up` jalan. Tes keamanan lulus. |

Setiap fase diakhiri satu commit.

## 8. Status implementasi

| Fase | Status |
|---|---|
| 0 Fondasi, spike | **selesai** kecuali spike voice+DAVE yang butuh Discord sungguhan (skrip siap: `spikes/voice_recv_spike.py`) |
| 1 OpenRouter + persona | **selesai** |
| 2 Memori, tools, reminder | **selesai** |
| 3 Voice keluar (TTS, pemutar) | **selesai**, model sungguhan diuji; belum didengar di Discord |
| 4 Voice masuk (VAD, STT, barge-in) | **selesai di sisi kode**; rantai audio diuji dengan model sungguhan; dekripsi DAVE diuji dengan sesi palsu, **belum dengan Discord** |
| 5 Aksi Discord, Docker | **selesai** (image dibangun dan di-smoke-test) |

279 tes otomatis. Yang belum bisa diverifikasi tanpa Discord dan orang sungguhan: (1) audio masuk dengan DAVE, (2) latensi nyata end-to-end, (3) kualitas suara menurut telinga Anda.

### Temuan selama implementasi (bug yang tertangkap tes)

- Pemutar audio mengisi nol di batas kalimat (klik 20 ms) karena hanya menyambung satu chunk per frame.
- Reminder dengan `AllowedMentions(users=[...])` membiarkan `@everyone` dan `@role` aktif (default True) sehingga isi reminder bisa mem-ping seluruh server. Kini `everyone/roles` dimatikan eksplisit.
- `clean_for_speech` menghapus `**tebal**` karena regex aksi `*...*` mencocokkan bagian dalamnya.
- `AudioSink.__del__` memanggil `cleanup()` pada event loop yang sudah tertutup.
