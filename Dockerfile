FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# libopus: encoder suara Discord. libgomp1: runtime OpenMP untuk onnxruntime/ctranslate2.
# (ffmpeg tidak perlu: audio dikirim sebagai PCM mentah, dan PyAV membawa libav sendiri.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopus0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependensi dulu (layer ter-cache selama pyproject/uv.lock tidak berubah).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY main.py ./
COPY src ./src
COPY personas ./personas
COPY scripts ./scripts

# Jalan sebagai non-root; folder yang di-mount dari host dibuat dulu supaya izinnya benar.
RUN useradd --create-home --uid 1000 waifu \
    && mkdir -p /app/data /app/models /app/log \
    && chown -R waifu:waifu /app/data /app/models /app/log
USER waifu

CMD ["python", "main.py"]
