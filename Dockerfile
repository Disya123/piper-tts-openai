FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget unzip curl ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN if [ "$(uname -m)" = "x86_64" ]; then PIPER_ARCH="amd64"; elif [ "$(uname -m)" = "aarch64" ]; then PIPER_ARCH="arm64"; else PIPER_ARCH="amd64"; fi && \
    wget -q "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_${PIPER_ARCH}.tar.gz" -O /tmp/piper.tar.gz && \
    tar -xzf /tmp/piper.tar.gz -C /tmp && \
    cp /tmp/piper/piper /usr/local/bin/ && \
    chmod +x /usr/local/bin/piper && \
    rm -rf /tmp/piper /tmp/piper.tar.gz

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /models && python download_model.py

ENV API_KEY=sk-piper
ENV MODELS_DIR=/models
ENV DEFAULT_VOICE=ru_RU-dmitri-medium

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
