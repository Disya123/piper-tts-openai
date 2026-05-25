FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from piper import PiperVoice; print('Piper loaded:', PiperVoice)"

COPY . .

RUN mkdir -p /models && python download_model.py

ENV API_KEY=sk-piper
ENV MODELS_DIR=/models
ENV DEFAULT_VOICE=ru_RU-dmitri-medium

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]