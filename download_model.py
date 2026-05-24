import os
import urllib.request

MODEL_URL = os.environ.get("MODEL_URL", "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx")
MODEL_CONFIG_URL = os.environ.get("MODEL_CONFIG_URL", "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json")
MODEL_DIR = os.environ.get("MODEL_DIR", "/models")


def download(url: str, path: str):
    print(f"Downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)
    print(f"Saved: {path}")


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    download(MODEL_URL, os.path.join(MODEL_DIR, "model.onnx"))
    download(MODEL_CONFIG_URL, os.path.join(MODEL_DIR, "model.onnx.json"))
    print("Default model downloaded!")