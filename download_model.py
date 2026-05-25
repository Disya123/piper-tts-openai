import os
import sys
from pathlib import Path
from urllib.request import urlretrieve

MODEL_NAME = os.environ.get("DEFAULT_VOICE", "ru_RU-dmitri-medium")
MODELS_DIR = os.environ.get("MODELS_DIR", "/models")


def piper_voice_url(model_name: str):
    parts = model_name.split("-")
    if len(parts) < 3:
        return None, None

    lang_full = parts[0]

    if "_" in lang_full:
        lang_code, lang_region = lang_full.split("_", 1)
    else:
        lang_code = lang_full
        lang_region = lang_full

    speaker = parts[1]
    quality = parts[2]

    base = f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/{lang_code}/{lang_code}_{lang_region}/{speaker}/{quality}/{lang_code}_{lang_region}-{speaker}-{quality}"
    return f"{base}.onnx", f"{base}.onnx.json"


if __name__ == "__main__":
    model_name = MODEL_NAME
    model_dir = Path(MODELS_DIR) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    onnx_url, config_url = piper_voice_url(model_name)
    if not onnx_url:
        print(f"Cannot resolve URL for model: {model_name}")
        sys.exit(1)

    model_path = model_dir / f"{model_name}.onnx"
    config_path = model_dir / f"{model_name}.onnx.json"

    print(f"Downloading default model: {model_name}")
    urlretrieve(onnx_url, str(model_path))
    print(f"Saved: {model_path}")

    urlretrieve(config_url, str(config_path))
    print(f"Saved: {config_path}")

    print("Done!")