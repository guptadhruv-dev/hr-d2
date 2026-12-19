from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASR = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
QWEN_NPU = "https://huggingface.co/Qengineering/Qwen3.5-4B-rk3588/resolve/main"
OPENCV_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
RKLLM = "https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api"


@dataclass(frozen=True)
class Model:
    key: str
    url: str
    target: str
    groups: tuple[str, ...]


MODELS = (
    Model("vad", f"{ASR}/silero_vad_v5.onnx", "silero_vad_v5.onnx", ("pi", "mac")),
    Model(
        "faces",
        f"{OPENCV_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "face_detection_yunet_2023mar.onnx",
        ("pi", "mac"),
    ),
    Model(
        "parakeet",
        f"{ASR}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        ("pi", "mac"),
    ),
    Model(
        "tts",
        f"{KOKORO}/kokoro-v1.0.onnx",
        "kokoro-onnx/kokoro-v1.0.onnx",
        ("mac",),
    ),
    Model(
        "tts-int8",
        f"{KOKORO}/kokoro-v1.0.int8.onnx",
        "kokoro-onnx/kokoro-v1.0.int8.onnx",
        ("pi", "mac"),
    ),
    Model(
        "tts-voices",
        f"{KOKORO}/voices-v1.0.bin",
        "kokoro-onnx/voices-v1.0.bin",
        ("pi", "mac"),
    ),
    Model(
        "npu-llm",
        f"{QWEN_NPU}/qwen3.5-4b_w8a8_rk3588.rkllm",
        "rkllm/qwen3.5-4b_w8a8_rk3588.rkllm",
        ("npu",),
    ),
    Model(
        "npu-runtime",
        f"{RKLLM}/aarch64/librkllmrt.so",
        "rkllm/librkllmrt.so",
        ("npu",),
    ),
)


def fetch(model: Model, dest: Path) -> None:
    target = dest / model.target
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"ok    {model.key:<18} {target.name}")
        return
    print(f"fetch {model.key:<18} {model.url}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        download = Path(tmp) / model.url.rsplit("/", 1)[1]
        with urllib.request.urlopen(model.url) as response, download.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        if download.name.endswith(".tar.bz2"):
            with tarfile.open(download) as archive:
                archive.extractall(tmp, filter="data")
            extracted = Path(tmp) / model.target
            if not extracted.is_dir():
                raise RuntimeError(f"{download.name} did not contain {model.target}/")
            extracted.rename(target)
        else:
            download.rename(target)
    print(f"done  {model.key:<18} {target.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download HR-D2 models")
    parser.add_argument("--group", default="pi", choices=["pi", "mac", "npu"])
    parser.add_argument("--only", nargs="*", help="model keys to fetch")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)
    chosen = [m for m in MODELS if args.group in m.groups and (not args.only or m.key in args.only)]
    for model in chosen:
        fetch(model, args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
