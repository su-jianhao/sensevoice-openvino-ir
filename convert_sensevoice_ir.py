#!/usr/bin/env python3
"""Download FP32 SenseVoice ONNX and convert it into OpenVINO IR (Q8 INT8_SYM and/or FP16).

Note: Does NOT generate or distribute ov_cache/*.blob files, because OpenVINO compiled
GPU caches are hardware- and driver-specific and are auto-generated at first runtime.
"""

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request


FP32_SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2025-09-09.tar.bz2"
)
DEFAULT_BASE = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_WORK_DIR = pathlib.Path(__file__).resolve().parent / "work"
DEFAULT_OUT_DIR = DEFAULT_BASE / "models" / "sensevoice-openvino-q8"


def _add_openvino_dll_dir() -> None:
    import openvino as ov

    ov_libs = pathlib.Path(ov.__file__).resolve().parent / "libs"
    if ov_libs.exists():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(ov_libs))
        os.environ["PATH"] = str(ov_libs) + os.pathsep + os.environ.get("PATH", "")


def convert(precision: str, out_dir: pathlib.Path, work_dir: pathlib.Path, keep_fp32: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    archive = work_dir / "sense_fp32.tar.bz2"
    extracted = work_dir / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2025-09-09"

    try:
        if not (extracted / "model.onnx").exists():
            print(f"[1/3] Downloading FP32 SenseVoice ONNX (~900 MB) -> {archive}")
            urllib.request.urlretrieve(FP32_SENSEVOICE_URL, archive)
            print("[1/3] Extracting archive...")
            with tarfile.open(archive, "r:bz2") as tf:
                tf.extractall(work_dir)
            archive.unlink()

        shutil.copy2(extracted / "tokens.txt", out_dir / "tokens.txt")

        _add_openvino_dll_dir()
        import openvino as ov

        print(f"[2/3] Converting ONNX -> OpenVINO model (OpenVINO {ov.__version__})...")
        ov_model = ov.convert_model(str(extracted / "model.onnx"))
        ov_model.reshape({"x": [1, 167, 560], "x_length": [1], "language": [1], "text_norm": [1]})

        if precision in ("fp16", "both"):
            fp16_xml = out_dir / "sense_fp16.xml"
            print(f"[3/3] Saving FP16 IR -> {fp16_xml}")
            ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

        if precision in ("q8", "both"):
            try:
                import nncf
            except ImportError:
                print("[3/3] Installing nncf for INT8_SYM weight compression...")
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nncf"], check=True)
                import nncf

            q8_xml = out_dir / "sense_q8.xml"
            print(f"[3/3] Compressing weights to INT8_SYM (Q8) -> {q8_xml}")
            q8_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
            ov.save_model(q8_model, str(q8_xml))

        print(f"\nDone! Output directory: {out_dir}")
        print("Note: ov_cache/ will be created automatically on first inference for your local GPU/driver.")
    finally:
        if not keep_fp32:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP32 SenseVoice ONNX to OpenVINO IR (Q8 / FP16).")
    parser.add_argument("--precision", default="q8", choices=["q8", "fp16", "both"], help="Target OpenVINO IR precision (default: q8)")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR, help="Output model directory")
    parser.add_argument("--work-dir", type=pathlib.Path, default=DEFAULT_WORK_DIR, help="Temporary download/extract directory")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep downloaded FP32 ONNX files in work-dir")
    args = parser.parse_args()

    convert(
        precision=args.precision,
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        keep_fp32=args.keep_fp32,
    )


if __name__ == "__main__":
    main()
