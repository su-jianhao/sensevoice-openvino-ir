# SenseVoiceSmall OpenVINO IR Converter (`Q8` / `FP16`)

[繁體中文](./README_zh.md) | [简体中文](./README_ch.md)

A standalone conversion tool for **Intel CPUs, Intel integrated GPUs (UHD / Iris Xe / Arc), and Intel NPUs (AI Boost)** that converts the FP32 `SenseVoiceSmall` ONNX model into **Weight-only `INT8_SYM` (`Q8`)** or **`FP16`** OpenVINO IR format.  
Designed for Intel laptops and mini-PCs without a discrete NVIDIA GPU, achieving **20x–94x real-time** Chinese ASR inference speed.

---

## Benchmark Results

Test environment: `Intel Core i3-N305` (8 cores) + `Intel UHD Graphics` (driver `32.0.101.7088`), Windows 11, OpenVINO `2026.4.1`  
Test audio: `333.42 seconds` (~5.5 min Mandarin tech video)

| Model Format & Backend | Model Size | First Compile | Pure Inference | Speedup | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| GPU` (Intel UHD)** | `234.1 MB` | `15.87 s` | **`14.42 s`** | **23.11x** | **Recommended**: smallest footprint, fastest inference; instant load with `CACHE_DIR` |
| **`OpenVINO Q8 IR \| CPU`** | `234.1 MB` | `5.67 s` | **`16.35 s`** | **20.39x** | Fast fallback when Intel GPU is unavailable |
| **`OpenVINO FP16 IR \| GPU` (Intel UHD)** | `463.8 MB` | `7.11 s` | **`16.57 s`** | **20.13x** | No `nncf` quantization needed, lossless precision |
| **`OpenVINO FP16 IR \| CPU`** | `463.8 MB` | `5.44 s` | `27.38 s` | 12.18x | — |
| *Ref: `FunASR GGUF Q8 \| Vulkan`* | *`244.1 MB`* | *None* | *`36.56 s`* | *9.12x* | *`llama.cpp` Vulkan build (includes VAD & punctuation)* |
| *Ref: `int8.onnx \| OpenVINO GPU`* | *`237 MB`* | *`104.35 s`* | *`213.07 s`* | *1.56x* | *CPU dynamic-quant ops (`DynamicQuantizeLinear`) severely bottleneck Intel iGPU* |

### Additional Benchmark: Core Ultra 5 228V (CPU / Arc 130V iGPU / AI Boost NPU)

Test environment: `Intel Core Ultra 5 228V` + `Intel Arc 130V GPU (16GB)` + `Intel AI Boost (NPU)`, Windows 11, OpenVINO `2026.4.1`, NNCF `3.4.0`  
Test source audio: [`liveinlaEP_1`](https://archive.org/details/liveinlaEP_1) (*"訪談LA！｜EP1數據分析師能吃嗎？到底在幹嘛？"* from Internet Archive, `1775.74 s` / `29.60 min` Mandarin podcast, `44.1 kHz` stereo MP3 decoded to `16 kHz` mono WAV, `178` chunks of 10s; `kaldi-native-fbank` + LFR extraction took `~1.8–2.4 s`)

| Model & Backend (`infer_sensevoice_ir.py`) | Mode (`AsyncInferQueue`) | Compile (1st / Cached) | Pure Inference | Speedup | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| NPU` (AI Boost)** | `THROUGHPUT` + `NPU_TURBO` (`8` reqs) | `24.11 s` / — | **`5.04 s`** | **352.30x** | Fastest sustained throughput (`99.57%` token match vs CPU) |
| **`OpenVINO Q8 IR \| GPU` (Arc 130V)** | `THROUGHPUT` (`4` reqs) | `3.58 s` / `1.02 s` | **`5.33 s`** | **333.27x** | Fast compile & instant `ov_cache` reload (`99.15%` token match vs CPU) |
| **`OpenVINO Q8 IR \| GPU` (Arc 130V)** | `LATENCY` (`1` req) | `1.02 s` (cached) | `6.42 s` | **276.47x** | Lowest single-request latency (`36.8 ms` burst per 10s chunk) |
| **`OpenVINO Q8 IR \| CPU` (228V)** | `THROUGHPUT` (`4` reqs) | `3.56 s` / `1.67 s` | `28.14 s` | **63.11x** | Multi-stream CPU fallback (vs `95.74 s` / `18.55x` single-stream sync) |
| *Ref: `ONNX Runtime \| OpenVINO EP (NPU)`* | *FP32 ONNX (`ov 2025.4.1`)* | *`2.21 s` (cached)* | *`7.08 s`* | *250.82x* | *No IR conversion needed, but 1.4x slower than native Q8 IR and requires `openvino==2025.4.x`* |
| *Ref: `ONNX Runtime \| OpenVINO EP (GPU)`* | *FP32 ONNX (`ov 2025.4.1`)* | *`12.79 s`* | *`11.84 s`* | *150.04x* | *Faster than DirectML, 2.2x slower than native Q8 IR GPU* |
| *Ref: `ONNX Runtime \| DirectML (GPU)`* | *FP32 ONNX (`ort-dml 1.24.4`)* | *`2.35 s`* | *`21.56 s`* | *82.35x* | *Runs on Arc 130V GPU (`device_id=0`); DirectML does not support Intel NPU on this machine* |
| *Ref: `ONNX Runtime \| CPU`* | *FP32 ONNX* | *`2.05 s`* | *`89.22 s`* | *19.90x* | *—* |

> **Why `AsyncInferQueue` + `THROUGHPUT` matters**: Running `req.infer` synchronously one chunk at a time yielded `94.33x` on NPU (`18.83 s`), `77.49x` on GPU (`22.91 s`), and `18.55x` on CPU (`95.74 s`). Switching to `PERFORMANCE_HINT="THROUGHPUT"` + `AsyncInferQueue` (and `NPU_TURBO=True` on NPU) increased throughput by **3.4x–4.3x** across all three devices. Both `Q8` and `FP16` run cleanly on `NPU`, `GPU`, and `CPU` (`99.42%` Q8-vs-FP16 token agreement on NPU).

### Why Convert from FP32 ONNX Instead of Using `int8.onnx`?
1. Pre-quantized `model.int8.onnx` models typically use CPU-oriented dynamic quantization operators (`DynamicQuantizeLinear` / `MatMulInteger`), which lack efficient OpenCL/GPU kernels on Intel iGPUs—causing >100s compile times and >10x slower inference.
2. Converting from the original **FP32 `model.onnx`** into **Weight-only `INT8_SYM` (`Q8`)** or **`FP16`** OpenVINO IR allows Intel UHD Graphics to run native GPU kernels at full speed. Real-world Chinese speech tests confirm identical transcription output across **FP32 / FP16 / Q8**.

### Why Are `ov_cache/` Files Not Distributed?
- OpenVINO compiled `.blob` files inside `ov_cache/` are **tied to the specific CPU / GPU / NPU hardware and graphics/NPU driver version**, so they are not portable across machines.
- **No ONNX re-conversion is needed for NPU**: this tool outputs portable `.xml`, `.bin`, and `tokens.txt` files that work directly across `CPU`, `GPU`, and `NPU`. Each machine will automatically compile and cache its own `ov_cache/` on first inference when `CACHE_DIR` is configured, so subsequent runs load from cache without recompiling.

---

## Requirements

- **Python**: `3.10` – `3.13`
- **Dependencies** (listed in [`requirements.txt`](./requirements.txt)):
  - `openvino>=2026.4.1` (tested on `2026.4.1-22982-e213a147257-releases/2026/4`)
  - `nncf>=2.14.0` (only required for `--precision q8` / `both` weight-only compression; no calibration dataset needed)
  - `numpy>=1.26.0`
- **Windows 11 Note**:
  - `nncf` imports `scipy` and `numpy` native `.pyd` extensions. If Windows **Smart App Control** is enabled, it may block unsigned `.pyd` files (in that case, use `--precision fp16` or adjust Smart App Control).

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download FP32 Source Model & Convert to OpenVINO IR
```powershell
# Convert to Q8 (INT8_SYM) OpenVINO IR (default output: ..\models\sensevoice-openvino-q8\)
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision q8

# Convert to FP16 IR (does not require nncf)
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision fp16 --out-dir .\models_out

# Convert both Q8 and FP16 IR for comparison
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision both --out-dir .\models_out
```

### 3. Run Inference on NPU / GPU / CPU (`infer_sensevoice_ir.py`)
`infer_sensevoice_ir.py` supports `auto` (prefers `NPU` → `GPU` → `CPU`), `NPU`, `GPU`, and `CPU` with `CACHE_DIR`, `PERFORMANCE_HINT="THROUGHPUT"`, `NPU_TURBO=True`, and `AsyncInferQueue`.
```powershell
# Install audio feature extractor (plus ffmpeg in PATH if input is MP3/M4A)
.\.venv\Scripts\python.exe -m pip install kaldi-native-fbank

# Auto-select device (NPU > GPU > CPU)
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device auto

# Target GPU or CPU explicitly
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device GPU --out .\transcript.txt
```

### CLI Options
| Option | Default | Description |
| :--- | :--- | :--- |
| `--precision` | `q8` | Target IR precision: `q8` (Weight-only `INT8_SYM`), `fp16`, or `both` |
| `--out-dir` | `../models/sensevoice-openvino-q8` | Output directory for `.xml`, `.bin`, and `tokens.txt` |
| `--work-dir` | `./work` | Temporary download/extraction directory (~900 MB FP32 archive) |
| `--keep-fp32` | Off | Keep temporary FP32 ONNX files (deleted automatically by default) |

### Output Structure
```text
<out-dir>/
├── sense_q8.xml      # OpenVINO IR graph (static shape [1, 167, 560] for 10s chunks)
├── sense_q8.bin      # Weights (~234.1 MB for Q8; ~463.8 MB for FP16)
└── tokens.txt        # SenseVoice vocabulary (25,055 tokens)
```

### Conversion Parameters Used
`convert_sensevoice_ir.py` applies the following exact OpenVINO & NNCF parameters:
- **Graph conversion**: `ov.convert_model("model.onnx")`
- **Static input reshape** (10s window, 80-mel fbank with LFR `m=7, n=6`):
  ```python
  ov_model.reshape({"x": [1, 167, 560], "x_length": [1], "language": [1], "text_norm": [1]})
  ```
- **Q8 weight compression** (no calibration data required; compresses 350/350 layers, per-channel):
  ```python
  q8_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
  ov.save_model(q8_model, "sense_q8.xml")
  ```
- **FP16 export**:
  ```python
  ov.save_model(ov_model, "sense_fp16.xml", compress_to_fp16=True)
  ```

---

## Minimal Python Inference Example

```python
import os
import pathlib
import numpy as np
import openvino as ov

# Ensure OpenVINO shared libraries are discoverable on Windows
ov_libs = pathlib.Path(ov.__file__).resolve().parent / "libs"
if ov_libs.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(ov_libs))

core = ov.Core()
core.set_property({"CACHE_DIR": "./ov_cache"})  # Auto-cached per machine on first run

device = next((d for d in ("NPU", "GPU") if d in core.available_devices), "CPU")  # Or set "GPU" / "CPU" directly
compiled = core.compile_model("sense_q8.xml", device)
req = compiled.create_infer_request()

# Input: 10s 80-mel fbank with LFR (7/6), static shape [1, 167, 560]
outputs = req.infer({
    "x": np.zeros((1, 167, 560), dtype=np.float32),
    "x_length": np.array([167], dtype=np.int32),
    "language": np.array([3], dtype=np.int32),    # 3 = zh
    "text_norm": np.array([14], dtype=np.int32),  # 14 = withitn (ITN + punctuation)
})
logits = outputs["logits"]  # shape: (1, 167, 25055)
```

---

## Acknowledgements & Related Work
- **SenseVoiceSmall**: [FunAudioLLM / SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- **FP32 ONNX Export**: [k2-fsa / sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- **Inference & Compression**: [OpenVINO](https://github.com/openvinotoolkit/openvino) & [NNCF](https://github.com/openvinotoolkit/nncf)
- **Related Community Work**: [18582088138 / FunASR_openvino](https://github.com/18582088138/FunASR_openvino) (`ov_convert_FunASR.py` ONNX export reference)
