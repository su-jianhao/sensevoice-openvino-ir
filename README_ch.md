# SenseVoiceSmall OpenVINO IR Converter (`Q8` / `FP16`)

[English](./README.md) | [繁體中文](./README_zh.md)

专为 **Intel CPU、Intel 核显（UHD / Iris Xe / Arc）与 Intel NPU（AI Boost）** 设计的 `SenseVoiceSmall` OpenVINO IR 转换工具。  
通过将原始 FP32 ONNX 模型重新转换为 **Weight-only `INT8_SYM` (`Q8`)** 或 **`FP16`** OpenVINO IR，让无 NVIDIA 独显的 Intel 笔记本与低功耗主机也能稳定跑出 **20x–94x 实时速度**的中文语音识别。

---

## 实测性能对比

测试环境：`Intel Core i3-N305`（8 核心）+ `Intel UHD Graphics`（驱动 `32.0.101.7088`）、Windows 11、OpenVINO `2026.4.1`  
测试音频：`333.42 秒`（约 5 分半钟中文科技视频）

| 模型格式与执行后端 | 模型大小 | 首次编译时间 | 纯推理耗时 | 速度倍率 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| GPU`（Intel UHD）** | `234.1 MB` | `15.87 秒` | **`14.42 秒`** | **23.11x** | **推荐**：体积最小、速度最快，启用 `CACHE_DIR` 后免重编译 |
| **`OpenVINO Q8 IR \| CPU`** | `234.1 MB` | `5.67 秒` | **`16.35 秒`** | **20.39x** | 无 Intel GPU 时的极速备选 |
| **`OpenVINO FP16 IR \| GPU`（Intel UHD）** | `463.8 MB` | `7.11 秒` | **`16.57 秒`** | **20.13x** | 无需 NNCF 量化、无损精度 |
| **`OpenVINO FP16 IR \| CPU`** | `463.8 MB` | `5.44 秒` | `27.38 秒` | 12.18x | — |
| *对照：`FunASR GGUF Q8 \| Vulkan`* | *`244.1 MB`* | *免编译* | *`36.56 秒`* | *9.12x* | *`llama.cpp` Vulkan 版（含 VAD 与标点）* |
| *对照：`int8.onnx \| OpenVINO GPU`* | *`237 MB`* | *`104.35 秒`* | *`213.07 秒`* | *1.56x* | *CPU 动态量化算子在 Intel iGPU 上会严重降速* |

### 延伸实测：Core Ultra 5 228V（CPU / Arc 130V 核显 / AI Boost NPU）

测试环境：`Intel Core Ultra 5 228V` + `Intel Arc 130V GPU (16GB)` + `Intel AI Boost (NPU)`、Windows 11、OpenVINO `2026.4.1`、NNCF `3.4.0`  
测试来源音频：[`liveinlaEP_1`](https://archive.org/details/liveinlaEP_1)（Internet Archive 中文播客 *“訪談LA！｜EP1數據分析師能吃嗎？到底在幹嘛？”*，`1775.74 秒` / `29.60 分钟`，`44.1 kHz` 立体声 MP3 转为 `16 kHz` 单声道 WAV，共 `178` 个 10 秒切片；`kaldi-native-fbank` + LFR 特征提取耗时约 `1.8–2.4 秒`）

| 模型与后端（`infer_sensevoice_ir.py`） | 模式（`AsyncInferQueue`） | 编译时间（首次 / 缓存） | 纯推理耗时 | 速度倍率 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| NPU`（AI Boost）** | `THROUGHPUT` + `NPU_TURBO`（`8` 并发） | `24.11 秒` / — | **`5.04 秒`** | **352.30x** | 最高持续吞吐（与 CPU Token 一致率 `99.57%`） |
| **`OpenVINO Q8 IR \| GPU`（Arc 130V）** | `THROUGHPUT`（`4` 并发） | `3.58 秒` / `1.02 秒` | **`5.33 秒`** | **333.27x** | 编译极快、支持 `ov_cache` 秒开（与 CPU 一致率 `99.15%`） |
| **`OpenVINO Q8 IR \| GPU`（Arc 130V）** | `LATENCY`（`1` 并发） | `1.02 秒`（缓存） | `6.42 秒` | **276.47x** | 单请求最低延迟（单切片突发仅 `36.8 ms`） |
| **`OpenVINO Q8 IR \| CPU`（228V）** | `THROUGHPUT`（`4` 并发） | `3.56 秒` / `1.67 秒` | `28.14 秒` | **63.11x** | 多流 CPU 备选（对比单流同步 `95.74 秒` / `18.55x`） |
| *对照：`ONNX Runtime \| OpenVINO EP (NPU)`* | *FP32 ONNX（`ov 2025.4.1`）* | *`2.21 秒`（缓存）* | *`7.08 秒`* | *250.82x* | *免转 IR，但比原生 Q8 IR 慢 1.4 倍且绑定 `openvino==2025.4.x`* |
| *对照：`ONNX Runtime \| OpenVINO EP (GPU)`* | *FP32 ONNX（`ov 2025.4.1`）* | *`12.79 秒`* | *`11.84 秒`* | *150.04x* | *优于 DirectML，但比原生 Q8 IR GPU 慢 2.2 倍* |
| *对照：`ONNX Runtime \| DirectML (GPU)`* | *FP32 ONNX（`ort-dml 1.24.4`）* | *`2.35 秒`* | *`21.56 秒`* | *82.35x* | *仅支持 Arc 130V GPU（`device_id=0`）；实测 DirectML 在本机不支持 Intel NPU* |
| *对照：`ONNX Runtime \| CPU`* | *FP32 ONNX* | *`2.05 秒`* | *`89.22 秒`* | *19.90x* | *—* |

> **调优关键说明**：若只用单线程同步 `req.infer` 逐片推理，NPU / GPU / CPU 分别为 `94.33x`（`18.83 秒`）、`77.49x`（`22.91 秒`）与 `18.55x`（`95.74 秒`）；改用 `PERFORMANCE_HINT="THROUGHPUT"` + `AsyncInferQueue`（NPU 同时启用 `NPU_TURBO=True`）后，三个设备的吞吐量全部提升 **3.4 倍–4.3 倍**。`Q8` 与 `FP16` 在 NPU 上的 Token 一致率达 `99.42%`。

### 为什么不能直接用现成的 `int8.onnx` 跑 OpenVINO GPU？
1. 社区常见的 `model.int8.onnx` 采用针对 CPU AVX2/VNNI 设计的动态量化算子（`DynamicQuantizeLinear` / `MatMulInteger`），在 Intel GPU 上缺乏高效 kernel，会导致编译超过 100 秒且推理反而比 CPU 慢 10 倍以上。
2. 改由原始 **FP32 `model.onnx`** 通过 OpenVINO 转为 **Weight-only `INT8_SYM` (`Q8`)** 或 **`FP16`** 后，Intel 核显能以原生 GPU kernel 全速运算，而且经实测在真实中文语音上，**FP32 / FP16 / Q8 的识别文字输出几乎完全一致**。

### 为什么本工具不附带 `ov_cache/` 缓存文件？
- OpenVINO 编译生成的 `ov_cache/*.blob` 文件**绑定特定 CPU / GPU / NPU 硬件型号与显卡／NPU 驱动版本**，无法跨机器通用。
- **使用 NPU 不需要重新转换 ONNX**：同一份可移植的 `.xml` + `.bin` + `tokens.txt` 可直接用于 `CPU`、`GPU` 与 `NPU`。各用户在自己电脑首次推理时设置 `CACHE_DIR`，就会自动编译并生成专属于该机器的 `.blob` 缓存，后续启动直接加载、免重编译。

---

## 环境需求

- **Python**：`3.10` ～ `3.13`
- **必要依赖**（见 [`requirements.txt`](./requirements.txt)）：
  - `openvino>=2026.4.1`（实测版本：`2026.4.1-22982-e213a147257-releases/2026/4`）
  - `nncf>=2.14.0`（仅在执行 `--precision q8` / `both` 权重量化时需要，且为免校准数据的 Weight-only 压缩）
  - `numpy>=1.26.0`
- **Windows 11 注意事项**：
  - `nncf` 会加载 `scipy` 与 `numpy` 原生 `.pyd` 扩展模块；若系统开启“智能应用控制（Smart App Control）”可能会拦截未签名的 `.pyd`（此时可只转 `--precision fp16` 或调整系统设置）。

---

## 快速开始

### 1. 创建虚拟环境并安装依赖
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 一键下载 FP32 原模型并转换为 OpenVINO IR
```powershell
# 默认导出 Q8 (INT8_SYM) OpenVINO IR 至 ..\models\sensevoice-openvino-q8\
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision q8

# 导出 FP16 IR（不依赖 nncf）
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision fp16 --out-dir .\models_out

# 同时导出 Q8 与 FP16 以便对比测试
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision both --out-dir .\models_out
```

### 3. 在 NPU / GPU / CPU 上运行通用推理脚本（`infer_sensevoice_ir.py`）
`infer_sensevoice_ir.py` 支持 `auto`（优先 `NPU` → `GPU` → `CPU`）、`NPU`、`GPU`、`CPU`，并默认启用 `CACHE_DIR`、`PERFORMANCE_HINT="THROUGHPUT"`、`NPU_TURBO=True` 与 `AsyncInferQueue`。
```powershell
# 安装音频特征依赖（若输入为 MP3/M4A 等非 16kHz WAV 格式，需系统已安装 ffmpeg）
.\.venv\Scripts\python.exe -m pip install kaldi-native-fbank

# 自动选择最佳设备（NPU > GPU > CPU）
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device auto

# 指定使用 GPU 或 CPU，并导出文本文件
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device GPU --out .\transcript.txt
```

### 常用参数说明
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--precision` | `q8` | 输出精度：`q8`（Weight-only `INT8_SYM`）、`fp16`、`both` |
| `--out-dir` | `../models/sensevoice-openvino-q8` | 输出目录（存放 `.xml`、`.bin`、`tokens.txt`） |
| `--work-dir` | `./work` | 临时下载 FP32 压缩包（约 900 MB）与解压目录 |
| `--keep-fp32` | 关闭 | 保留临时的 FP32 原文件（默认转换完成后自动删除以节省空间） |

### 输出文件结构
```text
<out-dir>/
├── sense_q8.xml      # OpenVINO IR 图结构（固定输入形状 [1, 167, 560]，对应 10 秒窗）
├── sense_q8.bin      # 量化权重（Q8 约 234.1 MB；FP16 约 463.8 MB）
└── tokens.txt        # SenseVoice 词表（25,055 tokens）
```

### 实际使用的转换参数
`convert_sensevoice_ir.py` 内部应用的 OpenVINO 与 NNCF 转换参数如下：
- **模型转换**：`ov.convert_model("model.onnx")`
- **固定输入形状**（对应 10 秒窗、80-mel fbank 经 LFR `m=7, n=6` 拼接）：
  ```python
  ov_model.reshape({"x": [1, 167, 560], "x_length": [1], "language": [1], "text_norm": [1]})
  ```
- **Q8 权重压缩**（免校准数据，per-channel 对称压缩全部 350/350 层）：
  ```python
  q8_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
  ov.save_model(q8_model, "sense_q8.xml")
  ```
- **FP16 导出**：
  ```python
  ov.save_model(ov_model, "sense_fp16.xml", compress_to_fp16=True)
  ```

---

## Python 推理最小示例（含 `CACHE_DIR` 与 DLL 路径设置）

```python
import os
import pathlib
import numpy as np
import openvino as ov

# Windows 环境下确保 OpenVINO 动态链接库可被正确加载
ov_libs = pathlib.Path(ov.__file__).resolve().parent / "libs"
if ov_libs.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(ov_libs))

core = ov.Core()
core.set_property({"CACHE_DIR": "./ov_cache"})  # 首次执行后自动缓存，下次启动秒开

device = next((d for d in ("NPU", "GPU") if d in core.available_devices), "CPU")  # 也可直接指定 "GPU" 或 "CPU"
compiled = core.compile_model("sense_q8.xml", device)
req = compiled.create_infer_request()

# 输入为 10 秒 80-mel fbank 经 LFR (7/6) 拼接后的特征，固定形状 [1, 167, 560]
outputs = req.infer({
    "x": np.zeros((1, 167, 560), dtype=np.float32),
    "x_length": np.array([167], dtype=np.int32),
    "language": np.array([3], dtype=np.int32),    # 3 = zh
    "text_norm": np.array([14], dtype=np.int32),  # 14 = withitn（含逆文本正则化与标点）
})
logits = outputs["logits"]  # shape: (1, 171, 25055)
```

---

## 上游致谢与相关项目
- **SenseVoiceSmall 模型**：[FunAudioLLM / SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- **FP32 ONNX 导出**：[k2-fsa / sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- **推理与压缩框架**：[OpenVINO](https://github.com/openvinotoolkit/openvino) & [NNCF](https://github.com/openvinotoolkit/nncf)
- **相关社区项目**：[18582088138 / FunASR_openvino](https://github.com/18582088138/FunASR_openvino)（`ov_convert_FunASR.py` ONNX 导出参考）
