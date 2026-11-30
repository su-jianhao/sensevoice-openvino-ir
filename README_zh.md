# SenseVoiceSmall OpenVINO IR Converter (`Q8` / `FP16`)

[English](./README.md) | [简体中文](./README_ch.md)

專為 **Intel CPU、Intel 內顯（UHD / Iris Xe / Arc）與 Intel NPU（AI Boost）** 設計的 `SenseVoiceSmall` OpenVINO IR 轉換工具。  
透過將原始 FP32 ONNX 模型重新轉為 **Weight-only `INT8_SYM` (`Q8`)** 或 **`FP16`** OpenVINO IR，讓無 NVIDIA 獨顯的 Intel 筆電與低功耗主機也能穩定跑出 **20x～94x 即時速度**的中文語音辨識。

---

## 實測效能對比

測試環境：`Intel Core i3-N305`（8 核心）+ `Intel UHD Graphics`（驅動 `32.0.101.7088`）、Windows 11、OpenVINO `2026.4.1`  
測試音訊：`333.42 秒`（約 5 分半鐘中文科技影片）

| 模型格式與執行後端 | 模型大小 | 首次編譯時間 | 純推論耗時 | 速度倍率 | 說明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| GPU`（Intel UHD）** | `234.1 MB` | `15.87 秒` | **`14.42 秒`** | **23.11x** | **推薦**：體積最小、速度最快，啟用 `CACHE_DIR` 後免重編譯 |
| **`OpenVINO Q8 IR \| CPU`** | `234.1 MB` | `5.67 秒` | **`16.35 秒`** | **20.39x** | 無 Intel GPU 時的極速備援 |
| **`OpenVINO FP16 IR \| GPU`（Intel UHD）** | `463.8 MB` | `7.11 秒` | **`16.57 秒`** | **20.13x** | 不須 NNCF 量化、無損精度 |
| **`OpenVINO FP16 IR \| CPU`** | `463.8 MB` | `5.44 秒` | `27.38 秒` | 12.18x | — |
| *對照：`FunASR GGUF Q8 \| Vulkan`* | *`244.1 MB`* | *免編譯* | *`36.56 秒`* | *9.12x* | *`llama.cpp` Vulkan 版（含 VAD 與標點）* |
| *對照：`int8.onnx \| OpenVINO GPU`* | *`237 MB`* | *`104.35 秒`* | *`213.07 秒`* | *1.56x* | *CPU 動態量化算子在 Intel iGPU 上會嚴重降速* |

### 延伸實測：Core Ultra 5 228V（CPU / Arc 130V 內顯 / AI Boost NPU）

測試環境：`Intel Core Ultra 5 228V` + `Intel Arc 130V GPU (16GB)` + `Intel AI Boost (NPU)`、Windows 11、OpenVINO `2026.4.1`、NNCF `3.4.0`  
測試來源音訊：[`liveinlaEP_1`](https://archive.org/details/liveinlaEP_1)（Internet Archive 中文 Podcast *「訪談LA！｜EP1數據分析師能吃嗎？到底在幹嘛？」*，`1775.74 秒` / `29.60 分鐘`，`44.1 kHz` 立體聲 MP3 轉為 `16 kHz` 單聲道 WAV，共 `178` 個 10 秒切片；`kaldi-native-fbank` + LFR 特徵提取耗時約 `1.8～2.4 秒`）

| 模型與後端（`infer_sensevoice_ir.py`） | 模式（`AsyncInferQueue`） | 編譯時間（首次 / 快取） | 純推論耗時 | 速度倍率 | 說明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`OpenVINO Q8 IR \| NPU`（AI Boost）** | `THROUGHPUT` + `NPU_TURBO`（`8` 並發） | `24.11 秒` / — | **`5.04 秒`** | **352.30x** | 最高持續吞吐（與 CPU Token 一致率 `99.57%`） |
| **`OpenVINO Q8 IR \| GPU`（Arc 130V）** | `THROUGHPUT`（`4` 並發） | `3.58 秒` / `1.02 秒` | **`5.33 秒`** | **333.27x** | 編譯極快、支援 `ov_cache` 秒開（與 CPU 一致率 `99.15%`） |
| **`OpenVINO Q8 IR \| GPU`（Arc 130V）** | `LATENCY`（`1` 並發） | `1.02 秒`（快取） | `6.42 秒` | **276.47x** | 單請求最低延遲（單切片突發僅 `36.8 ms`） |
| **`OpenVINO Q8 IR \| CPU`（228V）** | `THROUGHPUT`（`4` 並發） | `3.56 秒` / `1.67 秒` | `28.14 秒` | **63.11x** | 多串流 CPU 備援（相較單串流同步 `95.74 秒` / `18.55x`） |
| *對照：`ONNX Runtime \| OpenVINO EP (NPU)`* | *FP32 ONNX（`ov 2025.4.1`）* | *`2.21 秒`（快取）* | *`7.08 秒`* | *250.82x* | *免轉 IR，但比原生 Q8 IR 慢 1.4 倍且綁定 `openvino==2025.4.x`* |
| *對照：`ONNX Runtime \| OpenVINO EP (GPU)`* | *FP32 ONNX（`ov 2025.4.1`）* | *`12.79 秒`* | *`11.84 秒`* | *150.04x* | *優於 DirectML，但比原生 Q8 IR GPU 慢 2.2 倍* |
| *對照：`ONNX Runtime \| DirectML (GPU)`* | *FP32 ONNX（`ort-dml 1.24.4`）* | *`2.35 秒`* | *`21.56 秒`* | *82.35x* | *僅支援 Arc 130V GPU（`device_id=0`）；實測 DirectML 在本機不支援 Intel NPU* |
| *對照：`ONNX Runtime \| CPU`* | *FP32 ONNX* | *`2.05 秒`* | *`89.22 秒`* | *19.90x* | *—* |

> **調優關鍵說明**：若只用單執行緒同步 `req.infer` 逐片推論，NPU / GPU / CPU 分別為 `94.33x`（`18.83 秒`）、`77.49x`（`22.91 秒`）與 `18.55x`（`95.74 秒`）；改用 `PERFORMANCE_HINT="THROUGHPUT"` + `AsyncInferQueue`（NPU 同時啟用 `NPU_TURBO=True`）後，三個裝置的吞吐量全部提升 **3.4 倍～4.3 倍**。`Q8` 與 `FP16` 在 NPU 上的 Token 一致率達 `99.42%`。

### 為什麼不能直接用現成的 `int8.onnx` 跑 OpenVINO GPU？
1. 社群常見的 `model.int8.onnx` 採用針對 CPU AVX2/VNNI 設計的動態量化算子（`DynamicQuantizeLinear` / `MatMulInteger`），在 Intel GPU 上缺乏高效 kernel，會導致編譯超過 100 秒且推論反而比 CPU 慢 10 倍以上。
2. 改由原始 **FP32 `model.onnx`** 透過 OpenVINO 轉成 **Weight-only `INT8_SYM` (`Q8`)** 或 **`FP16`** 後，Intel UHD 內顯能以原生 GPU kernel 全速運算，而且經實測在真實中文語音上，**FP32 / FP16 / Q8 的辨識文字輸出完全一致**。

### 為什麼本工具不附帶 `ov_cache/` 快取檔？
- OpenVINO 編譯生成的 `ov_cache/*.blob` 檔案**綁定特定 CPU / GPU / NPU 硬體型號與顯示卡／NPU 驅動版本**，無法跨機器通用。
- **使用 NPU 不需要重新轉換 ONNX**：同一份可攜式的 `.xml` + `.bin` + `tokens.txt` 可直接用於 `CPU`、`GPU` 與 `NPU`。各使用者在自己電腦首次推論時設定 `CACHE_DIR`，就會自動編譯並生成專屬於該機器的 `.blob` 快取，後續啟動直接載入、免重編譯。

---

## 環境需求

- **Python**：`3.10` ～ `3.13`
- **必要套件**：
  - `openvino>=2026.4.1`（實測版本：`2026.4.1-22982-e213a147257-releases/2026/4`）
  - `nncf`（僅於執行 `--precision q8` / `both` 權重壓縮時需要，且為免校準資料的 Weight-only 壓縮；腳本若偵測未安裝會自動安裝）
- **Windows 11 注意事項**：
  - `nncf` 會載入 `scipy` 與 `numpy` 原生 `.pyd` 擴充模組；若系統開啟「智慧型應用程式控制（Smart App Control）」可能會封鎖未簽章的 `.pyd`（此時可只轉 `--precision fp16` 或調整系統設定）。

---

## 快速開始

### 1. 建立環境並安裝 OpenVINO
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "openvino>=2026.4.1" nncf
```

### 2. 一鍵下載 FP32 原檔並轉換為 OpenVINO IR
```powershell
# 預設轉出 Q8 (INT8_SYM) OpenVINO IR 至 ..\models\sensevoice-openvino-q8\
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision q8

# 轉出 FP16 IR（不依賴 nncf）
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision fp16 --out-dir .\models_out

# 同時轉出 Q8 與 FP16 以便對比測試
.\.venv\Scripts\python.exe convert_sensevoice_ir.py --precision both --out-dir .\models_out
```

### 3. 在 NPU / GPU / CPU 上執行通用推論腳本（`infer_sensevoice_ir.py`）
`infer_sensevoice_ir.py` 支援 `auto`（優先 `NPU` → `GPU` → `CPU`）、`NPU`、`GPU`、`CPU`，並預設啟用 `CACHE_DIR`、`PERFORMANCE_HINT="THROUGHPUT"`、`NPU_TURBO=True` 與 `AsyncInferQueue`。
```powershell
# 安裝音訊特徵套件（若輸入為 MP3/M4A 等非 16kHz WAV 格式，需系統已安裝 ffmpeg）
.\.venv\Scripts\python.exe -m pip install kaldi-native-fbank

# 自動選擇最佳裝置（NPU > GPU > CPU）
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device auto

# 指定使用 GPU 或 CPU，並輸出文字檔
.\.venv\Scripts\python.exe infer_sensevoice_ir.py --model .\models_out\sense_q8.xml --audio .\sample.wav --device GPU --out .\transcript.txt
```

### 常用參數說明
| 參數 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `--precision` | `q8` | 輸出精度：`q8`（Weight-only `INT8_SYM`）、`fp16`、`both` |
| `--out-dir` | `../models/sensevoice-openvino-q8` | 輸出目錄（存放 `.xml`、`.bin`、`tokens.txt`） |
| `--work-dir` | `./work` | 暫存下載 FP32 壓縮檔（約 900 MB）與解壓目錄 |
| `--keep-fp32` | 關閉 | 保留暫存的 FP32 原檔（預設轉換完成後自動刪除以節省空間） |

### 輸出檔案結構
```text
<out-dir>/
├── sense_q8.xml      # OpenVINO IR 圖結構（固定輸入形狀 [1, 167, 560]，對應 10 秒窗）
├── sense_q8.bin      # 量化權重（Q8 約 234.1 MB；FP16 約 463.8 MB）
└── tokens.txt        # SenseVoice 詞表（25,055 tokens）
```

### 實際使用的轉換參數
`convert_sensevoice_ir.py` 內部套用的 OpenVINO 與 NNCF 轉換參數如下：
- **模型轉換**：`ov.convert_model("model.onnx")`
- **固定輸入形狀**（對應 10 秒窗、80-mel fbank 經 LFR `m=7, n=6` 拼接）：
  ```python
  ov_model.reshape({"x": [1, 167, 560], "x_length": [1], "language": [1], "text_norm": [1]})
  ```
- **Q8 權重壓縮**（免校準資料，per-channel 對稱壓縮全部 350/350 層）：
  ```python
  q8_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
  ov.save_model(q8_model, "sense_q8.xml")
  ```
- **FP16 匯出**：
  ```python
  ov.save_model(ov_model, "sense_fp16.xml", compress_to_fp16=True)
  ```

---

## Python 推論最小範例（含 `CACHE_DIR` 與 DLL 路徑設定）

```python
import os
import pathlib
import numpy as np
import openvino as ov

# Windows 環境下確保 OpenVINO 動態連結庫可被正確載入
ov_libs = pathlib.Path(ov.__file__).resolve().parent / "libs"
if ov_libs.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(ov_libs))

core = ov.Core()
core.set_property({"CACHE_DIR": "./ov_cache"})  # 首次執行後自動快取，下次啟動秒開

device = next((d for d in ("NPU", "GPU") if d in core.available_devices), "CPU")  # 也可直接指定 "GPU" 或 "CPU"
compiled = core.compile_model("sense_q8.xml", device)
req = compiled.create_infer_request()

# 輸入為 10 秒 80-mel fbank 經 LFR (7/6) 拼接後的特徵，固定形狀 [1, 167, 560]
outputs = req.infer({
    "x": np.zeros((1, 167, 560), dtype=np.float32),
    "x_length": np.array([167], dtype=np.int32),
    "language": np.array([3], dtype=np.int32),    # 3 = zh
    "text_norm": np.array([14], dtype=np.int32),  # 14 = withitn（含逆文本正規化與標點）
})
logits = outputs["logits"]  # shape: (1, 167, 25055)
```

---

## 上游致謝與相關專案
- **SenseVoiceSmall 模型**：[FunAudioLLM / SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- **FP32 ONNX 匯出**：[k2-fsa / sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- **推論與壓縮框架**：[OpenVINO](https://github.com/openvinotoolkit/openvino) & [NNCF](https://github.com/openvinotoolkit/nncf)
- **相關社群專案**：[18582088138 / FunASR_openvino](https://github.com/18582088138/FunASR_openvino)（`ov_convert_FunASR.py` ONNX 匯出參考）
