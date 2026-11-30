#!/usr/bin/env python3
"""General OpenVINO IR inference script for SenseVoiceSmall (NPU / GPU / CPU).

Supports 16kHz WAV directly (and MP3/M4A/etc. via ffmpeg if available),
extracts 80-mel Kaldi fbank + LFR (m=7, n=6) features in 10s chunks [1, 167, 560],
and runs OpenVINO inference with CACHE_DIR and optional NPU Turbo + AsyncInferQueue.
"""

import argparse
import os
import pathlib
import subprocess
import tempfile
import time
import wave
from typing import List, Tuple

import numpy as np
import openvino as ov


def _add_openvino_dll_dir() -> None:
    ov_libs = pathlib.Path(ov.__file__).resolve().parent / "libs"
    if ov_libs.exists():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(ov_libs))
        os.environ["PATH"] = str(ov_libs) + os.pathsep + os.environ.get("PATH", "")


def load_tokens(tokens_path: pathlib.Path) -> List[str]:
    tokens: List[str] = []
    with tokens_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            tokens.append(parts[0] if parts else "")
    return tokens


def load_audio_16k_mono(audio_path: pathlib.Path) -> Tuple[np.ndarray, float]:
    """Load audio as 16kHz mono int16 PCM samples, converting via ffmpeg if needed."""
    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                n_frames = wf.getnframes()
                samples = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
                return samples, n_frames / 16000.0

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = pathlib.Path(tmp.name)
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(audio_path),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True)
        with wave.open(str(tmp_wav), "rb") as wf:
            n_frames = wf.getnframes()
            samples = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
            return samples, n_frames / 16000.0
    finally:
        tmp_wav.unlink(missing_ok=True)


def extract_lfr_chunks(samples: np.ndarray) -> List[np.ndarray]:
    """Split 16kHz PCM int16 audio into 10s chunks of [1, 167, 560] LFR fbank features."""
    try:
        import kaldi_native_fbank as knf
    except ImportError as exc:
        raise ImportError(
            "kaldi-native-fbank is required for audio feature extraction. "
            "Install it with: uv pip install kaldi-native-fbank (or pip install kaldi-native-fbank)"
        ) from exc

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.window_type = "hamming"
    opts.mel_opts.num_bins = 80

    chunk_samples = 16000 * 10
    n_chunks = max(1, int(np.ceil(len(samples) / chunk_samples)))
    m, n = 7, 6
    chunks: List[np.ndarray] = []

    for i in range(n_chunks):
        seg = samples[i * chunk_samples : (i + 1) * chunk_samples].astype(np.float32) / 32768.0
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, seg.tolist())
        fbank.input_finished()
        frames = np.array(
            [fbank.get_frame(j) for j in range(fbank.num_frames_ready)],
            dtype=np.float32,
        )
        if frames.shape[0] == 0:
            chunks.append(np.zeros((1, 167, 560), dtype=np.float32))
            continue

        t_lfr = int(np.ceil(frames.shape[0] / n))
        left_pad = np.repeat(frames[:1], (m - 1) // 2, axis=0)
        frames_padded = np.concatenate([left_pad, frames], axis=0)
        lfr_list = []
        for k in range(t_lfr):
            idx = k * n
            win = frames_padded[idx : idx + m]
            if win.shape[0] < m:
                pad = np.repeat(frames_padded[-1:], m - win.shape[0], axis=0)
                win = np.concatenate([win, pad], axis=0)
            lfr_list.append(win.reshape(-1))
        lfr = np.stack(lfr_list, axis=0)
        if lfr.shape[0] < 167:
            lfr = np.concatenate([lfr, np.zeros((167 - lfr.shape[0], 560), dtype=np.float32)], axis=0)
        chunks.append(lfr[:167][None, :, :])

    return chunks


def ctc_greedy_decode(token_ids: np.ndarray, tokens: List[str]) -> str:
    out: List[str] = []
    prev = -1
    for idx in token_ids.tolist():
        if idx != 0 and idx != prev and idx < len(tokens):
            tok = tokens[idx]
            if not (tok.startswith("<|") and tok.endswith("|>")):
                out.append(tok)
        prev = idx
    return "".join(out).replace("▁", " ").strip()


def select_device(core: ov.Core, requested: str) -> str:
    available = core.available_devices
    req = requested.upper()
    if req == "AUTO":
        for candidate in ("NPU", "GPU", "CPU"):
            if candidate in available:
                return candidate
        return available[0]
    if req not in available:
        raise RuntimeError(f"Requested device '{req}' not found in available devices: {available}")
    return req


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SenseVoiceSmall OpenVINO IR inference on NPU / GPU / CPU.")
    parser.add_argument("--model", type=pathlib.Path, required=True, help="Path to sense_q8.xml or sense_fp16.xml")
    parser.add_argument("--audio", type=pathlib.Path, required=True, help="Path to input audio (.wav, .mp3, etc.)")
    parser.add_argument("--tokens", type=pathlib.Path, default=None, help="Path to tokens.txt (default: <model_dir>/tokens.txt)")
    parser.add_argument("--device", default="auto", choices=["auto", "NPU", "GPU", "CPU", "npu", "gpu", "cpu"], help="Target device (default: auto -> NPU > GPU > CPU)")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("./ov_cache"), help="OpenVINO CACHE_DIR (default: ./ov_cache)")
    parser.add_argument("--perf-hint", default="THROUGHPUT", choices=["THROUGHPUT", "LATENCY"], help="OpenVINO PERFORMANCE_HINT (default: THROUGHPUT)")
    parser.add_argument("--no-npu-turbo", action="store_true", help="Disable NPU_TURBO when running on NPU")
    parser.add_argument("--language", type=int, default=3, help="Language ID (default: 3 = zh)")
    parser.add_argument("--text-norm", type=int, default=14, help="Text norm ID (default: 14 = withitn)")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Optional path to save transcription text")
    args = parser.parse_args()

    _add_openvino_dll_dir()

    tokens_path = args.tokens or (args.model.parent / "tokens.txt")
    tokens = load_tokens(tokens_path)

    samples, audio_dur = load_audio_16k_mono(args.audio)
    t0 = time.perf_counter()
    chunks = extract_lfr_chunks(samples)
    t_fbank = time.perf_counter() - t0

    core = ov.Core()
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(args.cache_dir)})

    device = select_device(core, args.device)
    compile_cfg = {"PERFORMANCE_HINT": args.perf_hint}
    if device == "NPU" and not args.no_npu_turbo:
        compile_cfg["NPU_TURBO"] = True

    t0 = time.perf_counter()
    compiled = core.compile_model(str(args.model), device, compile_cfg)
    t_compile = time.perf_counter() - t0

    opt_reqs = compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
    x_len = np.array([167], dtype=np.int32)
    lang = np.array([args.language], dtype=np.int32)
    tnorm = np.array([args.text_norm], dtype=np.int32)

    chunk_ids: List[np.ndarray] = [np.empty(0, dtype=np.int32)] * len(chunks)

    def _on_complete(req: ov.InferRequest, idx: int) -> None:
        chunk_ids[idx] = req.get_output_tensor(0).data[0].argmax(axis=-1).copy()

    queue = ov.AsyncInferQueue(compiled, max(1, opt_reqs))
    queue.set_callback(_on_complete)

    t0 = time.perf_counter()
    for idx, feat in enumerate(chunks):
        queue.start_async({"x": feat, "x_length": x_len, "language": lang, "text_norm": tnorm}, userdata=idx)
    queue.wait_all()
    t_infer = time.perf_counter() - t0

    texts = [ctc_greedy_decode(ids, tokens) for ids in chunk_ids]
    full_text = "\n".join(t for t in texts if t)

    print(f"Device: {device} ({core.get_property(device, 'FULL_DEVICE_NAME')})")
    print(f"Audio: {audio_dur:.2f} s ({len(chunks)} chunks) | Fbank+LFR: {t_fbank:.2f} s")
    print(f"Compile: {t_compile:.2f} s | Inference: {t_infer:.2f} s ({audio_dur / max(t_infer, 1e-6):.2f}x real-time) | Async reqs: {opt_reqs}")

    if args.out is not None:
        args.out.write_text(full_text, encoding="utf-8")
        print(f"Saved transcript -> {args.out}")
    else:
        print("\n--- Transcript (first 5 chunks) ---")
        for i, t in enumerate(texts[:5]):
            print(f"[{i * 10}s-{(i + 1) * 10}s] {t}")


if __name__ == "__main__":
    main()
