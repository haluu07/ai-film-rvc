"""Core logging, GPU detection, subprocess, FFmpeg, and audio DSP utilities."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

LOGGER_NAME = "ai_film_rvc"


def setup_logging(log_level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure root logger for console and optional UTF-8 file logging."""
    logger = logging.getLogger(LOGGER_NAME)
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate output when re-initialized in tests.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(subname: str | None = None) -> logging.Logger:
    """Return a child logger under the main pipeline logger."""
    base = logging.getLogger(LOGGER_NAME)
    if not subname:
        return base
    return base.getChild(subname)


def detect_device(prefer_cuda: bool = True, gpu_id: int = 0) -> dict[str, Any]:
    """Detect PyTorch and CUDA availability without crashing if torch is absent."""
    info: dict[str, Any] = {
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "torch_version": None,
        "cuda_version": None,
    }
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return info

    info["torch_version"] = getattr(torch, "__version__", None)
    info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_ok = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_ok

    if prefer_cuda and cuda_ok:
        device_count = torch.cuda.device_count()
        idx = gpu_id if 0 <= gpu_id < device_count else 0
        props = torch.cuda.get_device_properties(idx)
        info["device"] = f"cuda:{idx}" if device_count > 1 else "cuda"
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def check_binary(name: str) -> str | None:
    """Return resolved executable path on PATH or None."""
    return shutil.which(name)


def run_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    check: bool = True,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with UTF-8 decoding safe for Vietnamese filenames/titles."""
    merged_env = os.environ.copy()
    merged_env["PYTHONUTF8"] = "1"
    merged_env["PYTHONIOENCODING"] = "utf-8"
    if env:
        merged_env.update(env)

    str_cmd = [str(part) for part in cmd]
    cwd_str = str(cwd) if cwd is not None else None

    if stream_output:
        tail_lines: deque[str] = deque(maxlen=200)
        proc = subprocess.Popen(
            str_cmd,
            cwd=cwd_str,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                tail_lines.append(line)
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait(timeout=timeout)
        except Exception:
            proc.kill()
            proc.wait()
            raise
        stdout_tail = "".join(tail_lines)
        result = subprocess.CompletedProcess(str_cmd, rc, stdout=stdout_tail, stderr="")
        if check and rc != 0:
            raise RuntimeError(
                f"Command failed (exit {rc}): {' '.join(str_cmd)}\n"
                f"OUTPUT: {stdout_tail[-1500:]}"
            )
        return result

    result = subprocess.run(
        str_cmd,
        cwd=cwd_str,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        stderr_tail = (result.stderr or "")[-1500:]
        stdout_tail = (result.stdout or "")[-800:]
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(str_cmd)}\n"
            f"STDERR: {stderr_tail}\nSTDOUT: {stdout_tail}"
        )
    return result


def probe_audio_duration(path: Path) -> float:
    """Return audio duration in seconds via soundfile, falling back to ffprobe."""
    if not path.exists():
        return 0.0
    try:
        info = sf.info(str(path))
        if info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    ffprobe = check_binary("ffprobe")
    if ffprobe:
        res = run_subprocess(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            try:
                return float(res.stdout.strip())
            except ValueError:
                return 0.0
    return 0.0


def ffmpeg_convert_wav(
    src: Path,
    dst: Path,
    sample_rate: int = 48000,
    mono: bool = True,
) -> Path:
    """Convert any media file to 16-bit PCM WAV using ffmpeg."""
    ffmpeg = check_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg before running this stage.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    channels = "1" if mono else "2"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        channels,
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    run_subprocess(cmd)
    return dst


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling for 1D or 2D (samples, channels) arrays."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    resampled = signal.resample_poly(audio, up, down, axis=0)
    return np.asarray(resampled, dtype=np.float32)


def load_audio(
    path: Path,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load audio as float32 numpy array, optionally downmixing and resampling."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim == 2:
        if mono:
            data = np.mean(data, axis=1, dtype=np.float32)
    elif not mono:
        data = np.stack([data, data], axis=1)

    if target_sr is not None and sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr

    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    return data, int(sr)


def save_wav(path: Path, audio: np.ndarray, sr: int, subtype: str = "PCM_16") -> Path:
    """Save float audio array safely as WAV, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(path), arr, int(sr), subtype=subtype)
    return path


def _linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 1e-12:
        return floor_db
    return max(floor_db, 20.0 * math.log10(val))


def _max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts))


def compute_audio_metrics(audio: np.ndarray, sr: int) -> dict[str, float | int]:
    """Compute acoustic QA metrics for dataset filtering and review diagnostics."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)

    n_samples = int(arr.shape[0])
    if n_samples == 0 or sr <= 0:
        return {
            "duration_sec": 0.0,
            "peak_linear": 0.0,
            "peak_db": -120.0,
            "rms_linear": 0.0,
            "rms_db": -120.0,
            "clipping_ratio": 0.0,
            "max_consecutive_clips": 0,
            "snr_db": 0.0,
            "dc_offset": 0.0,
        }

    abs_arr = np.abs(arr)
    peak_linear = float(np.max(abs_arr))
    rms_linear = float(np.sqrt(np.mean(arr * arr)))
    clip_mask = abs_arr >= 0.99
    clipping_ratio = float(np.mean(clip_mask))
    max_consecutive_clips = _max_consecutive_true(clip_mask)
    dc_offset = float(abs(np.mean(arr)))

    # Frame-level SNR estimate: 90th percentile speech RMS vs 15th percentile floor RMS.
    frame_len = max(1, int(0.03 * sr))  # 30ms frames
    n_frames = n_samples // frame_len
    if n_frames >= 4:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        p90 = float(np.percentile(frame_rms, 90))
        p15 = float(np.percentile(frame_rms, 15))
        snr_db = _linear_to_db(p90) - _linear_to_db(max(p15, 1e-6))
    else:
        snr_db = 0.0

    return {
        "duration_sec": round(n_samples / float(sr), 4),
        "peak_linear": round(peak_linear, 6),
        "peak_db": round(_linear_to_db(peak_linear), 3),
        "rms_linear": round(rms_linear, 6),
        "rms_db": round(_linear_to_db(rms_linear), 3),
        "clipping_ratio": round(clipping_ratio, 6),
        "max_consecutive_clips": max_consecutive_clips,
        "snr_db": round(snr_db, 3),
        "dc_offset": round(dc_offset, 6),
    }


def _bs1770_k_weight_coeffs(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Compute ITU-R BS.1770-4 K-weighting biquad coefficients for arbitrary sample rate."""
    fs = float(sr)

    # Stage 1: high-shelf pre-filter (+4 dB gain around 1681.97 Hz, Q=0.707175).
    f0 = 1681.974450955533
    g = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = math.pow(10.0, g / 20.0)
    vb = math.pow(vh, 0.4996667741545416)
    a0 = 1.0 + k / q + k * k
    b1 = np.array(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        dtype=np.float64,
    )
    a1 = np.array(
        [
            1.0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0,
        ],
        dtype=np.float64,
    )

    # Stage 2: RLB high-pass filter (38.135 Hz, Q=0.500327).
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / fs)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array(
        [
            1.0,
            2.0 * (k_hp * k_hp - 1.0) / (1.0 + k_hp / q_hp + k_hp * k_hp),
            (1.0 - k_hp / q_hp + k_hp * k_hp) / (1.0 + k_hp / q_hp + k_hp * k_hp),
        ],
        dtype=np.float64,
    )
    # Normalize numerator of stage 2 to unity passband gain (BS.1770 exact convention).
    b2 = b2 / (1.0 + k_hp / q_hp + k_hp * k_hp)
    return (b1, a1), (b2, a2)


def measure_lufs_bs1770(audio: np.ndarray, sr: int) -> float:
    """Measure integrated loudness (LUFS). Uses pyloudnorm if installed, else BS.1770-4."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or sr <= 0:
        return -120.0

    # Prefer pyloudnorm when available for reference parity.
    try:
        import pyloudnorm as pyln  # type: ignore[import-not-found]

        meter = pyln.Meter(sr)
        if arr.shape[0] >= int(0.4 * sr):
            loudness = float(meter.integrated_loudness(arr))
            if math.isfinite(loudness):
                return loudness
    except Exception:
        pass

    # Pure numpy/scipy ITU-R BS.1770-4 fallback.
    if arr.ndim == 1:
        channels = arr[:, None]
    else:
        channels = arr

    (b1, a1), (b2, a2) = _bs1770_k_weight_coeffs(sr)
    filtered = signal.lfilter(b1, a1, channels, axis=0)
    filtered = signal.lfilter(b2, a2, filtered, axis=0)

    power = filtered * filtered
    n_samples = power.shape[0]
    block_len = int(round(0.400 * sr))
    step_len = max(1, int(round(0.100 * sr)))

    if n_samples < block_len:
        mean_energy = float(np.sum(np.mean(power, axis=0)))
        if mean_energy <= 1e-12:
            return -120.0
        return -0.691 + 10.0 * math.log10(mean_energy)

    block_energies: list[float] = []
    for start in range(0, n_samples - block_len + 1, step_len):
        blk = power[start : start + block_len]
        # Equal unity weight for mono/stereo (L/R = 1.0).
        e = float(np.sum(np.mean(blk, axis=0)))
        block_energies.append(e)

    energies = np.asarray(block_energies, dtype=np.float64)
    if energies.size == 0:
        return -120.0

    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-12))
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -120.0

    mean_abs = float(np.mean(energies[abs_mask]))
    rel_threshold = -0.691 + 10.0 * math.log10(max(mean_abs, 1e-12)) - 10.0
    rel_mask = abs_mask & (block_lufs > rel_threshold)
    if not np.any(rel_mask):
        return -0.691 + 10.0 * math.log10(max(mean_abs, 1e-12))

    gated_energy = float(np.mean(energies[rel_mask]))
    return -0.691 + 10.0 * math.log10(max(gated_energy, 1e-12))


def apply_fade(
    audio: np.ndarray,
    sr: int,
    fade_in_ms: float = 15.0,
    fade_out_ms: float = 15.0,
) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out."""
    out = np.array(audio, dtype=np.float64, copy=True)
    n = out.shape[0]
    if n <= 1:
        return out

    fade_in = min(int(round(sr * max(0.0, fade_in_ms) / 1000.0)), n // 2)
    fade_out = min(int(round(sr * max(0.0, fade_out_ms) / 1000.0)), n // 2)

    if fade_in > 0:
        curve = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float64))
        if out.ndim == 2:
            out[:fade_in] *= curve[:, None]
        else:
            out[:fade_in] *= curve

    if fade_out > 0:
        curve = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_out, dtype=np.float64))
        if out.ndim == 2:
            out[-fade_out:] *= curve[:, None]
        else:
            out[-fade_out:] *= curve

    return out


def apply_gain_db(audio: np.ndarray, gain_db: float) -> np.ndarray:
    """Multiply signal by linear factor corresponding to gain_db."""
    if abs(gain_db) < 1e-6:
        return np.asarray(audio, dtype=np.float64)
    factor = math.pow(10.0, gain_db / 20.0)
    return np.asarray(audio, dtype=np.float64) * factor


def soft_limit(audio: np.ndarray, ceiling_db: float = -1.0, knee_ratio: float = 0.8) -> np.ndarray:
    """Smooth soft-knee peak limiter guaranteeing output peak <= ceiling_db."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr

    ceiling = math.pow(10.0, ceiling_db / 20.0)
    peak = float(np.max(np.abs(arr)))
    if peak <= ceiling:
        return arr

    knee = ceiling * max(0.1, min(0.95, knee_ratio))
    headroom = ceiling - knee
    mag = np.abs(arr)
    out = arr.copy()
    over = mag > knee
    if np.any(over):
        excess = (mag[over] - knee) / max(headroom, 1e-9)
        limited_mag = knee + headroom * np.tanh(excess)
        out[over] = np.sign(arr[over]) * limited_mag

    # Final safety guard in case of floating-point overshoot.
    return np.clip(out, -ceiling, ceiling)


def file_fingerprint(path: Path) -> str:
    """Compute a fast deterministic fingerprint from resolved path, size, and mtime_ns."""
    h = hashlib.sha256()
    resolved = str(path.resolve())
    h.update(resolved.encode("utf-8", errors="replace"))
    if path.exists():
        st = path.stat()
        h.update(f"|{st.st_size}|{st.st_mtime_ns}".encode("ascii"))
    else:
        h.update(b"|MISSING")
    return h.hexdigest()[:16]


def sanitize_filename(text: str, max_len: int = 64) -> str:
    """Make a safe filesystem stem while staying readable."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return (cleaned or "clip")[:max_len]


def sum_wav_durations(directory: Path, pattern: str = "*.wav") -> tuple[int, float]:
    """Count matching audio files and return (count, total_duration_sec)."""
    if not directory.exists():
        return 0, 0.0
    files = sorted(p for p in directory.glob(pattern) if p.is_file())
    total = 0.0
    for f in files:
        total += probe_audio_duration(f)
    return len(files), total
