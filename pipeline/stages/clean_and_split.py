"""Stage 2: Vocal separation (UVR5 preferred, Demucs htdemucs fallback) + Silero VAD dataset filtering."""

from __future__ import annotations

import csv
import gc
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.config import resolve_project_directories
from pipeline.state import PipelineState
from pipeline.utils import (
    check_binary,
    compute_audio_metrics,
    detect_device,
    get_logger,
    load_audio,
    resample_audio,
    run_subprocess,
    save_wav,
    sum_wav_durations,
)

STAGE_NAME = "clean_and_split"
METADATA_COLUMNS = [
    "file",
    "character",
    "source_file",
    "start_sec",
    "end_sec",
    "duration_sec",
    "sample_rate",
    "peak_db",
    "rms_db",
    "clipping_ratio",
    "snr_db",
    "speech_ratio",
    "status",
    "reason",
]


def _separate_with_uvr5(
    input_wav: Path,
    out_wav: Path,
    uvr_cfg: dict[str, Any],
    log: Any,
) -> bool:
    """Attempt vocal separation via UVR5 (audio-separator Python API/CLI or custom command)."""
    custom_cmd = uvr_cfg.get("custom_cmd")
    model_filename = str(uvr_cfg.get("model_filename") or "UVR-MDX-NET-Inst_HQ_3.onnx")
    tmp_dir = out_wav.parent / "_uvr_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        if custom_cmd:
            cmd_str = str(custom_cmd).format(
                input=str(input_wav),
                output=str(out_wav),
                out_dir=str(tmp_dir),
                model=model_filename,
            )
            import shlex

            run_subprocess(shlex.split(cmd_str))
            if out_wav.is_file() and out_wav.stat().st_size > 0:
                return True
            vocals = sorted(tmp_dir.glob("*vocal*.wav")) + sorted(tmp_dir.glob("*Vocals*.wav"))
            if vocals:
                shutil.move(str(vocals[0]), str(out_wav))
                return True
            return False

        # Prefer audio-separator CLI subprocess so a failed UVR5/ONNX/torchvision attempt
        # leaves zero VRAM pinned in the parent Python process.
        cli = check_binary("audio-separator")
        if cli:
            run_subprocess(
                [
                    cli,
                    str(input_wav),
                    "--model_filename",
                    model_filename,
                    "--output_dir",
                    str(tmp_dir),
                    "--output_format",
                    "WAV",
                ]
            )
            found = sorted(
                p for p in tmp_dir.glob("*.wav") if "vocal" in p.name.lower() and p.is_file()
            )
            if found:
                shutil.move(str(found[0]), str(out_wav))
                log.info("UVR5 (audio-separator CLI) separated: %s", input_wav.name)
                return True
            return False

        # Fallback: audio-separator Python API when CLI executable is not on PATH.
        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]

            separator = Separator(output_dir=str(tmp_dir), output_format="WAV")
            separator.load_model(model_filename=model_filename)
            output_files = separator.separate(str(input_wav))
            vocal_file: Path | None = None
            for fname in output_files:
                candidate = Path(fname)
                if not candidate.is_absolute():
                    candidate = tmp_dir / candidate
                if "vocal" in candidate.name.lower() and candidate.is_file():
                    vocal_file = candidate
                    break
            if vocal_file is None:
                found = sorted(
                    p for p in tmp_dir.glob("*.wav") if "vocal" in p.name.lower() and p.is_file()
                )
                vocal_file = found[0] if found else None
            if vocal_file is not None:
                shutil.move(str(vocal_file), str(out_wav))
                log.info("UVR5 (audio-separator API) separated: %s", input_wav.name)
                return True
            return False
        except ImportError:
            pass
        return False
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _has_demucs() -> bool:
    try:
        import demucs  # type: ignore[import-not-found] # noqa: F401

        return True
    except Exception:
        return bool(check_binary("demucs"))


def _release_cuda_cache() -> None:
    """Release Python garbage and PyTorch cached CUDA blocks after separation/fallback."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _separate_with_demucs(
    input_wav: Path,
    out_wav: Path,
    demucs_cfg: dict[str, Any],
    device: str,
    log: Any,
) -> None:
    """Separate vocals using Demucs htdemucs."""
    model_name = str(demucs_cfg.get("model") or "htdemucs")
    shifts = int(demucs_cfg.get("shifts", 1))
    overlap = float(demucs_cfg.get("overlap", 0.25))
    segment = demucs_cfg.get("segment")
    tmp_dir = out_wav.parent / "_demucs_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    demucs_device = "cuda" if device.startswith("cuda") else "cpu"

    try:
        cmd_base = [sys.executable, "-m", "demucs"]
        if not _has_demucs():
            raise RuntimeError(
                "Neither UVR5 (audio-separator) nor Demucs is installed. "
                "Install with: pip install audio-separator  OR  pip install demucs"
            )
        cli = check_binary("demucs")
        try:
            import demucs  # type: ignore[import-not-found] # noqa: F401
        except Exception:
            cmd_base = [cli] if cli else cmd_base

        def _build_demucs_cmd(target_dev: str) -> list[str]:
            c = [
                *cmd_base,
                "--two-stems=vocals",
                "-n",
                model_name,
                "-d",
                target_dev,
                "--shifts",
                str(shifts),
                "--overlap",
                str(overlap),
            ]
            if segment is not None:
                c.extend(["--segment", str(int(segment))])
            c.extend(["-o", str(tmp_dir), str(input_wav)])
            return c

        log.info("Demucs (%s on %s) separating: %s", model_name, demucs_device, input_wav.name)
        cpu_fallback_on_oom = bool(demucs_cfg.get("cpu_fallback_on_oom", True))
        try:
            run_subprocess(_build_demucs_cmd(demucs_device))
        except RuntimeError as exc:
            err_l = str(exc).lower()
            is_oom = "out of memory" in err_l or "cudaerrormemoryallocation" in err_l
            if demucs_device == "cuda" and cpu_fallback_on_oom and is_oom:
                log.warning(
                    "Demucs hit CUDA OOM on %s (check nvidia-smi for other GPU processes); retrying on CPU...",
                    input_wav.name,
                )
                _release_cuda_cache()
                run_subprocess(_build_demucs_cmd("cpu"))
            else:
                raise

        vocal_candidate = tmp_dir / model_name / input_wav.stem / "vocals.wav"
        if not vocal_candidate.is_file():
            matches = sorted(tmp_dir.rglob("vocals.wav"))
            if not matches:
                raise RuntimeError(f"Demucs finished but vocals.wav not found for {input_wav.name}")
            vocal_candidate = matches[0]
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(vocal_candidate), str(out_wav))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        _release_cuda_cache()


def separate_vocal_file(
    input_wav: Path,
    out_wav: Path,
    sep_cfg: dict[str, Any],
    device: str,
    log: Any,
    uvr5_state: dict[str, Any] | None = None,
) -> str:
    """Separate a raw audio file into a vocals WAV. Returns engine name used."""
    engine_pref = str(sep_cfg.get("engine") or "auto").lower()
    uvr_cfg = sep_cfg.get("uvr5") or {}
    demucs_cfg = sep_cfg.get("demucs") or {}

    if uvr5_state is None:
        uvr5_state = {"disabled": False, "reason": None}

    if engine_pref in ("auto", "uvr5") and not (engine_pref == "auto" and uvr5_state.get("disabled")):
        try:
            ok = _separate_with_uvr5(input_wav, out_wav, uvr_cfg, log)
            if ok:
                return "uvr5"
            if engine_pref == "uvr5":
                raise RuntimeError(
                    "UVR5 separation requested but audio-separator / custom_cmd unavailable or failed."
                )
            uvr5_state["disabled"] = True
            uvr5_state["reason"] = "unavailable"
            _release_cuda_cache()
            log.warning(
                "UVR5 unavailable/failed (unavailable); switching to Demucs for remaining files."
            )
        except Exception as exc:
            if engine_pref == "uvr5":
                raise
            uvr5_state["disabled"] = True
            uvr5_state["reason"] = str(exc)
            _release_cuda_cache()
            log.warning(
                "UVR5 unavailable/failed (%s); switching to Demucs for remaining files.",
                exc,
            )

    _separate_with_demucs(input_wav, out_wav, demucs_cfg, device, log)
    return "demucs"


def _load_silero_vad_detector() -> tuple[Any, Any, str] | None:
    """Try loading Silero VAD via silero_vad package or torch.hub."""
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore[import-not-found]

        model = load_silero_vad()
        return model, get_speech_timestamps, "silero_vad"
    except Exception:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        get_speech_timestamps = utils[0]
        return model, get_speech_timestamps, "silero_torch_hub"
    except Exception:
        return None


def _detect_speech_intervals_energy(
    audio_16k: np.ndarray,
    sr_16k: int,
    threshold_db: float = -35.0,
    min_speech_ms: int = 250,
    min_silence_ms: int = 250,
) -> list[tuple[float, float]]:
    """Lightweight RMS energy VAD fallback (only enabled when allow_energy_vad_fallback=True)."""
    frame_len = max(1, int(0.02 * sr_16k))
    n_frames = len(audio_16k) // frame_len
    if n_frames == 0:
        return []
    frames = audio_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    active = db >= threshold_db

    # Close short silent gaps inside words/sentences.
    max_gap_frames = max(1, int(round(min_silence_ms / 20.0)))
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) <= max_gap_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    intervals: list[tuple[float, float]] = []
    min_frames = max(1, int(round(min_speech_ms / 20.0)))
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) >= min_frames:
                intervals.append((i * 0.02, j * 0.02))
            i = j
        else:
            i += 1
    return intervals


def detect_speech_intervals(
    audio_16k: np.ndarray,
    sr_16k: int,
    filter_cfg: dict[str, Any],
    log: Any,
    cached_silero: tuple[Any, Any, str] | None = None,
) -> tuple[list[tuple[float, float]], str]:
    """Return list of (start_sec, end_sec) speech segments and VAD engine name used."""
    threshold = float(filter_cfg.get("vad_threshold", 0.5))
    allow_energy = bool(filter_cfg.get("allow_energy_vad_fallback", False))

    if cached_silero is not None:
        import torch  # type: ignore[import-not-found]

        model, get_speech_timestamps, engine_name = cached_silero
        wav_tensor = torch.from_numpy(audio_16k.astype(np.float32))
        stamps = get_speech_timestamps(
            wav_tensor,
            model,
            threshold=threshold,
            sampling_rate=sr_16k,
            min_speech_duration_ms=250,
            min_silence_duration_ms=250,
        )
        intervals = [(s["start"] / float(sr_16k), s["end"] / float(sr_16k)) for s in stamps]
        return intervals, engine_name

    if allow_energy:
        log.warning("Silero VAD unavailable; using RMS energy VAD fallback (allow_energy_vad_fallback=True).")
        min_rms_db = float(filter_cfg.get("min_rms_db", -38.0))
        return _detect_speech_intervals_energy(
            audio_16k,
            sr_16k,
            threshold_db=min_rms_db - 2.0,
        ), "energy_fallback"

    raise RuntimeError(
        "Silero VAD is unavailable. Install with 'pip install silero-vad' "
        "(or set dataset_filter.allow_energy_vad_fallback: true for testing)."
    )


def _find_lowest_energy_split(audio: np.ndarray, sr: int, start_idx: int, end_idx: int) -> int:
    """Find quietest 20ms frame between start_idx and end_idx for natural speech cuts."""
    win = max(1, int(0.02 * sr))
    region = audio[start_idx:end_idx]
    if region.size <= win * 2:
        return (start_idx + end_idx) // 2
    n_frames = region.size // win
    frames = region[: n_frames * win].reshape(n_frames, win)
    energies = np.mean(frames.astype(np.float64) ** 2, axis=1)
    min_frame = int(np.argmin(energies))
    return start_idx + min_frame * win + win // 2


def _group_and_split_intervals(
    speech_intervals: list[tuple[float, float]],
    audio_hi: np.ndarray,
    sr_hi: int,
    min_sec: float,
    max_sec: float,
    pad_ms: float,
) -> list[tuple[float, float, float]]:
    """
    Convert raw VAD speech intervals into padded chunks targeting [min_sec, max_sec].
    Returns list of (start_sec, end_sec, speech_ratio).
    """
    total_dur = len(audio_hi) / float(sr_hi)
    if total_dur <= 0.0 or not speech_intervals:
        return []

    def _speech_overlap_ratio(a: float, b: float) -> float:
        dur = max(1e-6, b - a)
        ov = 0.0
        for s, e in speech_intervals:
            lo = max(a, s)
            hi = min(b, e)
            if hi > lo:
                ov += hi - lo
        return min(1.0, ov / dur)

    pad_sec = max(0.0, pad_ms / 1000.0)
    merged: list[tuple[float, float]] = []
    cur_s, cur_e = speech_intervals[0]
    for s, e in speech_intervals[1:]:
        # Merge adjacent intervals if combined span fits cleanly within max_sec.
        if (e - cur_s) <= max_sec and (s - cur_e) <= 1.2:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    # Split any chunk longer than max_sec at lowest-energy valley inside [0.5*max_sec, max_sec-0.2].
    chunks: list[tuple[float, float, float]] = []
    for s, e in merged:
        c_start = max(0.0, s - pad_sec)
        c_end = min(total_dur, e + pad_sec)
        while (c_end - c_start) > max_sec:
            lo_idx = int(round((c_start + max(min_sec, max_sec * 0.5)) * sr_hi))
            hi_idx = int(round((c_start + max_sec - 0.15) * sr_hi))
            hi_idx = min(len(audio_hi), max(lo_idx + 1, hi_idx))
            split_idx = _find_lowest_energy_split(audio_hi, sr_hi, lo_idx, hi_idx)
            split_sec = split_idx / float(sr_hi)
            if split_sec <= c_start + 0.5:
                split_sec = c_start + max_sec
            chunks.append((c_start, split_sec, _speech_overlap_ratio(c_start, split_sec)))
            c_start = split_sec
        if (c_end - c_start) >= min_sec:
            chunks.append((c_start, c_end, _speech_overlap_ratio(c_start, c_end)))

    return chunks


def _classify_clip(
    metrics: dict[str, float | int],
    speech_ratio: float,
    filter_cfg: dict[str, Any],
) -> tuple[str, list[str]]:
    """Return ('clean', []) or ('review', [reason_codes...])."""
    reasons: list[str] = []
    if float(metrics["clipping_ratio"]) > float(filter_cfg.get("max_clipping_ratio", 0.001)):
        reasons.append("clipping_detected")
    elif int(metrics["max_consecutive_clips"]) > int(filter_cfg.get("max_consecutive_clips", 6)):
        reasons.append("clipping_burst")

    if float(metrics["peak_db"]) > float(filter_cfg.get("max_peak_db", -0.1)):
        reasons.append("peak_too_hot")
    if float(metrics["rms_db"]) < float(filter_cfg.get("min_rms_db", -38.0)):
        reasons.append("too_quiet")
    if float(metrics["snr_db"]) < float(filter_cfg.get("min_snr_db", 12.0)):
        reasons.append("low_snr")
    if speech_ratio < float(filter_cfg.get("min_speech_ratio", 0.55)):
        reasons.append("low_speech_ratio")
    if float(metrics["dc_offset"]) > float(filter_cfg.get("max_dc_offset", 0.05)):
        reasons.append("dc_offset")

    if reasons:
        return "review", reasons
    return "clean", []


def _write_metadata_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in METADATA_COLUMNS})


def split_and_filter_vocals(
    char_id: str,
    vocal_files: list[Path],
    dataset_dir: Path,
    review_dir: Path,
    target_sr: int,
    filter_cfg: dict[str, Any],
    log: Any,
    cached_silero: tuple[Any, Any, str] | None = None,
) -> dict[str, Any]:
    """Slice separated vocal WAVs into clean dataset/ and suspect dataset_review/ folders."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    min_sec = float(filter_cfg.get("min_clip_sec", 3.0))
    max_sec = float(filter_cfg.get("max_clip_sec", 10.0))
    pad_ms = float(filter_cfg.get("pad_ms", 120))

    clean_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    clean_total_sec = 0.0
    review_total_sec = 0.0
    vad_engine_used = "none"

    for vpath in vocal_files:
        audio_hi, sr_hi = load_audio(vpath, target_sr=target_sr, mono=True)
        if audio_hi.size == 0:
            continue
        audio_16k = resample_audio(audio_hi, sr_hi, 16000) if sr_hi != 16000 else audio_hi
        intervals, vad_engine_used = detect_speech_intervals(
            audio_16k,
            16000,
            filter_cfg,
            log,
            cached_silero=cached_silero,
        )
        chunks = _group_and_split_intervals(
            intervals,
            audio_hi,
            sr_hi,
            min_sec=min_sec,
            max_sec=max_sec,
            pad_ms=pad_ms,
        )
        for idx, (s_sec, e_sec, speech_ratio) in enumerate(chunks, start=1):
            s_idx = max(0, int(round(s_sec * sr_hi)))
            e_idx = min(len(audio_hi), int(round(e_sec * sr_hi)))
            clip = audio_hi[s_idx:e_idx]
            if clip.size == 0:
                continue

            metrics = compute_audio_metrics(clip, sr_hi)
            status, reasons = _classify_clip(metrics, speech_ratio, filter_cfg)
            clip_name = f"{char_id}_{vpath.stem}_{idx:04d}.wav"

            if status == "clean":
                out_path = dataset_dir / clip_name
                clean_total_sec += float(metrics["duration_sec"])
            else:
                out_path = review_dir / clip_name
                review_total_sec += float(metrics["duration_sec"])

            save_wav(out_path, clip, sr_hi, subtype="PCM_16")
            row = {
                "file": clip_name,
                "character": char_id,
                "source_file": vpath.name,
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "duration_sec": round(float(metrics["duration_sec"]), 3),
                "sample_rate": sr_hi,
                "peak_db": metrics["peak_db"],
                "rms_db": metrics["rms_db"],
                "clipping_ratio": metrics["clipping_ratio"],
                "snr_db": metrics["snr_db"],
                "speech_ratio": round(speech_ratio, 4),
                "status": status,
                "reason": ";".join(reasons),
            }
            if status == "clean":
                clean_rows.append(row)
            else:
                review_rows.append(row)

    _write_metadata_csv(dataset_dir / "metadata.csv", clean_rows)
    _write_metadata_csv(review_dir / "review_metadata.csv", review_rows)
    return {
        "clean_clips": len(clean_rows),
        "review_clips": len(review_rows),
        "clean_minutes": round(clean_total_sec / 60.0, 3),
        "review_minutes": round(review_total_sec / 60.0, 3),
        "vad_engine": vad_engine_used,
    }


def run_clean_and_split(
    cfg: dict[str, Any],
    project_root: Path,
    state: PipelineState,
    characters: list[str],
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "strict-auto",
) -> dict[str, Any]:
    """Run Stage 2: vocal separation + Silero VAD slicing/filtering per character."""
    log = get_logger(STAGE_NAME)
    dirs = resolve_project_directories(cfg, project_root)
    proj_cfg = cfg.get("project", {})
    target_sr = int(proj_cfg.get("sample_rate_dataset", 40000))
    sep_cfg = cfg.get("separation", {})
    filter_cfg = cfg.get("dataset_filter", {})
    dev_info = detect_device(
        prefer_cuda=str(proj_cfg.get("device", "auto")) != "cpu",
        gpu_id=int(proj_cfg.get("gpu_id", 0)),
    )
    device = str(dev_info["device"])

    log.info(
        "Stage 2/5 [clean_and_split] started | device=%s | target_sr=%d | sep_engine=%s | dry_run=%s",
        device,
        target_sr,
        sep_cfg.get("engine", "auto"),
        dry_run,
    )

    cached_silero: tuple[Any, Any, str] | None = None
    if not dry_run:
        cached_silero = _load_silero_vad_detector()
        if cached_silero is not None:
            log.info("Loaded Silero VAD backend: %s", cached_silero[2])

    uvr5_state: dict[str, Any] = {"disabled": False, "reason": None}
    results: dict[str, Any] = {}
    for char_id in characters:
        raw_dir = dirs["raw_downloads"] / char_id
        sep_dir = dirs["separated"] / char_id
        ds_dir = dirs["dataset"] / char_id
        rev_dir = dirs["dataset_review"] / char_id
        for d in (sep_dir, ds_dir, rev_dir):
            d.mkdir(parents=True, exist_ok=True)

        try:
            raw_files = sorted(p for p in raw_dir.glob("*.wav") if p.is_file())
            existing_vocals = sorted(p for p in sep_dir.glob("*.wav") if p.is_file())
            clean_count, clean_sec = sum_wav_durations(ds_dir, "*.wav")

            if resume and state.is_character_done(STAGE_NAME, char_id) and clean_count > 0:
                log.info(
                    "[%s] Skipped (resume): already has %d clean clips (%.2f min).",
                    char_id,
                    clean_count,
                    clean_sec / 60.0,
                )
                results[char_id] = {
                    "status": "skipped_resume",
                    "clean_clips": clean_count,
                    "clean_minutes": round(clean_sec / 60.0, 2),
                }
                continue

            if dry_run:
                log.info(
                    "[%s] DRY-RUN: raw_files=%d, existing_vocals=%d, existing_clean=%d (%.2f min); "
                    "would separate (%s) and split via Silero VAD into %dHz mono (%.1f-%.1fs).",
                    char_id,
                    len(raw_files),
                    len(existing_vocals),
                    clean_count,
                    clean_sec / 60.0,
                    sep_cfg.get("engine", "auto"),
                    target_sr,
                    float(filter_cfg.get("min_clip_sec", 3.0)),
                    float(filter_cfg.get("max_clip_sec", 10.0)),
                )
                results[char_id] = {"status": "dry_run", "raw_files": len(raw_files), "clean_clips": clean_count}
                continue

            # Step 2A: Vocal separation
            engines_used: set[str] = set()
            for rfile in raw_files:
                out_vocal = sep_dir / f"{rfile.stem}_vocals.wav"
                if resume and out_vocal.is_file() and out_vocal.stat().st_size > 0:
                    log.debug("[%s] Skipping already separated: %s", char_id, rfile.name)
                    continue
                eng = separate_vocal_file(
                    rfile, out_vocal, sep_cfg, device, log, uvr5_state=uvr5_state
                )
                engines_used.add(eng)

            vocal_files = sorted(p for p in sep_dir.glob("*.wav") if p.is_file())
            if not vocal_files:
                log.warning("[%s] No vocal files available in %s; skipping VAD split.", char_id, sep_dir)
                state.mark_character(STAGE_NAME, char_id, "no_data", metrics={"clean_minutes": 0.0})
                results[char_id] = {"status": "no_data", "clean_minutes": 0.0}
                continue

            # Step 2B: VAD split & quality routing
            split_metrics = split_and_filter_vocals(
                char_id=char_id,
                vocal_files=vocal_files,
                dataset_dir=ds_dir,
                review_dir=rev_dir,
                target_sr=target_sr,
                filter_cfg=filter_cfg,
                log=log,
                cached_silero=cached_silero,
            )
            split_metrics["separation_engines"] = sorted(engines_used)
            status = "completed" if split_metrics["clean_clips"] > 0 else "needs_review"
            state.mark_character(STAGE_NAME, char_id, status, metrics=split_metrics)
            log.info(
                "[%s] Dataset built: clean=%d clips (%.2f min), review=%d clips (%.2f min), vad=%s",
                char_id,
                split_metrics["clean_clips"],
                split_metrics["clean_minutes"],
                split_metrics["review_clips"],
                split_metrics["review_minutes"],
                split_metrics["vad_engine"],
            )
            results[char_id] = {"status": status, **split_metrics}

        except Exception as exc:
            log.error("[%s] Stage %s failed gracefully: %s", char_id, STAGE_NAME, exc)
            if not dry_run:
                state.mark_character(STAGE_NAME, char_id, "failed", error=str(exc))
            results[char_id] = {"status": "failed", "error": str(exc)}

    return results
