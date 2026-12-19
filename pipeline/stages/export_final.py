"""Stage 5: Assemble pure dialogue master track on exact timeline, handle overlaps, normalize to -16 LUFS."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.config import resolve_project_directories
from pipeline.state import PipelineState
from pipeline.utils import (
    apply_fade,
    check_binary,
    get_logger,
    load_audio,
    measure_lufs_bs1770,
    probe_audio_duration,
    run_subprocess,
    save_wav,
    soft_limit,
)

STAGE_NAME = "export_final"


def _normalize_with_ffmpeg_two_pass(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    true_peak_db: float,
    lra: float,
    log: Any,
) -> np.ndarray | None:
    """Two-pass ffmpeg loudnorm normalization. Returns normalized array or None on failure."""
    ffmpeg = check_binary("ffmpeg")
    if not ffmpeg:
        return None
    if len(audio) < int(3.0 * sr):
        # ffmpeg loudnorm is less reliable on very short clips; use BS.1770 linear gain instead.
        return None

    with tempfile.TemporaryDirectory(prefix="loudnorm_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "in.wav"
        out_wav = tmp_dir / "out.wav"
        save_wav(in_wav, audio, sr, subtype="FLOAT")

        # Pass 1: measure
        p1 = run_subprocess(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(in_wav),
                "-af",
                f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}:print_format=json",
                "-f",
                "null",
                "-",
            ],
            check=False,
        )
        if p1.returncode != 0:
            return None

        # Extract JSON block from stderr.
        stderr = p1.stderr or ""
        start = stderr.rfind("{")
        end = stderr.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            stats = json.loads(stderr[start : end + 1])
            measured_i = float(stats["input_i"])
            if not math.isfinite(measured_i):
                return None
        except Exception:
            return None

        # Pass 2: linear loudnorm
        af = (
            f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true:print_format=summary"
        )
        p2 = run_subprocess(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_wav),
                "-af",
                af,
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_f32le",
                str(out_wav),
            ],
            check=False,
        )
        if p2.returncode != 0 or not out_wav.is_file():
            return None

        norm_audio, _ = load_audio(out_wav, target_sr=sr, mono=True)
        norm_audio = soft_limit(norm_audio, ceiling_db=true_peak_db)
        log.debug("Applied ffmpeg two-pass loudnorm (input_i=%s LUFS).", stats["input_i"])
        return norm_audio


def normalize_dialogue_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -16.0,
    true_peak_db: float = -1.0,
    lra: float = 11.0,
    use_ffmpeg_fallback: bool = True,
    log: Any = None,
) -> tuple[np.ndarray, float, float, str]:
    """
    Normalize dialogue master track to target_lufs with true-peak ceiling.
    Returns (normalized_audio, final_lufs, final_peak_db, method_used).
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or float(np.max(np.abs(arr))) <= 1e-8:
        return arr, -120.0, -120.0, "silent"

    has_pyloudnorm = False
    try:
        import pyloudnorm  # type: ignore[import-not-found] # noqa: F401

        has_pyloudnorm = True
    except Exception:
        has_pyloudnorm = False

    method = "bs1770_python"
    norm: np.ndarray | None = None

    if not has_pyloudnorm and use_ffmpeg_fallback and log is not None:
        norm = _normalize_with_ffmpeg_two_pass(arr, sr, target_lufs, true_peak_db, lra, log)
        if norm is not None:
            method = "ffmpeg_loudnorm_2pass"

    if norm is None:
        if has_pyloudnorm:
            method = "pyloudnorm"
        # Iterative linear gain + soft peak limiter (converges tightly around -16 LUFS).
        work = arr.copy()
        for _ in range(3):
            cur_lufs = measure_lufs_bs1770(work, sr)
            if cur_lufs <= -100.0:
                break
            delta_db = target_lufs - cur_lufs
            if abs(delta_db) < 0.1:
                break
            work = work * math.pow(10.0, delta_db / 20.0)
            work = soft_limit(work, ceiling_db=true_peak_db)
        norm = work

    # Guarantee final peak never exceeds ceiling.
    norm = soft_limit(norm, ceiling_db=true_peak_db)
    final_lufs = measure_lufs_bs1770(norm, sr)
    peak_lin = float(np.max(np.abs(norm)))
    final_peak_db = -120.0 if peak_lin <= 1e-12 else 20.0 * math.log10(peak_lin)
    return norm, round(final_lufs, 3), round(final_peak_db, 3), method


def _apply_overlap_duck(
    canvas: np.ndarray,
    sr: int,
    ov_start: int,
    ov_end: int,
    duck_db: float,
) -> None:
    """Attenuate existing audio inside [ov_start, ov_end) with smooth 20ms ramps."""
    if ov_end <= ov_start:
        return
    gain = math.pow(10.0, duck_db / 20.0)
    span = ov_end - ov_start
    env = np.full(span, gain, dtype=np.float64)
    ramp = min(int(round(0.02 * sr)), span // 2)
    if ramp > 0:
        env[:ramp] = np.linspace(1.0, gain, ramp, dtype=np.float64)
        env[-ramp:] = np.linspace(gain, 1.0, ramp, dtype=np.float64)
    canvas[ov_start:ov_end] *= env


def _apply_overlap_trim_prev(
    canvas: np.ndarray,
    sr: int,
    ov_start: int,
    ov_end: int,
    fade_ms: float,
) -> None:
    """Fade out and silence previously placed overlapping audio from ov_start onward."""
    if ov_end <= ov_start:
        return
    fade_len = min(int(round(sr * max(5.0, fade_ms) / 1000.0)), ov_end - ov_start)
    if fade_len > 0:
        curve = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float64))
        canvas[ov_start : ov_start + fade_len] *= curve
    if ov_start + fade_len < ov_end:
        canvas[ov_start + fade_len : ov_end] = 0.0


def run_export_final(
    cfg: dict[str, Any],
    project_root: Path,
    state: PipelineState,
    shots: list[dict[str, Any]],
    output_path: Path,
    characters: list[str] | None = None,
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "strict-auto",
) -> dict[str, Any]:
    """Assemble final dialogue master WAV (no BGM) aligned to timeline start_sec."""
    log = get_logger(STAGE_NAME)
    dirs = resolve_project_directories(cfg, project_root)
    lines_dir = dirs["outputs_lines"]
    exp_cfg = cfg.get("export", {})
    target_sr = int(exp_cfg.get("sample_rate", 48000))
    target_lufs = float(exp_cfg.get("target_lufs", -16.0))
    true_peak_db = float(exp_cfg.get("true_peak_db", -1.0))
    lra = float(exp_cfg.get("lra", 11.0))
    fade_ms = float(exp_cfg.get("fade_ms", 15.0))
    overlap_mode = str(exp_cfg.get("overlap_mode", "mix_safe")).lower()
    overlap_duck_db = float(exp_cfg.get("overlap_duck_db", -3.5))
    use_ffmpeg_fallback = bool(exp_cfg.get("use_ffmpeg_loudnorm_fallback", True))

    all_chars = set(cfg.get("characters", {}).keys())
    if characters is not None and set(characters) != all_chars:
        log.warning(
            "Character filter active (%s): export will only include selected characters.",
            ",".join(characters),
        )
        selected_shots = [s for s in shots if s["character"] in set(characters)]
    else:
        selected_shots = list(shots)

    ordered_shots = sorted(selected_shots, key=lambda s: (float(s["start_sec"]), s["shot_id"]))

    log.info(
        "Stage 5/5 [export_final] started | shots=%d | sr=%dHz | target=%.1f LUFS | overlap_mode=%s | dry_run=%s",
        len(ordered_shots),
        target_sr,
        target_lufs,
        overlap_mode,
        dry_run,
    )

    placed_items: list[dict[str, Any]] = []
    skipped_shots: list[str] = []

    for shot in ordered_shots:
        shot_id = shot["shot_id"]
        line_path = lines_dir / f"{shot_id}.wav"
        start_sec = max(0.0, float(shot["start_sec"]))

        if line_path.is_file() and line_path.stat().st_size > 0:
            dur = probe_audio_duration(line_path)
            placed_items.append(
                {
                    "shot_id": shot_id,
                    "character": shot["character"],
                    "path": line_path,
                    "start_sec": start_sec,
                    "duration_sec": dur,
                    "end_sec": start_sec + dur,
                }
            )
        elif dry_run:
            vo_cand = dirs["scenes_vo"] / shot["vo_file"]
            est_dur = probe_audio_duration(vo_cand) if vo_cand.is_file() else 0.0
            placed_items.append(
                {
                    "shot_id": shot_id,
                    "character": shot["character"],
                    "path": line_path,
                    "start_sec": start_sec,
                    "duration_sec": est_dur,
                    "end_sec": start_sec + est_dur,
                    "missing_in_dry_run": True,
                }
            )
        else:
            log.warning("[%s] Missing converted line WAV (%s); skipping in master mix.", shot_id, line_path)
            skipped_shots.append(shot_id)

    # Detect overlaps across ordered shots.
    overlaps: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    for item in placed_items:
        for prev in active:
            ov_start = max(prev["start_sec"], item["start_sec"])
            ov_end = min(prev["end_sec"], item["end_sec"])
            if ov_end > ov_start + 1e-4:
                overlaps.append(
                    {
                        "prev_shot": prev["shot_id"],
                        "next_shot": item["shot_id"],
                        "overlap_start_sec": round(ov_start, 4),
                        "overlap_end_sec": round(ov_end, 4),
                        "overlap_duration_sec": round(ov_end - ov_start, 4),
                        "handling_mode": overlap_mode,
                    }
                )
        active = [p for p in active if p["end_sec"] > item["start_sec"]]
        active.append(item)

    if dry_run:
        est_total = max((p["end_sec"] for p in placed_items), default=0.0)
        log.info(
            "DRY-RUN: would assemble %d shots (est duration=%.2fs, detected overlaps=%d) -> %s",
            len(placed_items),
            est_total,
            len(overlaps),
            output_path,
        )
        return {
            "status": "dry_run",
            "shots": len(placed_items),
            "estimated_duration_sec": round(est_total, 3),
            "overlap_count": len(overlaps),
            "output_file": str(output_path),
        }

    if not placed_items:
        msg = "No converted line WAV files found in outputs/lines/ to assemble."
        log.warning(msg)
        state.mark_export("no_data", summary={"skipped_shots": skipped_shots}, error=msg)
        return {"status": "no_data", "error": msg, "skipped_shots": skipped_shots}

    # Load all clips at target sample rate and compute exact canvas length.
    loaded_clips: list[tuple[dict[str, Any], np.ndarray, int, int]] = []
    max_end_sample = 0
    for item in placed_items:
        clip, _ = load_audio(item["path"], target_sr=target_sr, mono=True)
        if clip.size == 0:
            skipped_shots.append(item["shot_id"])
            continue
        clip_faded = apply_fade(clip, target_sr, fade_in_ms=fade_ms, fade_out_ms=fade_ms)
        start_sample = int(round(item["start_sec"] * target_sr))
        end_sample = start_sample + len(clip_faded)
        max_end_sample = max(max_end_sample, end_sample)
        loaded_clips.append((item, clip_faded, start_sample, end_sample))

    tail_pad = int(round(0.25 * target_sr))
    canvas = np.zeros(max_end_sample + tail_pad, dtype=np.float64)
    placed_spans: list[tuple[int, int, str]] = []

    for item, clip_faded, start_sample, end_sample in loaded_clips:
        # Handle any overlap against previously placed audio explicitly.
        for prev_s, prev_e, prev_id in placed_spans:
            ov_s = max(prev_s, start_sample)
            ov_e = min(prev_e, end_sample)
            if ov_e > ov_s:
                ov_sec = (ov_e - ov_s) / float(target_sr)
                log.info(
                    "Overlap handled (%s): %s <-> %s | %.2fs-%.2fs (%.2fs)",
                    overlap_mode,
                    prev_id,
                    item["shot_id"],
                    ov_s / float(target_sr),
                    ov_e / float(target_sr),
                    ov_sec,
                )
                if overlap_mode == "duck":
                    _apply_overlap_duck(canvas, target_sr, ov_s, ov_e, overlap_duck_db)
                elif overlap_mode == "trim_prev":
                    _apply_overlap_trim_prev(canvas, target_sr, ov_s, ov_e, fade_ms)
                # mix_safe sums cleanly and relies on post-mix soft peak limiting.

        canvas[start_sample:end_sample] += clip_faded
        placed_spans.append((start_sample, end_sample, item["shot_id"]))

    # Normalize pure dialogue master track to -16 LUFS (no background music mixed).
    master, final_lufs, final_peak_db, norm_method = normalize_dialogue_lufs(
        canvas,
        target_sr,
        target_lufs=target_lufs,
        true_peak_db=true_peak_db,
        lra=lra,
        use_ffmpeg_fallback=use_ffmpeg_fallback,
        log=log,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(output_path, master, target_sr, subtype=str(exp_cfg.get("subtype", "PCM_16")))

    overlap_report_path: Path | None = None
    if overlaps:
        overlap_report_path = output_path.parent / "overlap_report.json"
        overlap_report_path.write_text(
            json.dumps(
                {
                    "output_file": str(output_path),
                    "overlap_mode": overlap_mode,
                    "overlap_count": len(overlaps),
                    "overlaps": overlaps,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    summary = {
        "output_file": str(output_path),
        "sample_rate": target_sr,
        "channels": 1,
        "duration_sec": round(len(master) / float(target_sr), 3),
        "target_lufs": target_lufs,
        "measured_lufs": final_lufs,
        "peak_db": final_peak_db,
        "norm_method": norm_method,
        "overlap_mode": overlap_mode,
        "overlap_count": len(overlaps),
        "overlap_report": str(overlap_report_path) if overlap_report_path else None,
        "included_shots": len(loaded_clips),
        "skipped_shots": skipped_shots,
    }
    state.mark_export("completed", summary=summary)
    log.info(
        "Master dialogue exported: %s | dur=%.2fs | %.2f LUFS | peak=%.2f dBFS | method=%s | overlaps=%d",
        output_path,
        summary["duration_sec"],
        final_lufs,
        final_peak_db,
        norm_method,
        len(overlaps),
    )
    return {"status": "completed", **summary}
