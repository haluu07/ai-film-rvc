"""Stage 4: Convert original acting VO lines using per-character RVC models."""

from __future__ import annotations

import hashlib
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.config import resolve_character_model_files, resolve_project_directories
from pipeline.state import PipelineState
from pipeline.utils import (
    apply_gain_db,
    detect_device,
    file_fingerprint,
    get_logger,
    load_audio,
    run_subprocess,
    save_wav,
    soft_limit,
)

STAGE_NAME = "convert_lines"


def resolve_vo_path(vo_file: str, project_root: Path, scenes_vo_dir: Path) -> Path:
    """Resolve vo_file against literal path, project_root, and scenes_vo/."""
    raw = Path(vo_file)
    if raw.is_absolute():
        return raw
    cand_root = project_root / raw
    if cand_root.is_file():
        return cand_root
    cand_vo = scenes_vo_dir / raw
    if cand_vo.is_file():
        return cand_vo
    return cand_vo


def _compute_shot_fingerprint(
    vo_path: Path,
    model_pth: Path | None,
    model_idx: Path | None,
    params: dict[str, Any],
    mode: str,
) -> str:
    h = hashlib.sha256()
    h.update(file_fingerprint(vo_path).encode("ascii"))
    h.update((file_fingerprint(model_pth) if model_pth else "NO_PTH").encode("ascii"))
    h.update((file_fingerprint(model_idx) if model_idx else "NO_IDX").encode("ascii"))
    h.update(
        f"|{params['pitch']}|{params['index_rate']}|{params['rms_mix_rate']}|"
        f"{params['protect']}|{params['gain_db']}|{mode}".encode("ascii")
    )
    return h.hexdigest()[:16]


def _run_rvc_inference(
    backend: str,
    input_wav: Path,
    output_wav: Path,
    model_pth: Path,
    model_idx: Path | None,
    params: dict[str, Any],
    rvc_cfg: dict[str, Any],
    device_info: dict[str, Any],
    project_root: Path,
) -> None:
    """Run local RVC inference via configured backend."""
    f0_method = str(rvc_cfg.get("f0_method", "rmvpe"))
    repo_dir_str = str(rvc_cfg.get("repo_dir") or "").strip()
    custom_cmd = rvc_cfg.get("custom_infer_cmd")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    if backend == "rvc_python":
        try:
            from rvc_python.infer import RVCInference  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "rvc_python backend requested but 'rvc-python' is not installed. "
                "Install it in a Python 3.10/3.11 venv or configure infer_backend: applio|rvc_webui|custom_cmd."
            ) from exc

        rvc = RVCInference(device=device_info["device"])
        rvc.load_model(str(model_pth), index_path=str(model_idx) if model_idx else "")
        rvc.set_params(
            f0method=f0_method,
            f0up_key=int(params["pitch"]),
            index_rate=float(params["index_rate"]),
            rms_mix_rate=float(params["rms_mix_rate"]),
            protect=float(params["protect"]),
        )
        rvc.infer_file(str(input_wav), str(output_wav))
        return

    if backend == "custom_cmd":
        if not custom_cmd:
            raise RuntimeError("rvc.infer_backend='custom_cmd' requires rvc.custom_infer_cmd to be set.")
        formatted = str(custom_cmd).format(
            input=str(input_wav),
            output=str(output_wav),
            model_pth=str(model_pth),
            model_index=str(model_idx) if model_idx else "",
            pitch=int(params["pitch"]),
            index_rate=float(params["index_rate"]),
            rms_mix_rate=float(params["rms_mix_rate"]),
            protect=float(params["protect"]),
            f0_method=f0_method,
            device=device_info["device"],
        )
        run_subprocess(shlex.split(formatted), cwd=project_root)
        return

    if not repo_dir_str:
        raise RuntimeError(
            f"rvc.repo_dir is empty for infer_backend='{backend}'. "
            "Set rvc.repo_dir in config.yaml or switch to infer_backend='rvc_python' / 'custom_cmd'."
        )
    repo_dir = Path(repo_dir_str)
    if not repo_dir.exists():
        raise RuntimeError(f"Configured rvc.repo_dir does not exist: {repo_dir}")

    if backend == "applio":
        core_py = repo_dir / "core.py"
        if not core_py.is_file():
            raise RuntimeError(f"Applio entrypoint not found: {core_py}")
        cmd = [
            sys.executable,
            str(core_py),
            "infer",
            "--input-path",
            str(input_wav),
            "--output-path",
            str(output_wav),
            "--pth-path",
            str(model_pth),
            "--index-path",
            str(model_idx) if model_idx else "",
            "--pitch",
            str(int(params["pitch"])),
            "--index-rate",
            str(float(params["index_rate"])),
            "--volume-envelope",
            str(float(params["rms_mix_rate"])),
            "--protect",
            str(float(params["protect"])),
            "--f0-method",
            f0_method,
            "--export-format",
            "WAV",
        ]
        run_subprocess(cmd, cwd=repo_dir)
        return

    if backend == "rvc_webui":
        infer_cli = repo_dir / "tools" / "infer_cli.py"
        if not infer_cli.is_file():
            raise RuntimeError(f"RVC-WebUI infer CLI not found: {infer_cli}")
        cmd = [
            sys.executable,
            str(infer_cli),
            "--f0up_key",
            str(int(params["pitch"])),
            "--input_path",
            str(input_wav),
            "--index_path",
            str(model_idx) if model_idx else "",
            "--f0method",
            f0_method,
            "--opt_path",
            str(output_wav),
            "--model_name",
            str(model_pth.name),
            "--index_rate",
            str(float(params["index_rate"])),
            "--device",
            device_info["device"],
            "--rms_mix_rate",
            str(float(params["rms_mix_rate"])),
            "--protect",
            str(float(params["protect"])),
        ]
        run_subprocess(cmd, cwd=repo_dir)
        return

    raise RuntimeError(
        f"Unsupported rvc.infer_backend: '{backend}'. Expected rvc_python | applio | rvc_webui | custom_cmd."
    )


def _postprocess_line_audio(path: Path, gain_db: float, target_sr: int | None = None) -> None:
    """Validate generated WAV, optionally apply per-shot gain_db, and soft-limit safely."""
    audio, sr = load_audio(path, target_sr=target_sr, mono=True)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise RuntimeError(f"Converted audio is empty or contains invalid samples: {path}")
    if abs(gain_db) >= 1e-4:
        processed = apply_gain_db(audio, gain_db)
        processed = soft_limit(processed, ceiling_db=-0.5)
        save_wav(path, processed, sr, subtype="PCM_16")


def run_convert_lines(
    cfg: dict[str, Any],
    project_root: Path,
    state: PipelineState,
    shots: list[dict[str, Any]],
    characters: list[str],
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "strict-auto",
) -> dict[str, Any]:
    """Run Stage 4: convert each shot's acting VO into outputs/lines/{shot_id}.wav."""
    log = get_logger(STAGE_NAME)
    dirs = resolve_project_directories(cfg, project_root)
    scenes_vo_dir = dirs["scenes_vo"]
    lines_dir = dirs["outputs_lines"]
    lines_dir.mkdir(parents=True, exist_ok=True)

    proj_cfg = cfg.get("project", {})
    rvc_cfg = cfg.get("rvc", {})
    infer_backend = str(rvc_cfg.get("infer_backend") or "rvc_python").lower()
    allow_bootstrap_passthrough = bool(cfg.get("bootstrap", {}).get("allow_passthrough_vo", True))
    dev_info = detect_device(
        prefer_cuda=str(proj_cfg.get("device", "auto")) != "cpu",
        gpu_id=int(proj_cfg.get("gpu_id", 0)),
    )
    allowed_chars = set(characters)
    target_shots = [s for s in shots if s["character"] in allowed_chars]

    log.info(
        "Stage 4/5 [convert_lines] started | shots=%d (of %d) | backend=%s | device=%s | mode=%s | dry_run=%s",
        len(target_shots),
        len(shots),
        infer_backend,
        dev_info["device"],
        mode,
        dry_run,
    )

    results: dict[str, Any] = {}
    for shot in target_shots:
        shot_id = shot["shot_id"]
        char_id = shot["character"]
        vo_path = resolve_vo_path(shot["vo_file"], project_root, scenes_vo_dir)
        out_path = lines_dir / f"{shot_id}.wav"
        params = {
            "pitch": int(shot["pitch"]),
            "index_rate": float(shot["index_rate"]),
            "rms_mix_rate": float(shot["rms_mix_rate"]),
            "protect": float(shot["protect"]),
            "gain_db": float(shot["gain_db"]),
        }

        try:
            model_pth, model_idx, _ = resolve_character_model_files(cfg, project_root, char_id)
            fp = _compute_shot_fingerprint(vo_path, model_pth, model_idx, params, mode)

            if resume and state.is_shot_done(shot_id, fp, out_path):
                log.info("[%s] Skipped (resume): unchanged shot -> %s", shot_id, out_path.name)
                results[shot_id] = {"status": "skipped_resume", "output_file": str(out_path)}
                continue

            if not vo_path.is_file():
                msg = f"Original VO file missing: {vo_path}"
                if dry_run:
                    log.warning("[%s] DRY-RUN WARNING: %s (char=%s)", shot_id, msg, char_id)
                    results[shot_id] = {"status": "dry_run_missing_vo", "error": msg}
                    continue
                raise FileNotFoundError(msg)

            if dry_run:
                has_model = model_pth is not None and model_pth.is_file()
                log.info(
                    "[%s] DRY-RUN: char=%s | vo=%s | model=%s | pitch=%+d idx=%.2f rms=%.2f prot=%.2f gain=%+.1fdB -> %s",
                    shot_id,
                    char_id,
                    vo_path.name,
                    model_pth.name if has_model else "MISSING",
                    params["pitch"],
                    params["index_rate"],
                    params["rms_mix_rate"],
                    params["protect"],
                    params["gain_db"],
                    out_path.name,
                )
                results[shot_id] = {"status": "dry_run", "has_model": has_model}
                continue

            if model_pth is None or not model_pth.is_file():
                if mode == "bootstrap" and allow_bootstrap_passthrough:
                    log.warning(
                        "[%s] [BOOTSTRAP PASSTHROUGH] Model missing for '%s'; copying/gain-adjusting VO for timeline preview.",
                        shot_id,
                        char_id,
                    )
                    audio, sr = load_audio(vo_path, mono=True)
                    processed = apply_gain_db(audio, params["gain_db"])
                    processed = soft_limit(processed, ceiling_db=-0.5)
                    save_wav(out_path, processed, sr, subtype="PCM_16")
                    state.mark_shot(
                        shot_id,
                        "completed_bootstrap",
                        fingerprint=fp,
                        output_file=str(out_path),
                        character=char_id,
                    )
                    results[shot_id] = {"status": "completed_bootstrap", "output_file": str(out_path)}
                    continue
                raise RuntimeError(
                    f"RVC model (.pth) missing for character '{char_id}'. "
                    "Provide models/<character>/<character>.pth or train >= min_clean_minutes first."
                )

            _run_rvc_inference(
                backend=infer_backend,
                input_wav=vo_path,
                output_wav=out_path,
                model_pth=model_pth,
                model_idx=model_idx,
                params=params,
                rvc_cfg=rvc_cfg,
                device_info=dev_info,
                project_root=project_root,
            )
            if not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError(f"RVC inference did not create output file: {out_path}")

            _postprocess_line_audio(out_path, params["gain_db"])
            state.mark_shot(
                shot_id,
                "completed",
                fingerprint=fp,
                output_file=str(out_path),
                character=char_id,
            )
            log.info("[%s] Converted (%s) -> %s", shot_id, char_id, out_path)
            results[shot_id] = {"status": "completed", "output_file": str(out_path)}

        except Exception as exc:
            log.error("[%s] Shot conversion failed gracefully (char=%s): %s", shot_id, char_id, exc)
            if not dry_run:
                state.mark_shot(shot_id, "failed", error=str(exc), character=char_id)
            results[shot_id] = {"status": "failed", "error": str(exc)}

    return results
