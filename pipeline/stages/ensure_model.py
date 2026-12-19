"""Stage 3: Verify existing RVC model or train locally on GPU when clean dataset meets threshold."""

from __future__ import annotations

import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

from pipeline.config import resolve_character_model_files, resolve_project_directories
from pipeline.state import PipelineState
from pipeline.utils import (
    detect_device,
    get_logger,
    run_subprocess,
    sum_wav_durations,
)

STAGE_NAME = "ensure_model"


def _write_training_checklist(
    model_dir: Path,
    char_id: str,
    clean_min: float,
    required_min: float,
    review_count: int,
    dataset_dir: Path,
    review_dir: Path,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    text = (
        f"CHARACTER: {char_id}\n"
        f"STATUS: needs_data\n"
        f"CLEAN DATASET: {clean_min:.2f} min / {required_min:.2f} min required\n"
        f"FILES IN REVIEW: {review_count}\n\n"
        "NEXT STEPS:\n"
        f"1. Review flagged audio files in: {review_dir}\n"
        f"   (inspect review_metadata.csv and move acceptable clips into {dataset_dir})\n"
        "2. Or add more YouTube queries in config.yaml and re-run with --resume.\n"
        f"3. Or drop a pre-trained RVC model (.pth + .index) into: {model_dir}\n"
    )
    (model_dir / "TRAINING_STATUS.txt").write_text(text, encoding="utf-8")


def _build_training_command(
    backend: str,
    char_id: str,
    dataset_dir: Path,
    model_dir: Path,
    rvc_cfg: dict[str, Any],
    device_info: dict[str, Any],
) -> list[str]:
    """Construct local GPU training command for applio, rvc_webui, or custom_cmd."""
    epochs = int(rvc_cfg.get("epochs", 200))
    batch_size = int(rvc_cfg.get("batch_size", 8))
    save_every = int(rvc_cfg.get("save_every_epoch", 25))
    sr = int(rvc_cfg.get("sample_rate", 40000))
    f0_method = str(rvc_cfg.get("f0_method", "rmvpe"))
    repo_dir_str = str(rvc_cfg.get("repo_dir") or "").strip()
    custom_cmd = rvc_cfg.get("custom_train_cmd")

    if backend == "custom_cmd":
        if not custom_cmd:
            raise RuntimeError("rvc.trainer_backend='custom_cmd' requires rvc.custom_train_cmd to be set.")
        formatted = str(custom_cmd).format(
            character=char_id,
            dataset_dir=str(dataset_dir),
            model_dir=str(model_dir),
            epochs=epochs,
            batch_size=batch_size,
            save_every=save_every,
            sample_rate=sr,
            f0_method=f0_method,
            device=device_info["device"],
        )
        return shlex.split(formatted)

    if not repo_dir_str:
        raise RuntimeError(
            f"rvc.repo_dir is empty for trainer_backend='{backend}'. "
            "Set rvc.repo_dir in config.yaml to your local Applio or RVC-WebUI folder, "
            "or switch to trainer_backend='custom_cmd', or place a pre-trained .pth/.index in models/<character>/."
        )

    repo_dir = Path(repo_dir_str)
    if not repo_dir.exists():
        raise RuntimeError(f"Configured rvc.repo_dir does not exist: {repo_dir}")

    if backend == "applio":
        core_py = repo_dir / "core.py"
        if not core_py.is_file():
            raise RuntimeError(f"Applio entrypoint not found: {core_py}")
        return [
            sys.executable,
            str(core_py),
            "train",
            "--model-name",
            char_id,
            "--sample-rate",
            str(sr),
            "--total-epoch",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--save-every-epoch",
            str(save_every),
            "--save-only-latest",
            "--save-every-weights",
            "--checkpointing",
            "--gpu",
            "0" if device_info["cuda_available"] else "-",
        ]

    if backend == "rvc_webui":
        train_py = repo_dir / "infer" / "modules" / "train" / "train.py"
        if not train_py.is_file():
            raise RuntimeError(f"RVC-WebUI train script not found: {train_py}")
        return [
            sys.executable,
            str(train_py),
            "-se",
            str(save_every),
            "-te",
            str(epochs),
            "-pg",
            str(repo_dir / "assets" / "pretrained_v2" / f"f0G{sr // 1000}k.pth"),
            "-pd",
            str(repo_dir / "assets" / "pretrained_v2" / f"f0D{sr // 1000}k.pth"),
            "-g",
            "0" if device_info["cuda_available"] else "",
            "-bs",
            str(batch_size),
            "-e",
            char_id,
            "-sr",
            f"{sr // 1000}k",
            "-sw",
            "1",
            "-v",
            "v2",
            "-f0",
            "1",
            "-l",
            "1",
            "-c",
            "0",
        ]

    raise RuntimeError(f"Unsupported rvc.trainer_backend: '{backend}'. Expected applio | rvc_webui | custom_cmd.")


def _collect_trained_artifacts(repo_dir: Path | None, char_id: str, model_dir: Path) -> tuple[Path | None, Path | None]:
    """Locate newly trained .pth and .index files and copy them into models/{char_id}/."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if repo_dir is None or not repo_dir.exists():
        return None, None

    char_logs_dir = repo_dir / "logs" / char_id

    def _is_inference_weight(path: Path) -> bool:
        name = path.name
        if "pretrained" in str(path).lower():
            return False
        if name.startswith(("G_", "D_")):
            return False
        return path.is_file() and path.stat().st_size > 0

    pth_candidates: list[Path] = []
    if char_logs_dir.exists():
        pth_candidates = sorted(
            (p for p in char_logs_dir.rglob("*.pth") if _is_inference_weight(p)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not pth_candidates:
        pth_candidates = sorted(
            (p for p in repo_dir.rglob(f"*{char_id}*.pth") if _is_inference_weight(p)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    idx_candidates: list[Path] = []
    if char_logs_dir.exists():
        idx_candidates = sorted(
            (p for p in char_logs_dir.rglob("*.index") if p.is_file() and p.stat().st_size > 0),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not idx_candidates:
        idx_candidates = sorted(
            (p for p in repo_dir.rglob(f"*{char_id}*.index") if p.is_file() and p.stat().st_size > 0),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    dst_pth: Path | None = None
    dst_idx: Path | None = None
    if pth_candidates:
        dst_pth = model_dir / f"{char_id}.pth"
        shutil.copy2(pth_candidates[0], dst_pth)
    if idx_candidates:
        dst_idx = model_dir / f"{char_id}.index"
        shutil.copy2(idx_candidates[0], dst_idx)
    return dst_pth, dst_idx


def run_ensure_model(
    cfg: dict[str, Any],
    project_root: Path,
    state: PipelineState,
    characters: list[str],
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "strict-auto",
) -> dict[str, Any]:
    """Run Stage 3: check for existing RVC model or train if clean dataset >= threshold."""
    log = get_logger(STAGE_NAME)
    dirs = resolve_project_directories(cfg, project_root)
    proj_cfg = cfg.get("project", {})
    rvc_cfg = cfg.get("rvc", {})
    backend = str(rvc_cfg.get("trainer_backend") or "applio").lower()
    dev_info = detect_device(
        prefer_cuda=str(proj_cfg.get("device", "auto")) != "cpu",
        gpu_id=int(proj_cfg.get("gpu_id", 0)),
    )

    log.info(
        "Stage 3/5 [ensure_model] started | backend=%s | device=%s | cuda=%s | dry_run=%s",
        backend,
        dev_info["device"],
        dev_info["cuda_available"],
        dry_run,
    )

    results: dict[str, Any] = {}
    for char_id in characters:
        char_cfg = cfg.get("characters", {}).get(char_id, {})
        required_min = float(char_cfg.get("min_clean_minutes", 5.0))
        ds_dir = dirs["dataset"] / char_id
        rev_dir = dirs["dataset_review"] / char_id

        try:
            pth_path, idx_path, model_dir = resolve_character_model_files(cfg, project_root, char_id)
            model_dir.mkdir(parents=True, exist_ok=True)

            if pth_path is not None and pth_path.is_file() and pth_path.stat().st_size > 0:
                log.info(
                    "[%s] Found existing RVC model: pth=%s | index=%s",
                    char_id,
                    pth_path,
                    idx_path if idx_path else "none",
                )
                if not dry_run:
                    state.mark_character(
                        STAGE_NAME,
                        char_id,
                        "completed",
                        metrics={
                            "source": "existing",
                            "model_pth": str(pth_path),
                            "model_index": str(idx_path) if idx_path else None,
                        },
                    )
                results[char_id] = {
                    "status": "completed",
                    "source": "existing",
                    "model_pth": str(pth_path),
                    "model_index": str(idx_path) if idx_path else None,
                }
                continue

            # Scan dataset directly so manual curation from dataset_review/ is recognized immediately.
            clean_count, clean_sec = sum_wav_durations(ds_dir, "*.wav")
            clean_min = clean_sec / 60.0
            review_count, review_sec = sum_wav_durations(rev_dir, "*.wav")

            if clean_min < required_min:
                log.warning(
                    "[%s] MODEL MISSING & INSUFFICIENT CLEAN DATA: %.2f min < required %.2f min "
                    "(%d clean clips, %d waiting in dataset_review/%s). "
                    "Review flagged clips or fetch more speech before training.",
                    char_id,
                    clean_min,
                    required_min,
                    clean_count,
                    review_count,
                    char_id,
                )
                if not dry_run:
                    if mode == "bootstrap":
                        _write_training_checklist(
                            model_dir, char_id, clean_min, required_min, review_count, ds_dir, rev_dir
                        )
                    state.mark_character(
                        STAGE_NAME,
                        char_id,
                        "needs_data",
                        metrics={
                            "clean_clips": clean_count,
                            "clean_minutes": round(clean_min, 3),
                            "required_minutes": required_min,
                            "review_clips": review_count,
                            "review_minutes": round(review_sec / 60.0, 3),
                        },
                        error=f"Insufficient clean dataset: {clean_min:.2f}m < {required_min:.2f}m",
                    )
                results[char_id] = {
                    "status": "needs_data",
                    "clean_minutes": round(clean_min, 3),
                    "required_minutes": required_min,
                }
                continue

            if not dev_info["cuda_available"]:
                log.warning(
                    "[%s] CUDA GPU not detected; RVC training on CPU will be very slow. "
                    "Verify nvidia-smi and install CUDA-enabled PyTorch.",
                    char_id,
                )

            if dry_run:
                log.info(
                    "[%s] DRY-RUN: clean dataset %.2f min >= %.2f min (%d clips). "
                    "Would train RVC model via backend='%s' -> %s",
                    char_id,
                    clean_min,
                    required_min,
                    clean_count,
                    backend,
                    model_dir,
                )
                results[char_id] = {
                    "status": "dry_run_train",
                    "clean_minutes": round(clean_min, 3),
                    "backend": backend,
                }
                continue

            cmd = _build_training_command(backend, char_id, ds_dir, model_dir, rvc_cfg, dev_info)
            repo_dir_str = str(rvc_cfg.get("repo_dir") or "").strip()
            repo_dir = Path(repo_dir_str) if repo_dir_str else None
            cwd = repo_dir if (repo_dir and repo_dir.exists()) else project_root

            log.info("[%s] Launching RVC training: %s", char_id, " ".join(cmd))
            if backend == "applio" and repo_dir is not None:
                # Applio Click CLI sequence: preprocess -> extract -> train -> index.
                core_py = str(repo_dir / "core.py")
                sr = str(int(rvc_cfg.get("sample_rate", 40000)))
                f0 = str(rvc_cfg.get("f0_method", "rmvpe"))
                gpu_arg = "0" if dev_info["cuda_available"] else "-"

                preprocess_cmd = [
                    sys.executable,
                    core_py,
                    "preprocess",
                    "--model-name",
                    char_id,
                    "--dataset-path",
                    str(ds_dir),
                    "--sample-rate",
                    sr,
                    "--cut-preprocess",
                    "Simple",
                ]
                log.info("[%s] Applio preprocess: %s", char_id, " ".join(preprocess_cmd))
                run_subprocess(preprocess_cmd, cwd=cwd, stream_output=True)

                extract_cmd = [
                    sys.executable,
                    core_py,
                    "extract",
                    "--model-name",
                    char_id,
                    "--f0-method",
                    f0,
                    "--sample-rate",
                    sr,
                    "--gpu",
                    gpu_arg,
                ]
                log.info("[%s] Applio extract: %s", char_id, " ".join(extract_cmd))
                run_subprocess(extract_cmd, cwd=cwd, stream_output=True)

                train_res = run_subprocess(cmd, cwd=cwd, stream_output=True)

                index_cmd = [
                    sys.executable,
                    core_py,
                    "index",
                    "--model-name",
                    char_id,
                    "--index-algorithm",
                    "Auto",
                ]
                log.info("[%s] Applio index: %s", char_id, " ".join(index_cmd))
                run_subprocess(index_cmd, cwd=cwd, stream_output=True)
            else:
                train_res = run_subprocess(cmd, cwd=cwd, stream_output=True)

            # Check model_dir first (custom_cmd may output directly there), else copy from repo_dir.
            pth_after, idx_after, _ = resolve_character_model_files(cfg, project_root, char_id)
            if pth_after is None:
                pth_after, idx_after = _collect_trained_artifacts(repo_dir, char_id, model_dir)

            if pth_after is None or not pth_after.is_file():
                diag_tail = (train_res.stdout or "")[-1000:].strip()
                extra = f"\nLast training output:\n{diag_tail}" if diag_tail else ""
                raise RuntimeError(
                    f"Training command finished for '{char_id}', but no .pth model was found in {model_dir}.{extra}"
                )

            state.mark_character(
                STAGE_NAME,
                char_id,
                "completed",
                metrics={
                    "source": f"trained:{backend}",
                    "model_pth": str(pth_after),
                    "model_index": str(idx_after) if idx_after else None,
                    "clean_minutes": round(clean_min, 3),
                },
            )
            log.info("[%s] RVC training completed: %s", char_id, pth_after)
            results[char_id] = {
                "status": "completed",
                "source": f"trained:{backend}",
                "model_pth": str(pth_after),
                "model_index": str(idx_after) if idx_after else None,
            }

        except Exception as exc:
            log.error("[%s] Stage %s failed gracefully: %s", char_id, STAGE_NAME, exc)
            if not dry_run:
                state.mark_character(STAGE_NAME, char_id, "failed", error=str(exc))
            results[char_id] = {"status": "failed", "error": str(exc)}

    return results
