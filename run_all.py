#!/usr/bin/env python3
"""
Single CLI entrypoint for the local GPU AI Film RVC Voice Pipeline.

Usage:
    python run_all.py --config config.yaml --script timeline/shots.csv \
        --output outputs/mix/film_dialogue.wav --resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.config import (
    ensure_project_directories,
    load_config,
    load_shots_csv,
    parse_character_filter,
    write_sample_shots_csv,
)
from pipeline.stages.clean_and_split import run_clean_and_split
from pipeline.stages.convert_lines import run_convert_lines
from pipeline.stages.ensure_model import run_ensure_model
from pipeline.stages.export_final import run_export_final
from pipeline.stages.search_and_fetch import run_search_and_fetch
from pipeline.state import STAGE_NAMES, PipelineState
from pipeline.utils import check_binary, detect_device, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_all.py",
        description="Local GPU AI Film Voice Pipeline (fetch -> separate/VAD -> RVC model -> convert -> master mix).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (auto-generated with 6 default characters if missing).",
    )
    parser.add_argument(
        "--script",
        default="timeline/shots.csv",
        help="Path to timeline shots CSV.",
    )
    parser.add_argument(
        "--output",
        default="outputs/mix/film_dialogue.wav",
        help="Output path for final -16 LUFS master dialogue WAV.",
    )
    parser.add_argument(
        "--state",
        default="state.json",
        help="Path to state JSON used for --resume.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed characters/shots recorded in state.json.",
    )
    parser.add_argument(
        "--character",
        nargs="+",
        default=None,
        help="Filter one or more characters (e.g. --character domixi nhism or --character domixi,nhism).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions across stages without downloading, training, or writing final audio.",
    )
    parser.add_argument(
        "--mode",
        choices=["strict-auto", "bootstrap"],
        default="strict-auto",
        help="strict-auto requires real RVC models; bootstrap allows passthrough VO preview and generates helper checklists.",
    )
    parser.add_argument(
        "--stages",
        default=None,
        help=f"Optional comma-separated subset of stages: {','.join(STAGE_NAMES)}",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity level.",
    )
    return parser.parse_args(argv)


def _parse_stages(raw: str | None) -> list[str]:
    if not raw:
        return list(STAGE_NAMES)
    requested = [s.strip() for s in raw.split(",") if s.strip()]
    invalid = [s for s in requested if s not in STAGE_NAMES]
    if invalid:
        raise ValueError(
            f"Invalid stage name(s): {', '.join(invalid)}. Valid stages: {', '.join(STAGE_NAMES)}"
        )
    # Keep canonical pipeline execution order.
    return [s for s in STAGE_NAMES if s in requested]


def _resolve_relative(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()

    try:
        cfg, project_root, config_created = load_config(config_path)
        selected_stages = _parse_stages(args.stages)
        characters = parse_character_filter(args.character, cfg)
    except Exception as exc:
        print(f"FATAL CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    log_file = None if args.dry_run else (project_root / "outputs" / "pipeline.log")
    log = setup_logging(log_level=args.log_level, log_file=log_file)

    ensure_project_directories(cfg, project_root, characters=list(cfg.get("characters", {}).keys()))

    script_path = _resolve_relative(args.script, project_root)
    output_path = _resolve_relative(args.output, project_root)
    state_path = _resolve_relative(args.state, project_root)

    if config_created:
        log.info("Auto-generated default config with 6 characters: %s", config_path)

    if not script_path.exists():
        if args.mode == "bootstrap":
            write_sample_shots_csv(script_path)
            log.info("Bootstrap mode created sample timeline CSV: %s", script_path)
        elif not args.dry_run and ("convert_lines" in selected_stages or "export_final" in selected_stages):
            log.error("Timeline CSV not found: %s (create it or run with --mode bootstrap).", script_path)
            return 2

    shots: list[dict] = []
    if script_path.exists():
        try:
            shots = load_shots_csv(script_path, cfg)
        except Exception as exc:
            log.error("Invalid timeline CSV (%s): %s", script_path, exc)
            return 2

    dev_info = detect_device(
        prefer_cuda=str(cfg.get("project", {}).get("device", "auto")) != "cpu",
        gpu_id=int(cfg.get("project", {}).get("gpu_id", 0)),
    )
    ffmpeg_ok = bool(check_binary("ffmpeg"))

    log.info("=" * 72)
    log.info("AI Film RVC Voice Pipeline")
    log.info("  Python   : %s", sys.version.split()[0])
    log.info(
        "  Device   : %s (CUDA=%s, GPU=%s, VRAM=%s GB, PyTorch=%s)",
        dev_info["device"],
        dev_info["cuda_available"],
        dev_info["gpu_name"] or "n/a",
        dev_info["vram_gb"] if dev_info["vram_gb"] is not None else "n/a",
        dev_info["torch_version"] or "not-installed",
    )
    log.info("  FFmpeg   : %s", "found" if ffmpeg_ok else "MISSING")
    log.info("  Mode     : %s | Resume=%s | Dry-run=%s", args.mode, args.resume, args.dry_run)
    log.info("  Config   : %s", config_path)
    log.info("  Script   : %s (%d shots)", script_path, len(shots))
    log.info("  Output   : %s", output_path)
    log.info("  Chars    : %s", ", ".join(characters))
    log.info("  Stages   : %s", " -> ".join(selected_stages))
    log.info("=" * 72)

    if not ffmpeg_ok:
        log.warning("ffmpeg not found on PATH. Install ffmpeg for audio slicing and two-pass loudnorm.")
    if not dev_info["cuda_available"]:
        log.warning(
            "CUDA GPU is not active in PyTorch. Check 'nvidia-smi' and install matching CUDA PyTorch wheel (see README.md)."
        )

    state = PipelineState(state_path=state_path, config_path=str(config_path), mode=args.mode)

    stage_runners = {
        "search_and_fetch": lambda: run_search_and_fetch(
            cfg, project_root, state, characters, args.resume, args.dry_run, args.mode
        ),
        "clean_and_split": lambda: run_clean_and_split(
            cfg, project_root, state, characters, args.resume, args.dry_run, args.mode
        ),
        "ensure_model": lambda: run_ensure_model(
            cfg, project_root, state, characters, args.resume, args.dry_run, args.mode
        ),
        "convert_lines": lambda: run_convert_lines(
            cfg, project_root, state, shots, characters, args.resume, args.dry_run, args.mode
        ),
        "export_final": lambda: run_export_final(
            cfg, project_root, state, shots, output_path, characters, args.resume, args.dry_run, args.mode
        ),
    }

    for stage_name in selected_stages:
        stage_runners[stage_name]()

    if not args.dry_run:
        state.save()

    print(state.format_summary(characters=characters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
