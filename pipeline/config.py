"""Configuration schema, defaults, auto-generation, and timeline CSV loader."""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SHOT_COLUMNS = [
    "shot_id",
    "character",
    "vo_file",
    "start_sec",
    "pitch",
    "index_rate",
    "rms_mix_rate",
    "protect",
    "gain_db",
]

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "ai_film_rvc",
        "sample_rate_dataset": 40000,  # 40000 or 48000 (mono WAV for RVC)
        "sample_rate_export": 48000,
        "device": "auto",  # auto | cuda | cpu
        "gpu_id": 0,
        "paths": {
            "raw_downloads": "raw_downloads",
            "separated": "separated",
            "dataset": "dataset",
            "dataset_review": "dataset_review",
            "models": "models",
            "scenes_vo": "scenes_vo",
            "timeline": "timeline",
            "outputs_lines": "outputs/lines",
            "outputs_mix": "outputs/mix",
        },
    },
    "fetch": {
        "max_results_per_query": 6,
        "max_raw_minutes_per_character": 25,
        "min_video_duration_sec": 90,
        "max_video_duration_sec": 7200,
        "segment_sec": 180,
        "audio_format": "wav",
        "sleep_interval_sec": 2,
        "prefer_urls_only": True,
        "exclude_keywords": [
            "nhạc",
            "nhac",
            "nhạc nền",
            "bgm",
            "lofi",
            "chill",
            "playlist",
            "instrumental",
            "không lời",
            "beat",
            "soundtrack",
            "ost",
            "1 hour",
            "1 hours",
            "full album",
            "tuyển tập",
            "music",
            "song",
            "remix",
            "karaoke",
            "music video",
            "mv official",
            "nhạc chế",
            "cover",
            "nonstop",
            "edm",
            "beats",
            "rap battle",
            "cùng ae",
            "cung ae",
            "anh em refund",
            "ae refund",
            "team refund",
            "mixicorp",
            "mukbang",
            "irl",
            "y.e.p",
            "yep",
            "check var",
            "reuniting",
            "a journey with",
            "cùng độ mixi",
            "cung do mixi",
            "collab",
            "var khoa",
            "refund brothers",
        ],
        "cookies_from_browser": None,
        "yt_dlp_extra_args": [],
    },
    "separation": {
        "engine": "auto",  # auto (try uvr5, fallback demucs) | uvr5 | demucs
        "uvr5": {
            "backend": "audio_separator",  # audio_separator | custom_cmd
            "model_filename": "UVR-MDX-NET-Inst_HQ_3.onnx",
            "custom_cmd": None,
        },
        "demucs": {
            "model": "htdemucs",
            "shifts": 1,
            "overlap": 0.25,
            "segment": 7,
            "cpu_fallback_on_oom": True,
        },
    },
    "dataset_filter": {
        "vad_engine": "silero",  # silero
        "allow_energy_vad_fallback": False,
        "min_clip_sec": 3.0,
        "max_clip_sec": 10.0,
        "pad_ms": 120,
        "vad_threshold": 0.5,
        "min_speech_ratio": 0.55,
        "max_clipping_ratio": 0.001,
        "max_consecutive_clips": 6,
        "min_rms_db": -38.0,
        "max_peak_db": -0.1,
        "min_snr_db": 12.0,
        "max_dc_offset": 0.05,
    },
    "rvc": {
        "trainer_backend": "applio",  # applio | rvc_webui | custom_cmd
        "infer_backend": "rvc_python",  # rvc_python | applio | rvc_webui | custom_cmd
        "repo_dir": "",  # Đường dẫn thư mục Applio hoặc RVC-WebUI local
        "f0_method": "rmvpe",
        "sample_rate": 40000,
        "epochs": 200,
        "batch_size": 8,
        "save_every_epoch": 25,
        "custom_train_cmd": None,
        "custom_infer_cmd": None,
        "default_params": {
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
        },
    },
    "bootstrap": {
        "allow_passthrough_vo": True,
    },
    "export": {
        "sample_rate": 48000,
        "channels": 1,
        "subtype": "PCM_16",
        "target_lufs": -16.0,
        "true_peak_db": -1.0,
        "lra": 11.0,
        "fade_ms": 15.0,
        "overlap_mode": "mix_safe",  # mix_safe | duck | trim_prev
        "overlap_duck_db": -3.5,
        "use_ffmpeg_loudnorm_fallback": True,
    },
    "characters": {
        "domixi": {
            "display_name": "Độ Mixi",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/domixi",
            "model_pth": "models/domixi/domixi.pth",
            "model_index": "models/domixi/domixi.index",
            "urls": [
                "https://www.youtube.com/watch?v=p5pxFbaMxSY",
                "https://www.youtube.com/watch?v=ngmDWcSAL1s",
            ],
            "queries": [
                "Độ Mixi tâm sự đêm khuya",
                "Độ Mixi talkshow phỏng vấn",
                "MixiGaming kể chuyện đời thường",
                "Độ Mixi nói chuyện giao lưu",
            ],
        },
        "nhism": {
            "display_name": "Nhism Refund Gaming",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/nhism",
            "model_pth": "models/nhism/nhism.pth",
            "model_index": "models/nhism/nhism.index",
            "urls": [
                "https://www.youtube.com/watch?v=ojfzLah0zfI",
                "https://www.youtube.com/watch?v=VjTib-j3PmA",
                "https://www.youtube.com/watch?v=CkqxwIvueoE",
            ],
            "queries": [
                "Nhism stream solo nói chuyện",
                "Nhism tâm sự một mình",
                "Nhism kể chuyện đời thường",
                "Nhism phỏng vấn",
            ],
        },
        "rambo": {
            "display_name": "Rambo Refund Gaming",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/rambo",
            "model_pth": "models/rambo/rambo.pth",
            "model_index": "models/rambo/rambo.index",
            "urls": [
                "https://www.youtube.com/watch?v=AOlWcShBLhA",
                "https://www.youtube.com/watch?v=SehOuvXKu_s",
            ],
            "queries": [
                "Rambo stream solo tâm sự",
                "Rambo nói chuyện một mình",
                "Rambo kể chuyện đời thường",
                "Rambo phỏng vấn",
            ],
        },
        "qnt": {
            "display_name": "QNT Refund Gaming",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/qnt",
            "model_pth": "models/qnt/qnt.pth",
            "model_index": "models/qnt/qnt.index",
            "urls": [
                "https://www.youtube.com/watch?v=SJ93IvO4jo0",
                "https://www.youtube.com/watch?v=eS5xlQYT63c",
            ],
            "queries": [
                "QNT stream solo nói chuyện",
                "QNT tâm sự một mình",
                "QNT kể chuyện đời thường",
                "QNT talkshow phỏng vấn",
            ],
        },
        "thayonip": {
            "display_name": "Thầy Onip Refund Gaming",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/thayonip",
            "model_pth": "models/thayonip/thayonip.pth",
            "model_index": "models/thayonip/thayonip.index",
            "urls": [
                "https://www.youtube.com/watch?v=qxM8fZAG2LY",
                "https://www.youtube.com/watch?v=bnajNgIhZVI",
            ],
            "queries": [
                "Thầy Onip stream solo nói chuyện",
                "Pino N.T.K tâm sự nói chuyện",
                "Thầy Onip kể chuyện một mình",
                "Onip nói chuyện giao lưu",
            ],
        },
        "snake": {
            "display_name": "Snake Refund Gaming",
            "min_clean_minutes": 5,
            "pitch": 0,
            "index_rate": 0.75,
            "rms_mix_rate": 0.25,
            "protect": 0.33,
            "gain_db": 0.0,
            "model_dir": "models/snake",
            "model_pth": "models/snake/snake.pth",
            "model_index": "models/snake/snake.index",
            "urls": [
                "https://www.youtube.com/watch?v=SMmrhWXY0TQ",
                "https://www.youtube.com/watch?v=vbXx076v1pc",
            ],
            "queries": [
                "Snake Refund stream solo nói chuyện",
                "Snake tâm sự một mình",
                "Snake kể chuyện đời thường",
                "Snake phỏng vấn",
            ],
        },
    },
}

CONFIG_HEADER = """# ==============================================================================
# AI Film RVC Voice Pipeline - Configuration
# ==============================================================================
# - Tu dong sinh boi run_all.py neu chua ton tai.
# - Khai bao san 6 nhan vat: domixi, nhism, rambo, qnt, thayonip, snake.
# - Dataset audio: mono WAV 40000 Hz (co the doi sang 48000 neu model RVC 48k).
# - Dan 1-2 link YouTube solo vao characters.<id>.urls de dam bao thuan 1 giong noi.
# - Chi su dung tu lieu co quyen/duoc dong thuan hop phap (xem README.md).
# ==============================================================================

"""

SAMPLE_SHOTS = [
    ("s01_d01_domixi", "domixi", "s01_d01_domixi.wav", "0.0", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d02_nhism", "nhism", "s01_d02_nhism.wav", "3.8", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d03_rambo", "rambo", "s01_d03_rambo.wav", "7.4", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d04_qnt", "qnt", "s01_d04_qnt.wav", "11.2", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d05_thayonip", "thayonip", "s01_d05_thayonip.wav", "14.8", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d06_snake", "snake", "s01_d06_snake.wav", "18.5", "0", "0.75", "0.25", "0.33", "0.0"),
    ("s01_d07_domixi", "domixi", "s01_d07_domixi.wav", "22.2", "0", "0.80", "0.20", "0.33", "0.5"),
    ("s01_d08_rambo", "rambo", "s01_d08_rambo.wav", "24.7", "0", "0.75", "0.25", "0.33", "0.0"),
]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values onto a copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def ensure_config_file(config_path: Path) -> bool:
    """Auto-generate config.yaml with default 6 characters if missing. Returns True if created."""
    if config_path.exists():
        return False
    config_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_body = yaml.safe_dump(
        DEFAULT_CONFIG,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    config_path.write_text(CONFIG_HEADER + yaml_body, encoding="utf-8")
    return True


def load_config(config_path: Path) -> tuple[dict[str, Any], Path, bool]:
    """Load config YAML (auto-generating if missing). Returns (cfg, project_root, was_created)."""
    created = ensure_config_file(config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML root in {config_path}: expected a mapping.")

    # Preserve user characters while ensuring missing default subkeys are filled.
    cfg = _deep_merge(DEFAULT_CONFIG, raw)
    project_root = config_path.resolve().parent
    return cfg, project_root, created


def resolve_project_directories(cfg: dict[str, Any], project_root: Path) -> dict[str, Path]:
    """Resolve configured relative project directories against project_root."""
    paths_cfg = cfg.get("project", {}).get("paths", {})
    resolved: dict[str, Path] = {}
    for key, rel in paths_cfg.items():
        p = Path(str(rel))
        resolved[key] = p if p.is_absolute() else (project_root / p)
    return resolved


def ensure_project_directories(
    cfg: dict[str, Any],
    project_root: Path,
    characters: list[str] | None = None,
) -> dict[str, Path]:
    """Create all required project directories and per-character subdirectories."""
    dirs = resolve_project_directories(cfg, project_root)
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    char_ids = characters if characters is not None else list(cfg.get("characters", {}).keys())
    per_char_keys = ("raw_downloads", "separated", "dataset", "dataset_review", "models")
    for char_id in char_ids:
        for key in per_char_keys:
            if key in dirs:
                (dirs[key] / char_id).mkdir(parents=True, exist_ok=True)
    return dirs


def parse_character_filter(raw_chars: list[str] | None, cfg: dict[str, Any]) -> list[str]:
    """Parse --character values (space or comma separated) and validate against config."""
    all_chars = list(cfg.get("characters", {}).keys())
    if not raw_chars:
        return all_chars

    selected: list[str] = []
    seen: set[str] = set()
    for token in raw_chars:
        for part in token.split(","):
            char_id = part.strip().lower()
            if not char_id:
                continue
            if char_id not in cfg.get("characters", {}):
                raise ValueError(
                    f"Unknown character '{char_id}'. Available characters: {', '.join(all_chars)}"
                )
            if char_id not in seen:
                seen.add(char_id)
                selected.append(char_id)
    if not selected:
        return all_chars
    return selected


def write_sample_shots_csv(script_path: Path) -> Path:
    """Create a sample timeline/shots.csv covering all 6 characters."""
    script_path.parent.mkdir(parents=True, exist_ok=True)
    with script_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_SHOT_COLUMNS)
        writer.writerows(SAMPLE_SHOTS)
    return script_path


def _parse_float(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    s = str(value).strip()
    if s == "":
        return float(default)
    return float(s)


def _parse_int(value: Any, default: int) -> int:
    if value is None:
        return int(default)
    s = str(value).strip()
    if s == "":
        return int(default)
    return int(round(float(s)))


def load_shots_csv(script_path: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Load and validate timeline shots CSV, merging character default RVC parameters."""
    if not script_path.exists():
        raise FileNotFoundError(f"Timeline script not found: {script_path}")

    chars_cfg = cfg.get("characters", {})
    global_defaults = cfg.get("rvc", {}).get("default_params", {})
    shots: list[dict[str, Any]] = []

    with script_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file is empty or missing header: {script_path}")
        header = [h.strip() for h in reader.fieldnames if h is not None]
        missing = [col for col in REQUIRED_SHOT_COLUMNS if col not in header]
        if missing:
            raise ValueError(
                f"CSV '{script_path}' is missing required columns: {', '.join(missing)}. "
                f"Expected: {', '.join(REQUIRED_SHOT_COLUMNS)}"
            )

        for idx, row in enumerate(reader, start=2):
            shot_id = (row.get("shot_id") or "").strip()
            character = (row.get("character") or "").strip().lower()
            vo_file = (row.get("vo_file") or "").strip()
            if not shot_id:
                continue
            if not character or not vo_file:
                raise ValueError(f"Row {idx} in {script_path} missing character or vo_file.")

            char_cfg = chars_cfg.get(character, {})
            pitch_def = char_cfg.get("pitch", global_defaults.get("pitch", 0))
            index_def = char_cfg.get("index_rate", global_defaults.get("index_rate", 0.75))
            rms_def = char_cfg.get("rms_mix_rate", global_defaults.get("rms_mix_rate", 0.25))
            protect_def = char_cfg.get("protect", global_defaults.get("protect", 0.33))
            gain_def = char_cfg.get("gain_db", global_defaults.get("gain_db", 0.0))

            shots.append(
                {
                    "shot_id": shot_id,
                    "character": character,
                    "vo_file": vo_file,
                    "start_sec": _parse_float(row.get("start_sec"), 0.0),
                    "pitch": _parse_int(row.get("pitch"), int(pitch_def)),
                    "index_rate": _parse_float(row.get("index_rate"), float(index_def)),
                    "rms_mix_rate": _parse_float(row.get("rms_mix_rate"), float(rms_def)),
                    "protect": _parse_float(row.get("protect"), float(protect_def)),
                    "gain_db": _parse_float(row.get("gain_db"), float(gain_def)),
                }
            )
    return shots


def resolve_character_model_files(
    cfg: dict[str, Any],
    project_root: Path,
    character: str,
) -> tuple[Path | None, Path | None, Path]:
    """Locate (model_pth, model_index, model_dir) for a character with directory fallback scan."""
    char_cfg = cfg.get("characters", {}).get(character, {})
    dirs = resolve_project_directories(cfg, project_root)
    default_dir = dirs["models"] / character

    model_dir_val = char_cfg.get("model_dir")
    if model_dir_val:
        md = Path(str(model_dir_val))
        model_dir = md if md.is_absolute() else (project_root / md)
    else:
        model_dir = default_dir

    def _resolve_optional(val: Any) -> Path | None:
        if not val:
            return None
        p = Path(str(val))
        return p if p.is_absolute() else (project_root / p)

    pth = _resolve_optional(char_cfg.get("model_pth"))
    if pth is None or not pth.is_file() or pth.stat().st_size == 0:
        # Fallback: pick first non-empty .pth inside model_dir.
        pth = None
        if model_dir.exists():
            candidates = sorted(
                p for p in model_dir.glob("*.pth") if p.is_file() and p.stat().st_size > 0
            )
            if candidates:
                pth = candidates[0]

    idx = _resolve_optional(char_cfg.get("model_index"))
    if idx is None or not idx.is_file() or idx.stat().st_size == 0:
        idx = None
        if model_dir.exists():
            candidates = sorted(
                p for p in model_dir.glob("*.index") if p.is_file() and p.stat().st_size > 0
            )
            if candidates:
                idx = candidates[0]

    return pth, idx, model_dir
