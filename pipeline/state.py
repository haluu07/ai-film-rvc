"""Persistent atomic JSON state tracker supporting --resume across all stages."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STAGE_NAMES = (
    "search_and_fetch",
    "clean_and_split",
    "ensure_model",
    "convert_lines",
    "export_final",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empty_state(config_path: str = "", mode: str = "strict-auto") -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _utc_now(),
        "config_path": config_path,
        "mode": mode,
        "stages": {
            "search_and_fetch": {"characters": {}},
            "clean_and_split": {"characters": {}},
            "ensure_model": {"characters": {}},
            "convert_lines": {"shots": {}},
            "export_final": {"status": "pending", "updated_at": None, "summary": {}, "error": None},
        },
    }


class PipelineState:
    """Atomic JSON-backed state store for resumable multi-stage runs."""

    def __init__(self, state_path: Path, config_path: str = "", mode: str = "strict-auto") -> None:
        self.state_path = state_path
        self.data = _empty_state(config_path=config_path, mode=mode)
        self.load()
        self.data["config_path"] = config_path or self.data.get("config_path", "")
        self.data["mode"] = mode

    def load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "stages" in loaded:
                base = _empty_state()
                for k, v in loaded.items():
                    if k == "stages" and isinstance(v, dict):
                        for st in STAGE_NAMES:
                            if st in v and isinstance(v[st], dict):
                                base["stages"][st].update(v[st])
                    else:
                        base[k] = v
                self.data = base
        except Exception:
            # Corrupted state file should not block pipeline execution; start fresh in memory.
            self.data = _empty_state()

    def save(self) -> None:
        """Atomically persist state.json using a temporary sibling file and os.replace."""
        self.data["updated_at"] = _utc_now()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.state_path)

    def get_character_record(self, stage: str, char_id: str) -> dict[str, Any]:
        return (
            self.data.setdefault("stages", {})
            .setdefault(stage, {})
            .setdefault("characters", {})
            .get(char_id, {})
        )

    def is_character_done(self, stage: str, char_id: str) -> bool:
        rec = self.get_character_record(stage, char_id)
        return rec.get("status") == "completed"

    def mark_character(
        self,
        stage: str,
        char_id: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
        items: list[str] | None = None,
        auto_save: bool = True,
    ) -> None:
        chars = (
            self.data.setdefault("stages", {})
            .setdefault(stage, {})
            .setdefault("characters", {})
        )
        prev = chars.get(char_id, {})
        rec: dict[str, Any] = {
            "status": status,
            "updated_at": _utc_now(),
            "metrics": metrics if metrics is not None else prev.get("metrics", {}),
            "error": error,
            "items": items if items is not None else prev.get("items", []),
        }
        chars[char_id] = rec
        if auto_save:
            self.save()

    def get_shot_record(self, shot_id: str) -> dict[str, Any]:
        return (
            self.data.setdefault("stages", {})
            .setdefault("convert_lines", {})
            .setdefault("shots", {})
            .get(shot_id, {})
        )

    def is_shot_done(self, shot_id: str, fingerprint: str, output_path: Path) -> bool:
        rec = self.get_shot_record(shot_id)
        return (
            rec.get("status") in ("completed", "completed_bootstrap")
            and rec.get("fingerprint") == fingerprint
            and output_path.is_file()
            and output_path.stat().st_size > 0
        )

    def mark_shot(
        self,
        shot_id: str,
        status: str,
        fingerprint: str | None = None,
        output_file: str | None = None,
        error: str | None = None,
        character: str | None = None,
        auto_save: bool = True,
    ) -> None:
        shots = (
            self.data.setdefault("stages", {})
            .setdefault("convert_lines", {})
            .setdefault("shots", {})
        )
        shots[shot_id] = {
            "status": status,
            "character": character,
            "fingerprint": fingerprint,
            "output_file": output_file,
            "error": error,
            "updated_at": _utc_now(),
        }
        if auto_save:
            self.save()

    def mark_export(
        self,
        status: str,
        summary: dict[str, Any] | None = None,
        error: str | None = None,
        auto_save: bool = True,
    ) -> None:
        self.data.setdefault("stages", {})["export_final"] = {
            "status": status,
            "updated_at": _utc_now(),
            "summary": summary or {},
            "error": error,
        }
        if auto_save:
            self.save()

    def format_summary(self, characters: list[str] | None = None) -> str:
        """Render a concise human-readable status summary across all stages."""
        lines: list[str] = ["", "=== PIPELINE SUMMARY ==="]
        char_stages = ("search_and_fetch", "clean_and_split", "ensure_model")
        for st in char_stages:
            chars = self.data["stages"].get(st, {}).get("characters", {})
            keys = characters if characters is not None else sorted(chars.keys())
            parts: list[str] = []
            for cid in keys:
                status = chars.get(cid, {}).get("status", "pending")
                parts.append(f"{cid}={status}")
            lines.append(f"  {st:<18}: " + (", ".join(parts) if parts else "none"))

        shots = self.data["stages"].get("convert_lines", {}).get("shots", {})
        if shots:
            counts: dict[str, int] = {}
            for rec in shots.values():
                s = rec.get("status", "pending")
                counts[s] = counts.get(s, 0) + 1
            count_str = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            lines.append(f"  {'convert_lines':<18}: {count_str} (total={len(shots)})")
        else:
            lines.append(f"  {'convert_lines':<18}: none")

        exp = self.data["stages"].get("export_final", {})
        exp_status = exp.get("status", "pending")
        exp_summary = exp.get("summary") or {}
        if exp_summary.get("output_file"):
            lines.append(
                f"  {'export_final':<18}: {exp_status} | "
                f"dur={exp_summary.get('duration_sec', 0):.2f}s | "
                f"lufs={exp_summary.get('measured_lufs', 'n/a')} | "
                f"peak={exp_summary.get('peak_db', 'n/a')} dBFS | "
                f"overlaps={exp_summary.get('overlap_count', 0)}"
            )
        else:
            lines.append(f"  {'export_final':<18}: {exp_status}")
        lines.append("========================")
        return "\n".join(lines)
