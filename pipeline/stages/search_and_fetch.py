"""Stage 1: Search YouTube, download clean speech candidates, and slice with ffmpeg."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pipeline.config import resolve_project_directories
from pipeline.state import PipelineState
from pipeline.utils import (
    check_binary,
    get_logger,
    run_subprocess,
    sum_wav_durations,
)

STAGE_NAME = "search_and_fetch"


def _has_yt_dlp_python() -> bool:
    try:
        import yt_dlp  # type: ignore[import-not-found] # noqa: F401

        return True
    except Exception:
        return False


def _search_candidates(
    query: str,
    max_results: int,
    cookies_from_browser: str | None = None,
    extra_args: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Search YouTube via yt-dlp Python API (preferred) or CLI fallback."""
    search_spec = f"ytsearch{max_results}:{query}"

    if _has_yt_dlp_python():
        import yt_dlp  # type: ignore[import-not-found]

        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
            "ignoreerrors": True,
        }
        if cookies_from_browser:
            opts["cookiesfrombrowser"] = (cookies_from_browser,)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(search_spec, download=False)
        entries = info.get("entries", []) if isinstance(info, dict) else []
        return [e for e in entries if isinstance(e, dict)]

    yt_dlp_cli = check_binary("yt-dlp")
    if not yt_dlp_cli:
        raise RuntimeError(
            "yt-dlp is not installed (neither Python module 'yt_dlp' nor CLI 'yt-dlp'). "
            "Install with: pip install yt-dlp"
        )

    cmd = [yt_dlp_cli, "--dump-json", "--flat-playlist", "--no-warnings", search_spec]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    if extra_args:
        cmd.extend(extra_args)

    res = run_subprocess(cmd, check=False)
    entries: list[dict[str, Any]] = []
    for line in (res.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def _download_audio_file(
    video_url: str,
    video_id: str,
    tmp_dir: Path,
    cookies_from_browser: str | None = None,
    extra_args: list[str] | None = None,
) -> Path:
    """Download best audio stream to tmp_dir/{video_id}.<ext> using yt-dlp."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(tmp_dir / f"{video_id}.%(ext)s")

    if _has_yt_dlp_python():
        import yt_dlp  # type: ignore[import-not-found]

        opts: dict[str, Any] = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "retries": 3,
        }
        if cookies_from_browser:
            opts["cookiesfrombrowser"] = (cookies_from_browser,)
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
    else:
        yt_dlp_cli = check_binary("yt-dlp")
        if not yt_dlp_cli:
            raise RuntimeError("yt-dlp CLI not found. Install with: pip install yt-dlp")
        cmd = [
            yt_dlp_cli,
            "-f",
            "bestaudio/best",
            "--no-playlist",
            "--no-warnings",
            "-o",
            out_template,
        ]
        if cookies_from_browser:
            cmd.extend(["--cookies-from-browser", cookies_from_browser])
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(video_url)
        run_subprocess(cmd)

    matches = sorted(p for p in tmp_dir.glob(f"{video_id}.*") if p.is_file() and p.stat().st_size > 0)
    if not matches:
        raise RuntimeError(f"Download finished but no audio file found for video '{video_id}'.")
    return matches[0]


def _slice_with_ffmpeg(
    src_audio: Path,
    out_dir: Path,
    video_id: str,
    segment_sec: int,
    sample_rate: int = 48000,
    max_total_sec: float | None = None,
) -> list[Path]:
    """Convert downloaded audio to 48kHz stereo PCM WAV and split into fixed segments."""
    ffmpeg = check_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg before running search_and_fetch.")

    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / f"{video_id}_seg%03d.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
        "-vn",
    ]
    if max_total_sec is not None and max_total_sec > 0:
        cmd.extend(["-t", str(int(max_total_sec))])
    cmd.extend(
        [
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            "-f",
            "segment",
            "-segment_time",
            str(max(30, int(segment_sec))),
            "-reset_timestamps",
            "1",
            str(pattern),
        ]
    )
    run_subprocess(cmd)
    return sorted(p for p in out_dir.glob(f"{video_id}_seg*.wav") if p.is_file() and p.stat().st_size > 0)


def _extract_video_id_from_url(url: str) -> str:
    """Extract YouTube video ID from common URL forms, falling back to a short hash."""
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower()
    if host.endswith("youtu.be"):
        vid = parsed.path.strip("/").split("/")[0]
        if vid:
            return re.sub(r"[^A-Za-z0-9_-]", "", vid)
    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        if qs.get("v"):
            return re.sub(r"[^A-Za-z0-9_-]", "", qs["v"][0])
        parts = [p for p in parsed.path.split("/") if p]
        for marker in ("live", "shorts", "embed"):
            if marker in parts:
                idx = parts.index(marker)
                if idx + 1 < len(parts):
                    return re.sub(r"[^A-Za-z0-9_-]", "", parts[idx + 1])
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:8]
    return f"url_{digest}"


def _is_valid_candidate(
    entry: dict[str, Any],
    min_dur: float,
    max_dur: float,
    exclude_keywords: list[str],
    seen_ids: set[str],
) -> tuple[bool, str]:
    vid = str(entry.get("id") or "").strip()
    if not vid:
        return False, "missing_id"
    if vid in seen_ids:
        return False, "duplicate_id"

    title = str(entry.get("title") or "").strip()
    title_l = title.lower()
    for kw in exclude_keywords:
        if kw and kw.lower() in title_l:
            return False, f"excluded_keyword:{kw}"

    dur = entry.get("duration")
    if dur is not None:
        try:
            dur_f = float(dur)
            if dur_f < min_dur:
                return False, f"too_short({dur_f:.0f}s)"
            if dur_f > max_dur:
                return False, f"too_long({dur_f:.0f}s)"
        except (TypeError, ValueError):
            pass

    return True, "ok"


def run_search_and_fetch(
    cfg: dict[str, Any],
    project_root: Path,
    state: PipelineState,
    characters: list[str],
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "strict-auto",
) -> dict[str, Any]:
    """Run Stage 1 for all selected characters with per-character error isolation."""
    log = get_logger(STAGE_NAME)
    dirs = resolve_project_directories(cfg, project_root)
    fetch_cfg = cfg.get("fetch", {})
    max_results = int(fetch_cfg.get("max_results_per_query", 6))
    max_raw_min = float(fetch_cfg.get("max_raw_minutes_per_character", 25))
    min_dur = float(fetch_cfg.get("min_video_duration_sec", 90))
    max_dur = float(fetch_cfg.get("max_video_duration_sec", 7200))
    segment_sec = int(fetch_cfg.get("segment_sec", 180))
    sleep_sec = float(fetch_cfg.get("sleep_interval_sec", 2))
    prefer_urls_only = bool(fetch_cfg.get("prefer_urls_only", True))
    exclude_keywords = list(fetch_cfg.get("exclude_keywords", []))
    cookies_browser = fetch_cfg.get("cookies_from_browser")
    extra_args = list(fetch_cfg.get("yt_dlp_extra_args") or [])

    results: dict[str, Any] = {}
    log.info(
        "Stage 1/5 [search_and_fetch] started | characters=%s | dry_run=%s | resume=%s | mode=%s",
        ",".join(characters),
        dry_run,
        resume,
        mode,
    )

    for char_id in characters:
        char_cfg = cfg.get("characters", {}).get(char_id, {})
        char_raw_dir = dirs["raw_downloads"] / char_id
        char_raw_dir.mkdir(parents=True, exist_ok=True)
        queries = list(char_cfg.get("queries", []))
        direct_urls = [str(u).strip() for u in (char_cfg.get("urls") or []) if str(u).strip()]
        should_search = (not direct_urls) or (not prefer_urls_only)

        try:
            existing_count, existing_sec = sum_wav_durations(char_raw_dir, "*.wav")
            existing_min = existing_sec / 60.0

            if resume and state.is_character_done(STAGE_NAME, char_id) and existing_count > 0:
                log.info(
                    "[%s] Skipped (resume): already completed with %d raw segments (%.2f min).",
                    char_id,
                    existing_count,
                    existing_min,
                )
                results[char_id] = {"status": "skipped_resume", "raw_minutes": round(existing_min, 2)}
                continue

            if existing_sec >= (max_raw_min * 60.0 - 1.0):
                log.info(
                    "[%s] Already has %.2f min >= target %.2f min in %s; marking completed.",
                    char_id,
                    existing_min,
                    max_raw_min,
                    char_raw_dir,
                )
                if not dry_run:
                    state.mark_character(
                        STAGE_NAME,
                        char_id,
                        "completed",
                        metrics={"segments": existing_count, "raw_minutes": round(existing_min, 2)},
                    )
                results[char_id] = {"status": "completed", "raw_minutes": round(existing_min, 2)}
                continue

            if dry_run:
                log.info(
                    "[%s] DRY-RUN: direct_urls=%d, search_enabled=%s, queries=%d (max_results=%d, target=%.1f min, segment=%ds); "
                    "existing=%.2f min (%d files).",
                    char_id,
                    len(direct_urls),
                    should_search,
                    len(queries) if should_search else 0,
                    max_results,
                    max_raw_min,
                    segment_sec,
                    existing_min,
                    existing_count,
                )
                for u in direct_urls:
                    log.info("  [%s] direct url: %s", char_id, u)
                if should_search:
                    for q in queries:
                        log.info("  [%s] query: %s", char_id, q)
                results[char_id] = {
                    "status": "dry_run",
                    "direct_urls": len(direct_urls),
                    "queries": len(queries) if should_search else 0,
                    "raw_minutes": round(existing_min, 2),
                }
                continue

            if not _has_yt_dlp_python() and not check_binary("yt-dlp"):
                raise RuntimeError(
                    "yt-dlp is missing. Install with 'pip install yt-dlp' "
                    "or place manual WAV files in raw_downloads/<character>/."
                )
            if not check_binary("ffmpeg"):
                raise RuntimeError("ffmpeg not found on PATH. Required to slice downloaded audio.")

            prev_rec = state.get_character_record(STAGE_NAME, char_id)
            downloaded_ids: set[str] = set(prev_rec.get("items") or [])
            seen_ids: set[str] = set(downloaded_ids)
            total_sec = existing_sec
            tmp_dir = char_raw_dir / "_tmp"
            new_segments = 0

            # 1) Direct per-character URLs take priority (guarantees pure single-speaker audio).
            for url in direct_urls:
                if total_sec >= (max_raw_min * 60.0 - 1.0):
                    break
                vid = _extract_video_id_from_url(url)
                if vid in seen_ids:
                    log.debug("[%s] Skipping already downloaded URL %s (%s)", char_id, vid, url)
                    continue
                seen_ids.add(vid)
                log.info("[%s] Fetching direct URL: %s (id=%s)", char_id, url, vid)
                try:
                    dl_path = _download_audio_file(
                        video_url=url,
                        video_id=vid,
                        tmp_dir=tmp_dir,
                        cookies_from_browser=cookies_browser,
                        extra_args=extra_args,
                    )
                    remaining_sec = max(float(segment_sec), max_raw_min * 60.0 - total_sec)
                    segs = _slice_with_ffmpeg(
                        dl_path,
                        char_raw_dir,
                        vid,
                        segment_sec=segment_sec,
                        max_total_sec=remaining_sec,
                    )
                    dl_path.unlink(missing_ok=True)
                    new_segments += len(segs)
                    downloaded_ids.add(vid)
                    _, total_sec = sum_wav_durations(char_raw_dir, "*.wav")
                    log.info(
                        "[%s] Sliced direct URL %s -> %d segments (total raw: %.2f / %.2f min)",
                        char_id,
                        vid,
                        len(segs),
                        total_sec / 60.0,
                        max_raw_min,
                    )
                except Exception as dl_exc:
                    log.warning("[%s] Failed direct URL %s (%s): %s", char_id, vid, url, dl_exc)
                finally:
                    if sleep_sec > 0:
                        time.sleep(sleep_sec)

            # 2) Automatic YouTube search only when no direct URLs were provided (or prefer_urls_only=False).
            if should_search:
                for query in queries:
                    if total_sec >= (max_raw_min * 60.0 - 1.0):
                        break
                    log.info("[%s] Searching YouTube: %r", char_id, query)
                    entries = _search_candidates(
                        query=query,
                        max_results=max_results,
                        cookies_from_browser=cookies_browser,
                        extra_args=extra_args,
                    )
                    for entry in entries:
                        if total_sec >= (max_raw_min * 60.0 - 1.0):
                            break
                        ok, reason = _is_valid_candidate(entry, min_dur, max_dur, exclude_keywords, seen_ids)
                        vid = str(entry.get("id") or "").strip()
                        title = str(entry.get("title") or vid)
                        if not ok:
                            log.debug("[%s] Skipping candidate %s (%s): %s", char_id, vid, title, reason)
                            continue
                        seen_ids.add(vid)
                        url = entry.get("url") or f"https://www.youtube.com/watch?v={vid}"
                        if not str(url).startswith("http"):
                            url = f"https://www.youtube.com/watch?v={vid}"

                        log.info("[%s] Fetching: %s (%s)", char_id, title, url)
                        try:
                            dl_path = _download_audio_file(
                                video_url=str(url),
                                video_id=vid,
                                tmp_dir=tmp_dir,
                                cookies_from_browser=cookies_browser,
                                extra_args=extra_args,
                            )
                            remaining_sec = max(float(segment_sec), max_raw_min * 60.0 - total_sec)
                            segs = _slice_with_ffmpeg(
                                dl_path,
                                char_raw_dir,
                                vid,
                                segment_sec=segment_sec,
                                max_total_sec=remaining_sec,
                            )
                            dl_path.unlink(missing_ok=True)
                            new_segments += len(segs)
                            downloaded_ids.add(vid)
                            _, total_sec = sum_wav_durations(char_raw_dir, "*.wav")
                            log.info(
                                "[%s] Sliced %s -> %d segments (total raw: %.2f / %.2f min)",
                                char_id,
                                vid,
                                len(segs),
                                total_sec / 60.0,
                                max_raw_min,
                            )
                        except Exception as dl_exc:
                            log.warning("[%s] Failed video %s (%s): %s", char_id, vid, url, dl_exc)
                        finally:
                            if sleep_sec > 0:
                                time.sleep(sleep_sec)

            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

            final_count, final_sec = sum_wav_durations(char_raw_dir, "*.wav")
            final_min = final_sec / 60.0
            status = "completed" if final_count > 0 else "no_data"
            state.mark_character(
                STAGE_NAME,
                char_id,
                status,
                metrics={
                    "segments": final_count,
                    "new_segments": new_segments,
                    "raw_minutes": round(final_min, 2),
                },
                items=sorted(downloaded_ids),
            )
            if status == "no_data":
                log.warning(
                    "[%s] No raw audio downloaded. Check network/queries or drop WAVs into %s.",
                    char_id,
                    char_raw_dir,
                )
            results[char_id] = {"status": status, "segments": final_count, "raw_minutes": round(final_min, 2)}

        except Exception as exc:
            log.error("[%s] Stage %s failed gracefully: %s", char_id, STAGE_NAME, exc)
            if not dry_run:
                state.mark_character(STAGE_NAME, char_id, "failed", error=str(exc))
            results[char_id] = {"status": "failed", "error": str(exc)}

    return results
