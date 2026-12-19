"""Unit and integration tests for the AI Film RVC Voice Pipeline."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from pipeline.config import (  # noqa: E402
    DEFAULT_CONFIG,
    ensure_project_directories,
    load_config,
    write_sample_shots_csv,
)
from pipeline.stages.clean_and_split import (  # noqa: E402
    separate_vocal_file,
    split_and_filter_vocals,
)
from pipeline.stages.convert_lines import run_convert_lines  # noqa: E402
from pipeline.stages.ensure_model import (  # noqa: E402
    _build_training_command,
    _collect_trained_artifacts,
    run_ensure_model,
)
from pipeline.stages.export_final import run_export_final  # noqa: E402
from pipeline.stages.search_and_fetch import (  # noqa: E402
    _extract_video_id_from_url,
    _is_valid_candidate,
    run_search_and_fetch,
)
from pipeline.state import PipelineState  # noqa: E402
from pipeline.utils import get_logger, measure_lufs_bs1770, save_wav  # noqa: E402


def _make_speech_like_burst(sr: int, duration_sec: float, amp: float = 0.28, freq: float = 180.0) -> np.ndarray:
    """Create a speech-like modulated harmonic waveform with brief silences for VAD/SNR tests."""
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq * t)
        + 0.30 * np.sin(2.0 * np.pi * freq * 2.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * freq * 3.0 * t)
    )
    # Amplitude modulation mimicking syllables with quiet valleys between phrases.
    env = np.clip(0.5 + 0.5 * np.sin(2.0 * np.pi * 2.2 * t), 0.0, 1.0)
    # Force short silence windows at edges and middle so p15 floor gives realistic SNR.
    silence_mask = np.ones(n, dtype=np.float64)
    silence_mask[: int(0.35 * sr)] = 0.001
    silence_mask[-int(0.35 * sr) :] = 0.001
    mid = n // 2
    silence_mask[mid - int(0.08 * sr) : mid + int(0.08 * sr)] = 0.001
    return (sig * env * silence_mask * amp).astype(np.float32)


class PipelineTests(unittest.TestCase):
    def test_config_autogen_and_six_characters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg, root, created = load_config(cfg_path)
            self.assertTrue(created)
            self.assertTrue(cfg_path.is_file())
            self.assertEqual(root, Path(tmp).resolve())

            expected_chars = ["domixi", "nhism", "rambo", "qnt", "thayonip", "snake"]
            self.assertEqual(list(cfg["characters"].keys()), expected_chars)
            for cid in expected_chars:
                c = cfg["characters"][cid]
                self.assertEqual(c["min_clean_minutes"], 5)
                self.assertEqual(c["pitch"], 0)
                self.assertGreaterEqual(len(c["queries"]), 1)
                for key in ("index_rate", "rms_mix_rate", "protect", "gain_db"):
                    self.assertIn(key, c)

    def test_clean_and_split_routes_clean_and_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 40000
            clean_wav = root / "clean_vocal.wav"
            clipped_wav = root / "clipped_vocal.wav"
            quiet_wav = root / "quiet_vocal.wav"

            save_wav(clean_wav, _make_speech_like_burst(sr, 4.5, amp=0.35), sr)
            clipped_sig = _make_speech_like_burst(sr, 4.5, amp=3.5)  # hard-clipped on save
            save_wav(clipped_wav, clipped_sig, sr)
            save_wav(quiet_wav, _make_speech_like_burst(sr, 4.5, amp=0.005), sr)

            ds_dir = root / "dataset" / "domixi"
            rev_dir = root / "dataset_review" / "domixi"
            filter_cfg = {
                "vad_engine": "silero",
                "allow_energy_vad_fallback": True,
                "min_clip_sec": 3.0,
                "max_clip_sec": 10.0,
                "pad_ms": 120,
                "vad_threshold": 0.5,
                "min_speech_ratio": 0.45,
                "max_clipping_ratio": 0.001,
                "max_consecutive_clips": 6,
                "min_rms_db": -38.0,
                "max_peak_db": -0.1,
                "min_snr_db": 12.0,
                "max_dc_offset": 0.05,
            }
            metrics = split_and_filter_vocals(
                char_id="domixi",
                vocal_files=[clean_wav, clipped_wav, quiet_wav],
                dataset_dir=ds_dir,
                review_dir=rev_dir,
                target_sr=sr,
                filter_cfg=filter_cfg,
                log=get_logger("test"),
                cached_silero=None,
            )

            self.assertGreaterEqual(metrics["clean_clips"], 1)
            self.assertGreaterEqual(metrics["review_clips"], 1)
            self.assertTrue((ds_dir / "metadata.csv").is_file())
            self.assertTrue((rev_dir / "review_metadata.csv").is_file())

            with (rev_dir / "review_metadata.csv").open("r", encoding="utf-8") as f:
                rev_rows = list(csv.DictReader(f))
            reasons = " | ".join(r["reason"] for r in rev_rows)
            self.assertIn("clipping_detected", reasons)

    def test_ensure_model_shortage_warns_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = load_config(root / "config.yaml")
            ensure_project_directories(cfg, root)
            state = PipelineState(root / "state.json", mode="bootstrap")

            # Add one tiny 2s clip for domixi (< 5 min threshold)
            save_wav(root / "dataset" / "domixi" / "tiny.wav", np.zeros(40000 * 2, dtype=np.float32), 40000)
            # Add fake existing model for nhism
            pth_nhism = root / "models" / "nhism" / "nhism.pth"
            pth_nhism.write_bytes(b"FAKE_MODEL_WEIGHTS")

            res = run_ensure_model(
                cfg, root, state, ["domixi", "nhism"], resume=False, dry_run=False, mode="bootstrap"
            )
            self.assertEqual(res["domixi"]["status"], "needs_data")
            self.assertTrue((root / "models" / "domixi" / "TRAINING_STATUS.txt").is_file())
            self.assertEqual(res["nhism"]["status"], "completed")
            self.assertEqual(res["nhism"]["source"], "existing")

    def test_convert_lines_isolation_and_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = load_config(root / "config.yaml")
            ensure_project_directories(cfg, root)

            vo_domixi = root / "scenes_vo" / "s01_d01_domixi.wav"
            save_wav(vo_domixi, _make_speech_like_burst(48000, 1.5, amp=0.3), 48000)

            shots = [
                {
                    "shot_id": "s01_d01_domixi",
                    "character": "domixi",
                    "vo_file": "s01_d01_domixi.wav",
                    "start_sec": 0.0,
                    "pitch": 0,
                    "index_rate": 0.75,
                    "rms_mix_rate": 0.25,
                    "protect": 0.33,
                    "gain_db": 0.0,
                },
                {
                    "shot_id": "s01_d02_nhism",
                    "character": "nhism",
                    "vo_file": "missing.wav",
                    "start_sec": 2.0,
                    "pitch": 0,
                    "index_rate": 0.75,
                    "rms_mix_rate": 0.25,
                    "protect": 0.33,
                    "gain_db": 0.0,
                },
            ]

            state_strict = PipelineState(root / "state_strict.json", mode="strict-auto")
            res_strict = run_convert_lines(
                cfg, root, state_strict, shots, ["domixi", "nhism"], mode="strict-auto"
            )
            self.assertEqual(res_strict["s01_d01_domixi"]["status"], "failed")
            self.assertEqual(res_strict["s01_d02_nhism"]["status"], "failed")

            state_boot = PipelineState(root / "state_boot.json", mode="bootstrap")
            res_boot = run_convert_lines(
                cfg, root, state_boot, shots, ["domixi", "nhism"], mode="bootstrap"
            )
            self.assertEqual(res_boot["s01_d01_domixi"]["status"], "completed_bootstrap")
            self.assertTrue((root / "outputs" / "lines" / "s01_d01_domixi.wav").is_file())
            self.assertEqual(res_boot["s01_d02_nhism"]["status"], "failed")

    def test_export_final_timing_overlap_and_lufs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = load_config(root / "config.yaml")
            ensure_project_directories(cfg, root)

            sr = 48000
            save_wav(root / "outputs" / "lines" / "shot_a.wav", _make_speech_like_burst(sr, 2.5, amp=0.18), sr)
            save_wav(root / "outputs" / "lines" / "shot_b.wav", _make_speech_like_burst(sr, 2.0, amp=0.22), sr)
            save_wav(root / "outputs" / "lines" / "shot_c.wav", _make_speech_like_burst(sr, 1.8, amp=0.15), sr)

            shots = [
                {"shot_id": "shot_a", "character": "domixi", "vo_file": "a.wav", "start_sec": 0.0, "pitch": 0, "index_rate": 0.75, "rms_mix_rate": 0.25, "protect": 0.33, "gain_db": 0.0},
                {"shot_id": "shot_b", "character": "nhism", "vo_file": "b.wav", "start_sec": 2.0, "pitch": 0, "index_rate": 0.75, "rms_mix_rate": 0.25, "protect": 0.33, "gain_db": 0.0},
                {"shot_id": "shot_c", "character": "rambo", "vo_file": "c.wav", "start_sec": 5.0, "pitch": 0, "index_rate": 0.75, "rms_mix_rate": 0.25, "protect": 0.33, "gain_db": 0.0},
            ]

            for ov_mode in ("mix_safe", "duck", "trim_prev"):
                cfg["export"]["overlap_mode"] = ov_mode
                out_wav = root / "outputs" / "mix" / f"dialogue_{ov_mode}.wav"
                state = PipelineState(root / f"state_{ov_mode}.json", mode="bootstrap")
                res = run_export_final(cfg, root, state, shots, out_wav, mode="bootstrap")

                self.assertEqual(res["status"], "completed")
                self.assertTrue(out_wav.is_file())
                self.assertEqual(res["overlap_count"], 1)
                self.assertGreaterEqual(res["duration_sec"], 6.8)

                data, out_sr = sf.read(str(out_wav), dtype="float32")
                self.assertEqual(out_sr, 48000)
                self.assertEqual(data.ndim, 1)

                measured = measure_lufs_bs1770(data, out_sr)
                self.assertGreaterEqual(measured, -17.0, f"{ov_mode}: LUFS too low ({measured})")
                self.assertLessEqual(measured, -15.0, f"{ov_mode}: LUFS too high ({measured})")
                peak_db = 20.0 * np.log10(max(float(np.max(np.abs(data))), 1e-12))
                self.assertLessEqual(peak_db, -0.8, f"{ov_mode}: peak exceeded ({peak_db} dBFS)")

            report = json.loads((root / "outputs" / "mix" / "overlap_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["overlap_count"], 1)
            self.assertAlmostEqual(report["overlaps"][0]["overlap_duration_sec"], 0.5, places=2)

    def test_cli_dry_run_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.yaml"
            script_path = root / "timeline" / "shots.csv"
            out_path = root / "outputs" / "mix" / "film_dialogue.wav"
            write_sample_shots_csv(script_path)

            # Dry-run auto-generates config.yaml and exits 0.
            cmd_dry = [
                sys.executable,
                str(PROJECT_DIR / "run_all.py"),
                "--config",
                str(cfg_path),
                "--script",
                str(script_path),
                "--output",
                str(out_path),
                "--character",
                "domixi,nhism",
                "--resume",
                "--dry-run",
            ]
            p_dry = subprocess.run(cmd_dry, capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual(p_dry.returncode, 0, f"STDERR:\n{p_dry.stderr}\nSTDOUT:\n{p_dry.stdout}")
            self.assertTrue(cfg_path.is_file())
            self.assertIn("PIPELINE SUMMARY", p_dry.stdout)

            # Bootstrap run on offline stages creates valid state.json.
            save_wav(root / "scenes_vo" / "s01_d01_domixi.wav", _make_speech_like_burst(48000, 1.5, amp=0.25), 48000)
            save_wav(root / "scenes_vo" / "s01_d02_nhism.wav", _make_speech_like_burst(48000, 1.5, amp=0.25), 48000)
            cmd_boot = [
                sys.executable,
                str(PROJECT_DIR / "run_all.py"),
                "--config",
                str(cfg_path),
                "--script",
                str(script_path),
                "--output",
                str(out_path),
                "--character",
                "domixi,nhism",
                "--mode",
                "bootstrap",
                "--stages",
                "ensure_model,convert_lines,export_final",
                "--resume",
            ]
            p_boot = subprocess.run(cmd_boot, capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual(p_boot.returncode, 0, f"STDERR:\n{p_boot.stderr}\nSTDOUT:\n{p_boot.stdout}")
            self.assertTrue((root / "state.json").is_file())
            self.assertTrue(out_path.is_file())
            state_data = json.loads((root / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state_data["stages"]["export_final"]["status"], "completed")

    def test_music_filter_and_sticky_uvr5_fallback(self) -> None:
        exclude = DEFAULT_CONFIG["fetch"]["exclude_keywords"]
        ok, reason = _is_valid_candidate(
            {"id": "b2IEBrb3xs4", "title": "Nhạc Nền LiveStream Độ Mixi [1 Hours ]", "duration": 3600},
            min_dur=90,
            max_dur=7200,
            exclude_keywords=exclude,
            seen_ids=set(),
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("excluded_keyword:"))

        for cid, char_cfg in DEFAULT_CONFIG["characters"].items():
            for q in char_cfg["queries"]:
                self.assertNotIn("nhạc", q.lower(), f"Query for {cid} contains 'nhạc': {q}")

        self.assertEqual(DEFAULT_CONFIG["separation"]["demucs"].get("segment"), 7)

        uvr5_state: dict = {"disabled": False, "reason": None}
        sep_cfg = {"engine": "auto", "uvr5": {}, "demucs": {"model": "htdemucs", "segment": 7}}
        log = get_logger("test_sticky")
        with (
            patch(
                "pipeline.stages.clean_and_split._separate_with_uvr5",
                side_effect=RuntimeError("operator torchvision::nms does not exist"),
            ) as mock_uvr5,
            patch("pipeline.stages.clean_and_split._separate_with_demucs") as mock_demucs,
        ):
            eng1 = separate_vocal_file(Path("a.wav"), Path("a_v.wav"), sep_cfg, "cuda:0", log, uvr5_state)
            eng2 = separate_vocal_file(Path("b.wav"), Path("b_v.wav"), sep_cfg, "cuda:0", log, uvr5_state)
            self.assertEqual(eng1, "demucs")
            self.assertEqual(eng2, "demucs")
            self.assertEqual(mock_uvr5.call_count, 1)
            self.assertEqual(mock_demucs.call_count, 2)
            self.assertTrue(uvr5_state["disabled"])

    def test_direct_urls_and_group_video_filter(self) -> None:
        exclude = DEFAULT_CONFIG["fetch"]["exclude_keywords"]
        for cid, char_cfg in DEFAULT_CONFIG["characters"].items():
            self.assertIn("urls", char_cfg, f"{cid} missing urls key")
            self.assertIsInstance(char_cfg["urls"], list)

        self.assertEqual(
            _extract_video_id_from_url("https://www.youtube.com/watch?v=abc123XYZ_-&t=12s"),
            "abc123XYZ_-",
        )
        self.assertEqual(_extract_video_id_from_url("https://youtu.be/xyz98765432"), "xyz98765432")
        self.assertEqual(
            _extract_video_id_from_url("https://www.youtube.com/live/liveID12345?feature=share"),
            "liveID12345",
        )

        group_titles = [
            "[IRL #13] MUKBANG NỒI LẨU ẾCH GIỮA MÙA ĐÔNG LẠNH CÙNG AE REFUND VÀ TÂM SỰ",
            "A JOURNEY WITH DO MIXI AND REUNITING WITH FAMILIAR NAMES",
            "(Talkshow) Check var story of Refund brothers fighting over a hot pot.",
            "ANH EM REFUND SUY CÙNG BẠN NHISM NHƯNG ÔNG THẦY ONIP LẠI VAR KHOA",
            "( MINI TALKSHOW ) BUỔI Y.E.P CUỐI NĂM CÙNG TEAM REFUND VÀ CÔNG TY MIXICORP",
        ]
        for idx, title in enumerate(group_titles):
            ok, reason = _is_valid_candidate(
                {"id": f"grp{idx}", "title": title, "duration": 1800},
                min_dur=90,
                max_dur=7200,
                exclude_keywords=exclude,
                seen_ids=set(),
            )
            self.assertFalse(ok, f"Should have rejected group title: {title}")
            self.assertTrue(reason.startswith("excluded_keyword:"), f"Unexpected reason: {reason}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = load_config(root / "config.yaml")
            ensure_project_directories(cfg, root)
            cfg["fetch"]["sleep_interval_sec"] = 0
            cfg["fetch"]["prefer_urls_only"] = True
            cfg["characters"]["nhism"]["urls"] = ["https://www.youtube.com/watch?v=soloNhism01"]
            state = PipelineState(root / "state.json", mode="strict-auto")

            def fake_download(video_url: str, video_id: str, tmp_dir: Path, **kwargs: object) -> Path:
                tmp_dir.mkdir(parents=True, exist_ok=True)
                p = tmp_dir / f"{video_id}.webm"
                p.write_bytes(b"FAKE")
                return p

            def fake_slice(src_audio: Path, out_dir: Path, video_id: str, **kwargs: object) -> list[Path]:
                seg = out_dir / f"{video_id}_seg000.wav"
                save_wav(seg, np.zeros(48000 * 3, dtype=np.float32), 48000)
                return [seg]

            with (
                patch("pipeline.stages.search_and_fetch._has_yt_dlp_python", return_value=True),
                patch("pipeline.stages.search_and_fetch.check_binary", return_value="/usr/bin/ffmpeg"),
                patch("pipeline.stages.search_and_fetch._search_candidates") as mock_search,
                patch("pipeline.stages.search_and_fetch._download_audio_file", side_effect=fake_download) as mock_dl,
                patch("pipeline.stages.search_and_fetch._slice_with_ffmpeg", side_effect=fake_slice),
            ):
                res = run_search_and_fetch(cfg, root, state, ["nhism"], resume=False, dry_run=False)
                self.assertEqual(res["nhism"]["status"], "completed")
                self.assertEqual(mock_dl.call_count, 1)
                self.assertEqual(mock_dl.call_args.kwargs["video_id"], "soloNhism01")
                self.assertEqual(mock_search.call_count, 0)

    def test_applio_cli_flags_and_artifact_collection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_dir = root / "Applio"
            repo_dir.mkdir(parents=True)
            (repo_dir / "core.py").write_text("# dummy", encoding="utf-8")

            cmd = _build_training_command(
                backend="applio",
                char_id="domixi",
                dataset_dir=root / "dataset" / "domixi",
                model_dir=root / "models" / "domixi",
                rvc_cfg={
                    "repo_dir": str(repo_dir),
                    "epochs": 150,
                    "batch_size": 4,
                    "save_every_epoch": 25,
                    "sample_rate": 40000,
                    "f0_method": "rmvpe",
                },
                device_info={"cuda_available": True, "device": "cuda"},
            )
            for flag in (
                "--model-name",
                "--sample-rate",
                "--total-epoch",
                "--batch-size",
                "--save-every-epoch",
                "--save-only-latest",
                "--save-every-weights",
                "--checkpointing",
            ):
                self.assertIn(flag, cmd)
            for bad in ("--model_name", "--sample_rate", "--total_epoch", "--batch_size", "True"):
                self.assertNotIn(bad, cmd)

            # Verify G_/D_ checkpoints are ignored in favor of inference weight + index.
            logs_dir = repo_dir / "logs" / "domixi"
            logs_dir.mkdir(parents=True)
            (logs_dir / "G_2333333.pth").write_bytes(b"GEN_CKPT")
            (logs_dir / "D_2333333.pth").write_bytes(b"DISC_CKPT")
            real_pth = logs_dir / "domixi_150e_3000s.pth"
            real_idx = logs_dir / "added_IVF256_Flat.index"
            real_pth.write_bytes(b"WEIGHTS")
            real_idx.write_bytes(b"INDEX")

            model_dir = root / "models" / "domixi"
            dst_pth, dst_idx = _collect_trained_artifacts(repo_dir, "domixi", model_dir)
            self.assertEqual(dst_pth, model_dir / "domixi.pth")
            self.assertEqual(dst_idx, model_dir / "domixi.index")
            self.assertEqual(dst_pth.read_bytes(), b"WEIGHTS")
            self.assertEqual(dst_idx.read_bytes(), b"INDEX")


if __name__ == "__main__":
    unittest.main()
