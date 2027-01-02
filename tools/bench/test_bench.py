#!/usr/bin/env python3
"""Pure-stdlib unit tests for Hayt's clean-room benchmark suite (`tools/bench/`).

Uses synthetic in-memory logs and fixture dicts only (zero game data or screenshots).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_pr  # noqa: E402
import check_burst_flicker  # noqa: E402
import report_bench  # noqa: E402
import run_bench  # noqa: E402
import score_log  # noqa: E402


SAMPLE_MANIFEST_A = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=11223344 effective=aabbccdd | "
    "console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=0 fallbacks=0 warnings=0"
)
SAMPLE_MANIFEST_B_MATCH = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=11223344 effective=eeff0011 | "
    "console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=1 fallbacks=0 warnings=0"
)
SAMPLE_MANIFEST_B_DRIFT = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=deadbeef effective=eeff0011 | "
    "console=series-x out=1920x1080 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=1 fallbacks=0 warnings=0"
)


class BenchManifestAndAbTests(unittest.TestCase):
    def test_parse_manifest_extracts_fields(self) -> None:
        log = f"2026-12-23T00:00:00Z INFO {SAMPLE_MANIFEST_A}\nother line\n"
        m = ab_pr.parse_manifest(log)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.profile, "bench-seriesx-1440p-nofg")
        self.assertEqual(m.intent, "11223344")
        self.assertEqual(m.effective, "aabbccdd")
        self.assertEqual(m.host, "apple9/64g/macos27/arm64-crossarch")
        self.assertEqual(m.overrides, 0)
        self.assertEqual(m.fallbacks, 0)

    def test_ab_validation_accepts_matching_intent_and_rejects_drift(self) -> None:
        ma = ab_pr.parse_manifest(SAMPLE_MANIFEST_A)
        mb_ok = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_MATCH)
        mb_bad = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_DRIFT)
        self.assertEqual(ab_pr.validate_ab_manifests(ma, mb_ok), [])
        errs = ab_pr.validate_ab_manifests(ma, mb_bad)
        self.assertTrue(any("intent hash mismatch" in e for e in errs), errs)
        self.assertEqual(ab_pr.validate_ab_manifests(ma, mb_bad, allow_intent_diff=True), [])

    def test_regression_threshold_enforcement(self) -> None:
        baseline = {
            "max_gpu_errors": 0,
            "max_unmap_waits": 0,
            "max_hitches": 1,
            "min_fps_med": 33.0,
            "min_fps_p5": 31.0,
            "require_warm_cache": True,
        }
        good = {
            "gpu_errors": 0,
            "unmap_waits": 0,
            "hitches": 0,
            "fps_med": 34.2,
            "fps_p5": 32.6,
            "warm_cache": True,
        }
        self.assertEqual(ab_pr.check_regression_thresholds(good, baseline), [])

        regressed = {
            "gpu_errors": 1,
            "unmap_waits": 2,
            "hitches": 4,
            "fps_med": 29.5,
            "fps_p5": 25.0,
            "warm_cache": False,
        }
        fails = ab_pr.check_regression_thresholds(regressed, baseline)
        self.assertEqual(len(fails), 6, fails)

    def test_markdown_report_contains_deltas_and_manifests(self) -> None:
        ma = ab_pr.parse_manifest(SAMPLE_MANIFEST_A)
        mb = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_MATCH)
        md = ab_pr.format_markdown_report(
            "main",
            "pr-test",
            [{"fps_med": 33.4, "gpu_ms": 31.8}],
            [{"fps_med": 34.2, "gpu_ms": 30.9}],
            ma,
            mb,
            [],
        )
        self.assertIn("+0.80", md)
        self.assertIn("intent=11223344", md)

    def test_score_log_slices_synthetic_pass_and_extracts_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-bench-test-") as td:
            run_dir = Path(td)
            markers = [
                {"event": "pass", "name": "1", "qpc_ticks": 1000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "phase", "name": "flight", "qpc_ticks": 2000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "finish", "name": "flyover", "qpc_ticks": 22000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:20Z"},
            ]
            (run_dir / "phase-markers.json").write_text(json.dumps(markers), encoding="utf-8")
            log_lines = [
                f"2026-12-23T00:59:55Z INFO {SAMPLE_MANIFEST_A}",
                "2026-12-23T00:59:56Z hayt_metal: shader cache /tmp/cache (compiler=metal3.2, 8 shards read)",
                "2026-12-23T00:59:58Z INFO shaders from the cache and translated so far hits=1200 misses=3",
                "2026-12-23T01:00:08Z INFO metal frame summary frame=300 fps=34.2 frame_ms=29.2 gpu_ms=27.5 upload_ms=0.4 present_ms=0.2 worst_ms=33 hitches=0 gpu_errors=0 skipped=0",
                "2026-12-23T01:00:14Z INFO metal frame summary frame=500 fps=35.0 frame_ms=28.6 gpu_ms=26.9 upload_ms=0.3 present_ms=0.2 worst_ms=31 hitches=0 gpu_errors=0 skipped=0",
                "2026-12-23T01:00:15Z INFO metal cpu breakdown frame=500 sync_ms=0.1 sub_ms=1.1 p50_ms=28.5 p95_ms=30.2 p99_ms=31.0 max_ms=32.0 over_100ms=0",
            ]
            (run_dir / "hayt.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            res = score_log.score_run(run_dir)
            self.assertEqual(res["manifest"], SAMPLE_MANIFEST_A)
            self.assertTrue(res["cache"]["warm"], res["cache"])
            self.assertEqual(res["overall"]["windows"], 2)
            self.assertAlmostEqual(res["overall"]["fps_med"], 34.6, places=2)
            self.assertEqual(res["overall"]["gpu_errors"], 0)
            self.assertEqual(res["overall"]["hitches"], 0)

    def test_ab_pr_dry_run_exits_zero(self) -> None:
        rc = ab_pr.main(["--dry-run", "--pairs", "2", "--profile", "bench-seriesx-1440p-nofg"])
        self.assertEqual(rc, 0)

    def _write_mock_runner(self, tmp: Path, mode: str) -> tuple[Path, Path]:
        order_log = tmp / "order.jsonl"
        runner = tmp / "mock_runner.py"
        runner.write_text(
            f"""#!/usr/bin/env python3
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--env", action="append", default=[])
args, _unknown = ap.parse_known_args()

out = args.out_dir
out.mkdir(parents=True, exist_ok=True)
env_map = dict(item.split("=", 1) for item in args.env if "=" in item)
arm = "B" if env_map.get("HAYT_TEST_ARM") == "B" else "A"

with open({str(order_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"arm": arm, "out_dir": str(out)}}) + "\\n")

mode = {mode!r}
if arm == "A":
    manifest = {SAMPLE_MANIFEST_A!r}
    fps, gpu_ms, gpu_errors = 33.0, 30.3, 0
else:
    if mode == "drift":
        manifest = {SAMPLE_MANIFEST_B_DRIFT!r}
        fps, gpu_ms, gpu_errors = 34.8, 28.7, 0
    elif mode == "regress":
        manifest = {SAMPLE_MANIFEST_B_MATCH!r}
        fps, gpu_ms, gpu_errors = 28.0, 35.7, 1
    else:
        manifest = {SAMPLE_MANIFEST_B_MATCH!r}
        fps, gpu_ms, gpu_errors = 34.8, 28.7, 0

markers = [
    {{"event": "pass", "name": "1", "qpc_ticks": 1000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"}},
    {{"event": "phase", "name": "flight", "qpc_ticks": 2000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"}},
    {{"event": "finish", "name": "flyover", "qpc_ticks": 22000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:20Z"}},
]
(out / "phase-markers.json").write_text(json.dumps(markers), encoding="utf-8")
log_lines = [
    f"2026-12-23T00:59:55Z INFO {{manifest}}",
    "2026-12-23T00:59:56Z hayt_metal: shader cache /tmp/cache (compiler=metal3.2, 8 shards read)",
    "2026-12-23T00:59:58Z INFO shaders from the cache and translated so far hits=1200 misses=2",
    f"2026-12-23T01:00:08Z INFO metal frame summary frame=300 fps={{fps:.2f}} frame_ms={{1000.0/fps:.2f}} gpu_ms={{gpu_ms:.2f}} upload_ms=0.3 present_ms=0.2 worst_ms=33 hitches=0 gpu_errors={{gpu_errors}} skipped=0",
    f"2026-12-23T01:00:14Z INFO metal frame summary frame=500 fps={{fps:.2f}} frame_ms={{1000.0/fps:.2f}} gpu_ms={{gpu_ms:.2f}} upload_ms=0.3 present_ms=0.2 worst_ms=32 hitches=0 gpu_errors={{gpu_errors}} skipped=0",
]
(out / "hayt.log").write_text("\\n".join(log_lines) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )
        return runner, order_log

    def test_interleaved_ab_end_to_end_pass_and_report_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-ab-e2e-") as td:
            tmp = Path(td)
            runner, order_log = self._write_mock_runner(tmp, "pass")
            baseline = tmp / "baseline.json"
            baseline.write_text(
                json.dumps({
                    "max_gpu_errors": 0,
                    "max_hitches": 0,
                    "min_fps_med": 33.0,
                    "min_fps_p5": 32.0,
                    "require_warm_cache": True,
                }),
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ab_pr.main([
                    "--repo", str(tmp),
                    "--game", str(tmp / "title.exe"),
                    "--bench-dir", str(tmp),
                    "--out-dir", str(out_dir),
                    "--single-checkout",
                    "--pairs", "2",
                    "--cooldown", "0",
                    "--arm-a-env", "HAYT_TEST_ARM=A",
                    "--arm-b-env", "HAYT_TEST_ARM=B",
                    "--baseline-json", str(baseline),
                    "--runner", str(runner),
                ])
            self.assertEqual(rc, 0, buf.getvalue())
            order = [json.loads(line)["arm"] for line in order_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(order, ["A", "B", "A", "B"])
            report = (out_dir / "ab-report.md").read_text(encoding="utf-8")
            self.assertIn("+1.80", report)
            self.assertIn("intent=11223344", report)
            summary = json.loads((out_dir / "ab-summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["schedule"], ["A", "B", "A", "B"])
            self.assertEqual(summary["integrity_errors"], [])
            self.assertEqual(summary["baseline_failures"], [])

    def test_interleaved_ab_fails_on_manifest_intent_drift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-ab-drift-") as td:
            tmp = Path(td)
            runner, _ = self._write_mock_runner(tmp, "drift")
            out_dir = tmp / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ab_pr.main([
                    "--repo", str(tmp),
                    "--game", str(tmp / "title.exe"),
                    "--bench-dir", str(tmp),
                    "--out-dir", str(out_dir),
                    "--single-checkout",
                    "--pairs", "1",
                    "--cooldown", "0",
                    "--arm-a-env", "HAYT_TEST_ARM=A",
                    "--arm-b-env", "HAYT_TEST_ARM=B",
                    "--runner", str(runner),
                ])
            self.assertEqual(rc, 3)
            summary = json.loads((out_dir / "ab-summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertTrue(any("intent hash mismatch" in e for e in summary["integrity_errors"]))

    def test_interleaved_ab_fails_on_baseline_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-ab-reg-") as td:
            tmp = Path(td)
            runner, _ = self._write_mock_runner(tmp, "regress")
            baseline = tmp / "baseline.json"
            baseline.write_text(
                json.dumps({"max_gpu_errors": 0, "min_fps_med": 33.0, "require_warm_cache": True}),
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ab_pr.main([
                    "--repo", str(tmp),
                    "--game", str(tmp / "title.exe"),
                    "--bench-dir", str(tmp),
                    "--out-dir", str(out_dir),
                    "--single-checkout",
                    "--pairs", "1",
                    "--cooldown", "0",
                    "--arm-a-env", "HAYT_TEST_ARM=A",
                    "--arm-b-env", "HAYT_TEST_ARM=B",
                    "--baseline-json", str(baseline),
                    "--runner", str(runner),
                ])
            self.assertEqual(rc, 3)
            summary = json.loads((out_dir / "ab-summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertEqual(len(summary["baseline_failures"]), 2, summary["baseline_failures"])

    def test_interleaved_fg_burst_discovery_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-fg-burst-") as td:
            shots = Path(td)
            for name in ("t002s-b0.png", "t002s-b0-fg.png", "t002s-b1.png", "t002s-b2.png", "t002s-b2-fg.png"):
                (shots / name).write_bytes(b"png")
            real = check_burst_flicker.discover_bursts(shots)
            self.assertEqual([p.name for p in real["t002s"]], ["t002s-b0.png", "t002s-b1.png", "t002s-b2.png"])
            inter = check_burst_flicker.discover_interleaved_bursts(shots)
            self.assertEqual(
                [p.name for p in inter["t002s"]],
                ["t002s-b0-fg.png", "t002s-b0.png", "t002s-b1.png", "t002s-b2-fg.png", "t002s-b2.png"],
            )

    def test_chroma_blink_and_drift_metrics(self) -> None:
        px = check_burst_flicker.PIPE_W * check_burst_flicker.PIPE_H
        f0 = bytearray([100, 100, 100] * px)
        # Middle frame shifts R up by +40 and B down by -40 (constant luma ~100, strong chroma flash!)
        f1 = bytearray([100, 100, 100] * px)
        for y in range(check_burst_flicker.TILE_H):
            for x in range(check_burst_flicker.TILE_W):
                off = (y * check_burst_flicker.PIPE_W + x) * 3
                f1[off] = 140
                f1[off + 2] = 60
        f2 = bytearray([110, 110, 110] * px)
        res = check_burst_flicker.analyze_temporal_blink_raws([bytes(f0), bytes(f1), bytes(f2)])
        self.assertEqual(res["worst_chroma_tile"], [0, 0])
        self.assertGreater(res["worst_chroma_blink_tile_mean"], 75.0)
        self.assertAlmostEqual(res["burst_drift_luma"], 10.0, places=2)
        self.assertAlmostEqual(res["burst_drift_chroma"], 0.0, places=2)

    def test_run_bench_dry_run_supports_visual_interval_and_fg(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-rb-dry-") as td:
            tmp = Path(td)
            (tmp / "virage.dll").write_bytes(b"MZ")
            tracks = tmp / "tracks" / "zones"
            tracks.mkdir(parents=True)
            (tracks / "demo.toml").write_text(
                '[route]\nmotion = "actor"\nstart = [0, 0, 0]\nend = [10, 0, 0]\n\n[[passes]]\nname = "p1"\nseconds = 20\n',
                encoding="utf-8",
            )
            buf = io.StringIO()
            old_argv = sys.argv
            try:
                sys.argv = [
                    "run_bench.py",
                    "--repo", str(tmp),
                    "--game", str(tmp / "game.exe"),
                    "--mods-dir", str(tmp),
                    "--tracks-dir", str(tmp / "tracks"),
                    "--track", "demo",
                    "--visual-shots",
                    "--visual-capture", "metal",
                    "--visual-interval", "5",
                    "--visual-burst", "6",
                    "--visual-burst-stride", "1",
                    "--visual-fg",
                    "--dry-run",
                ]
                with redirect_stdout(buf):
                    rc = run_bench.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue().split("\n\nCommand:", 1)[0])
            self.assertEqual(payload["env_overrides"].get("HAYT_VISUAL_SHOT_FG"), "1")
            self.assertIn("HAYT_VISUAL_SHOT_DIR", payload["env_overrides"])

    def test_run_bench_dry_run_mast_uses_c_and_e_drives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-rb-mast-") as td:
            tmp = Path(td)
            (tmp / "virage.dll").write_bytes(b"MZ")
            tracks = tmp / "tracks" / "zones"
            tracks.mkdir(parents=True)
            (tracks / "demo.toml").write_text(
                '[route]\nmotion = "actor"\nstart = [0, 0, 0]\nend = [10, 0, 0]\n\n[[passes]]\nname = "p1"\nseconds = 20\n',
                encoding="utf-8",
            )
            buf = io.StringIO()
            old_argv = sys.argv
            try:
                sys.argv = [
                    "run_bench.py",
                    "--repo", str(tmp),
                    "--game", str(tmp / "game.exe"),
                    "--mods-dir", str(tmp),
                    "--tracks-dir", str(tmp / "tracks"),
                    "--track", "demo",
                    "--runtime", "arm64-mast",
                    "--dry-run",
                ]
                with redirect_stdout(buf):
                    rc = run_bench.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            payload = json.loads(text.split("\n\nCommand:", 1)[0])
            env = payload["env_overrides"]
            self.assertEqual(env["BENCHMARK_GAME_EXE"], r"E:\game.exe")
            self.assertTrue(env["HAYT_MODS_DIR"].startswith("C:\\hayt-bench\\"))
            self.assertTrue(env["BENCHMARK_RUN_DIR"].startswith("C:\\hayt-bench\\"))
            for key in ("HAYT_MODS_DIR", "BENCHMARK_RUN_DIR", "BENCHMARK_METRICS_DIR", "BENCHMARK_FRAME_FILE", "BENCHMARK_GAME_EXE"):
                self.assertFalse(env[key].startswith("Z:"), f"{key} must not use Z: under Mast: {env[key]}")
            self.assertNotIn("HAYT_WINE_ARM64", env)
            for opt_key in (
                "BENCHMARK_FLIGHT_VIA",
                "BENCHMARK_FLIGHT_HOUR_CHANGES",
                "BENCHMARK_FLIGHT_PATH",
                "BENCHMARK_FLIGHT_PEDESTRIAN_DENSITY",
                "BENCHMARK_FLIGHT_VEHICLE_DENSITY",
            ):
                self.assertEqual(env[opt_key], " ")
            self.assertIn("--runtime arm64-mast", text)

    def test_find_surviving_game_pids_excludes_ancestors_and_cli_wrappers(self) -> None:
        ps_lines = [
            "100 1 /bin/bash bash run.sh",
            "200 100 ./target/release/hayt ./target/release/hayt bench run --game /tmp/demo.exe --runtime arm64-mast",
            "300 200 /usr/bin/python3 python3 tools/bench/run_bench.py --game /tmp/demo.exe",
            "400 1 ./target/release/hayt ./target/release/hayt bench run --game /tmp/demo.exe --runtime arm64-crossarch",
            "500 1 /opt/wine/bin/wine64-preloader /opt/wine/bin/wine hayt-rt.exe run --execute demo.exe",
            "600 1 /tmp/mast.framework/Helpers/mast-host mast-host hayt-rt.exe run --execute demo.exe",
            "700 1 /tmp/other/app other-app --note demo.exe",
        ]
        self.assertEqual(
            run_bench.find_surviving_game_pids(
                ps_lines,
                my_pid=300,
                runtime="arm64-mast",
                game_name="demo.exe",
            ),
            [500, 600],
        )
        self.assertEqual(
            run_bench.find_surviving_game_pids(
                ps_lines,
                my_pid=300,
                runtime="arm64-crossarch",
                game_name="demo.exe",
            ),
            [500],
        )

    def _make_fake_shader_repo(self, root: Path, *, shader_body: str = "fn a() {}", ext_ver: str = "1.0.0", own_ver: str = "0.1.0") -> Path:
        shader_src = root / "crates" / "hayt-shader" / "src"
        shader_src.mkdir(parents=True, exist_ok=True)
        (root / "crates" / "hayt-shader" / "Cargo.toml").write_text('[package]\nname = "hayt-shader"\n', encoding="utf-8")
        (root / "crates" / "hayt-shader" / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
        (shader_src / "lib.rs").write_text(shader_body, encoding="utf-8")
        (root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.88.0"\n', encoding="utf-8")
        (root / "Cargo.lock").write_text(
            f'version = 4\n\n[[package]]\nname = "hayt-shader"\nversion = "{own_ver}"\n\n'
            f'[[package]]\nname = "ext-dep"\nversion = "{ext_ver}"\nsource = "registry+https://example.invalid"\n',
            encoding="utf-8",
        )
        return root

    def _make_populated_cache(self, root: Path, shader_bucket: str = "aaaa1111bbbb2222") -> Path:
        sdir = root / "shaders" / shader_bucket
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "00.metallib").write_bytes(b"MTLB")
        mcache = root / "metal-cache-m4-v2-test"
        mcache.mkdir(parents=True, exist_ok=True)
        (mcache / "00.bin").write_bytes(b"1")
        (mcache / "01.bin").write_bytes(b"2")
        pdir = root / "pipelines"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "early-pipelines.txt").write_text("early\n", encoding="utf-8")
        (pdir / "prebuilt-metal-pipelines.txt").write_text("prebuilt\n", encoding="utf-8")
        idir = root / "images"
        idir.mkdir(parents=True, exist_ok=True)
        (idir / "img.bin").write_bytes(b"img")
        return root

    def test_compute_shader_inputs_digest_ignores_own_version_and_docs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-digest-") as td:
            repo = self._make_fake_shader_repo(Path(td))
            base = run_bench.compute_shader_inputs_digest(repo)
            self.assertEqual(len(base), 24)
            # Non-shader doc edits and workspace crate version bumps keep the same digest.
            (repo / "README.md").write_text("hello\n", encoding="utf-8")
            self._make_fake_shader_repo(repo, own_ver="0.2.0")
            self.assertEqual(run_bench.compute_shader_inputs_digest(repo), base)
            # Shader source edit changes digest.
            self._make_fake_shader_repo(repo, shader_body="fn b() {}", own_ver="0.2.0")
            changed_src = run_bench.compute_shader_inputs_digest(repo)
            self.assertNotEqual(changed_src, base)
            # External dependency version bump changes digest.
            self._make_fake_shader_repo(repo, shader_body="fn b() {}", ext_ver="2.0.0", own_ver="0.2.0")
            self.assertNotEqual(run_bench.compute_shader_inputs_digest(repo), changed_src)

    def test_build_warm_key_tracks_shader_digest_not_repo_sha(self) -> None:
        track = Path("/tmp/fake-track.toml")
        k1, _ = run_bench.build_warm_key(
            track_path=track,
            console="series-x",
            rays="1",
            hayt_metal4="default",
            runtime="arm64-mast",
            shader_dirs=["aaaa1111bbbb2222"],
            shader_inputs_digest="111122223333444455556666",
        )
        k2, _ = run_bench.build_warm_key(
            track_path=track,
            console="series-x",
            rays="1",
            hayt_metal4="default",
            runtime="arm64-mast",
            shader_dirs=["aaaa1111bbbb2222"],
            shader_inputs_digest="111122223333444455556666",
        )
        k3, _ = run_bench.build_warm_key(
            track_path=track,
            console="series-x",
            rays="1",
            hayt_metal4="default",
            runtime="arm64-mast",
            shader_dirs=["aaaa1111bbbb2222"],
            shader_inputs_digest="999988887777666655554444",
        )
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_cache_needs_offline_prewarm_matrix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-prewarm-mat-") as td:
            root = Path(td)
            repo = self._make_fake_shader_repo(root / "repo")
            digest = run_bench.compute_shader_inputs_digest(repo)

            empty = root / "empty"
            empty.mkdir()
            need, _ = run_bench.cache_needs_offline_prewarm(empty, digest, {}, repo)
            self.assertTrue(need)

            cache = self._make_populated_cache(root / "cache")
            need, _ = run_bench.cache_needs_offline_prewarm(cache, digest, {"_prewarm": {"shader_inputs_digest": digest}}, repo)
            self.assertFalse(need)

            need, reason = run_bench.cache_needs_offline_prewarm(cache, digest, {"_prewarm": {"shader_inputs_digest": "deadbeef00000000"}}, repo)
            self.assertTrue(need)
            self.assertIn("shader inputs changed", reason)

            # Legacy un-stamped cache: older than shader source -> prewarm; newer -> skip.
            lib = cache / "shaders" / "aaaa1111bbbb2222" / "00.metallib"
            for f in run_bench._shader_input_files(repo):
                os.utime(f, (2000, 2000))
            os.utime(lib, (1000, 1000))
            need, _ = run_bench.cache_needs_offline_prewarm(cache, digest, {}, repo)
            self.assertTrue(need)
            os.utime(lib, (3000, 3000))
            need, _ = run_bench.cache_needs_offline_prewarm(cache, digest, {}, repo)
            self.assertFalse(need)

    def test_prune_stale_cache_entries_preserves_early_pipelines_and_images(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-prune-") as td:
            cache = self._make_populated_cache(Path(td) / "cache")
            (cache / ".bench-warm.json").write_text("{}", encoding="utf-8")
            removed = run_bench.prune_stale_cache_entries(cache)
            self.assertIn("shaders/aaaa1111bbbb2222", removed)
            self.assertIn("metal-cache-m4-v2-test", removed)
            self.assertIn("pipelines/prebuilt-metal-pipelines.txt", removed)
            self.assertIn(".bench-warm.json", removed)
            self.assertTrue((cache / "pipelines" / "early-pipelines.txt").is_file())
            self.assertTrue((cache / "images" / "img.bin").is_file())
            self.assertFalse((cache / "pipelines" / "prebuilt-metal-pipelines.txt").exists())

    def test_clone_cache_cow_and_dry_run_flags(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-clone-") as td:
            tmp = Path(td)
            src = self._make_populated_cache(tmp / "master")
            dst = tmp / "copy"
            run_bench.clone_cache_cow(src, dst)
            self.assertTrue((dst / "shaders" / "aaaa1111bbbb2222" / "00.metallib").is_file())

            repo = self._make_fake_shader_repo(tmp / "repo")
            (tmp / "virage.dll").write_bytes(b"MZ")
            tracks = tmp / "tracks" / "zones"
            tracks.mkdir(parents=True)
            (tracks / "demo.toml").write_text(
                '[route]\nmotion = "actor"\nstart = [0, 0, 0]\nend = [10, 0, 0]\n\n[[passes]]\nname = "p1"\nseconds = 20\n',
                encoding="utf-8",
            )
            buf = io.StringIO()
            old_argv = sys.argv
            try:
                sys.argv = [
                    "run_bench.py",
                    "--repo", str(repo),
                    "--game", str(tmp / "game.exe"),
                    "--mods-dir", str(tmp),
                    "--tracks-dir", str(tmp / "tracks"),
                    "--track", "demo",
                    "--clone-cache", str(src),
                    "--dry-run",
                ]
                with redirect_stdout(buf):
                    rc = run_bench.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue().split("\n\nCommand:", 1)[0])
            cp = payload["cache_policy"]
            self.assertEqual(cp["clone_cache_source"], str(src.resolve()))
            self.assertEqual(cp["shader_inputs_digest"], run_bench.compute_shader_inputs_digest(repo))

            # Combining --clone-cache and --cache-dir must be rejected.
            old_argv = sys.argv
            try:
                sys.argv = [
                    "run_bench.py",
                    "--repo", str(repo),
                    "--game", str(tmp / "game.exe"),
                    "--mods-dir", str(tmp),
                    "--tracks-dir", str(tmp / "tracks"),
                    "--track", "demo",
                    "--clone-cache", str(src),
                    "--cache-dir", str(dst),
                    "--dry-run",
                ]
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                    run_bench.main()
                self.assertEqual(ctx.exception.code, 2)
            finally:
                sys.argv = old_argv

    def test_resolve_runtime_and_ab_pr_mast_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-rt-") as td:
            repo = Path(td)
            old_env = os.environ.pop("HAYT_ARM64_TRANSLATOR", None)
            try:
                # Explicit runtime passes straight through.
                self.assertEqual(run_bench.resolve_runtime("arm64-fex", repo, probe_system=False), "arm64-fex")
                self.assertEqual(run_bench.resolve_runtime("arm64-mast", repo, probe_system=False), "arm64-mast")
                # Without env, CLI, or Mast helper, falls back to arm64-crossarch when system probe is disabled.
                self.assertEqual(run_bench.resolve_runtime("auto", repo, probe_system=False), "arm64-crossarch")
                # Local target/mast helper selects arm64-mast.
                mast_bin = repo / "target/mast/mast.framework/Versions/Current/Helpers/mast"
                mast_bin.parent.mkdir(parents=True)
                mast_bin.write_bytes(b"")
                self.assertEqual(run_bench.resolve_runtime("auto", repo, probe_system=False), "arm64-mast")
                # HAYT_ARM64_TRANSLATOR overrides auto detection.
                for val, expected in (("fex", "arm64-fex"), ("crossarch", "arm64-crossarch"), ("mast", "arm64-mast")):
                    os.environ["HAYT_ARM64_TRANSLATOR"] = val
                    self.assertEqual(run_bench.resolve_runtime("auto", repo, probe_system=False), expected)
            finally:
                if old_env is None:
                    os.environ.pop("HAYT_ARM64_TRANSLATOR", None)
                else:
                    os.environ["HAYT_ARM64_TRANSLATOR"] = old_env

        for rt in ("auto", "arm64-mast"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ab_pr.main(["--dry-run", "--runtime", rt, "--profile", "bench-seriesx-1440p-nofg"])
            self.assertEqual(rc, 0)
            self.assertIn(f"runtime={rt}", buf.getvalue())

    def test_spawn_shot_helpers_and_cli_flags(self) -> None:
        self.assertIsNone(run_bench.parse_frame_summary_readiness("ordinary log line"))
        self.assertEqual(
            run_bench.parse_frame_summary_readiness(
                "\x1b[32mINFO\x1b[0m metal frame summary frame=1200 fps=40.0 gpu_ms=14.3 skipped=55"
            ),
            (14.3, 55),
        )
        self.assertEqual(run_bench.format_shot_trigger("00-spawn-1"), "00-spawn-1 1 4\n")
        self.assertEqual(run_bench.format_shot_trigger("00-spawn-2", burst=99, stride=0), "00-spawn-2 16 1\n")

        with tempfile.TemporaryDirectory(prefix="hayt-spawn-flag-") as td:
            tmp = Path(td)
            repo = tmp / "repo"
            repo.mkdir()
            (tmp / "game.exe").write_bytes(b"")
            (tmp / "virage.dll").write_bytes(b"")
            tracks = tmp / "tracks" / "zones"
            tracks.mkdir(parents=True)
            (tracks / "demo.toml").write_text(
                '[route]\nmotion = "actor"\nstart = [0, 0, 0]\nend = [10, 0, 0]\n\n[[passes]]\nname = "p1"\nseconds = 20\n',
                encoding="utf-8",
            )
            cases = [
                (["--visual-shots"], False, False),
                (["--visual-shots", "--spawn-shot"], True, False),
                (["--visual-shots", "--spawn-shot", "--no-spawn-shot"], False, False),
                (["--spawn-shot-only"], True, True),
            ]
            for extra, want_spawn, want_only in cases:
                buf = io.StringIO()
                old_argv = sys.argv
                try:
                    sys.argv = [
                        "run_bench.py",
                        "--repo", str(repo),
                        "--game", str(tmp / "game.exe"),
                        "--mods-dir", str(tmp),
                        "--tracks-dir", str(tmp / "tracks"),
                        "--track", "demo",
                        "--dry-run",
                        *extra,
                    ]
                    with redirect_stdout(buf):
                        rc = run_bench.main()
                finally:
                    sys.argv = old_argv
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue().split("\n\nCommand:", 1)[0])
                self.assertEqual(payload["spawn_shot"], want_spawn, extra)
                self.assertEqual(payload["spawn_shot_only"], want_only, extra)

    def test_spawn_world_entry_and_scratch_profile_helpers(self) -> None:
        self.assertTrue(
            run_bench.parse_spawn_world_entered(
                "\x1b[32mINFO\x1b[0m controls: map / menu state changed map=false playing=true"
            )
        )
        self.assertTrue(
            run_bench.parse_spawn_world_entered(
                "HAYT_KEYS menu: Enter not pressed again in this run, from 32.0 s: frame 900 ran 512 draws, over 50: the world"
            )
        )
        self.assertFalse(
            run_bench.parse_spawn_world_entered(
                "controls: map / menu state changed map=false playing=false"
            )
        )
        self.assertFalse(
            run_bench.parse_spawn_world_entered(
                "metal frame summary frame=236 fps=30.0 gpu_ms=8.1 skipped=0"
            )
        )

        with tempfile.TemporaryDirectory(prefix="hayt-spawn-saves-") as td:
            root = Path(td)
            support = root / "support"
            support.mkdir()
            self.assertEqual(run_bench.resolve_host_saves_dir(support), support / "Saves")
            custom = root / "custom-saves"
            (support / "saves-folder").write_text(f"{custom}\n", encoding="utf-8")
            self.assertEqual(run_bench.resolve_host_saves_dir(support), custom)

            saves = root / "saves"
            self.assertFalse(run_bench.has_completed_first_run_profile(saves))
            title_dir = saves / "TITLE001"
            title_dir.mkdir(parents=True)
            (title_dir / "settings.ini").write_text("ok=1\n", encoding="utf-8")
            self.assertFalse(run_bench.has_completed_first_run_profile(saves))

            xml = title_dir / "storage" / "settings" / "settings.xml"
            xml.parent.mkdir(parents=True)
            xml.write_text("<settings/>\n", encoding="utf-8")
            self.assertTrue(run_bench.has_completed_first_run_profile(saves))

            # Also verify profile-container detection independent of settings.xml.
            saves_alt = root / "saves-alt"
            prof = saves_alt / "TITLE001" / "saves" / "acct" / "user" / "SettingsProfileSettings~abc"
            prof.parent.mkdir(parents=True)
            prof.write_bytes(b"data")
            self.assertTrue(run_bench.has_completed_first_run_profile(saves_alt))

            # seed_scratch_saves copies real data and skips temp/, Backups/, and .hayt-synced-at.
            (title_dir / "temp").mkdir()
            (title_dir / "temp" / "telemetrycache.dat").write_bytes(b"tmp")
            (saves / "Backups").mkdir()
            (saves / "Backups" / "old.sav").write_bytes(b"old")
            (saves / ".hayt-synced-at").write_text("", encoding="utf-8")
            scratch = root / "scratch"
            run_bench.seed_scratch_saves(saves, scratch)
            self.assertTrue((scratch / "TITLE001" / "storage" / "settings" / "settings.xml").is_file())
            self.assertTrue((scratch / "TITLE001" / "settings.ini").is_file())
            self.assertFalse((scratch / "TITLE001" / "temp").exists())
            self.assertFalse((scratch / "Backups").exists())
            self.assertFalse((scratch / ".hayt-synced-at").exists())

    def test_spawn_shot_fast_fails_without_first_run_profile(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="hayt-spawn-missing-") as td:
            root = Path(td)
            run_dir = root / "run"
            empty_saves = root / "empty-saves"
            empty_saves.mkdir()
            old_data_dir = os.environ.pop("HAYT_DATA_DIR", None)
            old_keys = os.environ.pop("HAYT_KEYS", None)
            try:
                with (
                    mock.patch.object(run_bench.subprocess, "Popen") as popen_mock,
                    redirect_stderr(io.StringIO()) as err_buf,
                ):
                    res = run_bench.run_spawn_visual_check(
                        hayt_cmd=["hayt"],
                        repo=root,
                        game=root / "game.exe",
                        profile="16gb-safe",
                        runtime="arm64-crossarch",
                        run_dir=run_dir,
                        extra_env={},
                        startup_timeout=60,
                        host_saves_dir=empty_saves,
                    )
                popen_mock.assert_not_called()
                self.assertFalse(res["ok"])
                self.assertEqual(res["abort_reason"], "spawn_profile_missing")
                self.assertFalse(res["profile_seeded"])
                self.assertFalse(res["world_entered"])
                self.assertIn("no completed first-run profile", err_buf.getvalue())
                manifest = json.loads(
                    (run_dir / "visual-shots" / "spawn-shots-manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["abort_reason"], "spawn_profile_missing")
            finally:
                if old_data_dir is not None:
                    os.environ["HAYT_DATA_DIR"] = old_data_dir
                if old_keys is not None:
                    os.environ["HAYT_KEYS"] = old_keys


def _synthetic_summary(
    sec: int,
    fps: float,
    frame_ms: float,
    gpu_ms: float,
    *,
    worst_ms: int = 33,
    hitches: int = 0,
    gpu_errors: int = 0,
    skipped: int = 0,
    wrapped_mib: int = 9200,
    physical_mib: int = 2700,
) -> str:
    ts = f"2026-12-28T06:{sec // 60:02d}:{sec % 60:02d}.000Z"
    return (
        f"\x1b[2m{ts}\x1b[0m INFO hayt_gpu::metal: metal frame summary "
        f"frame={sec * 8} fps={fps:.2f} frame_ms={frame_ms:.1f} gpu_ms={gpu_ms:.1f} "
        f"worst_ms={worst_ms} hitches={hitches} gpu_errors={gpu_errors} skipped={skipped} "
        f"wrapped_mib={wrapped_mib} physical_mib={physical_mib}"
    )


def _synthetic_cpu(sec: int, p99_ms: float, over_100ms: int = 0) -> str:
    ts = f"2026-12-28T06:{sec // 60:02d}:{sec % 60:02d}.000Z"
    return (
        f"{ts} INFO hayt_gpu::metal: metal cpu breakdown "
        f"frame={sec * 8} sync_ms=3.0 sub_ms=0.2 p50_ms=25.0 p95_ms=28.0 "
        f"p99_ms={p99_ms:.1f} max_ms=34.0 over_100ms={over_100ms}"
    )


class BenchReportTests(unittest.TestCase):
    def _query_map(self, url: str) -> dict[str, str]:
        import urllib.parse

        parsed = urllib.parse.urlparse(url)
        return {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}

    def test_sanitize_scrubs_paths_ansi_and_exe(self) -> None:
        raw = (
            "\x1b[32mexe=/Users/alice/Games/Title.exe "
            "win=Z:\\Users\\bob\\Demo\\game.exe other=Z:\\Folder\\mod.dll\x1b[0m"
        )
        cleaned = report_bench.sanitize(raw)
        self.assertNotIn("\x1b[", cleaned)
        self.assertNotIn("/Users/", cleaned)
        self.assertNotIn("Z:\\", cleaned)
        self.assertNotIn(".exe", cleaned)

    def test_standalone_log_filters_menus_trims_warmup_and_formats_v21(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hayt.log"
            lines = [
                "2026-12-28T06:00:00.000Z INFO hayt-run: profile=bench-seriesx-1440p-nofg "
                "intent=aaaa1111 effective=bbbb2222 | console=series-x out=2560x1440 "
                "up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | "
                "overrides=1 fallbacks=0 warnings=0",
                "hayt_metal: shader cache /Users/alice/Library/Caches/hayt/metal-cache "
                "(compiler=metal4, 180 shards read, req_tpg=1)",
                "2026-12-28T06:00:02.000Z INFO shaders from the cache and translated so far hits=4800 misses=2",
                _synthetic_summary(5, 118.0, 8.4, 0.9),   # menu: filtered
                _synthetic_summary(10, 150.0, 6.6, 4.0),  # >140 fps: filtered
                _synthetic_summary(15, 20.0, 50.0, 40.0), # warmup 1: trimmed
                _synthetic_summary(20, 22.0, 45.0, 39.0), # warmup 2: trimmed
            ]
            fps_vals = [30.0, 35.0, 40.0, 42.0, 44.0, 45.0]
            for i, fps in enumerate(fps_vals):
                sec = 25 + i * 5
                lines.append(
                    _synthetic_summary(
                        sec,
                        fps,
                        1000.0 / fps,
                        24.0,
                        worst_ms=55 if i == 0 else 33,
                        hitches=1 if i == 2 else 0,
                        gpu_errors=2 if i >= 4 else 0,
                        skipped=3 if i == 1 else 0,
                        wrapped_mib=9000 + i * 100,
                        physical_mib=2500 + i * 50,
                    )
                )
                lines.append(_synthetic_cpu(sec, 29.0 + i, over_100ms=1 if i == 0 else 0))
            lines.append(
                "2026-12-28T06:01:35.000Z INFO shaders from the cache and translated so far hits=4834 misses=4"
            )
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")

            res = report_bench.generate_report(
                log,
                chip_override="Apple M4 Max",
                ram_gb_override=64,
                sha_override="abcdef0",
                dirty_override=False,
                peak_ram_gb=15.2,
                swap_delta_mib=0,
                thermal="level 1 (Fair)",
                power_override="AC power",
            )
            self.assertFalse(res["scripted"])
            self.assertTrue(res["warm_cache"])
            self.assertEqual(res["over_100ms"], 1)
            self.assertEqual(res["overall"]["peak_wrapped_mib"], 9500)
            self.assertEqual(res["overall"]["peak_physical_mib"], 2750)
            self.assertIn("1 frames >100 ms", res["metrics_line"])
            self.assertIn("30s measured / 1m 35s total crash-free", res["stability_line"])
            self.assertIn("1 frames >100 ms", res["stability_line"])
            self.assertIn("Zero Wine / Zero Rosetta", res["markdown"])
            self.assertIn("1 frames >100 ms", res["markdown"])
            self.assertNotIn("/Users/", res["markdown"])
            self.assertNotIn(".exe", res["markdown"])
            self.assertNotIn("100% draw", res["visuals_line"])

            q = self._query_map(res["submit_url"])
            self.assertEqual(q["template"], "benchmark_report.yml")
            self.assertEqual(q["project"], "Hayt")
            self.assertNotIn("track", q)
            self.assertNotIn("scene", q)
            self.assertIn("1 frames >100 ms", q["metrics"])
            self.assertIn("measured /", q["stability"])
            self.assertIn("Frame Generation OFF", q["fg_mode"])

    def test_standalone_warm_cache_scales_skipped_draws_by_windows(self) -> None:
        def _run_with_skipped(per_window: int) -> dict[str, object]:
            with tempfile.TemporaryDirectory(prefix="hayt-report-warm-") as td:
                log = Path(td) / "hayt.log"
                lines = [
                    "hayt-run: profile=default intent=aaaa1111 effective=bbbb2222 | console=series-s out=1920x1080 up=metalfx/balanced rays=0 fg=0 hdr=0 | host=apple7/32g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                    "hayt_metal: shader cache /tmp/cache (compiler=metal4, 119 shards read, req_tpg=1)",
                    "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=3600 misses=1",
                ]
                for i in range(52):
                    lines.append(
                        _synthetic_summary(
                            5 + i * 5,
                            12.0,
                            83.3,
                            80.0,
                            skipped=per_window,
                        )
                    )
                log.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return report_bench.generate_report(
                    log,
                    chip_override="Apple M1 Max",
                    ram_gb_override=32,
                    sha_override="abcdef0",
                    dirty_override=False,
                )

        warm_res = _run_with_skipped(5)
        self.assertEqual(warm_res["overall"]["windows"], 40)
        self.assertEqual(warm_res["overall"]["skipped_draws"], 200)
        self.assertTrue(warm_res["warm_cache"])

        cold_res = _run_with_skipped(10)
        self.assertEqual(cold_res["overall"]["windows"], 40)
        self.assertEqual(cold_res["overall"]["skipped_draws"], 400)
        self.assertFalse(cold_res["warm_cache"])
        self.assertIn("flight_skipped_draws=400>240", cold_res["cache"]["cold_reasons"])

    def test_metal3_pipeline_archives_read_marks_warm_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-bench-m3-") as td:
            run_dir = Path(td)
            markers = [
                {"event": "pass", "name": "1", "qpc_ticks": 1000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "phase", "name": "flight", "qpc_ticks": 2000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "finish", "name": "flyover", "qpc_ticks": 22000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:20Z"},
            ]
            (run_dir / "phase-markers.json").write_text(json.dumps(markers), encoding="utf-8")
            log_lines = [
                f"2026-12-23T00:59:55Z INFO {SAMPLE_MANIFEST_A}",
                "2026-12-23T00:59:56Z hayt_metal: shader cache /tmp/cache (compiler=metal3, 42 pipeline archives read)",
                "2026-12-23T00:59:58Z INFO shaders from the cache and translated so far hits=3000 misses=1",
                "2026-12-23T01:00:08Z INFO metal frame summary frame=300 fps=22.0 frame_ms=45.4 gpu_ms=40.0 upload_ms=0.4 present_ms=0.2 worst_ms=50 hitches=0 gpu_errors=0 skipped=0",
                "2026-12-23T01:00:14Z INFO metal frame summary frame=500 fps=22.5 frame_ms=44.4 gpu_ms=39.5 upload_ms=0.3 present_ms=0.2 worst_ms=49 hitches=0 gpu_errors=0 skipped=0",
            ]
            (run_dir / "hayt.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            res = score_log.score_run(run_dir)
            self.assertEqual(res["cache"]["compiler"], "metal3")
            self.assertEqual(res["cache"]["shards_read"], 42)
            self.assertTrue(res["cache"]["warm"], res["cache"])

        def _standalone(cache_line: str) -> dict[str, object]:
            with tempfile.TemporaryDirectory(prefix="hayt-report-m3-") as td:
                log = Path(td) / "hayt.log"
                lines = [
                    "hayt-run: profile=16gb-safe intent=aaaa1111 effective=bbbb2222 | console=series-s out=1280x720 up=metalfx/50% rays=0 fg=0 hdr=0 | host=apple7/16g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                    cache_line,
                    "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=3000 misses=1",
                ]
                for i in range(5):
                    lines.append(_synthetic_summary(5 + i * 5, 22.0, 45.4, 40.0, skipped=0))
                log.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return report_bench.generate_report(
                    log,
                    chip_override="Apple M1",
                    ram_gb_override=16,
                    sha_override="abcdef0",
                    dirty_override=False,
                )

        pruned = _standalone(
            "hayt_metal: shader cache /tmp/cache (compiler=metal3, 18 pipeline archives read, some made by another macOS removed)"
        )
        self.assertEqual(pruned["cache"]["compiler"], "metal3")
        self.assertEqual(pruned["cache"]["shards_read"], 18)
        self.assertTrue(pruned["warm_cache"])
        self.assertIn("WARM (18 Metal shards read, metal3)", pruned["markdown"])

        cold = _standalone(
            "hayt_metal: shader cache /tmp/cache (compiler=metal3, 0 pipeline archives read)"
        )
        self.assertEqual(cold["cache"]["compiler"], "metal3")
        self.assertEqual(cold["cache"]["shards_read"], 0)
        self.assertFalse(cold["warm_cache"])

    def test_long_standalone_log_trims_12_warmup_windows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hayt.log"
            lines = [
                "2026-12-28T06:00:00.000Z INFO hayt-run: profile=default console=series-s "
                "out=1920x1080 up=metalfx/balanced rays=0 fg=0 hdr=0 | "
                "host=apple9/16g/macos27/arm64-crossarch | overrides=0 fallbacks=0 warnings=0",
                "hayt_metal: shader cache /tmp/c (compiler=metal4, 10 shards read, req_tpg=1)",
                "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=100 misses=80",
            ]
            for i in range(32):
                fps = 15.0 if i < 12 else 40.0
                lines.append(_synthetic_summary(5 + i * 5, fps, 1000.0 / fps, 22.0))
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")

            res = report_bench.generate_report(log, chip_override="Apple M4", ram_gb_override=16)
            self.assertEqual(res["overall"]["windows"], 20)
            self.assertAlmostEqual(res["overall"]["fps_med"], 40.0, places=2)
            self.assertFalse(res["warm_cache"])
            self.assertIn("ARM64 Wine CrossArch", res["markdown"])

    def test_scripted_run_dir_and_scene_inference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_dir.mkdir()
            (run_dir / "run-meta.json").write_text(
                json.dumps(
                    {
                        "track": "virage-reference/vice-city-downtown-1",
                        "repo_sha": "7bd38832",
                        "passes": [{"index": 1, "zone": "vice-city-downtown-1", "name": "day-night"}],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "phase-markers.json").write_text(
                json.dumps(
                    [
                        {"event": "pass", "name": "1", "qpc_hz": 1000, "qpc_ticks": 0},
                        {"event": "phase", "name": "flight", "wall_utc": "2026-12-28T06:00:10.000Z", "qpc_hz": 1000, "qpc_ticks": 10000},
                        {"event": "finish", "name": "flyover", "wall_utc": "2026-12-28T06:00:40.000Z", "qpc_hz": 1000, "qpc_ticks": 40000},
                    ]
                ),
                encoding="utf-8",
            )
            log_lines = [
                "2026-12-28T06:00:00.000Z INFO hayt-run: profile=bench-seriesx-1440p-nofg "
                "console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
                "host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                "hayt_metal: shader cache /tmp/c (compiler=metal4, 50 shards read, req_tpg=1)",
                "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=900 misses=0",
                _synthetic_summary(16, 38.0, 26.3, 25.0),
                _synthetic_cpu(16, 30.0, over_100ms=0),
                _synthetic_summary(21, 39.0, 25.6, 24.8),
                _synthetic_cpu(21, 29.0, over_100ms=0),
                _synthetic_summary(26, 40.0, 25.0, 24.5),
                _synthetic_cpu(26, 28.0, over_100ms=0),
                "2026-12-28T06:00:45.000Z INFO shaders from the cache and translated so far hits=905 misses=0",
            ]
            (run_dir / "hayt.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            res = report_bench.generate_report(run_dir, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertTrue(res["scripted"])
            self.assertEqual(res["scene"], "VIrage Reference (6-Zone Standard Benchmark)")
            self.assertEqual(
                report_bench.infer_scene(
                    {
                        "track": "vice-city-downtown-1",
                        "track_path": "/path/virage-macos/tracks/zones/vice-city-downtown-1.toml",
                    },
                    [{"name": "day-night", "zone": "vice-city-downtown-1"}],
                    None,
                ),
                "Other Scripted Benchmark",
            )
            self.assertEqual(res["measured_seconds"], 30.0)
            self.assertEqual(res["total_seconds"], 45.0)
            self.assertIn("30s measured / 45s total crash-free", res["stability_line"])
            q = self._query_map(res["submit_url"])
            self.assertEqual(q["scene"], "VIrage Reference (6-Zone Standard Benchmark)")
            self.assertNotIn("track", q)

    def test_supports_frame_gen_sessions_require_fg_off_latest_and_cli_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fg_log = Path(td) / "fg.log"
            fg_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-x fg=1 out=2560x1440 up=metalfx/balanced rays=1 hdr=0 | host=apple9/64g/macos27/arm64-mast",
                        _synthetic_summary(5, 40.0, 25.0, 24.0),
                        _synthetic_summary(10, 42.0, 23.8, 23.0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fg_res = report_bench.generate_report(fg_log, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertEqual(fg_res["frame_gen_mode"], "metalfx")
            self.assertEqual(
                fg_res["fg_mode"],
                "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)",
            )
            self.assertIn("MetalFX FG ON", fg_res["markdown"])
            fg_q = self._query_map(fg_res["submit_url"])
            self.assertEqual(fg_q["fg_mode"], fg_res["fg_mode"])
            self.assertIn("(FG on)", fg_q["title"])
            self.assertNotIn("track", fg_q)
            with self.assertRaises(report_bench.ReportError):
                report_bench.generate_report(fg_log, require_fg_off=True)

            rs_log = Path(td) / "fg_redstone.log"
            rs_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-x fg=redstone out=2560x1440 up=fsr4/balanced rays=1 hdr=0 | host=apple9/64g/macos27/arm64-mast",
                        _synthetic_summary(5, 38.0, 26.3, 25.0),
                        _synthetic_summary(10, 40.0, 25.0, 24.0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rs_res = report_bench.generate_report(rs_log, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertEqual(rs_res["frame_gen_mode"], "redstone")
            self.assertEqual(
                rs_res["fg_mode"],
                "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)",
            )
            self.assertIn("AMD Redstone FG ON", rs_res["markdown"])
            with self.assertRaises(report_bench.ReportError):
                report_bench.generate_report(rs_log, require_fg_off=True)

            for fg_tok, expected_variant, expected_v22_mode in (
                ("redstone", "2x", "redstone/2x"),
                ("redstone/2x", "2x", "redstone/2x"),
                ("redstone/3x", "3x", "redstone/3x"),
                ("redstone/4x", "4x", "redstone/4x"),
                ("redstone/auto", "Auto", "redstone/auto"),
                ("redstone/extrap", "6-DOF Extrap", "redstone/extrap"),
                ("redstone/ane-worker", "2x, ANE Worker", "redstone/2x/ane-worker"),
                ("redstone/3x/ane-worker", "3x, ANE Worker", "redstone/3x/ane-worker"),
                ("redstone/auto/ane-worker", "Auto, ANE Worker", "redstone/auto/ane-worker"),
            ):
                var_log = Path(td) / f"fg_{fg_tok.replace('/', '_')}.log"
                lines = [
                    f"2026-12-28T06:00:00.000Z INFO hayt-run: console=series-s fg={fg_tok} out=1920x1080 up=fsr4/balanced rays=1 hdr=0 | host=apple10/16g/macos27/arm64-mast",
                    _synthetic_summary(5, 22.0, 45.4, 40.0),
                    _synthetic_cpu(5, 48.0, 0),
                    _synthetic_summary(10, 24.0, 41.6, 38.0),
                    _synthetic_cpu(10, 44.0, 0),
                ]
                var_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
                var_res = report_bench.generate_report(var_log, chip_override="Apple M5", ram_gb_override=16)
                self.assertEqual(var_res["frame_gen_mode"], "redstone")
                self.assertIn(f"AMD Redstone FG ON ({expected_variant};", var_res["markdown"])
                var_v22 = json.loads(var_res["mw_bench_v22"][len("MW_BENCH_V22 "):])
                self.assertEqual(var_v22["fg"], 1)
                self.assertEqual(var_v22["extended"]["fg_mode"], expected_v22_mode)
                with self.assertRaises(report_bench.ReportError):
                    report_bench.generate_report(var_log, require_fg_off=True)

            # Runtime log fallback for bare fg=redstone (auto multiplier and 6-DOF extrap override)
            auto_hint_log = Path(td) / "fg_redstone_auto_hint.log"
            auto_hint_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-x fg=redstone out=2560x1440 up=fsr4/balanced rays=1 hdr=0 | host=apple9/64g/macos27/arm64-mast",
                        "hayt_metal: AMD Redstone frame generation enabled (multiplier=auto, pacing=even)",
                        _synthetic_summary(5, 38.0, 26.3, 25.0),
                        _synthetic_cpu(5, 30.0, 0),
                        _synthetic_summary(10, 40.0, 25.0, 24.0),
                        _synthetic_cpu(10, 28.0, 0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            auto_hint_res = report_bench.generate_report(auto_hint_log, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertIn("AMD Redstone FG ON (Auto;", auto_hint_res["markdown"])
            auto_hint_v22 = json.loads(auto_hint_res["mw_bench_v22"][len("MW_BENCH_V22 "):])
            self.assertEqual(auto_hint_v22["extended"]["fg_mode"], "redstone/auto")

            extrap_hint_log = Path(td) / "fg_redstone_extrap_hint.log"
            extrap_hint_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-x fg=redstone out=2560x1440 up=fsr4/balanced rays=1 hdr=0 | host=apple9/64g/macos27/arm64-mast",
                        "hayt_metal: AMD Redstone frame generation enabled (multiplier=2x, pacing=even)",
                        "hayt_metal: AMD Redstone 6-DOF extrapolation enabled (HAYT_FG_EXTRAPOLATE=1, 0-frame holdback)",
                        _synthetic_summary(5, 38.0, 26.3, 25.0),
                        _synthetic_cpu(5, 30.0, 0),
                        _synthetic_summary(10, 40.0, 25.0, 24.0),
                        _synthetic_cpu(10, 28.0, 0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            extrap_hint_res = report_bench.generate_report(extrap_hint_log, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertIn("AMD Redstone FG ON (6-DOF Extrap;", extrap_hint_res["markdown"])
            extrap_hint_v22 = json.loads(extrap_hint_res["mw_bench_v22"][len("MW_BENCH_V22 "):])
            self.assertEqual(extrap_hint_v22["extended"]["fg_mode"], "redstone/extrap")

            # MetalFX FG emits extended.fg_mode == "metalfx"
            mfx_fg_log = Path(td) / "fg_metalfx_v22.log"
            mfx_fg_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-s fg=1 out=1920x1080 up=metalfx/balanced rays=1 hdr=0 | host=apple9/24g/macos27/arm64-mast",
                        _synthetic_summary(5, 30.0, 33.3, 28.0),
                        _synthetic_cpu(5, 40.0, 0),
                        _synthetic_summary(10, 32.0, 31.2, 27.0),
                        _synthetic_cpu(10, 38.0, 0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            mfx_fg_res = report_bench.generate_report(mfx_fg_log, chip_override="Apple M4 Pro", ram_gb_override=24)
            mfx_fg_v22 = json.loads(mfx_fg_res["mw_bench_v22"][len("MW_BENCH_V22 "):])
            self.assertEqual(mfx_fg_v22["fg"], 1)
            self.assertEqual(mfx_fg_v22["extended"]["fg_mode"], "metalfx")

            ok_log = Path(td) / "ok.log"
            ok_log.write_text(
                "\n".join(
                    [
                        "2026-12-28T06:00:00.000Z INFO hayt-run: console=series-s fg=0 out=1920x1080 up=metalfx/balanced rays=0 hdr=0 | host=apple9/16g/macos27/arm64-fex",
                        _synthetic_summary(5, 22.0, 45.4, 40.0),
                        _synthetic_summary(10, 23.0, 43.4, 39.0),
                        _synthetic_summary(15, 24.0, 41.6, 38.0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(report_bench.ReportError):
                report_bench.generate_report(ok_log, submit_base="http://insecure.example/new")

            old_env = os.environ.get("HAYT_BENCHMARK_SUBMIT_URL")
            old_xdg = os.environ.get("XDG_CACHE_HOME")
            os.environ["HAYT_BENCHMARK_SUBMIT_URL"] = "https://example.org/issues/new"
            os.environ["XDG_CACHE_HOME"] = str(Path(td) / "xdg")
            try:
                out_json = Path(td) / "report.json"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = report_bench.main([str(ok_log), "--json", "--out", str(out_json)])
                self.assertEqual(rc, 0)
                loaded = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(loaded["submit_url"].startswith("https://example.org/issues/new?"))
                self.assertIn("ARM64 Wine FEX", loaded["markdown"])

                url_buf = io.StringIO()
                with redirect_stdout(url_buf):
                    rc = report_bench.main([str(ok_log), "--url-only"])
                self.assertEqual(rc, 0)
                self.assertTrue(url_buf.getvalue().strip().startswith("https://example.org/issues/new?"))

                # --require-fg-off CLI flag rejects FG-on logs with exit code 2
                err_buf = io.StringIO()
                with redirect_stdout(err_buf):
                    rc = report_bench.main([str(fg_log), "--require-fg-off"])
                self.assertEqual(rc, 2)

                # Omitted target / --latest reads $XDG_CACHE_HOME/hayt/last-session.log
                latest_path = Path(td) / "xdg" / "hayt" / "last-session.log"
                latest_path.parent.mkdir(parents=True, exist_ok=True)
                latest_path.write_text(fg_log.read_text(encoding="utf-8"), encoding="utf-8")
                sum_buf = io.StringIO()
                with redirect_stdout(sum_buf):
                    rc = report_bench.main(["--summary-only"])
                self.assertEqual(rc, 0)
                sum_text = sum_buf.getvalue()
                self.assertIn("MetalWatch report ready (RENDERED FPS · METALFX FG", sum_text)
                self.assertIn("hayt bench report --open", sum_text)
                self.assertIn("hayt run --benchmark", sum_text)
            finally:
                if old_env is None:
                    os.environ.pop("HAYT_BENCHMARK_SUBMIT_URL", None)
                else:
                    os.environ["HAYT_BENCHMARK_SUBMIT_URL"] = old_env
                if old_xdg is None:
                    os.environ.pop("XDG_CACHE_HOME", None)
                else:
                    os.environ["XDG_CACHE_HOME"] = old_xdg


    def test_console_inherits_profile_unless_overridden(self) -> None:
        old_console = os.environ.pop("HAYT_CONSOLE", None)
        try:
            with tempfile.TemporaryDirectory(prefix="hayt-console-") as td:
                tmp = Path(td)
                repo = tmp / "repo"
                profiles = repo / "profiles"
                profiles.mkdir(parents=True)
                (profiles / "16gb-safe.toml").write_text(
                    'name = "16gb-safe"\n[intent]\nconsole = "series-s"\n',
                    encoding="utf-8",
                )
                (profiles / "bench-seriesx-1440p-nofg.toml").write_text(
                    'name = "bench-seriesx-1440p-nofg"\n[intent]\nconsole = "series-x"\n',
                    encoding="utf-8",
                )
                self.assertEqual(
                    run_bench.resolve_effective_console(None, {}, "16gb-safe", repo),
                    "series-s",
                )
                self.assertEqual(
                    run_bench.resolve_effective_console(None, {}, "bench-seriesx-1440p-nofg", repo),
                    "series-x",
                )
                self.assertEqual(
                    run_bench.resolve_effective_console("series-x", {}, "16gb-safe", repo),
                    "series-x",
                )
                self.assertEqual(
                    run_bench.resolve_effective_console(None, {"HAYT_CONSOLE": "series-x"}, "16gb-safe", repo),
                    "series-x",
                )
                self.assertEqual(
                    run_bench.resolve_effective_console(None, {}, "missing-profile", repo),
                    "series-s",
                )

                tracks = tmp / "tracks" / "zones"
                tracks.mkdir(parents=True)
                (tmp / "virage.dll").write_bytes(b"MZ")
                (tmp / "game.exe").write_bytes(b"")
                (tracks / "demo.toml").write_text(
                    '[route]\nmotion = "actor"\nstart = [0, 0, 0]\nend = [10, 0, 0]\n\n[[passes]]\nname = "p1"\nseconds = 20\n',
                    encoding="utf-8",
                )
                # Inherit series-s from 16gb-safe without injecting HAYT_CONSOLE.
                buf = io.StringIO()
                old_argv = sys.argv
                try:
                    sys.argv = [
                        "run_bench.py",
                        "--repo", str(repo),
                        "--game", str(tmp / "game.exe"),
                        "--mods-dir", str(tmp),
                        "--tracks-dir", str(tmp / "tracks"),
                        "--track", "demo",
                        "--profile", "16gb-safe",
                        "--dry-run",
                    ]
                    with redirect_stdout(buf):
                        rc = run_bench.main()
                finally:
                    sys.argv = old_argv
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue().split("\n\nCommand:", 1)[0])
                self.assertEqual(payload["console"], "series-s")
                self.assertNotIn("HAYT_CONSOLE", payload["env_overrides"])

                # Explicit --console series-x overrides profile and injects HAYT_CONSOLE.
                buf2 = io.StringIO()
                old_argv = sys.argv
                try:
                    sys.argv = [
                        "run_bench.py",
                        "--repo", str(repo),
                        "--game", str(tmp / "game.exe"),
                        "--mods-dir", str(tmp),
                        "--tracks-dir", str(tmp / "tracks"),
                        "--track", "demo",
                        "--profile", "16gb-safe",
                        "--console", "series-x",
                        "--dry-run",
                    ]
                    with redirect_stdout(buf2):
                        rc = run_bench.main()
                finally:
                    sys.argv = old_argv
                self.assertEqual(rc, 0)
                payload2 = json.loads(buf2.getvalue().split("\n\nCommand:", 1)[0])
                self.assertEqual(payload2["console"], "series-x")
                self.assertEqual(payload2["env_overrides"]["HAYT_CONSOLE"], "series-x")

                # ab_pr omits --console when console=None and derives summary console from manifest.
                ab_buf = io.StringIO()
                with redirect_stdout(ab_buf):
                    ab_rc = ab_pr.main(["--dry-run", "--profile", "16gb-safe"])
                self.assertEqual(ab_rc, 0)

                seen_cmds: list[list[str]] = []

                def fake_run(cmd: list[str], check: bool = False) -> mock.MagicMock:
                    seen_cmds.append(list(cmd))
                    out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "hayt.log").write_text(
                        "2026-12-28T06:00:00.000Z INFO hayt-run: profile=16gb-safe intent=aaaa1111 effective=bbbb2222 "
                        "| console=series-s out=1280x720 up=metalfx/balanced rays=0 fg=0 hdr=0 "
                        "| host=apple10/16g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0\n"
                        + _synthetic_summary(5, 22.0, 45.4, 40.0)
                        + "\n",
                        encoding="utf-8",
                    )
                    res = mock.MagicMock()
                    res.returncode = 0
                    return res

                ab_out = tmp / "ab-out"
                with (
                    mock.patch.object(ab_pr.subprocess, "run", side_effect=fake_run),
                    redirect_stdout(io.StringIO()),
                ):
                    rc = ab_pr.run_interleaved_ab(
                        repo=repo,
                        game=tmp / "game.exe",
                        bench_dir=tmp,
                        out_dir=ab_out,
                        arm_a_ref="main",
                        arm_b_ref="main",
                        arm_a_env=[],
                        arm_b_env=[],
                        profile="16gb-safe",
                        track="demo",
                        runtime="arm64-mast",
                        console=None,
                        fg="0",
                        pairs=1,
                        cooldown=0,
                        cache_dir=None,
                        baseline_json=None,
                        allow_intent_diff=False,
                        single_checkout=True,
                        visual_shots=False,
                        visual_burst=1,
                        visual_burst_stride=4,
                        runner=Path("run_bench.py"),
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_cmds), 2)
                for cmd in seen_cmds:
                    self.assertNotIn("--console", cmd)
                summary = json.loads((ab_out / "ab-summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["console"], "series-s")
        finally:
            if old_console is not None:
                os.environ["HAYT_CONSOLE"] = old_console

    def test_report_long_session_warm_res_and_past_discovery(self) -> None:
        self.assertTrue(report_bench.is_warm_ir_cache(4017, 5242, 66, 66))
        self.assertFalse(report_bench.is_warm_ir_cache(10, 500, 66, 66))
        self.assertFalse(report_bench.is_warm_ir_cache(200, 400, 200, 200))

        # Clean line-boundary truncation keeps code fences balanced.
        body = ("line item text here\n" * 90) + "```text\nhayt-run: profile=default host=apple9\n```"
        trunc = report_bench.truncate_cleanly(body, 1650)
        self.assertLessEqual(len(trunc), 1654)
        self.assertEqual(trunc.count("```") % 2, 0)
        self.assertEqual(report_bench.truncate_cleanly(body, 2400), body)

        with tempfile.TemporaryDirectory(prefix="hayt-past-rep-") as td:
            tmp = Path(td)
            repo = tmp / "repo"
            bench_logs = repo / "bench-logs"
            bench_logs.mkdir(parents=True)
            setup_log = bench_logs / "hayt-setup.log"
            setup_log.write_text("setting up environment\n" * 60, encoding="utf-8")

            log_lines = [
                "2027-01-01T10:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=fsr4/quality rays=1 fg=redstone/ane-worker hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0",
                "2027-01-01T10:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 144 shards read)",
                "2027-01-01T10:00:02.000Z INFO hayt_metal: first FSR 4 frame encoded 1280x720 -> 1920x1080",
                "2027-01-01T10:00:03.000Z INFO hayt_gpu::alpha_light_set: HAYT_ALPHA_LIGHT: the ray-traced alpha light volume is cleared after each dispatch of CS_SpatialFilterAlpha",
                "2027-01-01T10:00:04.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=4",
            ]
            for i in range(10):
                log_lines.append(_synthetic_summary(10 + i * 5, 24.0, 41.6, 40.0))
            disk_log = bench_logs / "hayt-session.log"
            disk_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            # Duplicate in last-session.log should dedup.
            last_log = tmp / "last-session.log"
            last_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            rep = report_bench.generate_report(disk_log, chip_override="Apple M4 Pro", ram_gb_override=24)
            self.assertEqual(rep["render_resolution"], "1280x720")
            self.assertIn("1280x720->1920x1080", rep["visuals_line"])
            self.assertTrue(rep["reduced_rt_switches"])
            self.assertEqual(rep["ray_tracing"], "Reduced switches (RT distance, cadence or alpha)")
            import urllib.parse
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(rep["submit_url"]).query)
            self.assertIn("host=apple9/24g/macos27/arm64-mast", qs["notes"][0])

            # History JSON entry merges with disk log and preserves Peak RAM.
            hist_file = tmp / "session-history.json"
            hist_entry = [
                {
                    "id": "hist-1",
                    "recordedAt": "2027-01-01T12:00:00Z",
                    "source": "launcherHistory",
                    "sourcePath": None,
                    "submittedToMetalWatch": True,
                    "submittedAt": "2027-01-01T12:05:00Z",
                    "report": {
                        "hardware": {
                            "model": "Mac16,11",
                            "chip": "Apple M4 Pro",
                            "gpuCores": 16,
                            "ramGB": 24,
                            "macOSVersion": "27.3",
                            "macOSBuild": "26C62",
                            "powerSource": "AC power",
                        },
                        "build": {"appVersion": "0.4.1", "gitShortSHA": "a98e1502", "gitDirty": False},
                        "telemetry": {
                            "startedAt": "2027-01-01T11:00:00Z",
                            "endedAt": "2027-01-01T12:00:00Z",
                            "peakProcessTreeBytes": 20_991_652_659,
                            "initialSwapBytes": 0,
                            "peakSwapBytes": 104_857_600,
                            "peakThermalLevel": 0,
                            "powerSource": "AC power",
                            "sampleCount": 120,
                        },
                        "manifest": {
                            "rawLine": "hayt-run: profile=default intent=8f58 effective=e882 | console=series-s out=1920x1080 up=fsr4/quality rays=1 fg=redstone/ane-worker hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0",
                            "profile": "default",
                            "console": "series-s",
                            "output": "1920x1080",
                            "upscaler": "fsr4/quality",
                            "rays": "1",
                            "fg": "redstone/ane-worker",
                            "hdr": "0",
                            "host": "apple9/24g/macos27/arm64-mast",
                        },
                        "benchmarkModeLaunch": False,
                        "frameGenMode": "redstone",
                        "totalGameplayWindows": 720,
                        "trimmedWarmupWindows": 12,
                        "measuredWindows": 708,
                        "sessionDurationSeconds": 3600.0,
                        "fpsMedian": 24.5,
                        "fpsMean": 24.8,
                        "fpsP10": 21.0,
                        "fpsMin": 15.0,
                        "frameMsMedian": 40.8,
                        "gpuMsMedian": 39.5,
                        "cpuGapMsMedian": 1.3,
                        "worstMsMax": 120.0,
                        "hitchesTotal": 0,
                        "gpuErrorsMax": 0,
                        "skippedTotal": 12,
                        "metalCompiler": "metal4",
                        "metalShardsRead": 144,
                        "irHits": 5242,
                        "irMisses": 66,
                        "irMissesDelta": 66,
                        "warmCache": True,
                    },
                }
            ]
            hist_file.write_text(json.dumps(hist_entry), encoding="utf-8")

            list_buf = io.StringIO()
            with redirect_stdout(list_buf):
                rc = report_bench.main([
                    "--list", "--json",
                    "--repo", str(repo),
                    "--history", str(hist_file),
                    "--last-session", str(last_log),
                ])
            self.assertEqual(rc, 0)
            listed = json.loads(list_buf.getvalue())
            self.assertEqual(len(listed), 2)
            self.assertEqual(listed[0]["source"], "launcherHistory")
            self.assertTrue(listed[0]["submitted"])
            self.assertEqual(listed[1]["source"], "benchLogs")

            pick_buf = io.StringIO()
            with redirect_stdout(pick_buf):
                rc = report_bench.main([
                    "--pick", "1", "--json",
                    "--repo", str(repo),
                    "--history", str(hist_file),
                    "--last-session", str(last_log),
                ])
            self.assertEqual(rc, 0)
            picked = json.loads(pick_buf.getvalue())
            self.assertIn("19.55 GB peak RAM", picked["stability_line"])
            self.assertIn("100 MiB swap delta", picked["stability_line"])
            self.assertIn("thermal level 0 (Nominal)", picked["stability_line"])

            pick_bad = io.StringIO()
            with redirect_stdout(pick_bad):
                rc = report_bench.main([
                    "--pick", "9",
                    "--repo", str(repo),
                    "--history", str(hist_file),
                    "--last-session", str(last_log),
                ])
            self.assertEqual(rc, 2)

            # History entry with p99MsMedian + renderResolution emits 1% low, res_in->res_out, and MW_BENCH_V22.
            hist_entry[0]["report"]["p99MsMedian"] = 40.0
            hist_entry[0]["report"]["renderResolution"] = "1280x720"
            hist_entry[0]["report"]["worldDensityReduced"] = False
            hist_entry[0]["report"]["over100MsTotal"] = 2
            hist_entry[0]["report"]["redstoneModeHint"] = "auto"
            hist_file.write_text(json.dumps(hist_entry), encoding="utf-8")
            pick_v22_buf = io.StringIO()
            with redirect_stdout(pick_v22_buf):
                rc = report_bench.main([
                    "--pick", "1", "--json",
                    "--repo", str(repo),
                    "--history", str(hist_file),
                    "--last-session", str(last_log),
                ])
            self.assertEqual(rc, 0)
            picked_v22 = json.loads(pick_v22_buf.getvalue())
            self.assertIn("1% low 25.0, p10", picked_v22["metrics_line"])
            self.assertIn("1280x720->1920x1080", picked_v22["visuals_line"])
            self.assertEqual(picked_v22["world_density"], "full")
            self.assertIn("AMD Redstone FG ON (Auto, ANE Worker;", picked_v22["markdown"])
            self.assertIsNotNone(picked_v22["mw_bench_v22"])
            self.assertTrue(picked_v22["mw_bench_v22"].startswith("MW_BENCH_V22 "))
            v22_hist = json.loads(picked_v22["mw_bench_v22"][len("MW_BENCH_V22 "):])
            self.assertEqual(v22_hist["low1"], 25.0)
            self.assertEqual(v22_hist["res_in"], "1280x720")
            self.assertEqual(v22_hist["world_density"], "full")
            self.assertEqual(v22_hist["fg"], 1)
            self.assertEqual(v22_hist["extended"]["fg_mode"], "redstone/auto/ane-worker")
            self.assertEqual(v22_hist["extended"]["res_out"], "1920x1080")
            self.assertEqual(v22_hist["extended"]["frames_gt100ms"], 2)

    def test_metalwatch_v22_low1_multi_upscaler_and_density(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-mw-v22-") as td:
            tmp = Path(td)
            # Case 1: MetalFX temporal scaler + stock full density + FG=0 + p99_ms
            mfx_lines = [
                "2027-01-01T10:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                "2027-01-01T10:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 144 shards read)",
                "2027-01-01T10:00:02.000Z INFO hayt_metal: MetalFX temporal scaler created 1280x720 -> 1920x1080 (cfmt=1 dfmt=1 mfmt=1 rfmt=1 auto_exp=1 dyn=0)",
                "2027-01-01T10:00:03.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=2",
                "2027-01-01T10:00:03.500Z population     crowd density 1.0, traffic density 1.0 (HAYT_CROWD_DENSITY, HAYT_TRAFFIC_DENSITY)",
            ]
            for i in range(10):
                mfx_lines.append(_synthetic_summary(10 + i * 5, 30.0, 33.3, 28.0))
                mfx_lines.append(_synthetic_cpu(10 + i * 5, 40.0, 0))
            mfx_log = tmp / "mfx.log"
            mfx_log.write_text("\n".join(mfx_lines) + "\n", encoding="utf-8")
            rep = report_bench.generate_report(
                mfx_log, chip_override="Apple M4 Pro", ram_gb_override=24, peak_ram_gb=14.25, swap_delta_mib=0
            )
            self.assertEqual(rep["render_resolution"], "1280x720")
            self.assertIn("1280x720->1920x1080", rep["visuals_line"])
            self.assertIn("1% low 25.0, p10 30.0", rep["metrics_line"])
            self.assertIn("Frame pacing: 1% low 25.0 FPS (p99 40.0 ms)", rep["markdown"])
            self.assertEqual(rep["world_density"], "full")
            line = rep["mw_bench_v22"]
            self.assertIsNotNone(line)
            self.assertIn(line, rep["markdown"])
            payload = json.loads(line[len("MW_BENCH_V22 "):])
            for key in ("hardware", "fps_avg", "fps_median", "low1", "res_in", "rt", "duration_s", "fg", "world_density", "extended"):
                self.assertIn(key, payload)
            self.assertEqual(payload["fg"], 0)
            self.assertNotIn("fg_mode", payload["extended"])
            self.assertEqual(payload["rt"], "Full")
            self.assertEqual(payload["low1"], 25.0)
            self.assertEqual(payload["res_in"], "1280x720")
            self.assertEqual(payload["world_density"], "full")
            self.assertEqual(payload["extended"]["res_out"], "1920x1080")
            self.assertEqual(payload["extended"]["gpu_err"], 0)
            self.assertEqual(payload["extended"]["frames_gt100ms"], 0)
            self.assertEqual(payload["extended"]["peak_ram_gb"], 14.25)

            # Case 2: render scale fallback + reduced density + FG=redstone
            rs_lines = [
                "2027-01-01T10:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-x out=2560x1440 up=metalfx/balanced rays=compute fg=redstone hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                "render scale   on: 0.5750 (1472x828; Series X FidelityFX default)",
                "2027-01-01T10:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 48 shards read)",
                "2027-01-01T10:00:02.000Z INFO hayt_hle::population: draw distance: the world detail scale set to 0.7 (the title had stored 1)",
                "2027-01-01T10:00:03.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=2",
            ]
            for i in range(10):
                rs_lines.append(_synthetic_summary(10 + i * 5, 30.0, 33.3, 28.0))
                rs_lines.append(_synthetic_cpu(10 + i * 5, 50.0, 1 if i == 0 else 0))
            rs_log = tmp / "rs.log"
            rs_log.write_text("\n".join(rs_lines) + "\n", encoding="utf-8")
            rep2 = report_bench.generate_report(rs_log, chip_override="Apple M4 Max", ram_gb_override=64)
            self.assertEqual(rep2["render_resolution"], "1472x828")
            self.assertEqual(rep2["world_density"], "reduced")
            p2 = json.loads(rep2["mw_bench_v22"][len("MW_BENCH_V22 "):])
            self.assertEqual(p2["fg"], 1)
            self.assertEqual(p2["extended"]["fg_mode"], "redstone/2x")
            self.assertEqual(p2["rt"], "Compute")
            self.assertEqual(p2["low1"], 20.0)
            self.assertEqual(p2["world_density"], "reduced")

            # Case 3: native resolution (no scaler line) + no p99_ms => explicit out->out, no MW_BENCH_V22
            nat_lines = [
                "2027-01-01T10:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=none rays=0 fg=0 hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                "2027-01-01T10:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 48 shards read)",
                "2027-01-01T10:00:03.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=2",
            ]
            for i in range(10):
                nat_lines.append(_synthetic_summary(10 + i * 5, 30.0, 33.3, 28.0))
            nat_log = tmp / "nat.log"
            nat_log.write_text("\n".join(nat_lines) + "\n", encoding="utf-8")
            rep3 = report_bench.generate_report(nat_log, chip_override="Apple M4 Pro", ram_gb_override=24)
            self.assertIn("1920x1080->1920x1080", rep3["visuals_line"])
            self.assertNotIn("1% low", rep3["metrics_line"])
            self.assertIsNone(rep3["mw_bench_v22"])


if __name__ == "__main__":
    unittest.main()
