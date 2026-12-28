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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_pr  # noqa: E402
import check_burst_flicker  # noqa: E402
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
                (["--visual-shots"], True, False),
                (["--visual-shots", "--no-spawn-shot"], False, False),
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


if __name__ == "__main__":
    unittest.main()
