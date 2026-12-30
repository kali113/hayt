#!/usr/bin/env python3
"""Interleaved A/B PR harness for Hayt (`hayt bench ab`, #488 + #604).

Runs interleaved arms (A, B, A, B, ...) with:
- Disposable detached git worktrees (or `--single-checkout` / same-ref mode)
- APFS Copy-on-Write cache cloning (`cp -cR`) so arms never cross-contaminate
- Pre-flight Low Power Mode (`pmset -g`) and Chromium GPU helper checks
- Automatic `hayt-run:` manifest verification across and within Arm A and Arm B
- Optional JSON baseline regression threshold enforcement (`--baseline-json`)
- Pasteable Markdown PR report (`ab-report.md`) and machine-readable `ab-summary.json`
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score_log  # noqa: E402

MANIFEST_RE = re.compile(
    r"hayt-run:\s+profile=(?P<profile>\S+)\s+intent=(?P<intent>[0-9a-f]{8})\s+"
    r"effective=(?P<effective>[0-9a-f]{8})\s+\|\s+(?P<body>.+?)\s+\|\s+"
    r"host=(?P<host>\S+)\s+\|\s+overrides=(?P<overrides>\d+)\s+"
    r"fallbacks=(?P<fallbacks>\d+)\s+warnings=(?P<warnings>\d+)"
)


@dataclass
class RunManifest:
    profile: str
    intent: str
    effective: str
    body: str
    host: str
    overrides: int
    fallbacks: int
    warnings: int
    raw: str


def parse_manifest(text: str) -> RunManifest | None:
    """Extract the first `hayt-run:` manifest line from a session log."""
    for line in text.splitlines():
        m = MANIFEST_RE.search(line)
        if m:
            return RunManifest(
                profile=m.group("profile"),
                intent=m.group("intent"),
                effective=m.group("effective"),
                body=m.group("body"),
                host=m.group("host"),
                overrides=int(m.group("overrides")),
                fallbacks=int(m.group("fallbacks")),
                warnings=int(m.group("warnings")),
                raw=m.group(0),
            )
    return None


def validate_ab_manifests(
    arm_a: RunManifest | None,
    arm_b: RunManifest | None,
    *,
    allow_intent_diff: bool = False,
) -> list[str]:
    """Return a list of integrity errors if Arm A and Arm B are not apples-to-apples."""
    errors: list[str] = []
    if arm_a is None:
        errors.append("Arm A log is missing a `hayt-run:` manifest line")
    if arm_b is None:
        errors.append("Arm B log is missing a `hayt-run:` manifest line")
    if arm_a is None or arm_b is None:
        return errors
    if arm_a.host != arm_b.host:
        errors.append(f"host mismatch: Arm A={arm_a.host} vs Arm B={arm_b.host}")
    if not allow_intent_diff and arm_a.intent != arm_b.intent:
        errors.append(
            f"intent hash mismatch (workload differed): Arm A={arm_a.intent} vs Arm B={arm_b.intent}"
        )
    if arm_a.profile != arm_b.profile and not allow_intent_diff:
        errors.append(f"profile mismatch: Arm A={arm_a.profile} vs Arm B={arm_b.profile}")
    return errors


def check_regression_thresholds(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
) -> list[str]:
    """Compare measured run metrics against a JSON baseline threshold specification."""
    failures: list[str] = []
    max_gpu_errors = int(baseline.get("max_gpu_errors", 0))
    if int(metrics.get("gpu_errors", 0)) > max_gpu_errors:
        failures.append(
            f"gpu_errors={metrics.get('gpu_errors')} exceeds max_gpu_errors={max_gpu_errors}"
        )
    max_unmap_waits = int(baseline.get("max_unmap_waits", 0))
    if int(metrics.get("unmap_waits", 0)) > max_unmap_waits:
        failures.append(
            f"unmap_waits={metrics.get('unmap_waits')} exceeds max_unmap_waits={max_unmap_waits}"
        )
    max_hitches = baseline.get("max_hitches")
    if max_hitches is not None and int(metrics.get("hitches", 0)) > int(max_hitches):
        failures.append(
            f"hitches={metrics.get('hitches')} exceeds max_hitches={max_hitches}"
        )
    min_fps_med = baseline.get("min_fps_med")
    if min_fps_med is not None and float(metrics.get("fps_med", 0.0)) < float(min_fps_med):
        failures.append(
            f"fps_med={metrics.get('fps_med'):.2f} below min_fps_med={float(min_fps_med):.2f}"
        )
    min_fps_p5 = baseline.get("min_fps_p5")
    if min_fps_p5 is not None and float(metrics.get("fps_p5", 0.0)) < float(min_fps_p5):
        failures.append(
            f"fps_p5={metrics.get('fps_p5'):.2f} below min_fps_p5={float(min_fps_p5):.2f}"
        )
    if baseline.get("require_warm_cache", True) and not metrics.get("warm_cache", True):
        failures.append("shader cache was COLD (require_warm_cache=true)")
    return failures


def clone_cache_cow(src: Path, dst: Path) -> None:
    """Clone a cache directory via APFS CoW (`cp -cR`) with fallback to regular copy."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Darwin":
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], check=False)
        if res.returncode == 0:
            return
    shutil.copytree(src, dst)


def preflight_warnings() -> list[str]:
    warnings: list[str] = []
    if platform.system() != "Darwin":
        return warnings
    pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, check=False)
    for line in pm.stdout.splitlines():
        if line.strip().startswith("lowpowermode") and line.strip().endswith("1"):
            warnings.append("macOS Low Power Mode is ON (disable before benchmarking)")
    ps = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, check=False)
    for name in ("Google Chrome Helper (GPU)", "Arc Helper (GPU)", "Brave Browser Helper (GPU)"):
        if name in ps.stdout:
            warnings.append(f"active Chromium GPU helper detected ({name}) — close before measuring")
    return warnings


def extract_pass_metrics(scored: dict[str, Any]) -> dict[str, Any]:
    """Normalize `score_log.score_run()` output into A/B summary metrics."""
    overall = scored.get("overall") or {}
    cache = scored.get("cache") or {}
    return {
        "windows": int(overall.get("windows", 0)),
        "fps_med": float(overall.get("fps_med", 0.0)),
        "fps_p5": float(overall.get("fps_p5", 0.0)),
        "gpu_ms": float(overall.get("gpu_ms_med", 0.0)),
        "frame_ms_med": float(overall.get("frame_ms_med", 0.0)),
        "hitches": int(overall.get("hitches", 0)),
        "gpu_errors": int(overall.get("gpu_errors", 0)),
        "unmap_waits": int(overall.get("unmap_waits", 0)),
        "warm_cache": bool(cache.get("warm", False)),
    }


def aggregate_arm_metrics(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated passes of one arm for baseline regression gating."""
    if not scores:
        return {
            "fps_med": 0.0,
            "fps_p5": 0.0,
            "gpu_ms": 0.0,
            "frame_ms_med": 0.0,
            "hitches": 0,
            "gpu_errors": 0,
            "unmap_waits": 0,
            "warm_cache": False,
        }
    return {
        "fps_med": statistics.median(float(r.get("fps_med", 0.0)) for r in scores),
        "fps_p5": statistics.median(float(r.get("fps_p5", 0.0)) for r in scores),
        "gpu_ms": statistics.median(float(r.get("gpu_ms", 0.0)) for r in scores),
        "frame_ms_med": statistics.median(float(r.get("frame_ms_med", 0.0)) for r in scores),
        "hitches": max(int(r.get("hitches", 0)) for r in scores),
        "gpu_errors": max(int(r.get("gpu_errors", 0)) for r in scores),
        "unmap_waits": max(int(r.get("unmap_waits", 0)) for r in scores),
        "warm_cache": all(bool(r.get("warm_cache", True)) for r in scores),
    }


def format_markdown_report(
    arm_a_label: str,
    arm_b_label: str,
    arm_a_scores: list[dict[str, Any]],
    arm_b_scores: list[dict[str, Any]],
    manifest_a: RunManifest | None,
    manifest_b: RunManifest | None,
    integrity_errors: list[str],
    baseline_failures: list[str] | None = None,
) -> str:
    def med(rows: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if key in r]
        return statistics.median(vals) if vals else 0.0

    def has_key(key: str) -> bool:
        return any(key in r for r in arm_a_scores) and any(key in r for r in arm_b_scores)

    a_fps, b_fps = med(arm_a_scores, "fps_med"), med(arm_b_scores, "fps_med")
    a_gpu, b_gpu = med(arm_a_scores, "gpu_ms"), med(arm_b_scores, "gpu_ms")
    delta_fps = b_fps - a_fps
    pct = (delta_fps / a_fps * 100.0) if a_fps > 0 else 0.0
    lines = [
        "### Hayt Interleaved A/B Report",
        "",
        f"- **Arm A:** `{arm_a_label}` ({len(arm_a_scores)} runs)",
        f"- **Arm B:** `{arm_b_label}` ({len(arm_b_scores)} runs)",
        f"- **Manifest A:** `{manifest_a.raw if manifest_a else 'MISSING'}`",
        f"- **Manifest B:** `{manifest_b.raw if manifest_b else 'MISSING'}`",
        "",
        "| Metric | Arm A (med) | Arm B (med) | Delta |",
        "|---|---:|---:|---:|",
        f"| FPS median | {a_fps:.2f} | {b_fps:.2f} | {delta_fps:+.2f} ({pct:+.1f}%) |",
        f"| GPU ms | {a_gpu:.2f} | {b_gpu:.2f} | {b_gpu - a_gpu:+.2f} ms |",
    ]
    if has_key("fps_p5"):
        a_p5, b_p5 = med(arm_a_scores, "fps_p5"), med(arm_b_scores, "fps_p5")
        lines.append(f"| FPS p5 | {a_p5:.2f} | {b_p5:.2f} | {b_p5 - a_p5:+.2f} |")
    if has_key("frame_ms_med"):
        a_fm, b_fm = med(arm_a_scores, "frame_ms_med"), med(arm_b_scores, "frame_ms_med")
        lines.append(f"| Frame ms | {a_fm:.2f} | {b_fm:.2f} | {b_fm - a_fm:+.2f} ms |")
    if has_key("hitches"):
        a_h = max(int(r.get("hitches", 0)) for r in arm_a_scores)
        b_h = max(int(r.get("hitches", 0)) for r in arm_b_scores)
        lines.append(f"| Hitches (max) | {a_h} | {b_h} | {b_h - a_h:+d} |")
    if has_key("gpu_errors"):
        a_e = max(int(r.get("gpu_errors", 0)) for r in arm_a_scores)
        b_e = max(int(r.get("gpu_errors", 0)) for r in arm_b_scores)
        lines.append(f"| GPU errors (max) | {a_e} | {b_e} | {b_e - a_e:+d} |")
    if has_key("warm_cache"):
        a_w = "WARM" if all(bool(r.get("warm_cache", False)) for r in arm_a_scores) else "COLD"
        b_w = "WARM" if all(bool(r.get("warm_cache", False)) for r in arm_b_scores) else "COLD"
        lines.append(f"| Shader cache | {a_w} | {b_w} | - |")
    if integrity_errors:
        lines.append("")
        lines.append("**Integrity warnings/errors:**")
        for err in integrity_errors:
            lines.append(f"- {err}")
    if baseline_failures:
        lines.append("")
        lines.append("**Baseline regression gate failures:**")
        for fail in baseline_failures:
            lines.append(f"- {fail}")
    return "\n".join(lines) + "\n"


def _load_manifest_for_pass(pass_dir: Path, scored: dict[str, Any]) -> RunManifest | None:
    raw = scored.get("manifest")
    if isinstance(raw, str) and raw:
        m = parse_manifest(raw)
        if m is not None:
            return m
    log_path = pass_dir / "hayt.log"
    if log_path.is_file():
        return parse_manifest(log_path.read_text(encoding="utf-8", errors="replace"))
    return None


def run_interleaved_ab(
    *,
    repo: Path,
    game: Path,
    bench_dir: Path,
    out_dir: Path,
    arm_a_ref: str,
    arm_b_ref: str,
    arm_a_env: list[str],
    arm_b_env: list[str],
    profile: str,
    track: str,
    runtime: str,
    console: str | None,
    fg: str,
    pairs: int,
    cooldown: int,
    cache_dir: Path | None,
    baseline_json: Path | None,
    allow_intent_diff: bool,
    single_checkout: bool,
    visual_shots: bool,
    visual_burst: int,
    visual_burst_stride: int,
    runner: Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    use_worktrees = (not single_checkout) and (arm_a_ref != arm_b_ref)
    created_worktrees: list[Path] = []
    wt_tmp: tempfile.TemporaryDirectory[str] | None = None

    try:
        arm_repos: dict[str, Path] = {"A": repo.resolve(), "B": repo.resolve()}
        if use_worktrees:
            wt_tmp = tempfile.TemporaryDirectory(prefix="hayt-ab-wt-")
            wt_root = Path(wt_tmp.name)
            for label, ref in (("A", arm_a_ref), ("B", arm_b_ref)):
                wt = wt_root / f"wt-{label}"
                subprocess.run(
                    ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt), ref],
                    check=True,
                )
                created_worktrees.append(wt)
                arm_repos[label] = wt

        arm_caches: dict[str, Path | None] = {"A": None, "B": None}
        if cache_dir is not None and cache_dir.is_dir():
            for label in ("A", "B"):
                dst = out_dir / f"cache-{label}"
                clone_cache_cow(cache_dir, dst)
                arm_caches[label] = dst

        arm_envs = {"A": arm_a_env, "B": arm_b_env}
        arm_scores: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        arm_manifests: dict[str, list[RunManifest | None]] = {"A": [], "B": []}
        schedule: list[tuple[int, str]] = [
            (pair_idx, arm) for pair_idx in range(1, pairs + 1) for arm in ("A", "B")
        ]
        pass_records: list[dict[str, Any]] = []

        for step_idx, (pair_idx, arm) in enumerate(schedule):
            if step_idx > 0 and cooldown > 0:
                time.sleep(cooldown)
            pass_dir = out_dir / f"pair{pair_idx}-arm{arm}"
            cmd: list[str] = [
                sys.executable,
                str(runner),
                "--repo",
                str(arm_repos[arm]),
                "--game",
                str(game),
                "--bench-dir",
                str(bench_dir),
                "--track",
                track,
                "--profile",
                profile,
                "--runtime",
                runtime,
                "--fg",
                fg,
                "--out-dir",
                str(pass_dir),
            ]
            if console is not None:
                cmd.extend(["--console", console])
            if arm_caches[arm] is not None:
                cmd.extend(["--cache-dir", str(arm_caches[arm])])
            for item in arm_envs[arm]:
                cmd.extend(["--env", item])
            if visual_shots:
                cmd.extend([
                    "--visual-shots",
                    "--visual-burst",
                    str(visual_burst),
                    "--visual-burst-stride",
                    str(visual_burst_stride),
                ])

            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                print(
                    f"error: arm {arm} pair {pair_idx} runner failed (rc={proc.returncode}); see {pass_dir}",
                    file=sys.stderr,
                )
                return 1

            scored = score_log.score_run(pass_dir)
            metrics = extract_pass_metrics(scored)
            manifest = _load_manifest_for_pass(pass_dir, scored)
            arm_scores[arm].append(metrics)
            arm_manifests[arm].append(manifest)
            pass_records.append({
                "pair": pair_idx,
                "arm": arm,
                "pass_dir": str(pass_dir),
                "metrics": metrics,
                "manifest": manifest.raw if manifest else None,
            })

        integrity_errors: list[str] = []
        for arm in ("A", "B"):
            eff_hashes = {m.effective for m in arm_manifests[arm] if m is not None}
            if len(eff_hashes) > 1:
                integrity_errors.append(
                    f"Arm {arm} effective hash drifted across passes: {sorted(eff_hashes)}"
                )
        manifest_a = next((m for m in arm_manifests["A"] if m is not None), None)
        manifest_b = next((m for m in arm_manifests["B"] if m is not None), None)
        integrity_errors.extend(
            validate_ab_manifests(manifest_a, manifest_b, allow_intent_diff=allow_intent_diff)
        )

        baseline_failures: list[str] = []
        if baseline_json is not None:
            baseline = json.loads(baseline_json.read_text(encoding="utf-8"))
            agg_b = aggregate_arm_metrics(arm_scores["B"])
            baseline_failures = check_regression_thresholds(agg_b, baseline)

        arm_a_label = arm_a_ref if not arm_a_env else f"{arm_a_ref} ({', '.join(arm_a_env)})"
        arm_b_label = arm_b_ref if not arm_b_env else f"{arm_b_ref} ({', '.join(arm_b_env)})"
        report_md = format_markdown_report(
            arm_a_label,
            arm_b_label,
            arm_scores["A"],
            arm_scores["B"],
            manifest_a,
            manifest_b,
            integrity_errors,
            baseline_failures,
        )
        (out_dir / "ab-report.md").write_text(report_md, encoding="utf-8")

        summary_console = console
        if summary_console is None and manifest_a is not None:
            m = re.search(r"\bconsole=(series-[sx])\b", manifest_a.body)
            if m:
                summary_console = m.group(1)

        summary = {
            "profile": profile,
            "track": track,
            "runtime": runtime,
            "console": summary_console,
            "fg": fg,
            "pairs": pairs,
            "schedule": [arm for _, arm in schedule],
            "arm_a_label": arm_a_label,
            "arm_b_label": arm_b_label,
            "arm_a_aggregate": aggregate_arm_metrics(arm_scores["A"]),
            "arm_b_aggregate": aggregate_arm_metrics(arm_scores["B"]),
            "manifest_a": asdict(manifest_a) if manifest_a else None,
            "manifest_b": asdict(manifest_b) if manifest_b else None,
            "integrity_errors": integrity_errors,
            "baseline_failures": baseline_failures,
            "passed": not integrity_errors and not baseline_failures,
            "passes": pass_records,
        }
        (out_dir / "ab-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(report_md, end="")
        if integrity_errors or baseline_failures:
            return 3
        return 0
    finally:
        for wt in created_worktrees:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)],
                check=False,
            )
        if wt_tmp is not None:
            wt_tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    env_game = os.environ.get("HAYT_GAME")
    env_bench = os.environ.get("HAYT_BENCH_DIR")

    ap = argparse.ArgumentParser(description="Hayt interleaved A/B PR benchmark harness")
    ap.add_argument("--repo", type=Path, default=Path(os.environ.get("HAYT_REPO_ROOT", ".")))
    ap.add_argument("--game", type=Path, default=Path(env_game) if env_game else None)
    ap.add_argument("--bench-dir", type=Path, default=Path(env_bench) if env_bench else None)
    ap.add_argument("--track", default="reference", help="Track TOML path or zone stem")
    ap.add_argument("--out-dir", type=Path, help="Output directory for A/B logs and reports")
    ap.add_argument("--arm-a-ref", default="main", help="Git ref for Arm A")
    ap.add_argument("--arm-b-ref", default="HEAD", help="Git ref for Arm B")
    ap.add_argument("--arm-a-env", action="append", default=[], help="KEY=VAL for Arm A")
    ap.add_argument("--arm-b-env", action="append", default=[], help="KEY=VAL for Arm B")
    ap.add_argument("--profile", default="bench-seriesx-1440p-nofg")
    ap.add_argument(
        "--runtime",
        choices=("auto", "arm64-mast", "arm64-crossarch", "arm64-fex"),
        default="auto",
        help="Runtime selection (default: auto, matching hayt doctor)",
    )
    ap.add_argument(
        "--console",
        choices=("series-s", "series-x"),
        default=None,
        help="Override HAYT_CONSOLE (default: inherit from --profile)",
    )
    ap.add_argument("--fg", choices=("0", "1"), default="0")
    ap.add_argument("--pairs", type=int, default=2, help="Number of interleaved (A, B) pairs")
    ap.add_argument("--cooldown", type=int, default=25, help="Cooldown seconds between arms")
    ap.add_argument("--cache-dir", type=Path, help="Warm cache directory to CoW-clone per arm")
    ap.add_argument("--baseline-json", type=Path, help="Optional JSON regression threshold file")
    ap.add_argument("--allow-intent-diff", action="store_true")
    ap.add_argument(
        "--single-checkout",
        action="store_true",
        help="Run both arms against --repo without creating detached git worktrees",
    )
    ap.add_argument("--visual-shots", action="store_true")
    ap.add_argument("--visual-burst", type=int, default=1)
    ap.add_argument("--visual-burst-stride", type=int, default=4)
    ap.add_argument(
        "--runner",
        type=Path,
        default=HERE / "run_bench.py",
        help="Benchmark pass runner script (default: tools/bench/run_bench.py)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    for w in preflight_warnings():
        print(f"warning: {w}", file=sys.stderr)

    plan = [arm for _ in range(args.pairs) for arm in ("A", "B")]
    if args.dry_run:
        print(f"hayt-bench-ab dry-run: repo={args.repo.resolve()} profile={args.profile} runtime={args.runtime}")
        print(f"  arm A: ref={args.arm_a_ref} env={args.arm_a_env}")
        print(f"  arm B: ref={args.arm_b_ref} env={args.arm_b_env}")
        print(f"  schedule: {' -> '.join(plan)} (cooldown={args.cooldown}s)")
        return 0

    if args.bench_dir is None:
        print(
            "error: pass --bench-dir or set HAYT_BENCH_DIR to your external scenario.jsonl pack directory",
            file=sys.stderr,
        )
        return 2
    if args.game is None:
        print(
            "error: pass --game or set HAYT_GAME to your title executable path",
            file=sys.stderr,
        )
        return 2

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = (args.out_dir or (HERE / "runs" / f"ab-{ts}")).resolve()
    return run_interleaved_ab(
        repo=args.repo.resolve(),
        game=args.game,
        bench_dir=args.bench_dir,
        out_dir=out_dir,
        arm_a_ref=args.arm_a_ref,
        arm_b_ref=args.arm_b_ref,
        arm_a_env=args.arm_a_env,
        arm_b_env=args.arm_b_env,
        profile=args.profile,
        track=args.track,
        runtime=args.runtime,
        console=args.console,
        fg=args.fg,
        pairs=max(1, args.pairs),
        cooldown=max(0, args.cooldown),
        cache_dir=args.cache_dir.resolve() if args.cache_dir else None,
        baseline_json=args.baseline_json.resolve() if args.baseline_json else None,
        allow_intent_diff=args.allow_intent_diff,
        single_checkout=args.single_checkout,
        visual_shots=args.visual_shots,
        visual_burst=args.visual_burst,
        visual_burst_stride=args.visual_burst_stride,
        runner=args.runner.resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
