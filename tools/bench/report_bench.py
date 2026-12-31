#!/usr/bin/env python3
"""Generate clean-room text-only FG-off benchmark reports and prefilled submit URLs.

Accepts either a `hayt bench run` directory (with `scenario.jsonl` / `phase-markers.json`
and `hayt.log`) or a standalone `hayt.log` file. Pure Python 3.11+ stdlib.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_log  # noqa: E402

DEFAULT_SUBMIT_BASE_URL = (
    "https://github.com/metalwatch-vi/metalwatch-vi.github.io/issues/new"
)

MAC_USER_PATH_RE = re.compile(r"/Users/[^\s,;:'\"()\[\]]+")
WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s,;:'\"()\[\]]+", re.I)
WINE_Z_PATH_RE = re.compile(r"Z:\\[^\s,;:'\"()\[\]]+", re.I)
EXE_NAME_RE = re.compile(r"\b[A-Za-z0-9._-]+\.exe\b", re.I)
MANIFEST_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s|]+)")


class ReportError(Exception):
    """Expected user-facing report generation error (maps to exit code 2)."""


@dataclass
class HardwareInfo:
    model: str
    chip: str
    gpu_cores: int | None
    ram_gb: int
    macos_version: str
    macos_build: str
    power_source: str

    @property
    def short_chip(self) -> str:
        return self.chip.replace("Apple ", "") if self.chip else "Apple Silicon"

    @property
    def one_line(self) -> str:
        parts = [
            f"Model: {self.model or 'Unknown'}",
            f"Chip: {self.chip or 'Unknown'}",
        ]
        if self.gpu_cores is not None:
            parts.append(f"GPU: {self.gpu_cores}c")
        parts.append(f"RAM: {self.ram_gb} GB")
        if self.macos_build:
            parts.append(f"macOS: {self.macos_version} ({self.macos_build})")
        elif self.macos_version:
            parts.append(f"macOS: {self.macos_version}")
        return " | ".join(parts)


def sanitize(text: str) -> str:
    """Scrub ANSI sequences, user paths, Wine Z: paths, and executable filenames."""
    out = score_log.ANSI_RE.sub("", text)
    for rx in (MAC_USER_PATH_RE, WIN_USER_PATH_RE, WINE_Z_PATH_RE):
        out = rx.sub("<path>", out)
    out = EXE_NAME_RE.sub("<title>", out)
    return out


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def runtime_annotation(host: str) -> str:
    if "arm64-mast" in host:
        return " (Zero Wine / Zero Rosetta)"
    if "arm64-crossarch" in host:
        return " (ARM64 Wine CrossArch)"
    if "arm64-fex" in host:
        return " (ARM64 Wine FEX)"
    return ""


def parse_manifest(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    out: dict[str, str] = {"raw": raw.strip()}
    for k, v in MANIFEST_KV_RE.findall(raw):
        out[k] = v
    return out


def _run_cmd(args: list[str]) -> str:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def detect_hardware(
    chip_override: str | None = None,
    ram_gb_override: int | None = None,
    power_override: str | None = None,
) -> HardwareInfo:
    model = _run_cmd(["sysctl", "-n", "hw.model"])
    chip = chip_override or _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    macos_version = _run_cmd(["sw_vers", "-productVersion"])
    macos_build = _run_cmd(["sw_vers", "-buildVersion"])

    ram_gb = ram_gb_override if ram_gb_override is not None else 0
    if ram_gb <= 0:
        mem_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
        try:
            ram_gb = int(mem_raw) >> 30
        except ValueError:
            ram_gb = 0

    gpu_cores: int | None = None
    ioreg_out = _run_cmd(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"])
    if ioreg_out:
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', ioreg_out)
        if m:
            val = int(m.group(1))
            if val > 0:
                gpu_cores = val

    power = power_override or ""
    if not power:
        batt = _run_cmd(["pmset", "-g", "batt"])
        if "Battery Power" in batt:
            power = "Battery"
        else:
            power = "AC power"

    return HardwareInfo(
        model=model,
        chip=chip,
        gpu_cores=gpu_cores,
        ram_gb=ram_gb,
        macos_version=macos_version,
        macos_build=macos_build,
        power_source=power,
    )


def detect_build_meta(
    repo: Path | None,
    meta: dict[str, Any] | None,
    sha_override: str | None = None,
    dirty_override: bool | None = None,
) -> tuple[str | None, bool]:
    sha = sha_override or (str(meta.get("repo_sha")).strip() if meta and meta.get("repo_sha") else None)
    dirty = bool(dirty_override) if dirty_override is not None else False
    if repo is not None and (repo / ".git").exists():
        if not sha:
            found = _run_cmd(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
            sha = found or None
        if dirty_override is None:
            status = _run_cmd(["git", "-C", str(repo), "status", "--porcelain"])
            dirty = bool(status)
    return sha, dirty


def log_total_duration_seconds(log_path: Path, fallback: float) -> float:
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                m = score_log.ISO_TS_RE.match(score_log.ANSI_RE.sub("", raw).strip())
                if not m:
                    continue
                ts = score_log.parse_iso_utc(m.group(1))
                if ts is None:
                    continue
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
    if first_ts is not None and last_ts is not None and last_ts > first_ts:
        return (last_ts - first_ts).total_seconds()
    return fallback


def infer_scene(meta: dict[str, Any] | None, passes: list[dict[str, Any]], override: str | None) -> str | None:
    if override:
        return override
    if not meta or not passes:
        return None
    parts = [str(meta.get("track") or ""), str(meta.get("track_path") or "")]
    for p in passes:
        parts.append(str(p.get("name") or ""))
        parts.append(str(p.get("zone") or ""))
    blob = " ".join(parts).lower()
    if any(k in blob for k in ("virage-reference", "virage_reference", "virage reference")):
        return "VIrage Reference (6-Zone Standard Benchmark)"
    if "rush-hour" in blob or "rush_hour" in blob or "rush hour" in blob:
        return "Rush Hour (Standard Benchmark ~150s)"
    return "Other Scripted Benchmark"


def _standalone_cache_info(
    cache_raw: dict[str, Any],
    overall: dict[str, Any],
    ir_samples: list[dict[str, Any]],
    measure_start: datetime | None,
) -> dict[str, Any]:
    shards_read = cache_raw.get("shards_read")
    ir_hits = ir_samples[-1]["hits"] if ir_samples else None
    ir_misses_total = ir_samples[-1]["misses"] if ir_samples else None

    ir_misses_delta: int | None = None
    if ir_samples:
        base_miss = ir_samples[0]["misses"]
        if measure_start is not None:
            before = [s for s in ir_samples if s.get("ts") is not None and s["ts"] <= measure_start]
            if before:
                base_miss = before[-1]["misses"]
        ir_misses_delta = max(0, ir_samples[-1]["misses"] - base_miss)

    skipped = int(overall.get("skipped_draws", 0))
    windows = int(overall.get("windows", 0))
    max_warm_skipped = max(score_log.WARM_MAX_FLIGHT_SKIPPED, windows * 6)
    cold_reasons: list[str] = []
    if shards_read is None or shards_read <= 0:
        cold_reasons.append("shards_read=0")
    if ir_misses_delta is not None and ir_misses_delta > score_log.WARM_MAX_FLIGHT_IR_MISSES:
        cold_reasons.append(f"flight_ir_misses=+{ir_misses_delta}>{score_log.WARM_MAX_FLIGHT_IR_MISSES}")
    if ir_misses_total is not None and ir_misses_total > score_log.WARM_MAX_TOTAL_IR_MISSES:
        cold_reasons.append(f"total_ir_misses={ir_misses_total}>{score_log.WARM_MAX_TOTAL_IR_MISSES}")
    if skipped > max_warm_skipped:
        cold_reasons.append(f"flight_skipped_draws={skipped}>{max_warm_skipped}")

    return {
        "warm": len(cold_reasons) == 0,
        "cold_reasons": cold_reasons,
        "compiler": cache_raw.get("compiler"),
        "shards_read": shards_read,
        "ir_hits": ir_hits,
        "ir_misses_total": ir_misses_total,
        "ir_misses_delta": ir_misses_delta,
    }


def _profile_dropdown(manifest: dict[str, str]) -> str:
    return "Xbox Series X" if manifest.get("console") == "series-x" else "Xbox Series S"


def _ray_tracing_dropdown(manifest: dict[str, str]) -> str:
    rays = manifest.get("rays")
    if rays == "1":
        return "Hardware Metal RT (M3+ ray queries - Full or Indoors)"
    if rays == "compute":
        return "Software / Compute BVH RT (default translated compute RT)"
    if rays == "0":
        return "RT / BVH Disabled (RT Off / BVH_BUILDER=0)"
    return "Stock defaults / Not sure"


def _source_url_value(sha: str | None, dirty: bool) -> str:
    base = "https://github.com/dartersfloss/hayt"
    if sha:
        suffix = ", modified" if dirty else ""
        return f"{base} (commit {sha}{suffix})"
    return base


def _build_type_value(dirty: bool) -> str:
    if dirty:
        return "Custom build (open PRs, local patches, or custom branch)"
    return "Stock release / unmodified main"


def default_last_session_log() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg) / "hayt" / "last-session.log"
    return Path.home() / ".cache" / "hayt" / "last-session.log"


def frame_gen_mode(manifest: dict[str, str]) -> str:
    raw = (manifest.get("fg") or "").strip().lower()
    if raw == "redstone" or raw.startswith("redstone/"):
        return "redstone"
    if not raw or raw in ("0", "false", "off", "no"):
        return "off"
    return "metalfx"


def _redstone_variant_label(raw_fg: str) -> str:
    raw = (raw_fg or "").strip().lower()
    if not raw.startswith("redstone/"):
        return ""
    mapping = {
        "3x": "3x",
        "4x": "4x",
        "ane": "ANE",
        "ane-force": "ANE Force",
        "ane-worker": "ANE Worker",
    }
    parts = [mapping[tok] for tok in raw.split("/")[1:] if tok in mapping]
    return ", ".join(parts)


def _fg_dropdown(fg_mode: str) -> str:
    if fg_mode == "off":
        return "Frame Generation OFF (preferred - pure native FPS)"
    return "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)"


def _fg_description(fg_mode: str, raw_fg: str = "") -> str:
    if fg_mode == "metalfx":
        return "MetalFX FG ON (rendered-only native FPS reported; includes FG GPU cost)"
    if fg_mode == "redstone":
        variant = _redstone_variant_label(raw_fg)
        if variant:
            return f"AMD Redstone FG ON ({variant}; rendered-only native FPS reported; includes FG GPU cost)"
        return "AMD Redstone FG ON (rendered-only native FPS reported; includes FG GPU cost)"
    return "OFF (pure native FPS)"


def _fg_badge(fg_mode: str) -> str:
    if fg_mode == "metalfx":
        return "RENDERED FPS · METALFX FG"
    if fg_mode == "redstone":
        return "RENDERED FPS · REDSTONE FG"
    return "NATIVE FPS · FG OFF"


def build_submit_url(
    *,
    base_url: str,
    hw_one_line: str,
    short_chip: str,
    ram_gb: int,
    manifest: dict[str, str],
    fps_med: float,
    source_url: str,
    build_type: str,
    scene: str | None,
    metrics_line: str,
    stability_line: str,
    visuals_line: str,
    markdown: str,
    fg_mode: str = "off",
) -> str:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ReportError(f"submit base URL must use https:// (got: {base_url!r})")

    res_tag = manifest.get("out") or "native"
    fg_suffix = " (FG on)" if fg_mode != "off" else ""
    title = f"[Mac Test] Hayt on {short_chip} / {ram_gb} GB: {res_tag} / {fps_med:.2f} median native FPS{fg_suffix}"

    params: list[tuple[str, str]] = [
        ("template", "benchmark_report.yml"),
        ("labels", "benchmark"),
        ("title", title),
        ("project", "Hayt"),
        ("source_url", source_url),
        ("build_type", build_type),
        ("hardware", hw_one_line),
        # Clean-room policy: omit `track` because upstream dropdown strings embed
        # third-party port names; the Hayt runtime is documented in `notes`.
        ("profile", _profile_dropdown(manifest)),
    ]
    if scene:
        params.append(("scene", scene))
    params.extend([
        ("ray_tracing", _ray_tracing_dropdown(manifest)),
        ("fg_mode", _fg_dropdown(fg_mode)),
        ("metrics", metrics_line),
        ("stability", stability_line),
        ("visuals", visuals_line),
        ("notes", markdown[:1400]),
    ])
    sep = "&" if parsed.query else "?"
    return f"{base_url}{sep}{urllib.parse.urlencode(params)}"


def generate_report(
    target: Path,
    *,
    repo: Path | None = None,
    hardware_override: str | None = None,
    chip_override: str | None = None,
    ram_gb_override: int | None = None,
    sha_override: str | None = None,
    dirty_override: bool | None = None,
    peak_ram_gb: float | None = None,
    swap_delta_mib: int | None = None,
    thermal: str | None = None,
    power_override: str | None = None,
    scene_override: str | None = None,
    submit_base: str | None = None,
    require_fg_off: bool = False,
) -> dict[str, Any]:
    if not target.exists():
        raise ReportError(f"path not found: {target}")

    is_dir = target.is_dir()
    log_path = target / "hayt.log" if is_dir else target
    if not log_path.is_file():
        raise ReportError(f"log file not found: {log_path}")

    meta: dict[str, Any] | None = None
    passes: list[dict[str, Any]] = []
    overall: dict[str, Any] = {"windows": 0}
    cache_info: dict[str, Any] = {}
    manifest_raw: str | None = None
    trimmed_warmup = 0
    total_gameplay = 0
    scripted = False
    measured_s = 0.0

    if is_dir:
        scored = score_log.score_run(target)
        meta = scored.get("meta") if isinstance(scored.get("meta"), dict) else None
        manifest_raw = scored.get("manifest")
        passes = scored.get("passes") or []
        scored_overall = scored.get("overall") or {"windows": 0}
        if passes and scored_overall.get("windows", 0) > 0:
            scripted = True
            overall = scored_overall
            cache_raw = scored.get("cache") or {}
            cache_info = {
                "warm": bool(cache_raw.get("warm")),
                "cold_reasons": list(cache_raw.get("cold_reasons") or []),
                "compiler": cache_raw.get("compiler"),
                "shards_read": cache_raw.get("shards_read"),
                "ir_hits": cache_raw.get("ir_hits"),
                "ir_misses_total": cache_raw.get("ir_misses_total"),
                "ir_misses_delta": cache_raw.get("flight_ir_misses"),
            }
            qpc_vals = [p["qpc_seconds"] for p in passes if p.get("qpc_seconds") is not None]
            if len(qpc_vals) == len(passes) and qpc_vals:
                measured_s = float(sum(qpc_vals))
            else:
                measured_s = float(overall["windows"] * 5)
            total_gameplay = int(overall["windows"])

    if not scripted:
        summaries, cpus, cache_raw = score_log.parse_hayt_log(log_path)
        manifest_raw = manifest_raw or cache_raw.get("manifest")
        gameplay = [r for r in summaries if r["fps"] <= 140.0 and r["gpu_ms"] >= 2.0]
        total_gameplay = len(gameplay)
        if total_gameplay < 2:
            raise ReportError(
                f"insufficient gameplay windows in {log_path} (found {total_gameplay}, need at least 2)"
            )
        if total_gameplay >= 30:
            trimmed_warmup = 12
        elif total_gameplay >= 6:
            trimmed_warmup = 2
        else:
            trimmed_warmup = 0

        measured_s_rows = gameplay[trimmed_warmup:]
        measure_start = measured_s_rows[0]["ts"] if measured_s_rows else None
        if measure_start is not None:
            measured_cpus = [c for c in cpus if c["ts"] is not None and c["ts"] >= measure_start]
        else:
            measured_cpus = cpus
        overall = score_log.summarize_rows(measured_s_rows, measured_cpus)
        measured_s = float(overall["windows"] * 5)
        cache_info = _standalone_cache_info(
            cache_raw, overall, cache_raw.get("ir_samples") or [], measure_start
        )

    manifest = parse_manifest(manifest_raw)
    fg_mode = frame_gen_mode(manifest)
    if require_fg_off and fg_mode != "off":
        raise ReportError(
            f"Frame Generation is enabled (fg={manifest.get('fg')}); --require-fg-off requires FG OFF."
        )

    total_s = max(log_total_duration_seconds(log_path, measured_s), measured_s)

    hw = detect_hardware(
        chip_override=chip_override,
        ram_gb_override=ram_gb_override,
        power_override=power_override,
    )
    hw_one_line = sanitize(hardware_override) if hardware_override else hw.one_line

    sha, dirty = detect_build_meta(
        repo=repo or (Path(meta["repo"]) if meta and meta.get("repo") else None),
        meta=meta,
        sha_override=sha_override,
        dirty_override=dirty_override,
    )
    source_url = _source_url_value(sha, dirty)
    build_type = _build_type_value(dirty)
    scene = infer_scene(meta, passes if scripted else [], scene_override)

    fps_mean = float(overall["fps_mean"])
    fps_med = float(overall["fps_med"])
    frame_med = float(overall["frame_ms_med"])
    gpu_med = float(overall["gpu_ms_med"])
    cpu_gap_med = float(overall["cpu_gap_ms_med"])
    fps_p10 = float(overall["fps_p10"])
    fps_min = float(overall["fps_min"])
    worst_max = float(overall["worst_ms_max"])
    hitches = int(overall["hitches"])
    gpu_errors = int(overall["gpu_errors"])
    skipped = int(overall.get("skipped_draws", 0))
    over_100 = int(overall["over_100ms"]) if "over_100ms" in overall else None
    p99_med = float(overall["p99_ms"]) if "p99_ms" in overall else None
    peak_wrapped = overall.get("peak_wrapped_mib")
    peak_physical = overall.get("peak_physical_mib")

    over_suffix = f", {over_100} frames >100 ms" if over_100 is not None else ""
    metrics_line = (
        f"{fps_mean:.2f} avg / {fps_med:.2f} median native FPS "
        f"({frame_med:.1f} ms frame, {gpu_med:.1f} ms GPU, {cpu_gap_med:.1f} ms CPU gap, "
        f"p10 {fps_p10:.1f}, slowest 5s {fps_min:.1f}{over_suffix})"
    )

    stab_parts = [f"{format_duration(measured_s)} measured / {format_duration(total_s)} total crash-free"]
    if over_100 is not None:
        stab_parts.append(f"{over_100} frames >100 ms")
    if peak_ram_gb is not None:
        stab_parts.append(f"{peak_ram_gb:.2f} GB peak RAM")
    if swap_delta_mib is not None:
        stab_parts.append(f"{swap_delta_mib} MiB swap delta")
    if thermal:
        stab_parts.append(f"thermal {thermal}")
    stab_parts.append(f"{gpu_errors} GPU errors")
    stab_parts.append(f"{hitches} hitches")
    stab_parts.append(hw.power_source)
    stability_line = ", ".join(stab_parts)

    vis_parts: list[str] = []
    if manifest.get("out"):
        vis_parts.append(manifest["out"])
    if manifest.get("up"):
        vis_parts.append(manifest["up"])
    if manifest.get("rays"):
        vis_parts.append(f"rays={manifest['rays']}")
    if manifest.get("hdr") and manifest["hdr"] != "0":
        vis_parts.append(f"hdr={manifest['hdr']}")
    visuals_line = ", ".join(vis_parts)

    cache_state = "WARM" if cache_info.get("warm") else "COLD"
    shards = cache_info.get("shards_read")
    comp = cache_info.get("compiler")
    cache_detail = ""
    if shards is not None:
        comp_txt = f", {comp}" if comp else ""
        cache_detail = f" ({shards} Metal shards read{comp_txt})"

    build_label = f"Hayt ({sha}{', modified' if dirty else ''})" if sha else "Hayt"
    heading = (
        "### Hayt Benchmark Report (Text Only, FG Off)"
        if fg_mode == "off"
        else "### Hayt Session Report (Text Only, Rendered-Only Native FPS)"
    )
    md_lines = [
        heading,
        "",
        f"- **Hardware:** {hw_one_line}",
        f"- **Build:** {build_label}",
        f"- **Source:** {source_url}",
    ]
    if manifest.get("host"):
        host = manifest["host"]
        md_lines.append(f"- **Runtime / Host:** `{host}`{runtime_annotation(host)}")
    if manifest.get("profile"):
        md_lines.append(f"- **Profile:** `{manifest['profile']}` ({_profile_dropdown(manifest)})")
    if scene:
        md_lines.append(f"- **Scene:** {scene}")
    if visuals_line:
        md_lines.append(f"- **Visuals:** {visuals_line}")
    md_lines.append(f"- **Frame Generation:** {_fg_description(fg_mode, manifest.get('fg') or '')}")
    md_lines.append(f"- **Cache Status:** {cache_state}{cache_detail}")
    md_lines.append("")
    if scripted:
        md_lines.append(
            f"**Native Performance ({overall['windows']} measured 5s windows across {len(passes)} scripted pass(es)):**"
        )
    else:
        md_lines.append(
            f"**Native Performance ({overall['windows']} measured 5s windows, {trimmed_warmup} warmup trimmed of {total_gameplay} total):**"
        )
    md_lines.append(f"- {metrics_line}")
    if p99_med is not None:
        md_lines.append(
            f"- Frame pacing: p99 {p99_med:.1f} ms, worst {worst_max:.0f} ms, "
            f"{over_100 or 0} frames >100 ms, skipped={skipped}"
        )
    elif over_100 is not None:
        md_lines.append(
            f"- Frame pacing: worst {worst_max:.0f} ms, {over_100} frames >100 ms, skipped={skipped}"
        )
    else:
        md_lines.append(f"- Frame pacing: worst {worst_max:.0f} ms, skipped={skipped}")
    md_lines.append("")
    md_lines.append("**Stability & Memory:**")
    md_lines.append(f"- {stability_line}")
    if peak_wrapped is not None and peak_physical is not None:
        md_lines.append(f"- Peak GPU memory: wrapped={peak_wrapped} MiB, physical={peak_physical} MiB")
    if cache_info.get("ir_hits") is not None and cache_info.get("ir_misses_total") is not None:
        delta = cache_info.get("ir_misses_delta")
        delta_txt = f", steady-state delta=+{delta}" if delta is not None else ""
        md_lines.append(
            f"- Shader IR cache: hits={cache_info['ir_hits']}, misses={cache_info['ir_misses_total']}{delta_txt}"
        )
    if manifest.get("raw"):
        md_lines.extend(["", "```text", sanitize(manifest["raw"]), "```"])

    markdown = sanitize("\n".join(md_lines))

    base_url = (
        (submit_base or "").strip()
        or os.environ.get("HAYT_BENCHMARK_SUBMIT_URL", "").strip()
        or DEFAULT_SUBMIT_BASE_URL
    )
    submit_url = build_submit_url(
        base_url=base_url,
        hw_one_line=hw_one_line,
        short_chip=hw.short_chip,
        ram_gb=hw.ram_gb,
        manifest=manifest,
        fps_med=fps_med,
        source_url=source_url,
        build_type=build_type,
        scene=scene,
        metrics_line=metrics_line,
        stability_line=stability_line,
        visuals_line=visuals_line,
        markdown=markdown,
        fg_mode=fg_mode,
    )

    return {
        "schema_version": 1,
        "scripted": scripted,
        "hardware": hw_one_line,
        "source_url": source_url,
        "build_type": build_type,
        "profile": _profile_dropdown(manifest),
        "scene": scene,
        "ray_tracing": _ray_tracing_dropdown(manifest),
        "frame_gen_mode": fg_mode,
        "fg_mode": _fg_dropdown(fg_mode),
        "metrics_line": metrics_line,
        "stability_line": stability_line,
        "visuals_line": visuals_line,
        "warm_cache": bool(cache_info.get("warm")),
        "measured_seconds": round(measured_s, 2),
        "total_seconds": round(total_s, 2),
        "over_100ms": over_100,
        "overall": overall,
        "cache": cache_info,
        "markdown": markdown,
        "submit_url": submit_url,
    }


def format_terminal_summary(data: dict[str, Any], cmd_hint: str = "hayt bench report") -> str:
    fg_mode = str(data.get("frame_gen_mode") or "off")
    badge = _fg_badge(fg_mode)
    cache_tag = "WARM CACHE" if data.get("warm_cache") else "COLD CACHE"
    ov = data["overall"]
    duration = format_duration(float(data.get("total_seconds") or 0.0))
    lines = [
        "────────────────────────────────────────────────────────────",
        f"MetalWatch report ready ({badge} · {cache_tag})",
        (
            f"  {ov['fps_med']:.2f} med / {ov['fps_mean']:.2f} avg native FPS "
            f"({ov['frame_ms_med']:.1f} ms frame, {ov['gpu_ms_med']:.1f} ms GPU) · "
            f"{duration} · {ov['gpu_errors']} GPU errors"
        ),
        f"  Submit (opens pre-filled GitHub form): {cmd_hint} --open",
        f"  Copy text-only Markdown:               {cmd_hint} --copy",
    ]
    if fg_mode != "off":
        lines.append(
            "  Note: FG was on — rendered-only native FPS is pre-filled under FG-ON. "
            "Use 'hayt run --benchmark' for a pure FG-Off score."
        )
    lines.append("────────────────────────────────────────────────────────────")
    return "\n".join(lines) + "\n"


def _copy_to_clipboard(text: str) -> None:
    try:
        subprocess.run(["pbcopy"], input=text, text=True, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ReportError(f"failed to copy report via pbcopy: {exc}") from exc


def _open_url(url: str) -> None:
    try:
        subprocess.run(["open", url], check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ReportError(f"failed to open URL: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a clean-room Markdown report and prefilled MetalWatch submit URL from a Hayt run dir or log."
    )
    ap.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=None,
        help="Run directory containing hayt.log, standalone hayt.log path, or omit to use the latest CLI session log",
    )
    ap.add_argument("--latest", action="store_true", help="Read the latest rolling CLI session log")
    ap.add_argument("--repo", type=Path, help="Repository path for git SHA / dirty detection")
    ap.add_argument("--hardware", help="Override formatted hardware string")
    ap.add_argument("--chip", help="Override detected chip name")
    ap.add_argument("--ram-gb", type=int, help="Override detected RAM in GB")
    ap.add_argument("--sha", help="Override git short SHA")
    ap.add_argument("--dirty", action="store_true", default=None, help="Mark build as modified/custom")
    ap.add_argument("--peak-ram-gb", type=float, help="Optional peak process-tree RAM in GB")
    ap.add_argument("--swap-delta-mib", type=int, help="Optional swap delta in MiB")
    ap.add_argument("--thermal", help="Optional thermal label (e.g. 'level 1 (Fair)')")
    ap.add_argument("--power", help="Override power source (e.g. 'AC power' or 'Battery')")
    ap.add_argument("--scene", help="Explicit scene dropdown value")
    ap.add_argument("--submit-base", help="Override HTTPS issue URL base")
    ap.add_argument("--require-fg-off", action="store_true", help="Fail if Frame Generation was enabled")
    ap.add_argument("--summary-only", action="store_true", help="Print a concise terminal summary with submit commands")
    ap.add_argument("--cmd-hint", default=None, help="CLI command hint prefix used with --summary-only")
    ap.add_argument("--url-only", action="store_true", help="Print only the prefilled submit URL")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--out", type=Path, help="Write output (Markdown, URL, or JSON) to a file")
    ap.add_argument("--copy", action="store_true", help="Copy Markdown report to clipboard (pbcopy)")
    ap.add_argument("--open", action="store_true", help="Open submit URL in default browser (open)")
    args = ap.parse_args(argv)

    use_latest = args.latest or args.target is None
    target = default_last_session_log() if use_latest else args.target
    if use_latest and not target.exists():
        print(
            f"error: no saved session log found at {target}; run 'hayt run <exe>' first or pass a log/run directory path",
            file=sys.stderr,
        )
        return 2

    try:
        data = generate_report(
            target,
            repo=args.repo,
            hardware_override=args.hardware,
            chip_override=args.chip,
            ram_gb_override=args.ram_gb,
            sha_override=args.sha,
            dirty_override=args.dirty,
            peak_ram_gb=args.peak_ram_gb,
            swap_delta_mib=args.swap_delta_mib,
            thermal=args.thermal,
            power_override=args.power,
            scene_override=args.scene,
            submit_base=args.submit_base,
            require_fg_off=args.require_fg_off,
        )
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        output = json.dumps(data, indent=2) + "\n"
    elif args.url_only:
        output = data["submit_url"] + "\n"
    elif args.summary_only:
        hint = args.cmd_hint or ("hayt bench report" if use_latest else f"hayt bench report {target}")
        output = format_terminal_summary(data, cmd_hint=hint)
    else:
        output = f"{data['markdown']}\n\nSubmit to MetalWatch URL:\n{data['submit_url']}\n"

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")

    try:
        if args.copy:
            _copy_to_clipboard(data["markdown"])
        if args.open:
            _open_url(data["submit_url"])
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
