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
FSR4_RES_RE = re.compile(r"first FSR 4 frame encoded\s+(\d+x\d+)\s*->\s*(\d+x\d+)")
MFX_SCALER_RES_RE = re.compile(
    r"MetalFX(?:\s*4|4)?\s+(?:temporal|spatial)\s+scaler(?:\s+created)?\s+(\d+x\d+)\s*->\s*(\d+x\d+)"
)
REDSTONE_RES_RE = re.compile(
    r"AMD Redstone(?:\s+active\s*\((?:m3,\s*)?|\s+)(\d+x\d+)\s*->\s*(\d+x\d+)"
)
REDSTONE_MULT_RE = re.compile(r"multiplier=(2x|3x|4x|auto)\b", re.IGNORECASE)
MFX_CTX_RENDER_RE = re.compile(
    r"MetalFX upscaler context created .*?max_render=\[(\d+),\s*(\d+)\]"
)
RENDER_SCALE_RES_RE = re.compile(r"render scale\s+on:\s+[0-9.]+\s+\((\d+x\d+);")
POP_DENSITY_RE = re.compile(r"(?:crowd|traffic)\s+density\s+([0-9.]+)")
DRAW_SCALE_RE = re.compile(r"draw distance:\s*the world detail scale set to\s+([0-9.]+)")
MAX_DISCOVER_LOG_BYTES = 64 * 1024 * 1024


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


def is_warm_ir_cache(
    measured_windows: int,
    ir_hits: int | None,
    ir_misses_total: int | None,
    ir_misses_delta: int | None,
) -> bool:
    steady = ir_misses_delta if ir_misses_delta is not None else 0
    total = ir_misses_total if ir_misses_total is not None else 0
    if (
        steady <= score_log.WARM_MAX_FLIGHT_IR_MISSES
        and total <= score_log.WARM_MAX_TOTAL_IR_MISSES
    ):
        return True
    measured_minutes = (measured_windows * 5) / 60.0
    if measured_minutes < 10.0:
        return False
    hits = ir_hits or 0
    total_ir = hits + total
    if total_ir <= 0:
        return False
    hit_ratio = hits / total_ir
    steady_rate = steady / measured_minutes
    total_rate = total / measured_minutes
    return hit_ratio >= 0.96 and steady_rate <= 1.0 and total_rate <= 1.5


def truncate_cleanly(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    prefix = text[:max_length]
    nl = prefix.rfind("\n")
    result = prefix[:nl] if nl != -1 else prefix
    if result.count("```") % 2 == 1:
        result += "\n```"
    return result


def _fps_low1(p99_ms: float | None) -> float | None:
    if p99_ms is None or p99_ms <= 0.0:
        return None
    return 1000.0 / p99_ms


def _mw_v22_rt_label(rays: str | None, reduced_rt: bool) -> str:
    if rays == "0":
        return "Off"
    if reduced_rt and rays in ("1", "compute"):
        return "Reduced"
    if rays == "compute":
        return "Compute"
    if rays == "1":
        return "Full"
    return "Unknown"


def format_mw_bench_v22(
    *,
    hw: HardwareInfo,
    fps_mean: float,
    fps_med: float,
    fps_low1: float | None,
    fps_p10: float,
    res_in: str | None,
    res_out: str | None,
    rays: str | None,
    reduced_rt: bool,
    measured_s: float,
    fg_mode: str,
    world_density_reduced: bool,
    over_100: int | None,
    peak_ram_gb: float | None,
    swap_delta_mib: int | float | None,
    gpu_errors: int,
    fg_detail: str | None = None,
) -> str | None:
    """Build the frozen 9-field MW_BENCH_V22 single-line JSON contract."""
    if fps_low1 is None:
        return None
    eff_res_in = (res_in or res_out or "").strip()
    if not eff_res_in:
        return None
    hw_obj: dict[str, Any] = {"chip": hw.short_chip}
    if hw.gpu_cores is not None and hw.gpu_cores > 0:
        hw_obj["gpu_cores"] = int(hw.gpu_cores)
    hw_obj["ram_gb"] = int(hw.ram_gb)

    extended: dict[str, Any] = {}
    if res_out:
        extended["res_out"] = res_out
    if fg_mode != "off" and fg_detail:
        extended["fg_mode"] = fg_detail
    extended["power"] = "battery" if "battery" in (hw.power_source or "").lower() else "ac"
    extended["p10"] = round(float(fps_p10), 1)
    if over_100 is not None:
        extended["frames_gt100ms"] = int(over_100)
    if peak_ram_gb is not None and peak_ram_gb > 0:
        extended["peak_ram_gb"] = round(float(peak_ram_gb), 2)
    if swap_delta_mib is not None:
        extended["swap_mb"] = int(round(float(swap_delta_mib)))
    extended["gpu_err"] = int(gpu_errors)

    payload: dict[str, Any] = {
        "hardware": hw_obj,
        "fps_avg": round(float(fps_mean), 2),
        "fps_median": round(float(fps_med), 2),
        "low1": round(float(fps_low1), 1),
        "res_in": eff_res_in,
        "rt": _mw_v22_rt_label(rays, reduced_rt),
        "duration_s": int(round(measured_s)),
        "fg": 0 if fg_mode == "off" else 1,
        "world_density": "reduced" if world_density_reduced else "full",
        "extended": extended,
    }
    return "MW_BENCH_V22 " + json.dumps(payload, separators=(",", ":"))


def scan_log_extras(log_path: Path) -> tuple[str | None, bool, bool, str | None]:
    """Extract (render_resolution, reduced_rt_switches, world_density_reduced, redstone_mode_hint) from a Hayt log file."""
    runtime_res: str | None = None
    fallback_res: str | None = None
    reduced_rt = False
    world_density_reduced = False
    redstone_mode_hint: str | None = None
    if not log_path.is_file():
        return None, reduced_rt, world_density_reduced, redstone_mode_hint
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = score_log.ANSI_RE.sub("", raw)
            if runtime_res is None:
                if "first FSR 4 frame encoded" in line:
                    m = FSR4_RES_RE.search(line)
                    if m:
                        runtime_res = m.group(1)
                elif "MetalFX" in line and "scaler" in line:
                    m = MFX_SCALER_RES_RE.search(line)
                    if m:
                        runtime_res = m.group(1)
                elif "AMD Redstone" in line and "->" in line:
                    m = REDSTONE_RES_RE.search(line)
                    if m:
                        runtime_res = m.group(1)
                elif fallback_res is None:
                    if "MetalFX upscaler context created" in line:
                        m = MFX_CTX_RENDER_RE.search(line)
                        if m:
                            fallback_res = f"{m.group(1)}x{m.group(2)}"
                    elif "render scale" in line:
                        m = RENDER_SCALE_RES_RE.search(line)
                        if m:
                            fallback_res = m.group(1)
            if redstone_mode_hint != "extrap":
                if "AMD Redstone 6-DOF extrapolation enabled" in line:
                    redstone_mode_hint = "extrap"
                elif "AMD Redstone frame generation enabled" in line:
                    m = REDSTONE_MULT_RE.search(line)
                    if m:
                        redstone_mode_hint = m.group(1).lower()
            if not reduced_rt and (
                "HAYT_ALPHA_LIGHT: the ray-traced alpha light volume is" in line
                or "HAYT_RAY_SKIP" in line
            ):
                reduced_rt = True
            if not world_density_reduced:
                if "population " in line:
                    for val_s in POP_DENSITY_RE.findall(line):
                        try:
                            if float(val_s) < 0.999:
                                world_density_reduced = True
                                break
                        except ValueError:
                            pass
                elif "draw distance: the world detail scale set to" in line:
                    m = DRAW_SCALE_RE.search(line)
                    if m:
                        try:
                            if float(m.group(1)) < 0.999:
                                world_density_reduced = True
                        except ValueError:
                            pass
    return (runtime_res or fallback_res), reduced_rt, world_density_reduced, redstone_mode_hint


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
    if not is_warm_ir_cache(windows, ir_hits, ir_misses_total, ir_misses_delta):
        if ir_misses_delta is not None and ir_misses_delta > score_log.WARM_MAX_FLIGHT_IR_MISSES:
            cold_reasons.append(
                f"flight_ir_misses=+{ir_misses_delta}>{score_log.WARM_MAX_FLIGHT_IR_MISSES}"
            )
        if ir_misses_total is not None and ir_misses_total > score_log.WARM_MAX_TOTAL_IR_MISSES:
            cold_reasons.append(
                f"total_ir_misses={ir_misses_total}>{score_log.WARM_MAX_TOTAL_IR_MISSES}"
            )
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


def _ray_tracing_dropdown(manifest: dict[str, str], reduced_rt: bool = False) -> str:
    rays = manifest.get("rays")
    if rays == "1":
        if reduced_rt:
            return "Reduced switches (RT distance, cadence or alpha)"
        return "Hardware Metal RT (M3+ ray queries - Full or Indoors)"
    if rays == "compute":
        if reduced_rt:
            return "Reduced switches (RT distance, cadence or alpha)"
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


def default_session_history_path() -> Path:
    return Path.home() / "Library" / "Application Support" / "Hayt" / "session-history.json"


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


def _resolve_redstone_tokens(
    raw_fg: str, hint: str | None = None
) -> tuple[str, str | None] | None:
    raw = (raw_fg or "").strip().lower()
    if raw != "redstone" and not raw.startswith("redstone/"):
        return None
    tokens = raw.split("/")[1:] if raw.startswith("redstone/") else []
    precedence = ("extrap", "auto", "4x", "3x", "2x")
    mode_tok: str | None = None
    for cand in precedence:
        if cand in tokens:
            mode_tok = cand
            break
    if mode_tok is None:
        hint_norm = (hint or "").strip().lower()
        mode_tok = hint_norm if hint_norm in precedence else "2x"
    ane_tok: str | None = None
    for cand in ("ane-worker", "ane-force", "ane"):
        if cand in tokens:
            ane_tok = cand
            break
    return mode_tok, ane_tok


def _redstone_variant_label(raw_fg: str, hint: str | None = None) -> str:
    resolved = _resolve_redstone_tokens(raw_fg, hint)
    if resolved is None:
        return ""
    mode_tok, ane_tok = resolved
    mode_map = {
        "2x": "2x",
        "3x": "3x",
        "4x": "4x",
        "auto": "Auto",
        "extrap": "6-DOF Extrap",
    }
    ane_map = {
        "ane": "ANE",
        "ane-force": "ANE Force",
        "ane-worker": "ANE Worker",
    }
    parts = [mode_map[mode_tok]]
    if ane_tok and ane_tok in ane_map:
        parts.append(ane_map[ane_tok])
    return ", ".join(parts)


def _mw_v22_fg_mode(fg_mode: str, raw_fg: str = "", hint: str | None = None) -> str | None:
    if fg_mode == "off":
        return None
    if fg_mode == "metalfx":
        return "metalfx"
    if fg_mode == "redstone":
        resolved = _resolve_redstone_tokens(raw_fg or "redstone", hint)
        if resolved is None:
            return "redstone/2x"
        mode_tok, ane_tok = resolved
        return f"redstone/{mode_tok}/{ane_tok}" if ane_tok else f"redstone/{mode_tok}"
    return None


def _fg_dropdown(fg_mode: str) -> str:
    if fg_mode == "off":
        return "Frame Generation OFF (preferred - pure native FPS)"
    return "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)"


def _fg_description(fg_mode: str, raw_fg: str = "", hint: str | None = None) -> str:
    if fg_mode == "metalfx":
        return "MetalFX FG ON (rendered-only native FPS reported; includes FG GPU cost)"
    if fg_mode == "redstone":
        variant = _redstone_variant_label(raw_fg, hint)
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
    reduced_rt: bool = False,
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
        ("ray_tracing", _ray_tracing_dropdown(manifest, reduced_rt=reduced_rt)),
        ("fg_mode", _fg_dropdown(fg_mode)),
        ("metrics", metrics_line),
        ("stability", stability_line),
        ("visuals", visuals_line),
        ("notes", truncate_cleanly(markdown, 2400)),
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
    fps_low1 = _fps_low1(p99_med)
    if fps_low1 is not None:
        overall["fps_low1"] = round(fps_low1, 2)
    peak_wrapped = overall.get("peak_wrapped_mib")
    peak_physical = overall.get("peak_physical_mib")

    over_suffix = f", {over_100} frames >100 ms" if over_100 is not None else ""
    low1_segment = f"1% low {fps_low1:.1f}, " if fps_low1 is not None else ""
    metrics_line = (
        f"{fps_mean:.2f} avg / {fps_med:.2f} median native FPS "
        f"({frame_med:.1f} ms frame, {gpu_med:.1f} ms GPU, {cpu_gap_med:.1f} ms CPU gap, "
        f"{low1_segment}p10 {fps_p10:.1f}, slowest 5s {fps_min:.1f}{over_suffix})"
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

    render_res, raw_reduced_rt, world_density_reduced, redstone_mode_hint = scan_log_extras(log_path)
    reduced_rt = raw_reduced_rt and manifest.get("rays") in ("1", "compute")
    out_res = manifest.get("out") or ""

    vis_parts: list[str] = []
    if out_res:
        res_in_display = render_res or out_res
        vis_parts.append(f"{res_in_display}->{out_res}")
    elif render_res:
        vis_parts.append(render_res)
    if manifest.get("up"):
        vis_parts.append(manifest["up"])
    if manifest.get("rays"):
        vis_parts.append(f"rays={manifest['rays']}")
    if manifest.get("hdr") and manifest["hdr"] != "0":
        vis_parts.append(f"hdr={manifest['hdr']}")
    visuals_line = ", ".join(vis_parts)

    fg_detail = _mw_v22_fg_mode(fg_mode, manifest.get("fg") or "", redstone_mode_hint)
    mw_bench_v22 = format_mw_bench_v22(
        hw=hw,
        fps_mean=fps_mean,
        fps_med=fps_med,
        fps_low1=fps_low1,
        fps_p10=fps_p10,
        res_in=render_res or out_res or None,
        res_out=out_res or None,
        rays=manifest.get("rays"),
        reduced_rt=reduced_rt,
        measured_s=measured_s,
        fg_mode=fg_mode,
        world_density_reduced=world_density_reduced,
        over_100=over_100,
        peak_ram_gb=peak_ram_gb,
        swap_delta_mib=swap_delta_mib,
        gpu_errors=gpu_errors,
        fg_detail=fg_detail,
    )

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
    md_lines.append(f"- **Frame Generation:** {_fg_description(fg_mode, manifest.get('fg') or '', redstone_mode_hint)}")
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
    if p99_med is not None and fps_low1 is not None:
        md_lines.append(
            f"- Frame pacing: 1% low {fps_low1:.1f} FPS (p99 {p99_med:.1f} ms), worst {worst_max:.0f} ms, "
            f"{over_100 or 0} frames >100 ms, skipped={skipped}"
        )
    elif p99_med is not None:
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
    fence_lines: list[str] = []
    if manifest.get("raw"):
        fence_lines.append(sanitize(manifest["raw"]))
    if mw_bench_v22:
        fence_lines.append(mw_bench_v22)
    if fence_lines:
        md_lines.extend(["", "```text", *fence_lines, "```"])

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
        reduced_rt=reduced_rt,
    )

    return {
        "schema_version": 1,
        "scripted": scripted,
        "hardware": hw_one_line,
        "source_url": source_url,
        "build_type": build_type,
        "profile": _profile_dropdown(manifest),
        "scene": scene,
        "ray_tracing": _ray_tracing_dropdown(manifest, reduced_rt=reduced_rt),
        "frame_gen_mode": fg_mode,
        "fg_mode": _fg_dropdown(fg_mode),
        "metrics_line": metrics_line,
        "stability_line": stability_line,
        "visuals_line": visuals_line,
        "render_resolution": render_res,
        "reduced_rt_switches": reduced_rt,
        "world_density": "reduced" if world_density_reduced else "full",
        "mw_bench_v22": mw_bench_v22,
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


def _history_entry_to_report_data(entry: dict[str, Any], submit_base: str | None = None) -> dict[str, Any] | None:
    rep = entry.get("report")
    if not isinstance(rep, dict):
        return None
    manifest_dict = rep.get("manifest") if isinstance(rep.get("manifest"), dict) else {}
    manifest_raw = manifest_dict.get("rawLine") or ""
    manifest = parse_manifest(manifest_raw)
    if manifest_dict.get("output"):
        manifest.setdefault("out", str(manifest_dict["output"]))
    if manifest_dict.get("console"):
        manifest.setdefault("console", str(manifest_dict["console"]))
    if manifest_dict.get("rays") is not None:
        manifest.setdefault("rays", str(manifest_dict["rays"]))
    if manifest_dict.get("fg") is not None:
        manifest.setdefault("fg", str(manifest_dict["fg"]))
    if manifest_dict.get("upscaler"):
        manifest.setdefault("up", str(manifest_dict["upscaler"]))
    if manifest_dict.get("hdr") is not None:
        manifest.setdefault("hdr", str(manifest_dict["hdr"]))
    if manifest_dict.get("host"):
        manifest.setdefault("host", str(manifest_dict["host"]))
    if manifest_dict.get("profile"):
        manifest.setdefault("profile", str(manifest_dict["profile"]))

    hw_dict = rep.get("hardware") if isinstance(rep.get("hardware"), dict) else {}
    hw_model = str(hw_dict.get("model") or "Unknown")
    hw_chip = str(hw_dict.get("chip") or "Unknown")
    hw_cores = hw_dict.get("gpuCores")
    hw_ram = int(hw_dict.get("ramGB") or 0)
    hw_os = str(hw_dict.get("macOSVersion") or "")
    hw_build = str(hw_dict.get("macOSBuild") or "")
    hw_power = str(hw_dict.get("powerSource") or "AC power")
    hw = HardwareInfo(
        model=hw_model,
        chip=hw_chip,
        gpu_cores=int(hw_cores) if isinstance(hw_cores, (int, float)) else None,
        ram_gb=hw_ram,
        macos_version=hw_os,
        macos_build=hw_build,
        power_source=hw_power,
    )

    build_dict = rep.get("build") if isinstance(rep.get("build"), dict) else {}
    sha = build_dict.get("gitShortSHA")
    dirty = bool(build_dict.get("gitDirty"))
    app_ver = str(build_dict.get("appVersion") or "dev")
    source_url = (
        f"https://github.com/dartersfloss/hayt (v{app_ver}, commit {sha}{', modified' if dirty else ''})"
        if sha
        else f"https://github.com/dartersfloss/hayt (v{app_ver})"
    )
    build_type = _build_type_value(dirty)

    tel_dict = rep.get("telemetry") if isinstance(rep.get("telemetry"), dict) else {}
    sample_count = int(tel_dict.get("sampleCount") or 0)
    peak_bytes = int(tel_dict.get("peakProcessTreeBytes") or 0)
    init_swap = int(tel_dict.get("initialSwapBytes") or 0)
    peak_swap = int(tel_dict.get("peakSwapBytes") or 0)
    swap_delta_mib = int(round(max(0, peak_swap - init_swap) / 1_048_576.0))
    peak_thermal = int(tel_dict.get("peakThermalLevel") or 0)
    thermal_names = {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}

    measured_windows = int(rep.get("measuredWindows") or 0)
    trimmed_warmup = int(rep.get("trimmedWarmupWindows") or 0)
    total_gameplay = int(rep.get("totalGameplayWindows") or measured_windows)
    measured_s = float(measured_windows * 5)
    total_s = max(float(rep.get("sessionDurationSeconds") or measured_s), measured_s)

    fps_med = float(rep.get("fpsMedian") or 0.0)
    fps_mean = float(rep.get("fpsMean") or 0.0)
    fps_p10 = float(rep.get("fpsP10") or 0.0)
    fps_min = float(rep.get("fpsMin") or 0.0)
    frame_med = float(rep.get("frameMsMedian") or 0.0)
    gpu_med = float(rep.get("gpuMsMedian") or 0.0)
    cpu_gap_med = float(rep.get("cpuGapMsMedian") or 0.0)
    worst_max = float(rep.get("worstMsMax") or 0.0)
    p99_med = float(rep["p99MsMedian"]) if isinstance(rep.get("p99MsMedian"), (int, float)) else None
    fps_low1 = _fps_low1(p99_med)
    over_100 = rep.get("over100MsTotal")
    hitches = int(rep.get("hitchesTotal") or 0)
    gpu_errors = int(rep.get("gpuErrorsMax") or 0)
    skipped = int(rep.get("skippedTotal") or 0)
    peak_wrapped = rep.get("peakWrappedMiB")
    peak_physical = rep.get("peakPhysicalMiB")
    warm_cache = bool(rep.get("warmCache"))
    shards = rep.get("metalShardsRead")
    comp = rep.get("metalCompiler")
    ir_hits = rep.get("irHits")
    ir_misses = rep.get("irMisses")
    ir_delta = rep.get("irMissesDelta")
    render_res = rep.get("renderResolution")
    reduced_rt = bool(rep.get("reducedRTSwitches")) and manifest.get("rays") in ("1", "compute")
    world_density_reduced = bool(rep.get("worldDensityReduced"))

    fg_raw = str(rep.get("frameGenMode") or frame_gen_mode(manifest))
    fg_mode = fg_raw if fg_raw in ("off", "metalfx", "redstone") else frame_gen_mode(manifest)
    redstone_mode_hint = rep.get("redstoneModeHint")
    if not isinstance(redstone_mode_hint, str):
        redstone_mode_hint = None

    over_suffix = f", {over_100} frames >100 ms" if over_100 is not None else ""
    low1_segment = f"1% low {fps_low1:.1f}, " if fps_low1 is not None else ""
    metrics_line = (
        f"{fps_mean:.2f} avg / {fps_med:.2f} median native FPS "
        f"({frame_med:.1f} ms frame, {gpu_med:.1f} ms GPU, {cpu_gap_med:.1f} ms CPU gap, "
        f"{low1_segment}p10 {fps_p10:.1f}, slowest 5s {fps_min:.1f}{over_suffix})"
    )

    stab_parts = [f"{format_duration(measured_s)} measured / {format_duration(total_s)} total crash-free"]
    if over_100 is not None:
        stab_parts.append(f"{over_100} frames >100 ms")
    if peak_bytes > 0:
        stab_parts.append(f"{peak_bytes / 1_073_741_824.0:.2f} GB peak RAM")
    if sample_count > 0:
        stab_parts.append(f"{swap_delta_mib} MiB swap delta")
        stab_parts.append(f"thermal level {peak_thermal} ({thermal_names.get(peak_thermal, 'Unknown')})")
    stab_parts.append(f"{gpu_errors} GPU errors")
    stab_parts.append(f"{hitches} hitches")
    if sample_count > 0:
        stab_parts.append(hw.power_source)
    stability_line = ", ".join(stab_parts)

    out_res = manifest.get("out") or ""
    vis_parts: list[str] = []
    if out_res:
        res_in_display = render_res or out_res
        vis_parts.append(f"{res_in_display}->{out_res}")
    elif render_res:
        vis_parts.append(render_res)
    if manifest.get("up"):
        vis_parts.append(manifest["up"])
    if manifest.get("rays"):
        vis_parts.append(f"rays={manifest['rays']}")
    if manifest.get("hdr") and manifest["hdr"] != "0":
        vis_parts.append(f"hdr={manifest['hdr']}")
    visuals_line = ", ".join(vis_parts)

    fg_detail = _mw_v22_fg_mode(fg_mode, manifest.get("fg") or "", redstone_mode_hint)
    mw_bench_v22 = format_mw_bench_v22(
        hw=hw,
        fps_mean=fps_mean,
        fps_med=fps_med,
        fps_low1=fps_low1,
        fps_p10=fps_p10,
        res_in=render_res or out_res or None,
        res_out=out_res or None,
        rays=manifest.get("rays"),
        reduced_rt=reduced_rt,
        measured_s=measured_s,
        fg_mode=fg_mode,
        world_density_reduced=world_density_reduced,
        over_100=over_100,
        peak_ram_gb=(peak_bytes / 1_073_741_824.0) if peak_bytes > 0 else None,
        swap_delta_mib=swap_delta_mib if sample_count > 0 else None,
        gpu_errors=gpu_errors,
        fg_detail=fg_detail,
    )

    cache_state = "WARM" if warm_cache else "COLD"
    cache_detail = ""
    if shards is not None:
        comp_txt = f", {comp}" if comp else ""
        cache_detail = f" ({shards} Metal shards read{comp_txt})"
    heading = (
        "### Hayt Benchmark Report (Text Only, FG Off)"
        if fg_mode == "off"
        else "### Hayt Session Report (Text Only, Rendered-Only Native FPS)"
    )
    build_label = f"Hayt v{app_ver} ({sha}{', modified' if dirty else ''})" if sha else f"Hayt v{app_ver}"
    md_lines = [
        heading,
        "",
        f"- **Hardware:** {hw.one_line}",
        f"- **Build:** {build_label}",
        f"- **Source:** {source_url}",
    ]
    if manifest.get("host"):
        host = manifest["host"]
        md_lines.append(f"- **Runtime / Host:** `{host}`{runtime_annotation(host)}")
    if manifest.get("profile"):
        md_lines.append(f"- **Profile:** `{manifest['profile']}` ({_profile_dropdown(manifest)})")
    if visuals_line:
        md_lines.append(f"- **Visuals:** {visuals_line}")
    md_lines.append(f"- **Frame Generation:** {_fg_description(fg_mode, manifest.get('fg') or '', redstone_mode_hint)}")
    md_lines.append(f"- **Cache Status:** {cache_state}{cache_detail}")
    md_lines.append("")
    md_lines.append(
        f"**Native Performance ({measured_windows} measured 5s windows, {trimmed_warmup} warmup trimmed of {total_gameplay} total):**"
    )
    md_lines.append(f"- {metrics_line}")
    if p99_med is not None and fps_low1 is not None:
        md_lines.append(
            f"- Frame pacing: 1% low {fps_low1:.1f} FPS (p99 {float(p99_med):.1f} ms), worst {worst_max:.0f} ms, "
            f"{over_100 or 0} frames >100 ms, skipped={skipped}"
        )
    elif p99_med is not None:
        md_lines.append(
            f"- Frame pacing: p99 {float(p99_med):.1f} ms, worst {worst_max:.0f} ms, "
            f"{over_100 or 0} frames >100 ms, skipped={skipped}"
        )
    elif over_100 is not None:
        md_lines.append(f"- Frame pacing: worst {worst_max:.0f} ms, {over_100} frames >100 ms, skipped={skipped}")
    else:
        md_lines.append(f"- Frame pacing: worst {worst_max:.0f} ms, skipped={skipped}")
    md_lines.append("")
    md_lines.append("**Stability & Memory:**")
    md_lines.append(f"- {stability_line}")
    if peak_wrapped is not None and peak_physical is not None:
        md_lines.append(f"- Peak GPU memory: wrapped={peak_wrapped} MiB, physical={peak_physical} MiB")
    if ir_hits is not None and ir_misses is not None:
        delta_txt = f", steady-state delta=+{ir_delta}" if ir_delta is not None else ""
        md_lines.append(f"- Shader IR cache: hits={ir_hits}, misses={ir_misses}{delta_txt}")
    fence_lines: list[str] = []
    if manifest.get("raw"):
        fence_lines.append(sanitize(manifest["raw"]))
    if mw_bench_v22:
        fence_lines.append(mw_bench_v22)
    if fence_lines:
        md_lines.extend(["", "```text", *fence_lines, "```"])
    markdown = sanitize("\n".join(md_lines))

    base_url = (
        (submit_base or "").strip()
        or os.environ.get("HAYT_BENCHMARK_SUBMIT_URL", "").strip()
        or DEFAULT_SUBMIT_BASE_URL
    )
    submit_url = build_submit_url(
        base_url=base_url,
        hw_one_line=hw.one_line,
        short_chip=hw.short_chip,
        ram_gb=hw.ram_gb,
        manifest=manifest,
        fps_med=fps_med,
        source_url=source_url,
        build_type=build_type,
        scene=None,
        metrics_line=metrics_line,
        stability_line=stability_line,
        visuals_line=visuals_line,
        markdown=markdown,
        fg_mode=fg_mode,
        reduced_rt=reduced_rt,
    )
    return {
        "schema_version": 1,
        "scripted": False,
        "hardware": hw.one_line,
        "source_url": source_url,
        "build_type": build_type,
        "profile": _profile_dropdown(manifest),
        "scene": None,
        "ray_tracing": _ray_tracing_dropdown(manifest, reduced_rt=reduced_rt),
        "frame_gen_mode": fg_mode,
        "fg_mode": _fg_dropdown(fg_mode),
        "metrics_line": metrics_line,
        "stability_line": stability_line,
        "visuals_line": visuals_line,
        "render_resolution": render_res,
        "reduced_rt_switches": reduced_rt,
        "world_density": "reduced" if world_density_reduced else "full",
        "mw_bench_v22": mw_bench_v22,
        "warm_cache": warm_cache,
        "measured_seconds": round(measured_s, 2),
        "total_seconds": round(total_s, 2),
        "over_100ms": over_100,
        "overall": {
            "windows": measured_windows,
            "fps_mean": fps_mean,
            "fps_med": fps_med,
            "fps_p10": fps_p10,
            **({"fps_low1": round(fps_low1, 2)} if fps_low1 is not None else {}),
            "fps_min": fps_min,
            "frame_ms_med": frame_med,
            "gpu_ms_med": gpu_med,
            "cpu_gap_ms_med": cpu_gap_med,
            "worst_ms_max": worst_max,
            "hitches": hitches,
            "gpu_errors": gpu_errors,
            "skipped_draws": skipped,
        },
        "cache": {
            "warm": warm_cache,
            "cold_reasons": [],
            "compiler": comp,
            "shards_read": shards,
            "ir_hits": ir_hits,
            "ir_misses_total": ir_misses,
            "ir_misses_delta": ir_delta,
        },
        "markdown": markdown,
        "submit_url": submit_url,
    }


def _dedup_fingerprint(profile_or_eff: str, total_windows: int, fps_med: float, duration_s: float) -> str:
    return f"{profile_or_eff}|{total_windows}|{int(round(fps_med * 100))}|{int(round(duration_s / 10.0))}"


def _file_contains_frame_summary(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for chunk in iter(lambda: f.read(1 << 16), ""):
                if "metal frame summary" in chunk:
                    return True
    except OSError:
        return False
    return False


def discover_past_sessions(
    *,
    repo: Path | None = None,
    history_path: Path | None = None,
    last_session_path: Path | None = None,
    max_disk_logs: int = 25,
) -> list[dict[str, Any]]:
    hist_file = history_path if history_path is not None else default_session_history_path()
    cli_log = last_session_path if last_session_path is not None else default_last_session_log()
    repo_root = repo
    if repo_root is None:
        env_repo = os.environ.get("HAYT_REPO_ROOT", "").strip()
        if env_repo:
            repo_root = Path(env_repo)
    bench_logs_dir = (repo_root / "bench-logs") if repo_root is not None else None

    entries: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_fps: set[str] = set()

    if hist_file.is_file():
        try:
            loaded = json.loads(hist_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = []
        if isinstance(loaded, list):
            for item in loaded:
                if not isinstance(item, dict) or not isinstance(item.get("report"), dict):
                    continue
                rep = item["report"]
                manifest_d = rep.get("manifest") if isinstance(rep.get("manifest"), dict) else {}
                src_path = item.get("sourcePath")
                if isinstance(src_path, str) and src_path:
                    seen_paths.add(os.path.realpath(src_path))
                prof_or_eff = str(manifest_d.get("effective") or manifest_d.get("profile") or "default")
                total_w = int(rep.get("totalGameplayWindows") or rep.get("measuredWindows") or 0)
                fps_med = float(rep.get("fpsMedian") or 0.0)
                dur_s = float(rep.get("sessionDurationSeconds") or 0.0)
                fp = _dedup_fingerprint(prof_or_eff, total_w, fps_med, dur_s)
                seen_fps.add(fp)
                entries.append({
                    "source": str(item.get("source") or "launcherHistory"),
                    "source_path": src_path if isinstance(src_path, str) else None,
                    "recorded_at": str(item.get("recordedAt") or ""),
                    "submitted": bool(item.get("submittedToMetalWatch")),
                    "duration_seconds": dur_s,
                    "profile": str(manifest_d.get("profile") or "default"),
                    "visuals": str(manifest_d.get("output") or ""),
                    "fps_med": fps_med,
                    "warm_cache": bool(rep.get("warmCache")),
                    "frame_gen_mode": str(rep.get("frameGenMode") or "off"),
                    "history_entry": item,
                    "sort_ts": score_log.parse_iso_utc(str(item.get("recordedAt") or "")) or datetime.fromtimestamp(0, tz=score_log.parse_iso_utc("1970-01-01T00:00:00Z").tzinfo),  # type: ignore[union-attr]
                })

    disk_candidates: list[tuple[Path, str]] = []
    if bench_logs_dir is not None and bench_logs_dir.is_dir():
        found_logs: list[tuple[float, Path]] = []
        for p in bench_logs_dir.glob("*.log"):
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < 512 or st.st_size > MAX_DISCOVER_LOG_BYTES:
                continue
            found_logs.append((st.st_mtime, p))
        found_logs.sort(key=lambda pair: pair[0], reverse=True)
        for _, p in found_logs[:max_disk_logs]:
            disk_candidates.append((p, "benchLogs"))
    if cli_log.is_file():
        try:
            st = cli_log.stat()
            if 512 <= st.st_size <= MAX_DISCOVER_LOG_BYTES:
                disk_candidates.append((cli_log, "cliLastSession"))
        except OSError:
            pass

    epoch_tz = score_log.parse_iso_utc("1970-01-01T00:00:00Z").tzinfo  # type: ignore[union-attr]
    for path, source in disk_candidates:
        norm = os.path.realpath(path)
        if norm in seen_paths:
            continue
        seen_paths.add(norm)
        if not _file_contains_frame_summary(path):
            continue
        try:
            summaries, cpus, cache_raw = score_log.parse_hayt_log(path)
        except OSError:
            continue
        gameplay = [r for r in summaries if r["fps"] <= 140.0 and r["gpu_ms"] >= 2.0]
        total_w = len(gameplay)
        if total_w < 2:
            continue
        trim = 12 if total_w >= 30 else (2 if total_w >= 6 else 0)
        measured_rows = gameplay[trim:]
        measure_start = measured_rows[0]["ts"] if measured_rows else None
        measured_cpus = [c for c in cpus if c["ts"] is not None and c["ts"] >= measure_start] if measure_start else cpus
        overall = score_log.summarize_rows(measured_rows, measured_cpus)
        cache_info = _standalone_cache_info(cache_raw, overall, cache_raw.get("ir_samples") or [], measure_start)
        manifest = parse_manifest(cache_raw.get("manifest"))
        prof_or_eff = manifest.get("effective") or manifest.get("profile") or "default"
        fps_med = float(overall["fps_med"])
        dur_s = max(log_total_duration_seconds(path, float(overall["windows"] * 5)), float(overall["windows"] * 5))
        fp = _dedup_fingerprint(prof_or_eff, total_w, fps_med, dur_s)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        last_ts = gameplay[-1].get("ts")
        if last_ts is not None:
            sort_ts = last_ts
            recorded_at = last_ts.isoformat().replace("+00:00", "Z")
        else:
            mtime = path.stat().st_mtime
            sort_ts = datetime.fromtimestamp(mtime, tz=epoch_tz)
            recorded_at = sort_ts.isoformat().replace("+00:00", "Z")
        entries.append({
            "source": source,
            "source_path": str(path),
            "recorded_at": recorded_at,
            "submitted": False,
            "duration_seconds": dur_s,
            "profile": manifest.get("profile") or "default",
            "visuals": manifest.get("out") or "",
            "fps_med": fps_med,
            "warm_cache": bool(cache_info.get("warm")),
            "frame_gen_mode": frame_gen_mode(manifest),
            "history_entry": None,
            "sort_ts": sort_ts,
        })

    entries.sort(key=lambda e: e["sort_ts"], reverse=True)
    for idx, entry in enumerate(entries, start=1):
        entry["index"] = idx
    return entries


def format_past_sessions_list(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return (
            "No past Hayt sessions found in session-history.json, bench-logs/, or last-session.log.\n"
            "Pass an explicit log path: hayt bench report /path/to/hayt.log\n"
        )
    lines = ["Past Hayt sessions (newest first):", ""]
    for e in entries:
        warm = "WARM" if e["warm_cache"] else "COLD"
        fg = "FG-ON" if e["frame_gen_mode"] != "off" else "FG-OFF"
        sub = " [submitted]" if e["submitted"] else ""
        date_str = str(e["recorded_at"])[:16].replace("T", " ") or "unknown date"
        dur_str = format_duration(float(e["duration_seconds"]))
        vis = e["visuals"] or "native"
        lines.append(
            f"  [{e['index']}] {date_str} | {dur_str:>9} | {e['profile']} {vis} | "
            f"{e['fps_med']:.2f} med FPS | {warm} | {fg} | {e['source']}{sub}"
        )
    lines.extend([
        "",
        "Submit a past session: hayt bench report --pick 1 --open",
        "Copy report Markdown:  hayt bench report --pick 1 --copy",
    ])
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
    ap.add_argument("--list", action="store_true", help="List detected past sessions from history, bench-logs/, and last-session.log")
    ap.add_argument("--pick", type=int, default=None, help="Select a 1-indexed session from --list")
    ap.add_argument("--history", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--last-session", type=Path, default=None, help=argparse.SUPPRESS)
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

    if args.list:
        entries = discover_past_sessions(
            repo=args.repo,
            history_path=args.history,
            last_session_path=args.last_session,
        )
        if args.json:
            serializable = [{k: v for k, v in e.items() if k not in ("history_entry", "sort_ts")} for e in entries]
            output = json.dumps(serializable, indent=2) + "\n"
        else:
            output = format_past_sessions_list(entries)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(output, encoding="utf-8")
        sys.stdout.write(output)
        return 0

    data: dict[str, Any] | None = None
    use_latest = False
    target: Path | None = None
    if args.pick is not None:
        entries = discover_past_sessions(
            repo=args.repo,
            history_path=args.history,
            last_session_path=args.last_session,
        )
        if args.pick < 1 or args.pick > len(entries):
            print(
                f"error: --pick {args.pick} out of range (found {len(entries)} past session(s); run with --list)",
                file=sys.stderr,
            )
            return 2
        chosen = entries[args.pick - 1]
        if chosen.get("history_entry") is not None:
            data = _history_entry_to_report_data(chosen["history_entry"], submit_base=args.submit_base)
            if data is None:
                print(f"error: saved history entry {args.pick} is unreadable", file=sys.stderr)
                return 2
            if args.require_fg_off and data["frame_gen_mode"] != "off":
                print(
                    f"error: Frame Generation is enabled (fg={data['frame_gen_mode']}); --require-fg-off requires FG OFF.",
                    file=sys.stderr,
                )
                return 2
        elif chosen.get("source_path"):
            target = Path(chosen["source_path"])
        else:
            print(f"error: past session {args.pick} has no backing log path", file=sys.stderr)
            return 2
    else:
        use_latest = args.latest or args.target is None
        target = (args.last_session or default_last_session_log()) if use_latest else args.target
        if use_latest and not target.exists():
            print(
                f"error: no saved session log found at {target}; run 'hayt run <exe>' first or pass a log/run directory path",
                file=sys.stderr,
            )
            return 2

    if data is None:
        assert target is not None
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
        if args.cmd_hint:
            hint = args.cmd_hint
        elif args.pick is not None:
            hint = f"hayt bench report --pick {args.pick}"
        elif use_latest:
            hint = "hayt bench report"
        else:
            hint = f"hayt bench report {target}"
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
