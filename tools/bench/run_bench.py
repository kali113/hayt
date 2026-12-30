#!/usr/bin/env python3
"""Run a user-supplied scenario.jsonl benchmark track directly under Hayt on macOS.

Clean-room standalone wrapper that uses Hayt's `HAYT_MODS_DIR` loader to load
a user-supplied benchmark mod DLL in-memory without modifying title files or saves,
tracks `scenario.jsonl` wall-clock phase timestamps live, stops the process
group cleanly when the track finishes, captures native Metal visual shots via
the built-in `visual-shot.h` hook (opt-in), and scores Hayt's Metal log via
`score_log.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCORER = HERE / "score_log.py"
DEFAULT_LOG_ROOT = HERE / "runs"

TRACK_ALIASES: dict[str, str] = {}

HAYT_MANIFEST_RE = re.compile(r"hayt-run:\s+.+$")

FLIGHT_WEATHER: dict[str, int] = {
    "sunny": 0x614A1F91,
    "overcast": 0xBB898D2D,
    "fog": 0xD61BDE01,
}

PATH_COLUMNS = "seconds,x,y,z,pitch_deg,yaw_deg"
GPU_MEM_LIMIT_BYTES = 3_000_000_000
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SPAWN_GPU_MS_RE = re.compile(r"gpu_ms=([0-9.]+)")
SPAWN_SKIPPED_RE = re.compile(r"skipped=([0-9]+)")
SPAWN_WORLD_RE = re.compile(
    r"controls: map / menu state changed map=false playing=true|HAYT_KEYS menu:.*: the world"
)


def parse_spawn_world_entered(line: str) -> bool:
    """Return True when the log line confirms the game has entered the playable world."""
    clean = ANSI_RE.sub("", line).strip()
    return bool(SPAWN_WORLD_RE.search(clean))


def resolve_host_saves_dir(support_dir: Path | None = None) -> Path:
    """Resolve the shared macOS saves folder, mirroring `tools/macos/saves-folder.sh`."""
    support = (
        support_dir
        if support_dir is not None
        else Path(
            os.environ.get("HAYT_SUPPORT_DIR")
            or (Path.home() / "Library/Application Support/Hayt")
        )
    )
    pointer = support / "saves-folder"
    if pointer.is_file():
        try:
            first = pointer.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if first.startswith("/"):
                return Path(first)
        except (OSError, IndexError):
            pass
    return support / "Saves"


def has_completed_first_run_profile(saves_dir: Path) -> bool:
    """Return True when `saves_dir` contains title profile data from a completed first run."""
    if not saves_dir.is_dir():
        return False
    return any(
        any(saves_dir.glob(pattern))
        for pattern in (
            "*/storage/settings/settings.xml",
            "*/saves/*/*/SettingsProfileSettings*",
            "*/saves/*/*/Player*",
        )
    )


def seed_scratch_saves(src_saves: Path, dst_saves: Path) -> None:
    """Copy a read-only snapshot of host saves into a disposable scratch directory."""
    shutil.copytree(
        src_saves,
        dst_saves,
        ignore=shutil.ignore_patterns("Backups", "temp", ".hayt-synced-at"),
        dirs_exist_ok=True,
    )


def parse_frame_summary_readiness(line: str) -> tuple[float, int] | None:
    """Parse `(gpu_ms, skipped)` from a `metal frame summary` log line."""
    clean = ANSI_RE.sub("", line).strip()
    if "metal frame summary" not in clean:
        return None
    gm = SPAWN_GPU_MS_RE.search(clean)
    sm = SPAWN_SKIPPED_RE.search(clean)
    if gm is None:
        return None
    gpu_ms = float(gm.group(1))
    skipped = int(sm.group(1)) if sm is not None else 0
    return gpu_ms, skipped


def format_shot_trigger(label: str, burst: int = 1, stride: int = 4) -> str:
    """Format a trigger command for `HAYT_VISUAL_SHOT_TRIGGER`."""
    return f"{label} {max(1, min(16, burst))} {max(1, min(60, stride))}\n"
GPU_FAULT_RE = re.compile(
    r"kIOGPUCommandBufferCallbackErrorHang"
    r"|MTL4CommandQueueErrorDomain"
    r"|\bgpu_errors=[1-9]\d*"
    r"|unhandled exception 0xc0000005"
    r"|\b(?:SIGSEGV|SIGABRT|SIGBUS)\b|panicked at"
    r"|MTLCommandBufferStatusError|command buffer failed|GPU hang|faulted.*iogpu|iogpu=[1-9]"
    r"|probe=ignored|reason=silent-ignore|mtl4 replaced command queue"
)


def mac_to_wine_z(path: Path) -> str:
    return "Z:" + str(path.resolve()).replace("/", "\\")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class PassSpec:
    zone: str
    name: str
    motion: str
    seconds: int
    start: list[float]
    end: list[float]
    waypoints: list[list[float]] = field(default_factory=list)
    step_ms: int = 50
    hour: int = 12
    hour_after_half: int | None = None
    hour_changes: list[tuple[float, int]] = field(default_factory=list)
    weather: str = "sunny"
    weather_after_half: str = ""
    path_samples: list[list[float]] | None = None
    pedestrian_density: float | None = None
    vehicle_density: float | None = None
    env: dict[str, str] = field(default_factory=dict)


def resolve_bench_layout(
    virage_dir: Path | None,
    mods_dir: Path | None,
    tracks_dir: Path | None,
) -> tuple[Path, Path]:
    dll_candidates: list[Path] = []
    if mods_dir is not None:
        dll_candidates.append(mods_dir / "virage.dll")
    elif virage_dir is not None:
        dll_candidates.extend([
            virage_dir / "tools" / "virage.dll",
            virage_dir / "mods" / "virage.dll",
            virage_dir / "virage.dll",
        ])
    else:
        dll_candidates.append(HERE / "mods" / "virage.dll")
        upstream = HERE / "upstream"
        if upstream.is_dir():
            dll_candidates.extend(sorted(upstream.glob("**/virage.dll")))

    dll_path = next((p.resolve() for p in dll_candidates if p.is_file()), None)
    if dll_path is None:
        raise FileNotFoundError(
            "Could not locate virage.dll. Pass --bench-dir /path/to/bench-mod-dir "
            "(or set HAYT_BENCH_DIR), or pass --mods-dir /path/to/dir."
        )

    track_candidates: list[Path] = []
    if tracks_dir is not None:
        track_candidates.append(tracks_dir)
    elif virage_dir is not None:
        track_candidates.append(virage_dir / "tracks")
    else:
        upstream = HERE / "upstream"
        if upstream.is_dir():
            track_candidates.extend(sorted(upstream.glob("*/tracks")))
            track_candidates.extend(sorted(upstream.glob("*/*/tracks")))

    resolved_tracks = next((p.resolve() for p in track_candidates if p.is_dir()), None)
    if resolved_tracks is None:
        raise FileNotFoundError(
            "Could not locate tracks/ directory. Pass --bench-dir /path/to/bench-mod-dir "
            "(or set HAYT_BENCH_DIR), or pass --tracks-dir /path/to/tracks."
        )
    return dll_path, resolved_tracks


def resolve_mods_dir(dll_path: Path, run_dir: Path, create: bool) -> Path:
    parent = dll_path.parent.resolve()
    dlls = [p for p in parent.iterdir() if p.is_file() and p.suffix.lower() == ".dll"]
    if len(dlls) == 1 and dlls[0].name.lower() == "virage.dll":
        return parent
    staged = (run_dir / "_mod").resolve()
    if create:
        staged.mkdir(parents=True, exist_ok=True)
        link = staged / "virage.dll"
        if link.is_symlink() or link.exists():
            if not (link.is_symlink() and link.resolve() == dll_path.resolve()):
                link.unlink()
        if not link.exists():
            link.symlink_to(dll_path.resolve())
    return staged


def resolve_track_path(spec: str, tracks_dir: Path) -> Path:
    if spec in TRACK_ALIASES:
        return tracks_dir / TRACK_ALIASES[spec]
    p = Path(spec)
    if p.is_file():
        return p.resolve()
    cand = tracks_dir / spec
    if cand.is_file():
        return cand.resolve()
    if not spec.endswith(".toml"):
        cand2 = tracks_dir / "zones" / f"{spec}.toml"
        if cand2.is_file():
            return cand2.resolve()
    raise FileNotFoundError(f"Track not found: {spec}")


def load_track(
    path: Path,
    tracks_dir: Path,
    override: dict[str, Any] | None = None,
    stack: tuple[Path, ...] = (),
) -> list[PassSpec]:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Cyclic track include: {' -> '.join(p.name for p in (*stack, path))}")
    data = tomllib.loads(path.read_bytes().decode("utf-8"))
    ov = dict(override or {})

    if "include" in data:
        merged_ov = dict(data.get("override") or {})
        merged_ov.update(ov)
        shared_env = {str(k): str(v) for k, v in (data.get("environment") or {}).items()}
        out: list[PassSpec] = []
        for inc in data["include"]:
            rel = inc["track"]
            inc_path = (path.parent / rel).resolve()
            if not inc_path.is_file() and not rel.endswith(".toml"):
                inc_path = (path.parent / f"{rel}.toml").resolve()
            if not inc_path.is_file():
                inc_path = (tracks_dir / (rel if rel.endswith(".toml") else f"{rel}.toml")).resolve()
            subset = set(inc.get("passes") or [])
            sub = load_track(inc_path, tracks_dir, merged_ov, (*stack, path))
            for ps in sub:
                if subset and ps.name not in subset:
                    continue
                for k, v in shared_env.items():
                    ps.env.setdefault(k, v)
                out.append(ps)
        return out

    route = data.get("route") or {}
    motion = str(ov.get("motion", route.get("motion", "camera")))
    if motion in ("actor", "position", "smooth"):
        motion = "camera"
    step_ms = int(ov.get("step_ms", route.get("step_ms", 50)))
    track_env = {str(k): str(v) for k, v in (data.get("environment") or {}).items()}

    path_samples: list[list[float]] | None = None
    path_seconds: float | None = None
    if "path" in data:
        samples = data["path"]["samples"]
        path_samples = [[float(x) for x in row] for row in samples]
        path_seconds = path_samples[-1][0] - path_samples[0][0]
        start = path_samples[0][1:4]
        end = path_samples[-1][1:4]
        waypoints: list[list[float]] = []
        route_len = sum(math.dist(a[1:4], b[1:4]) for a, b in zip(path_samples, path_samples[1:]))
    else:
        start = [float(x) for x in route["start"]]
        end = [float(x) for x in route["end"]]
        waypoints = [[float(x) for x in wp] for wp in (route.get("waypoints") or [])]
        pts = [start, *waypoints, end]
        route_len = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))

    passes_raw = data.get("passes") or []
    out = []
    for raw in passes_raw:
        p = dict(raw)
        name = str(p.get("name", "pass"))
        if "seconds" in p:
            seconds = int(round(float(p["seconds"])))
        elif path_seconds is not None:
            seconds = int(round(path_seconds))
        elif "speed_mps" in p:
            seconds = max(1, int(round(route_len / float(p["speed_mps"]))))
        else:
            raise ValueError(f"{path.name}/{name}: missing seconds, speed_mps, or [path]")

        hour = int(ov.get("hour", p.get("hour", 12)))
        hour_after_half = ov.get("hour_after_half", p.get("hour_after_half"))
        if hour_after_half is not None:
            hour_after_half = int(hour_after_half)
        hour_changes = [
            (float(at), int(h)) for at, h in (p.get("hour_changes") or [])
        ]
        weather = str(ov.get("weather", p.get("weather", "sunny")))
        weather_after_half = str(ov.get("weather_after_half", p.get("weather_after_half", "")))

        out.append(PassSpec(
            zone=path.stem,
            name=name,
            motion=motion,
            seconds=seconds,
            start=start,
            end=end,
            waypoints=waypoints,
            step_ms=step_ms,
            hour=hour,
            hour_after_half=hour_after_half,
            hour_changes=hour_changes,
            weather=weather,
            weather_after_half=weather_after_half,
            path_samples=path_samples,
            pedestrian_density=float(p["pedestrian_density"]) if "pedestrian_density" in p else None,
            vehicle_density=float(p["vehicle_density"]) if "vehicle_density" in p else None,
            env=dict(track_env),
        ))
    return out


def format_path_csv(samples: list[list[float]]) -> bytes:
    rows = [PATH_COLUMNS, *(",".join(map(repr, s)) for s in samples)]
    return ("\n".join(rows) + "\n").encode("utf-8")


def resolve_mast_bin(repo: Path | None = None) -> str | None:
    cands: list[str] = []
    explicit = os.environ.get("HAYT_MAST_DIR", "").strip()
    if explicit:
        ep = Path(explicit)
        cands.extend([
            str(ep / "Versions/Current/Helpers/mast"),
            str(ep / "Helpers/mast"),
            str(ep / "Contents/Frameworks/mast.framework/Versions/Current/Helpers/mast"),
            str(ep / "mast.framework/Versions/Current/Helpers/mast"),
        ])
    if repo is not None:
        cands.extend([
            str(repo / "target/mast/mast.framework/Versions/Current/Helpers/mast"),
            str(repo / "target/mast/mast.framework/Helpers/mast"),
        ])
    found = shutil.which("mast")
    if found:
        cands.append(found)
    cands.extend([
        "/opt/homebrew/bin/mast",
        "/Applications/Mast.app/Contents/Frameworks/mast.framework/Versions/Current/Helpers/mast",
    ])
    for cand in cands:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def resolve_mast_drive_c(repo: Path) -> Path:
    mast_bin = resolve_mast_bin(repo)
    if not mast_bin:
        raise FileNotFoundError("Could not locate `mast` CLI binary (install with `brew install --cask metalsharp/tap/mast`).")
    rt_exe = repo / "target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe"
    if not rt_exe.is_file():
        raise FileNotFoundError(f"x86_64 runtime not built yet at {rt_exe}")

    def inspect_container() -> str | None:
        out = subprocess.check_output([mast_bin, "inspect", str(rt_exe)], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.strip().startswith("container"):
                parts = line.split(None, 1)
                if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{16,64}", parts[1].strip()):
                    return parts[1].strip()
        return None

    cid = inspect_container()
    if not cid:
        # Run with a short timeout and kill the process group if mast-host stays in its runloop.
        proc = subprocess.Popen(
            [mast_bin, "run", str(rt_exe), "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        cid = inspect_container()
    if not cid:
        raise RuntimeError(f"Could not resolve Mast container id for {rt_exe}")
    cpath_out = subprocess.check_output([mast_bin, "containers", "path", cid], text=True).strip()
    cpath = Path(cpath_out)
    if not cpath.is_dir():
        raise RuntimeError(f"Mast container path does not exist: {cpath}")
    return cpath


def clone_dir_cow(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["cp", "-cR", str(src), str(dst)], check=False)
    if res.returncode != 0:
        shutil.copytree(src, dst)


def sync_mast_cache_in(cache_dir: Path, drive_c: Path) -> None:
    guest_root = drive_c / "hayt" / "cache"
    guest_root.mkdir(parents=True, exist_ok=True)
    for sub in ("shaders", "pipelines"):
        src = cache_dir / sub
        if src.is_dir() and any(src.iterdir()):
            clone_dir_cow(src, guest_root / sub)


def sync_mast_cache_out(drive_c: Path, cache_dir: Path) -> None:
    guest_root = drive_c / "hayt" / "cache"
    if not guest_root.is_dir():
        return
    for sub in ("shaders", "pipelines"):
        src = guest_root / sub
        if src.is_dir() and any(src.iterdir()):
            dst = cache_dir / sub
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)


def build_benchmark_env(
    passes: list[PassSpec],
    game: Path,
    mods_dir: Path,
    run_dir: Path,
    startup_timeout: int,
    write_paths: bool,
    *,
    guest_run_dir: str | None = None,
    guest_mods_dir: str | None = None,
    guest_game_exe: str | None = None,
    path_output_dir: Path | None = None,
    seed_absent_for_mast: bool = False,
) -> dict[str, str]:
    env: dict[str, str] = {}
    win_run_dir = guest_run_dir if guest_run_dir is not None else mac_to_wine_z(run_dir)
    win_mods_dir = guest_mods_dir if guest_mods_dir is not None else mac_to_wine_z(mods_dir)
    win_game_exe = guest_game_exe if guest_game_exe is not None else mac_to_wine_z(game)
    path_dir = path_output_dir if path_output_dir is not None else run_dir
    env["HAYT_MODS_DIR"] = win_mods_dir
    env["HAYT_KEYS"] = ""
    env["VIRAGE_FLIGHT"] = "1"
    env["BENCHMARK_BOOT_FALLBACK"] = "1"
    env["BENCHMARK_CAMERA_ONLY"] = "1"
    env["BENCHMARK_PASS_COUNT"] = str(len(passes))
    env["BENCHMARK_SCENARIO_STARTUP_TIMEOUT"] = str(startup_timeout)
    env["BENCHMARK_RUN_DIR"] = win_run_dir
    env["BENCHMARK_METRICS_DIR"] = f"{win_run_dir}\\metrics"
    env["BENCHMARK_GAME_EXE"] = win_game_exe
    env["BENCHMARK_FRAME_FILE"] = f"{win_run_dir}\\presents.csv"

    for idx, ps in enumerate(passes, start=1):
        p = f"BENCHMARK_P{idx}_"
        env[p + "SCENARIO_SECONDS"] = str(ps.seconds)
        env[p + "FLIGHT_START"] = " ".join(map(str, ps.start))
        env[p + "FLIGHT_END"] = " ".join(map(str, ps.end))
        env[p + "FLIGHT_TRACE"] = "0"
        env[p + "FLIGHT_STATIONARY"] = "0"
        env[p + "FLIGHT_FROM_SPAWN"] = "0"
        env[p + "FLIGHT_INPUT"] = "0"
        env[p + "FLIGHT_INPUT_REPOSITION"] = "0"
        env[p + "FLIGHT_SMOOTH"] = "1" if ps.motion in ("smooth", "camera") else "0"
        env[p + "FLIGHT_ACTOR"] = "0"
        env[p + "FLIGHT_CAMERA"] = "1" if ps.motion == "camera" else "0"
        env[p + "FLIGHT_HOUR"] = str(ps.hour)
        env[p + "FLIGHT_HOUR_AFTER_HALF"] = str(ps.hour if ps.hour_after_half is None else ps.hour_after_half)
        env[p + "FLIGHT_WEATHER"] = str(FLIGHT_WEATHER.get(ps.weather, 0))
        env[p + "FLIGHT_WEATHER_AFTER_HALF"] = str(FLIGHT_WEATHER.get(ps.weather_after_half, 0))
        env[p + "FLIGHT_STEP_MS"] = str(ps.step_ms)
        if ps.hour_changes:
            env[p + "FLIGHT_HOUR_CHANGES"] = ";".join(
                f"{round(at * 1000)}:{h}" for at, h in ps.hour_changes
            )
        if ps.waypoints:
            env[p + "FLIGHT_VIA"] = ";".join(
                " ".join(map(str, wp)) for wp in ps.waypoints
            )
        if ps.path_samples is not None:
            path_file = path_dir / f"p{idx}-path.csv"
            if write_paths:
                path_dir.mkdir(parents=True, exist_ok=True)
                path_file.write_bytes(format_path_csv(ps.path_samples))
            env[p + "FLIGHT_PATH"] = f"{win_run_dir}\\p{idx}-path.csv"
        if ps.pedestrian_density is not None:
            env[p + "FLIGHT_PEDESTRIAN_DENSITY"] = str(round(ps.pedestrian_density * 1000))
        if ps.vehicle_density is not None:
            env[p + "FLIGHT_VEHICLE_DENSITY"] = str(round(ps.vehicle_density * 1000))
        for k, v in ps.env.items():
            env.setdefault(k, v)
    if seed_absent_for_mast:
        for opt_key in (
            "FLIGHT_VIA",
            "FLIGHT_HOUR_CHANGES",
            "FLIGHT_PATH",
            "FLIGHT_PEDESTRIAN_DENSITY",
            "FLIGHT_VEHICLE_DENSITY",
        ):
            if f"BENCHMARK_P1_{opt_key}" not in env:
                env.setdefault(f"BENCHMARK_{opt_key}", " ")
    return env


def git_short_head(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def check_gpu_memory() -> int | None:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator", "-w0"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    m = re.search(r'"In use system memory"=([0-9]+)', out)
    return int(m.group(1)) if m else None


CHROMIUM_GPU_APPS: tuple[tuple[str, str], ...] = (
    ("Google Chrome", "Google Chrome Helper"),
    ("Arc", "Arc Helper"),
    ("Brave", "Brave Browser Helper"),
    ("Microsoft Edge", "Microsoft Edge Helper"),
    ("Chromium", "Chromium Helper"),
    ("Opera", "Opera Helper"),
    ("Vivaldi", "Vivaldi Helper"),
)


def detect_chromium_gpu_helpers(ps_output: str | None = None) -> list[str]:
    if ps_output is None:
        try:
            ps_output = subprocess.check_output(
                ["ps", "-axo", "command="],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return []
    found: list[str] = []
    for line in ps_output.splitlines():
        if "--type=gpu-process" not in line:
            continue
        for label, token in CHROMIUM_GPU_APPS:
            if token in line and label not in found:
                found.append(label)
    return found


def get_host_ram_bytes() -> int | None:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out) if out else None
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def wait_for_gpu_memory(timeout_s: float = 45.0) -> int | None:
    deadline = time.monotonic() + timeout_s
    last = check_gpu_memory()
    while last is not None and last >= GPU_MEM_LIMIT_BYTES and time.monotonic() < deadline:
        time.sleep(1.0)
        last = check_gpu_memory()
    return last


def resolve_hayt_cli(repo: Path) -> list[str]:
    """Locate the native `hayt` host CLI binary (release -> debug -> PATH -> cargo)."""
    for cand in (repo / "target/release/hayt", repo / "target/debug/hayt"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand)]
    which = shutil.which("hayt")
    if which:
        return [which]
    return ["cargo", "run", "-p", "hayt-cli", "--quiet", "--"]


def extract_hayt_manifest(log_path: Path) -> str | None:
    if not log_path.is_file():
        return None
    try:
        for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            clean = ANSI_RE.sub("", raw).strip()
            m = HAYT_MANIFEST_RE.search(clean)
            if m:
                return m.group(0)
    except OSError:
        return None
    return None


def resolve_runtime(requested: str, repo: Path, *, probe_system: bool = True) -> str:
    """Resolve `--runtime auto` to `arm64-mast`, `arm64-fex`, or `arm64-crossarch`."""
    if requested != "auto":
        return requested
    env_tr = os.environ.get("HAYT_ARM64_TRANSLATOR", "").strip().lower()
    if env_tr in ("mast", "arm64-mast"):
        return "arm64-mast"
    if env_tr in ("fex", "arm64-fex"):
        return "arm64-fex"
    if env_tr in ("crossarch", "arm64-crossarch", "arm64"):
        return "arm64-crossarch"
    for cli in (repo / "target/release/hayt", repo / "target/debug/hayt"):
        if cli.is_file():
            try:
                proc = subprocess.run(
                    [str(cli), "doctor", "--json"],
                    cwd=str(repo),
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0:
                    rt = json.loads(proc.stdout).get("runtime")
                    if rt in ("arm64-mast", "arm64-crossarch", "arm64-fex"):
                        return str(rt)
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
                pass
    if (repo / "target/mast/mast.framework/Versions/Current/Helpers/mast").is_file():
        return "arm64-mast"
    if probe_system and platform.system() == "Darwin":
        for app_fw in (
            Path("/Applications/Mast.app/Contents/Frameworks/mast.framework"),
            Path.home() / "Applications/Mast.app/Contents/Frameworks/mast.framework",
        ):
            if app_fw.is_dir():
                return "arm64-mast"
    return "arm64-crossarch"


def lock_without_own_versions(lock_text: str) -> str:
    """Strip `version =` lines from workspace crates (no `source =`), matching `crates/hayt-shader/build.rs`."""
    out: list[str] = []
    for i, block in enumerate(lock_text.split("[[package]]")):
        if i > 0:
            out.append("[[package]]")
        own = i > 0 and not any(line.startswith("source = ") for line in block.splitlines())
        for line in block.splitlines(keepends=True):
            if not (own and line.startswith("version = ")):
                out.append(line)
    return "".join(out)


def _shader_input_files(repo: Path) -> list[Path]:
    shader_dir = repo / "crates" / "hayt-shader"
    src_dir = shader_dir / "src"
    if not src_dir.is_dir():
        return []
    files: list[Path] = []
    for p in (
        repo / "rust-toolchain.toml",
        shader_dir / "Cargo.toml",
        shader_dir / "build.rs",
        repo / "Cargo.lock",
    ):
        if p.is_file():
            files.append(p)
    files.extend(p for p in src_dir.rglob("*") if p.is_file())
    files.sort()
    return files


def compute_shader_inputs_digest(repo: Path) -> str:
    """24-char SHA-256 hex digest over shader translator inputs, mirroring `hayt_shader::SOURCE_HASH`."""
    files = _shader_input_files(repo)
    if not files:
        return "unknown"
    shader_dir = repo / "crates" / "hayt-shader"
    h = hashlib.sha256()
    for p in files:
        try:
            rel = p.relative_to(shader_dir).as_posix()
        except ValueError:
            try:
                rel = p.relative_to(repo).as_posix()
            except ValueError:
                rel = p.as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if p.name == "Cargo.lock":
            data = lock_without_own_versions(data.decode("utf-8", errors="replace")).encode("utf-8")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()[:24]


def newest_shader_source_mtime(repo: Path) -> float | None:
    files = _shader_input_files(repo)
    if not files:
        return None
    mtimes: list[float] = []
    for p in files:
        try:
            mtimes.append(p.stat().st_mtime)
        except OSError:
            pass
    return max(mtimes) if mtimes else None


def newest_cache_metallib_mtime(cache_dir: Path) -> float | None:
    if not cache_dir.is_dir():
        return None
    mtimes: list[float] = []
    for p in cache_dir.rglob("*.metallib"):
        try:
            mtimes.append(p.stat().st_mtime)
        except OSError:
            pass
    return max(mtimes) if mtimes else None


def cache_needs_offline_prewarm(
    cache_dir: Path | None,
    shader_digest: str,
    markers_db: dict[str, Any],
    repo: Path,
) -> tuple[bool, str]:
    """Return `(needs_prewarm, reason)` for `--prewarm auto`."""
    if cache_dir is None:
        return False, "no cache_dir"
    if not has_populated_metal_cache(cache_dir):
        return True, "missing metallib or metal-cache shards"
    prewarm_meta = markers_db.get("_prewarm")
    recorded = prewarm_meta.get("shader_inputs_digest") if isinstance(prewarm_meta, dict) else None
    if shader_digest != "unknown":
        if isinstance(recorded, str) and recorded:
            if recorded != shader_digest:
                return True, f"shader inputs changed ({recorded[:8]} -> {shader_digest[:8]})"
            return False, "shader digest matches"
        src_mtime = newest_shader_source_mtime(repo)
        cache_mtime = newest_cache_metallib_mtime(cache_dir)
        if src_mtime is not None and cache_mtime is not None and src_mtime > cache_mtime:
            return True, "shader sources newer than legacy cache"
        return False, "legacy populated cache newer than shader sources"
    return False, "populated cache"


def clone_cache_cow(src: Path, dst: Path) -> None:
    """Clone a cache directory via APFS CoW (`cp -cR`) on macOS, falling back to `shutil.copytree`."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Darwin":
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], check=False)
        if res.returncode == 0:
            return
    shutil.copytree(src, dst)


def prune_stale_cache_entries(cache_dir: Path) -> list[str]:
    """Remove stale shader/archive caches while preserving `pipelines/early-pipelines.txt` and `images/`."""
    removed: list[str] = []
    if not cache_dir.is_dir():
        return removed
    shaders_dir = cache_dir / "shaders"
    if shaders_dir.is_dir():
        for child in sorted(shaders_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed.append(child.relative_to(cache_dir).as_posix())
    for entry in sorted(cache_dir.glob("metal-cache-*")):
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed.append(entry.relative_to(cache_dir).as_posix())
    prebuilt = cache_dir / "pipelines" / "prebuilt-metal-pipelines.txt"
    if prebuilt.exists():
        prebuilt.unlink()
        removed.append(prebuilt.relative_to(cache_dir).as_posix())
    marker = cache_dir / ".bench-warm.json"
    if marker.exists():
        marker.unlink()
        removed.append(marker.relative_to(cache_dir).as_posix())
    return removed


def has_populated_metal_cache(cache_dir: Path | None) -> bool:
    if cache_dir is None or not cache_dir.is_dir():
        return False
    has_metallib = any(cache_dir.rglob("*.metallib"))
    if not has_metallib:
        return False
    metal_cache_files = 0
    for entry in cache_dir.glob("metal-cache-*"):
        if entry.is_dir():
            for child in entry.iterdir():
                if child.is_file():
                    metal_cache_files += 1
                    if metal_cache_files >= 2:
                        return True
    return False


def seed_pipelines_if_needed(cache_dir: Path, seed_path: Path) -> bool:
    dest = cache_dir / "pipelines"
    if dest.is_dir() and any(dest.iterdir()):
        return False
    src = seed_path / "pipelines" if (seed_path / "pipelines").is_dir() else seed_path
    if not src.is_dir() or not any(src.iterdir()):
        print(
            f"[bench-mac] warning: --seed-pipelines path has no pipelines content: {seed_path}",
            file=sys.stderr,
        )
        return False
    cache_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("prebuilt-metal-pipelines.txt"))
    print(f"[bench-mac] seeded pipelines: {src} -> {dest}", file=sys.stderr)
    return True


def cache_shader_dirs(cache_dir: Path | None) -> list[str]:
    if cache_dir is None:
        return []
    shaders = cache_dir / "shaders"
    if not shaders.is_dir():
        return []
    return sorted(p.name for p in shaders.iterdir() if p.is_dir())


def marker_path_for(cache_dir: Path | None, log_root: Path) -> Path:
    if cache_dir is not None:
        return cache_dir / ".bench-warm.json"
    return log_root / ".bench-warm-default.json"


def resolve_effective_console(
    explicit_console: str | None,
    extra_env: dict[str, str],
    profile: str,
    repo: Path,
) -> str:
    """Resolve the console mode matching `run_config` precedence."""
    valid = ("series-s", "series-x")
    if explicit_console in valid:
        return explicit_console
    env_override = extra_env.get("HAYT_CONSOLE")
    if env_override in valid:
        return env_override
    proc_env = os.environ.get("HAYT_CONSOLE")
    if proc_env in valid:
        return proc_env
    profile_path = Path(profile)
    if not profile_path.is_file():
        profile_path = repo / "profiles" / f"{profile.removesuffix('.toml')}.toml"
    if profile_path.is_file():
        try:
            data = tomllib.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        prof_console = data.get("intent", {}).get("console") if isinstance(data, dict) else None
        if prof_console in valid:
            return prof_console
    return "series-s"


def build_warm_key(
    track_path: Path,
    console: str,
    rays: str,
    hayt_metal4: str,
    runtime: str,
    shader_dirs: list[str],
    shader_inputs_digest: str = "unknown",
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "track_path": str(track_path.resolve()),
        "console": console,
        "rays": rays,
        "hayt_metal4": hayt_metal4,
        "runtime": runtime,
        "shader_inputs_digest": shader_inputs_digest,
        "shader_dirs": shader_dirs,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return digest, payload


def load_warm_markers(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_warm_markers(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_offline_prewarm(
    hayt_cmd: list[str],
    repo: Path,
    game: Path,
    profile: str,
    run_dir: Path,
    cache_dir: Path,
    base_env: dict[str, str],
) -> bool:
    cache_dir.mkdir(parents=True, exist_ok=True)
    strip_keys = {
        "HAYT_MODS_DIR",
        "VIRAGE_FLIGHT",
        "HAYT_KEYS",
    }
    for mode in ("only", "recent"):
        pre_env = os.environ.copy()
        for k, v in base_env.items():
            if k in strip_keys or k.startswith("BENCHMARK_"):
                continue
            pre_env[k] = v
        for k in list(pre_env):
            if k in strip_keys or k.startswith("BENCHMARK_"):
                pre_env.pop(k, None)
        pre_env["HAYT_CACHE_DIR"] = str(cache_dir)
        pre_env["HAYT_PREWARM"] = mode
        pre_env["HAYT_PREWARM_WINDOW"] = "0"
        log_file = run_dir / f"prewarm-{mode}.log"
        print(
            f"[bench-mac] offline prewarm mode={mode} (Direct-AIR) cache={cache_dir}",
            file=sys.stderr,
            flush=True,
        )
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [*hayt_cmd, "prewarm", "--profile", profile, "--mode", mode, str(game)],
                cwd=str(repo),
                env=pre_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if proc.returncode != 0:
            print(
                f"[bench-mac] error: offline prewarm mode={mode} failed (rc={proc.returncode}); see {log_file}",
                file=sys.stderr,
            )
            try:
                tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                for line in tail:
                    print(f"  {line}", file=sys.stderr)
            except OSError:
                pass
            return False

    if not any(cache_dir.rglob("*.metallib")):
        print(
            f"[bench-mac] error: offline prewarm produced no .metallib under {cache_dir}",
            file=sys.stderr,
        )
        return False
    return True


def run_scorer_json(run_dir: Path) -> dict[str, Any] | None:
    if not SCORER.is_file():
        return None
    try:
        out = subprocess.check_output(
            [sys.executable, str(SCORER), "--json", str(run_dir)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        return None


def archive_run_artifacts(run_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "hayt.log",
        "scenario.jsonl",
        "phase-markers.json",
        "presents.csv",
        "metrics",
        "run-meta.json",
        "visual-shots",
    ]
    for name in names:
        src = run_dir / name
        if src.exists():
            shutil.move(str(src), str(dest_dir / name))
    for path_csv in run_dir.glob("p*-path.csv"):
        shutil.move(str(path_csv), str(dest_dir / path_csv.name))


def stop_process_group(proc: subprocess.Popen[Any], grace_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


def find_surviving_game_pids(
    ps_lines: list[str],
    *,
    my_pid: int,
    ancestor_pids: set[int] | None = None,
    runtime: str,
    game_name: str,
) -> list[int]:
    game_needle = game_name.lower()
    if not game_needle:
        return []
    entries: list[tuple[int, int, str, str]] = []
    ppid_map: dict[int, int] = {}
    for line in ps_lines:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        ppid_map[pid] = ppid
        entries.append((pid, ppid, parts[2], parts[3]))
    ancestors = set(ancestor_pids) if ancestor_pids is not None else set()
    cur = my_pid
    for _ in range(64):
        parent = ppid_map.get(cur)
        if not parent or parent <= 1 or parent in ancestors:
            break
        ancestors.add(parent)
        cur = parent
    survivors: list[int] = []
    for pid, _ppid, comm, cmdline in entries:
        if pid == my_pid or pid in ancestors:
            continue
        comm_l = comm.lower()
        comm_base = os.path.basename(comm_l)
        if comm_base in ("ssh", "bash", "zsh", "python", "python3", "sh", "hayt"):
            continue
        cmdline_l = cmdline.lower()
        if " bench " in cmdline_l:
            continue
        is_wine_survivor = game_needle in cmdline_l and "mast-host" not in cmdline_l and (
            "hayt-rt.exe" in cmdline_l or "wine" in comm_l or "wine" in cmdline_l
        )
        is_mast_survivor = (
            runtime == "arm64-mast"
            and "mast-host" in cmdline_l
            and ("hayt-rt.exe" in cmdline_l or game_needle in cmdline_l)
        )
        if is_wine_survivor or is_mast_survivor:
            survivors.append(pid)
    return survivors


def cleanup_wine_prefix(
    proc_env: dict[str, str],
    pass_label: str,
    game_name: str,
    runtime: str = "arm64-crossarch",
) -> None:
    if runtime != "arm64-mast":
        wine_bin = proc_env.get("WINE")
        if wine_bin:
            wineserver = Path(wine_bin).parent / "wineserver"
            if wineserver.is_file():
                try:
                    subprocess.run(
                        [str(wineserver), "-k"],
                        env=proc_env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10.0,
                        check=False,
                    )
                except (subprocess.TimeoutExpired, OSError):
                    pass
    time.sleep(1.0)
    if not game_name:
        return
    try:
        ps_out = subprocess.check_output(
            ["ps", "-Ao", "pid=,ppid=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        survivors = find_surviving_game_pids(
            ps_out.splitlines(),
            my_pid=os.getpid(),
            runtime=runtime,
            game_name=game_name,
        )
        for pid in survivors:
            print(
                f"[bench-mac] [{pass_label}] killing surviving game pid={pid}",
                file=sys.stderr,
                flush=True,
            )
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    except (subprocess.CalledProcessError, OSError):
        pass


def find_game_window_id() -> str | None:
    swift_code = (
        "import CoreGraphics\n"
        "let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []\n"
        "var bestId: Int = -1; var bestArea: Double = 0\n"
        "for w in list {\n"
        "  let owner = (w[kCGWindowOwnerName as String] as? String ?? \"\").lowercased()\n"
        "  if owner.contains(\"wine\") || owner.contains(\"hayt\") || owner.contains(\"game\") || owner.contains(\"mast\") {\n"
        "    if let b = w[kCGWindowBounds as String] as? [String: Any],\n"
        "       let ww = b[\"Width\"] as? Double, let hh = b[\"Height\"] as? Double,\n"
        "       let wid = w[kCGWindowNumber as String] as? Int, ww >= 320, hh >= 200 {\n"
        "      let area = ww * hh\n"
        "      if area > bestArea { bestArea = area; bestId = wid }\n"
        "    }\n"
        "  }\n"
        "}\n"
        "if bestId > 0 { print(bestId) }\n"
    )
    try:
        out = subprocess.check_output(
            ["swift", "-e", swift_code],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        ).strip()
        return out if out.isdigit() else None
    except (subprocess.SubprocessError, OSError):
        return None


def capture_window_screencapture(out_png: Path) -> bool:
    tmp_png = out_png.with_suffix(".png.tmp")
    wid = find_game_window_id()
    cmds = []
    if wid:
        cmds.append(["screencapture", "-l", wid, "-x", "-o", str(tmp_png)])
    cmds.append(["screencapture", "-x", "-o", str(tmp_png)])
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0, check=False)
            if proc.returncode == 0 and tmp_png.is_file() and tmp_png.stat().st_size > 0:
                os.replace(tmp_png, out_png)
                return True
        except (subprocess.SubprocessError, OSError):
            pass
    try:
        tmp_png.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def execute_single_pass(
    hayt_cmd: list[str],
    repo: Path,
    game: Path,
    profile: str,
    runtime: str,
    mods_dir: Path,
    passes: list[PassSpec],
    pass_dir: Path,
    extra_env: dict[str, str],
    meta_template: dict[str, Any],
    startup_timeout: int,
    pass_timeout: int,
    pass_label: str,
    abort_on_gpu_error: bool = True,
    stall_timeout: int = 75,
    max_live_gpu_bytes: int | None = None,
    visual_shots: bool = False,
    visual_capture: str = "auto",
    visual_burst: int = 1,
    visual_burst_stride: int = 4,
    visual_interval: float = 0.0,
    visual_fg: bool = False,
    cache_dir: Path | None = None,
) -> tuple[bool, bool]:
    pass_dir.mkdir(parents=True, exist_ok=True)
    (pass_dir / "metrics").mkdir(exist_ok=True)
    mast_drive_c: Path | None = None
    mast_pass_dir: Path | None = None
    if runtime == "arm64-mast":
        mast_drive_c = resolve_mast_drive_c(repo)
        safe_pass_id = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{pass_dir.name}-{pass_label}").strip("-")
        mast_pass_dir = mast_drive_c / "hayt-bench" / safe_pass_id
        if mast_pass_dir.exists():
            shutil.rmtree(mast_pass_dir)
        mast_mods = mast_pass_dir / "mods"
        mast_mods.mkdir(parents=True, exist_ok=True)
        (mast_pass_dir / "metrics").mkdir(parents=True, exist_ok=True)
        shutil.copy2(mods_dir / "virage.dll", mast_mods / "virage.dll")
        if cache_dir is not None:
            sync_mast_cache_in(cache_dir, mast_drive_c)
        guest_run_dir = f"C:\\hayt-bench\\{safe_pass_id}"
        bench_env = build_benchmark_env(
            passes=passes,
            game=game,
            mods_dir=mast_mods,
            run_dir=pass_dir,
            startup_timeout=startup_timeout,
            write_paths=True,
            guest_run_dir=guest_run_dir,
            guest_mods_dir=f"{guest_run_dir}\\mods",
            guest_game_exe=f"E:\\{game.name}",
            path_output_dir=mast_pass_dir,
            seed_absent_for_mast=True,
        )
    else:
        bench_env = build_benchmark_env(
            passes=passes,
            game=game,
            mods_dir=mods_dir,
            run_dir=pass_dir,
            startup_timeout=startup_timeout,
            write_paths=True,
        )
    combined_overrides = dict(bench_env)
    combined_overrides.update(extra_env)

    shots_dir: Path | None = None
    trigger_path: Path | None = None
    use_metal_shots = False
    if visual_shots:
        shots_dir = pass_dir / "visual-shots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        trigger_path = shots_dir / ".trigger"
        try:
            trigger_path.unlink(missing_ok=True)
        except OSError:
            pass
        if visual_capture in ("auto", "metal"):
            use_metal_shots = True
            combined_overrides["HAYT_VISUAL_SHOT_DIR"] = str(shots_dir)
            combined_overrides["HAYT_VISUAL_SHOT_TRIGGER"] = str(trigger_path)
            if visual_fg:
                combined_overrides["HAYT_VISUAL_SHOT_FG"] = "1"

    pass_meta = dict(meta_template)
    pass_meta["run_dir"] = str(pass_dir)
    pass_meta["pass_label"] = pass_label
    pass_meta["env_overrides"] = combined_overrides
    (pass_dir / "run-meta.json").write_text(json.dumps(pass_meta, indent=2) + "\n", encoding="utf-8")

    proc_env = os.environ.copy()
    proc_env.update(combined_overrides)
    log_path = pass_dir / "hayt.log"
    scen_path = (mast_pass_dir / "scenario.jsonl") if mast_pass_dir is not None else (pass_dir / "scenario.jsonl")
    markers_path = pass_dir / "phase-markers.json"

    total_measured_s = sum(p.seconds for p in passes)
    markers: list[dict[str, Any]] = []
    seen_offset = 0
    log_offset = 0
    finished = False
    had_error = False
    flight_started = False
    abort_reason: str | None = None
    start_mono = time.monotonic()
    last_log_mono = start_mono
    last_log_poll = 0.0
    last_gpu_poll = 0.0
    hard_deadline = start_mono + startup_timeout + total_measured_s + len(passes) * pass_timeout

    cur_pass_idx = 0
    scheduled_shots: list[dict[str, Any]] = []
    pending_metal_shots: list[dict[str, Any]] = []
    completed_shots: list[dict[str, Any]] = []
    shot_timeout_s = max(2.5, 1.5 + visual_burst * 0.8)

    def expected_shot_files(label: str) -> list[Path]:
        assert shots_dir is not None
        if visual_burst <= 1:
            return [shots_dir / f"{label}.png"]
        return [shots_dir / f"{label}-b{i}.png" for i in range(visual_burst)]

    def paired_fg_files(label: str) -> list[Path]:
        assert shots_dir is not None
        if not (visual_fg and use_metal_shots):
            return []
        if visual_burst <= 1:
            cand = shots_dir / f"{label}-fg.png"
            return [cand] if cand.is_file() and cand.stat().st_size > 0 else []
        out: list[Path] = []
        for i in range(visual_burst):
            cand = shots_dir / f"{label}-b{i}-fg.png"
            if cand.is_file() and cand.stat().st_size > 0:
                out.append(cand)
        return out

    def interval_offsets(seconds: int, interval: float) -> list[float]:
        if interval <= 0.0:
            return []
        limit = max(2.0, float(seconds) - 2.0)
        offs: list[float] = []
        t = 2.0
        while t <= limit + 1e-6:
            offs.append(round(t, 3))
            t += interval
        return offs

    def schedule_shot(label: str, delay_s: float, ev: dict[str, Any]) -> None:
        prefix = f"p{max(1, cur_pass_idx)}-" if len(passes) > 1 else ""
        full_label = f"{prefix}{label}"
        scheduled_shots.append({
            "label": full_label,
            "due": time.monotonic() + delay_s,
            "event": f"{ev.get('event')}:{ev.get('name')}",
            "hour": ev.get("hour"),
            "position": ev.get("position"),
            "weather_hash": ev.get("weather_hash"),
        })

    def fire_shot(item: dict[str, Any]) -> None:
        assert shots_dir is not None
        label = item["label"]
        now_iso_s = utc_now_iso()
        if use_metal_shots and trigger_path is not None:
            tmp_trig = trigger_path.with_suffix(".trigger.tmp")
            tmp_trig.write_text(f"{label} {visual_burst} {visual_burst_stride}\n", encoding="utf-8")
            os.replace(tmp_trig, trigger_path)
            pending_metal_shots.append({
                **item,
                "triggered_utc": now_iso_s,
                "deadline": time.monotonic() + shot_timeout_s,
                "expected": expected_shot_files(label),
            })
            print(f"[{now_iso_s}] [{pass_label}] visual-shot trigger -> {label} (metal)", file=sys.stderr, flush=True)
        else:
            out_png = shots_dir / f"{label}.png"
            ok = capture_window_screencapture(out_png)
            completed_shots.append({
                "label": label,
                "files": [str(out_png)] if ok else [],
                "capture_method": "screencapture" if ok else "screencapture-failed",
                "wall_utc": now_iso_s,
                "scenario_event": item["event"],
                "hour": item["hour"],
                "position": item["position"],
                "weather_hash": item["weather_hash"],
            })
            print(
                f"[{now_iso_s}] [{pass_label}] visual-shot {'saved' if ok else 'FAILED'} -> {out_png.name} (screencapture)",
                file=sys.stderr,
                flush=True,
            )

    def poll_pending_metal(force_fallback: bool = False) -> None:
        if not pending_metal_shots or shots_dir is None:
            return
        now_m = time.monotonic()
        still_pending: list[dict[str, Any]] = []
        for item in pending_metal_shots:
            expected: list[Path] = item["expected"]
            present = [p for p in expected if p.is_file() and p.stat().st_size > 0]
            if len(present) == len(expected):
                completed_shots.append({
                    "label": item["label"],
                    "files": [str(p) for p in present],
                    "fg_files": [str(p) for p in paired_fg_files(item["label"])],
                    "capture_method": "metal",
                    "wall_utc": item["triggered_utc"],
                    "scenario_event": item["event"],
                    "hour": item["hour"],
                    "position": item["position"],
                    "weather_hash": item["weather_hash"],
                })
                continue
            if now_m >= item["deadline"] or force_fallback:
                if present:
                    completed_shots.append({
                        "label": item["label"],
                        "files": [str(p) for p in present],
                        "fg_files": [str(p) for p in paired_fg_files(item["label"])],
                        "capture_method": "metal-partial",
                        "wall_utc": item["triggered_utc"],
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                elif visual_capture == "auto" and not force_fallback:
                    out_png = shots_dir / f"{item['label']}.png"
                    ok = capture_window_screencapture(out_png)
                    completed_shots.append({
                        "label": item["label"],
                        "files": [str(out_png)] if ok else [],
                        "capture_method": "screencapture-fallback" if ok else "metal-timeout",
                        "wall_utc": utc_now_iso(),
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                    print(
                        f"[{utc_now_iso()}] [{pass_label}] visual-shot metal timeout -> "
                        f"{'screencapture-fallback OK' if ok else 'FAILED'} ({item['label']})",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    completed_shots.append({
                        "label": item["label"],
                        "files": [],
                        "capture_method": "metal-timeout",
                        "wall_utc": item["triggered_utc"],
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                continue
            still_pending.append(item)
        pending_metal_shots[:] = still_pending

    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [*hayt_cmd, "run", "--runtime", runtime, "--profile", profile, str(game)],
            cwd=str(repo),
            env=proc_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                now_mono = time.monotonic()
                if scen_path.is_file():
                    with scen_path.open("rb") as sf:
                        sf.seek(seen_offset)
                        chunk = sf.read()
                        if chunk:
                            last_nl = chunk.rfind(b"\n")
                            if last_nl != -1:
                                complete = chunk[: last_nl + 1]
                                seen_offset += len(complete)
                                now_iso = utc_now_iso()
                                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                                    raw_line = raw_line.strip()
                                    if not raw_line:
                                        continue
                                    try:
                                        ev = json.loads(raw_line)
                                    except json.JSONDecodeError:
                                        continue
                                    ev["wall_utc"] = now_iso
                                    markers.append(ev)
                                    print(
                                        f"[{now_iso}] [{pass_label}] event={ev.get('event')} "
                                        f"name={ev.get('name')} hour={ev.get('hour')}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    if ev.get("event") == "pass":
                                        cur_pass_idx += 1
                                    elif ev.get("event") == "phase" and ev.get("name") == "flight":
                                        flight_started = True
                                        if visual_shots:
                                            if visual_interval > 0.0:
                                                ps_idx = min(max(0, cur_pass_idx - 1), len(passes) - 1)
                                                for off_s in interval_offsets(passes[ps_idx].seconds, visual_interval):
                                                    schedule_shot(f"t{int(round(off_s)):03d}s", off_s, ev)
                                            else:
                                                schedule_shot("01-day-start", 2.0, ev)
                                    elif ev.get("event") == "checkpoint" and visual_shots and visual_interval <= 0.0:
                                        cname = ev.get("name")
                                        if cname == "quarter":
                                            schedule_shot("02-day-quarter", 0.0, ev)
                                        elif cname == "half":
                                            schedule_shot("03-night-half", 2.5, ev)
                                        elif cname == "three_quarters":
                                            schedule_shot("04-night-3q", 0.0, ev)
                                            ps_idx = min(max(0, cur_pass_idx - 1), len(passes) - 1)
                                            end_delay = min(12.0, max(2.0, passes[ps_idx].seconds * 0.20))
                                            schedule_shot("05-night-end", end_delay, ev)
                                    elif ev.get("event") == "finish" and ev.get("name") == "session":
                                        finished = True
                                    elif ev.get("event") == "error":
                                        had_error = True
                                        abort_reason = abort_reason or f"bench_error:{ev.get('name')}"
                                markers_path.write_text(
                                    json.dumps(markers, indent=2) + "\n", encoding="utf-8"
                                )
                if visual_shots:
                    due_now = [s for s in scheduled_shots if now_mono >= s["due"]]
                    if due_now:
                        scheduled_shots[:] = [s for s in scheduled_shots if now_mono < s["due"]]
                        for s in due_now:
                            fire_shot(s)
                    poll_pending_metal(force_fallback=False)
                if now_mono - last_log_poll >= 0.25 and log_path.is_file():
                    last_log_poll = now_mono
                    try:
                        cur_size = log_path.stat().st_size
                    except OSError:
                        cur_size = log_offset
                    if cur_size > log_offset:
                        last_log_mono = now_mono
                        with log_path.open("rb") as lf:
                            lf.seek(log_offset)
                            chunk = lf.read()
                        last_nl = chunk.rfind(b"\n")
                        if last_nl != -1:
                            complete = chunk[: last_nl + 1]
                            log_offset += len(complete)
                            if abort_on_gpu_error:
                                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                                    clean = ANSI_RE.sub("", raw_line).strip()
                                    m = GPU_FAULT_RE.search(clean)
                                    if m:
                                        print(
                                            f"[bench-mac] [{pass_label}] GPU/CRASH EARLY EXIT: {clean[:240]}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        had_error = True
                                        abort_reason = f"gpu_fault:{m.group(0)}"
                                        break
                if abort_reason is not None and not finished:
                    break
                if max_live_gpu_bytes is not None and now_mono - last_gpu_poll >= 2.0:
                    last_gpu_poll = now_mono
                    used = check_gpu_memory()
                    if used is not None and used >= max_live_gpu_bytes:
                        mib = used // (1024 * 1024)
                        cap_mib = max_live_gpu_bytes // (1024 * 1024)
                        print(
                            f"[bench-mac] [{pass_label}] GPU MEM CEILING EARLY EXIT: "
                            f"{mib} MiB >= {cap_mib} MiB",
                            file=sys.stderr,
                            flush=True,
                        )
                        had_error = True
                        abort_reason = "gpu_mem_ceiling"
                        break
                if finished:
                    if visual_shots and pending_metal_shots:
                        drain_until = time.monotonic() + shot_timeout_s
                        while pending_metal_shots and time.monotonic() < drain_until:
                            poll_pending_metal(force_fallback=False)
                            if pending_metal_shots:
                                time.sleep(0.1)
                    print(
                        f"[bench-mac] [{pass_label}] session finished; stopping Hayt...",
                        file=sys.stderr,
                    )
                    break
                if had_error:
                    print(
                        f"[bench-mac] [{pass_label}] benchmark mod reported error; stopping Hayt...",
                        file=sys.stderr,
                    )
                    break
                if proc.poll() is not None:
                    print(
                        f"[bench-mac] [{pass_label}] Hayt exited early (code={proc.returncode})",
                        file=sys.stderr,
                    )
                    break
                if (
                    stall_timeout > 0
                    and (flight_started or (now_mono - start_mono > 120.0))
                    and (now_mono - last_log_mono >= stall_timeout)
                ):
                    print(
                        f"[bench-mac] [{pass_label}] LOG STALL EARLY EXIT: "
                        f"no log output for {now_mono - last_log_mono:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    had_error = True
                    abort_reason = "log_stall"
                    break
                if now_mono >= hard_deadline:
                    print(
                        f"[bench-mac] [{pass_label}] watchdog timeout reached; stopping Hayt...",
                        file=sys.stderr,
                    )
                    had_error = True
                    abort_reason = "hard_deadline"
                    break
                time.sleep(0.1)
        except KeyboardInterrupt:
            print(f"\n[bench-mac] [{pass_label}] interrupted; stopping Hayt...", file=sys.stderr)
            had_error = True
            abort_reason = "keyboard_interrupt"
        finally:
            if visual_shots:
                poll_pending_metal(force_fallback=True)
            stop_process_group(proc)
            cleanup_wine_prefix(proc_env, pass_label, game.name, runtime=runtime)
            if mast_pass_dir is not None and mast_pass_dir.is_dir():
                for fname in ("scenario.jsonl", "presents.csv"):
                    src_f = mast_pass_dir / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, pass_dir / fname)
                for pcsv in mast_pass_dir.glob("p*-path.csv"):
                    shutil.copy2(pcsv, pass_dir / pcsv.name)
                src_metrics = mast_pass_dir / "metrics"
                if src_metrics.is_dir():
                    shutil.copytree(src_metrics, pass_dir / "metrics", dirs_exist_ok=True)
            if mast_drive_c is not None and cache_dir is not None:
                sync_mast_cache_out(mast_drive_c, cache_dir)
            if visual_shots and shots_dir is not None:
                manifest = {
                    "track": meta_template.get("track"),
                    "console": meta_template.get("console"),
                    "repo_sha": meta_template.get("repo_sha"),
                    "capture_mode": "metal" if use_metal_shots else "screencapture",
                    "visual_capture_arg": visual_capture,
                    "visual_burst": visual_burst,
                    "visual_interval": visual_interval,
                    "visual_fg": visual_fg and use_metal_shots,
                    "shots": completed_shots,
                }
                (shots_dir / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
            manifest_line = extract_hayt_manifest(log_path)
            if manifest_line is not None:
                pass_meta["hayt_run_manifest"] = manifest_line
            if abort_reason is not None:
                pass_meta["abort_reason"] = abort_reason
            if manifest_line is not None or abort_reason is not None:
                (pass_dir / "run-meta.json").write_text(
                    json.dumps(pass_meta, indent=2) + "\n", encoding="utf-8"
                )

    if not markers_path.is_file() and markers:
        markers_path.write_text(json.dumps(markers, indent=2) + "\n", encoding="utf-8")
    return finished, had_error


def run_spawn_visual_check(
    *,
    hayt_cmd: list[str],
    repo: Path,
    game: Path,
    profile: str,
    runtime: str,
    run_dir: Path,
    extra_env: dict[str, str],
    startup_timeout: int,
    visual_burst: int = 1,
    visual_burst_stride: int = 4,
    visual_fg: bool = False,
    cache_dir: Path | None = None,
    ready_fallback_s: float = 120.0,
    host_saves_dir: Path | None = None,
) -> dict[str, Any]:
    """Capture two spaced close-up character spawn shots without teleport mods."""
    shots_dir = run_dir / "visual-shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "spawn-shot"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "hayt.log"
    trigger_path = shots_dir / ".trigger"
    tmp_trigger = shots_dir / ".trigger.tmp"
    try:
        trigger_path.unlink(missing_ok=True)
    except OSError:
        pass

    labels = (("00-spawn-1", 2.0), ("00-spawn-2", 6.0))
    burst = max(1, min(16, visual_burst))
    stride = max(1, min(60, visual_burst_stride))

    caller_data_dir = "HAYT_DATA_DIR" in extra_env or bool(os.environ.get("HAYT_DATA_DIR", "").strip())
    caller_keys = "HAYT_KEYS" in extra_env or bool(os.environ.get("HAYT_KEYS", "").strip())
    saves_src = host_saves_dir if host_saves_dir is not None else resolve_host_saves_dir()
    profile_ready = has_completed_first_run_profile(saves_src)

    if not profile_ready and not caller_data_dir and not caller_keys:
        print(
            f"[bench-mac] [spawn-shot] no completed first-run profile found under {saves_src}; "
            "skipping unattended launch (complete the one-time legal/setup screens interactively "
            "once before using --spawn-shot)",
            file=sys.stderr,
            flush=True,
        )
        result = {
            "ok": False,
            "abort_reason": "spawn_profile_missing",
            "profile_seeded": False,
            "world_entered": False,
            "burst": burst,
            "stride": stride,
            "shots": [
                {
                    "label": label,
                    "triggered_utc": None,
                    "files": [],
                }
                for label, _ in labels
            ],
        }
        (shots_dir / "spawn-shots-manifest.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return result

    mast_drive_c: Path | None = None
    if runtime == "arm64-mast":
        mast_drive_c = resolve_mast_drive_c(repo)
        if cache_dir is not None:
            sync_mast_cache_in(cache_dir, mast_drive_c)

    proc_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BENCHMARK_", "VIRAGE_")) and k != "HAYT_MODS_DIR"
    }
    for k, v in extra_env.items():
        if not k.startswith(("BENCHMARK_", "VIRAGE_")) and k != "HAYT_MODS_DIR":
            proc_env[k] = v
    proc_env["HAYT_METAL_STATS"] = "1"
    proc_env["HAYT_PREWARM"] = "0"
    proc_env["HAYT_PREWARM_WINDOW"] = "0"
    proc_env["HAYT_VISUAL_SHOT_DIR"] = str(shots_dir)
    proc_env["HAYT_VISUAL_SHOT_TRIGGER"] = str(trigger_path)
    if visual_fg:
        proc_env["HAYT_VISUAL_SHOT_FG"] = "1"
    if not proc_env.get("HAYT_KEYS", "").strip():
        proc_env["HAYT_KEYS"] = "menu:Enter"
    if not proc_env.get("HAYT_HOST_PADS", "").strip():
        proc_env["HAYT_HOST_PADS"] = "0"

    scratch_root: Path | None = None
    profile_seeded = False
    if not caller_data_dir:
        proc_env["HAYT_SAVES_FOLDER"] = "0"
        if runtime == "arm64-mast":
            assert mast_drive_c is not None
            safe_spawn_id = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{run_dir.name}-spawn-shot").strip("-") or "spawn-shot"
            scratch_root = mast_drive_c / "hayt-bench" / safe_spawn_id
            scratch_saves = scratch_root / "saves"
            proc_env["HAYT_DATA_DIR"] = f"C:\\hayt-bench\\{safe_spawn_id}\\saves"
        else:
            scratch_root = log_dir / "scratch-saves"
            scratch_saves = scratch_root
            proc_env["HAYT_DATA_DIR"] = mac_to_wine_z(scratch_saves)
        if scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)
        if profile_ready:
            seed_scratch_saves(saves_src, scratch_saves)
            profile_seeded = True
        else:
            scratch_saves.mkdir(parents=True, exist_ok=True)

    def expected_files(label: str) -> list[Path]:
        if burst <= 1:
            return [shots_dir / f"{label}.png"]
        return [shots_dir / f"{label}-b{i}.png" for i in range(burst)]

    deadline_s = max(60.0, float(startup_timeout))
    fired: dict[str, str] = {}
    captured: dict[str, list[str]] = {}
    world_entered_at: float | None = None
    world_seen_at: float | None = None
    ready_at: float | None = None
    log_offset = 0
    abort_reason: str | None = None

    print(
        f"[bench-mac] [spawn-shot] launching close-up character check -> {shots_dir} "
        f"(profile_seeded={profile_seeded})",
        file=sys.stderr,
        flush=True,
    )
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [*hayt_cmd, "run", "--no-build", "--runtime", runtime, "--profile", profile, str(game)],
            cwd=str(repo),
            env=proc_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < deadline_s:
                if log_path.is_file():
                    sz = log_path.stat().st_size
                    if sz > log_offset:
                        with log_path.open("rb") as rf:
                            rf.seek(log_offset)
                            chunk = rf.read()
                        nl = chunk.rfind(b"\n")
                        if nl != -1:
                            chunk = chunk[: nl + 1]
                            log_offset += len(chunk)
                            for raw in chunk.decode("utf-8", errors="replace").splitlines():
                                if world_entered_at is None and parse_spawn_world_entered(raw):
                                    world_entered_at = time.monotonic()
                                    print(
                                        f"[bench-mac] [spawn-shot] world entered at +{world_entered_at - t0:.1f}s",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                if world_entered_at is None:
                                    continue
                                parsed = parse_frame_summary_readiness(raw)
                                if parsed is None:
                                    continue
                                gpu_ms, skipped = parsed
                                if gpu_ms >= 5.0:
                                    now_m = time.monotonic()
                                    if world_seen_at is None:
                                        world_seen_at = now_m
                                        print(
                                            f"[bench-mac] [spawn-shot] in-world gpu_ms={gpu_ms:.1f} "
                                            f"skipped={skipped} at +{world_seen_at - t0:.1f}s",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                    if ready_at is None and skipped < 100:
                                        ready_at = now_m
                                        print(
                                            f"[bench-mac] [spawn-shot] pipelines ready skipped={skipped} "
                                            f"gpu_ms={gpu_ms:.1f} at +{ready_at - t0:.1f}s",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                now_m = time.monotonic()
                if world_entered_at is not None and ready_at is None and (now_m - world_entered_at) >= ready_fallback_s:
                    ready_at = now_m
                    print(
                        f"[bench-mac] [spawn-shot] triggering after {ready_fallback_s:.0f}s pipeline wait",
                        file=sys.stderr,
                        flush=True,
                    )
                if ready_at is not None:
                    dt = now_m - ready_at
                    for label, delay_s in labels:
                        if label not in fired and dt >= delay_s:
                            tmp_trigger.write_text(
                                format_shot_trigger(label, burst=burst, stride=stride),
                                encoding="utf-8",
                            )
                            os.replace(tmp_trigger, trigger_path)
                            fired[label] = utc_now_iso()
                            print(
                                f"[bench-mac] [spawn-shot] trigger -> {label} (metal)",
                                file=sys.stderr,
                                flush=True,
                            )
                        if label in fired and label not in captured:
                            exp = expected_files(label)
                            present = [str(p) for p in exp if p.is_file() and p.stat().st_size > 0]
                            if len(present) == len(exp):
                                captured[label] = present
                                print(
                                    f"[bench-mac] [spawn-shot] captured {label} ({len(present)} file(s))",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    if len(captured) == len(labels) or dt >= 18.0:
                        if len(captured) < len(labels):
                            abort_reason = "spawn_shot_timeout"
                        break
                if proc.poll() is not None:
                    abort_reason = f"spawn_exited_{proc.returncode}"
                    break
                time.sleep(0.25)
            else:
                abort_reason = "spawn_startup_timeout"
                if world_entered_at is None:
                    print(
                        "[bench-mac] [spawn-shot] timed out before entering the playable world "
                        "(check spawn-shot/hayt.log for stuck menu or first-run prompts)",
                        file=sys.stderr,
                        flush=True,
                    )
        except KeyboardInterrupt:
            abort_reason = "keyboard_interrupt"
        finally:
            stop_process_group(proc)
            cleanup_wine_prefix(proc_env, "spawn-shot", game.name, runtime=runtime)
            if scratch_root is not None:
                shutil.rmtree(scratch_root, ignore_errors=True)
            try:
                trigger_path.unlink(missing_ok=True)
                tmp_trigger.unlink(missing_ok=True)
            except OSError:
                pass
            if mast_drive_c is not None and cache_dir is not None:
                sync_mast_cache_out(mast_drive_c, cache_dir)

    result = {
        "ok": len(captured) == len(labels),
        "abort_reason": abort_reason,
        "profile_seeded": profile_seeded,
        "world_entered": world_entered_at is not None,
        "burst": burst,
        "stride": stride,
        "shots": [
            {
                "label": label,
                "triggered_utc": fired.get(label),
                "files": captured.get(label, []),
            }
            for label, _ in labels
        ],
    }
    (shots_dir / "spawn-shots-manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    env_repo = os.environ.get("HAYT_REPO")
    env_game = os.environ.get("HAYT_GAME")
    env_virage = os.environ.get("HAYT_BENCH_DIR") or os.environ.get("VIRAGE_DIR")
    env_log_root = os.environ.get("BENCH_LOG_ROOT") or os.environ.get("VIRAGE_LOG_ROOT")

    ap = argparse.ArgumentParser(
        description="Run a user-supplied scenario.jsonl benchmark track directly under Hayt on macOS."
    )
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path(env_repo) if env_repo else None,
        help="Hayt checkout path (or set HAYT_REPO)",
    )
    ap.add_argument(
        "--game",
        type=Path,
        default=Path(env_game) if env_game else None,
        help="Path to the game executable (or set HAYT_GAME)",
    )
    ap.add_argument(
        "--bench-dir",
        "--virage-dir",
        dest="bench_dir",
        type=Path,
        default=Path(env_virage) if env_virage else None,
        help="Unzipped benchmark mod directory containing tools/ and tracks/ (or set HAYT_BENCH_DIR)",
    )
    ap.add_argument(
        "--mods-dir",
        type=Path,
        default=None,
        help="Optional directory containing the benchmark mod DLL (overrides --bench-dir lookup)",
    )
    ap.add_argument(
        "--tracks-dir",
        type=Path,
        default=None,
        help="Optional tracks/ directory (overrides --bench-dir lookup)",
    )
    ap.add_argument(
        "--log-root",
        type=Path,
        default=Path(env_log_root) if env_log_root else DEFAULT_LOG_ROOT,
        help="Parent directory for run outputs (or set BENCH_LOG_ROOT; default: ./runs)",
    )
    ap.add_argument(
        "--track",
        default="reference",
        help="Track TOML path or zone stem under tracks/",
    )
    ap.add_argument("--tag", default="", help="Optional suffix label for the run directory")
    ap.add_argument("--out-dir", type=Path, help="Explicit output directory for logs and markers")
    ap.add_argument(
        "--runtime",
        choices=("auto", "arm64-mast", "arm64-crossarch", "arm64-fex"),
        default="auto",
        help="Runtime selection (default: auto, matching hayt doctor)",
    )
    ap.add_argument(
        "--profile",
        default="bench-seriesx-1440p-nofg",
        help="Declarative profile under profiles/*.toml (default: bench-seriesx-1440p-nofg)",
    )
    ap.add_argument(
        "--console",
        choices=("series-s", "series-x"),
        default=None,
        help="Override HAYT_CONSOLE (default: inherit from --profile)",
    )
    ap.add_argument("--fg", choices=("0", "1"), default="0", help="HAYT_METALFX_FG (default: 0 for clean A/B)")
    ap.add_argument("--rays", choices=("0", "1", "compute"), help="Optional RAYS override")
    ap.add_argument("--cache-dir", type=Path, help="Explicit HAYT_CACHE_DIR for shader/pipeline caches")
    ap.add_argument(
        "--clone-cache",
        type=Path,
        help="APFS CoW-clone a warm master cache into an isolated temp HAYT_CACHE_DIR (cleaned up on exit)",
    )
    ap.add_argument(
        "--keep-cloned-cache",
        action="store_true",
        help="Keep the temporary directory created by --clone-cache after the run exits",
    )
    ap.add_argument(
        "--prune-stale-cache",
        action="store_true",
        help="Prune stale shaders/*, metal-cache-*, prebuilt-metal-pipelines.txt, and .bench-warm.json before offline prewarm",
    )
    ap.add_argument(
        "--seed-pipelines",
        type=Path,
        help="Optional warm cache root (with pipelines/) or pipelines/ dir to seed before prewarm=recent",
    )
    ap.add_argument(
        "--prewarm",
        choices=("auto", "always", "off"),
        default="auto",
        help="Offline host shader/PSO prebuild (default: auto)",
    )
    ap.add_argument(
        "--warmup",
        choices=("auto", "always", "off"),
        default="auto",
        help="Live track warmup and cold-cache self-healing retry (default: auto)",
    )
    ap.add_argument(
        "--max-warm-passes",
        type=int,
        default=2,
        help="Maximum total live warmup/rewarm passes before giving up (default: 2)",
    )
    ap.add_argument(
        "--allow-cold",
        action="store_true",
        help="Warn instead of exiting with code 2 if the final measured pass is still cold",
    )
    ap.add_argument("--fps-cap", type=int, help="Convenience flag to set HAYT_FRAME_RATE")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="Extra env var (repeatable)")
    ap.add_argument("--startup-timeout", type=int, default=300, help="Seconds allowed to reach first flight event")
    ap.add_argument("--pass-timeout", type=int, default=240, help="Extra watchdog margin per pass (seconds)")
    ap.add_argument("--skip-gpu-mem-check", action="store_true", help="Skip AGXAccelerator < 3 GB check")
    ap.add_argument(
        "--no-abort-on-gpu-error",
        action="store_true",
        help="Disable live GPU-error/hang/crash early exit during passes",
    )
    ap.add_argument(
        "--stall-timeout",
        type=int,
        default=75,
        help="Seconds of zero hayt.log growth before aborting as hung (0 disables; default: 75)",
    )
    ap.add_argument(
        "--max-live-gpu-gb",
        type=float,
        default=0.0,
        help="Live AGXAccelerator ceiling in GB (0 = auto 80%% of host RAM)",
    )
    ap.add_argument(
        "--visual-shots",
        action="store_true",
        help="Capture checkpoint PNGs during the measured pass (opt-in; off by default)",
    )
    ap.add_argument(
        "--visual-capture",
        choices=("auto", "metal", "screencapture"),
        default="auto",
        help="Visual capture backend when --visual-shots is set (default: auto)",
    )
    ap.add_argument(
        "--visual-burst",
        type=int,
        default=1,
        help="Frames to capture per checkpoint in Metal visual mode (1-16, default: 1)",
    )
    ap.add_argument(
        "--visual-burst-stride",
        type=int,
        default=4,
        help="Present frames between burst captures (default: 4)",
    )
    ap.add_argument(
        "--visual-interval",
        type=float,
        default=0.0,
        help="Schedule periodic visual bursts every N seconds across each flight (0 = 5 fixed checkpoints)",
    )
    ap.add_argument(
        "--visual-fg",
        action="store_true",
        help="Capture paired interpolated FG frames (<label>-bN-fg.png) alongside real frames in Metal visual mode",
    )
    ap.add_argument(
        "--spawn-shot",
        action="store_true",
        help="Also capture a 2-frame close-up character spawn shot after the measured pass (opt-in; requires a completed first-run profile)",
    )
    ap.add_argument(
        "--no-spawn-shot",
        action="store_true",
        help="Disable the close-up character spawn shot (default; kept for backwards compatibility)",
    )
    ap.add_argument(
        "--spawn-shot-only",
        action="store_true",
        help="Capture only the 2-frame close-up character spawn shot without running the flyover track",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print resolved config and env without launching")
    args = ap.parse_args()

    missing: list[str] = []
    if args.repo is None:
        missing.append("--repo (or HAYT_REPO)")
    if args.game is None:
        missing.append("--game (or HAYT_GAME)")

    dll_path: Path | None = None
    tracks_dir: Path | None = None
    layout_err: str | None = None
    try:
        dll_path, tracks_dir = resolve_bench_layout(
            args.bench_dir,
            args.mods_dir,
            args.tracks_dir,
        )
    except FileNotFoundError as exc:
        layout_err = str(exc)
        if args.bench_dir is None and args.mods_dir is None and args.tracks_dir is None:
            missing.append("--bench-dir (or HAYT_BENCH_DIR)")

    if missing:
        detail = f"\n{layout_err}" if layout_err and "--bench-dir" not in " ".join(missing) else ""
        ap.error(f"missing required argument(s): {', '.join(missing)}{detail}")
    if layout_err or dll_path is None or tracks_dir is None:
        ap.error(layout_err or "could not resolve benchmark mod layout")

    repo: Path = args.repo.resolve()
    game: Path = args.game.resolve()
    log_root: Path = args.log_root.resolve()

    track_path = resolve_track_path(args.track, tracks_dir)
    passes = load_track(track_path, tracks_dir)
    if not passes:
        print(f"error: track has 0 passes: {track_path}", file=sys.stderr)
        return 1

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_track = re.sub(r"[^A-Za-z0-9_-]+", "-", args.track).strip("-")
    suffix = f"-{re.sub(r'[^A-Za-z0-9_-]+', '-', args.tag).strip('-')}" if args.tag else ""
    run_dir = (args.out_dir or (log_root / f"{ts}-{safe_track}{suffix}")).resolve()
    mods_dir = resolve_mods_dir(dll_path, run_dir, create=not args.dry_run)

    runtime = resolve_runtime(args.runtime, repo)
    extra_env: dict[str, str] = {}
    extra_env["HAYT_PROFILE"] = args.profile
    if args.console is not None:
        extra_env["HAYT_CONSOLE"] = args.console
    extra_env["HAYT_METALFX_FG"] = args.fg
    extra_env["HAYT_METAL_STATS"] = "1"
    extra_env["HAYT_PREWARM"] = "0"
    extra_env["HAYT_PREWARM_WINDOW"] = "0"
    if args.rays is not None:
        extra_env["HAYT_RAYS"] = args.rays
    if args.cache_dir is not None:
        extra_env["HAYT_CACHE_DIR"] = str(args.cache_dir.resolve())
    if args.fps_cap is not None:
        extra_env["HAYT_FRAME_RATE"] = str(args.fps_cap)
    if runtime != "arm64-mast":
        extra_env["HAYT_WINE_ARM64"] = "1"
        extra_env["HAYT_ARM64_TRANSLATOR"] = "fex" if runtime == "arm64-fex" else "crossarch"

    for item in args.env:
        if "=" not in item:
            ap.error(f"--env expects KEY=VAL, got: {item}")
        k, v = item.split("=", 1)
        extra_env[k] = v

    effective_console = resolve_effective_console(args.console, extra_env, args.profile, repo)

    if args.clone_cache is not None and args.cache_dir is not None:
        ap.error("--clone-cache cannot be combined with --cache-dir")

    clone_cache_source: Path | None = args.clone_cache.resolve() if args.clone_cache else None
    resolved_cache_raw = extra_env.get("HAYT_CACHE_DIR") or os.environ.get("HAYT_CACHE_DIR")
    cache_dir: Path | None = (
        clone_cache_source
        if clone_cache_source is not None
        else (Path(resolved_cache_raw).resolve() if resolved_cache_raw else None)
    )
    seed_pipelines: Path | None = args.seed_pipelines.resolve() if args.seed_pipelines else None

    if runtime == "arm64-mast":
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{run_dir.name}-measured").strip("-")
        guest_run_preview = f"C:\\hayt-bench\\{safe_id}"
        bench_env = build_benchmark_env(
            passes=passes,
            game=game,
            mods_dir=mods_dir,
            run_dir=run_dir,
            startup_timeout=args.startup_timeout,
            write_paths=False,
            guest_run_dir=guest_run_preview,
            guest_mods_dir=f"{guest_run_preview}\\mods",
            guest_game_exe=f"E:\\{game.name}",
            seed_absent_for_mast=True,
        )
    else:
        bench_env = build_benchmark_env(
            passes=passes,
            game=game,
            mods_dir=mods_dir,
            run_dir=run_dir,
            startup_timeout=args.startup_timeout,
            write_paths=False,
        )
    # Explicit user --env / CLI flags win over defaults, except core VIRAGE/BENCHMARK wiring.
    combined_overrides = dict(bench_env)
    combined_overrides.update(extra_env)

    if args.visual_shots and args.visual_capture in ("auto", "metal"):
        shots_preview = run_dir / "visual-shots"
        combined_overrides["HAYT_VISUAL_SHOT_DIR"] = str(shots_preview)
        combined_overrides["HAYT_VISUAL_SHOT_TRIGGER"] = str(shots_preview / ".trigger")
        if args.visual_fg:
            combined_overrides["HAYT_VISUAL_SHOT_FG"] = "1"

    hayt_cmd = resolve_hayt_cli(repo)

    repo_sha = git_short_head(repo)
    shader_inputs_digest = compute_shader_inputs_digest(repo)
    rays_eff = str(combined_overrides.get("HAYT_RAYS", os.environ.get("HAYT_RAYS", "default")))
    metal4_eff = str(
        combined_overrides.get("HAYT_METAL4_CMD", os.environ.get("HAYT_METAL4_CMD", "default"))
    )
    marker_file = marker_path_for(cache_dir, log_root)
    markers_db = load_warm_markers(marker_file)
    warm_key, _warm_key_payload = build_warm_key(
        track_path=track_path,
        console=effective_console,
        rays=rays_eff,
        hayt_metal4=metal4_eff,
        runtime=runtime,
        shader_dirs=cache_shader_dirs(cache_dir),
        shader_inputs_digest=shader_inputs_digest,
    )

    if args.prewarm == "always":
        would_offline_prewarm = cache_dir is not None
        prewarm_reason = "forced (--prewarm always)"
    elif args.prewarm == "auto":
        would_offline_prewarm, prewarm_reason = cache_needs_offline_prewarm(
            cache_dir, shader_inputs_digest, markers_db, repo
        )
    else:
        would_offline_prewarm = False
        prewarm_reason = "disabled (--prewarm off)"

    if args.warmup == "always":
        would_live_warmup = args.max_warm_passes > 0
    elif args.warmup == "auto":
        would_live_warmup = args.max_warm_passes > 0 and warm_key not in markers_db
    else:
        would_live_warmup = False

    cache_policy: dict[str, Any] = {
        "cache_dir": str(cache_dir) if cache_dir else None,
        "clone_cache_source": str(clone_cache_source) if clone_cache_source else None,
        "prune_stale_cache": bool(args.prune_stale_cache),
        "shader_inputs_digest": shader_inputs_digest,
        "seed_pipelines": str(seed_pipelines) if seed_pipelines else None,
        "prewarm": args.prewarm,
        "prewarm_reason": prewarm_reason,
        "warmup": args.warmup,
        "max_warm_passes": args.max_warm_passes,
        "allow_cold": args.allow_cold,
        "would_offline_prewarm": would_offline_prewarm,
        "would_live_warmup": would_live_warmup,
        "marker_file": str(marker_file),
        "warm_key": warm_key,
    }

    total_measured_s = sum(p.seconds for p in passes)
    meta_template: dict[str, Any] = {
        "track": args.track,
        "track_path": str(track_path),
        "mod_dll": str(dll_path),
        "mods_dir": str(mods_dir),
        "run_dir": str(run_dir),
        "repo": str(repo),
        "repo_sha": repo_sha,
        "game": str(game),
        "runtime": runtime,
        "console": effective_console,
        "total_measured_seconds": total_measured_s,
        "spawn_shot": bool((args.spawn_shot or args.spawn_shot_only) and not args.no_spawn_shot),
        "spawn_shot_only": bool(args.spawn_shot_only and not args.no_spawn_shot),
        "cache_policy": cache_policy,
        "passes": [
            {
                "index": i,
                "zone": p.zone,
                "name": p.name,
                "seconds": p.seconds,
                "hour": p.hour,
                "hour_after_half": p.hour_after_half,
                "weather": p.weather,
                "has_path": p.path_samples is not None,
            }
            for i, p in enumerate(passes, start=1)
        ],
        "env_overrides": combined_overrides,
    }

    if args.dry_run:
        print(json.dumps(meta_template, indent=2))
        print("\nCommand:")
        print(f"  {' '.join(hayt_cmd)} run --runtime {runtime} --profile {args.profile} {game}")
        return 0

    if not repo.is_dir():
        print(f"error: repo not found: {repo}", file=sys.stderr)
        return 1
    if not game.is_file():
        print(f"error: game executable not found: {game}", file=sys.stderr)
        return 1

    if not args.skip_gpu_mem_check:
        used = check_gpu_memory()
        if used is not None and used >= GPU_MEM_LIMIT_BYTES:
            mib = used // (1024 * 1024)
            print(
                f"error: GPU still holds {mib} MiB from an earlier run; wait or reboot "
                "(or pass --skip-gpu-mem-check)",
                file=sys.stderr,
            )
            return 1

    if clone_cache_source is not None and not clone_cache_source.is_dir():
        print(f"error: --clone-cache source not found: {clone_cache_source}", file=sys.stderr)
        return 1

    cloned_root: Path | None = None
    try:
        if clone_cache_source is not None:
            cloned_root = Path(tempfile.mkdtemp(prefix="hayt-bench-clone-"))
            cache_dir = cloned_root / "cache"
            print(
                f"[bench-mac] cloning cache (APFS CoW): {clone_cache_source} -> {cache_dir}",
                file=sys.stderr,
            )
            clone_cache_cow(clone_cache_source, cache_dir)
            extra_env["HAYT_CACHE_DIR"] = str(cache_dir)
            marker_file = marker_path_for(cache_dir, log_root)
            markers_db = load_warm_markers(marker_file)
            meta_template["cache_policy"]["cache_dir"] = str(cache_dir)
            meta_template["cache_policy"]["marker_file"] = str(marker_file)

        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[bench-mac] track={args.track} passes={len(passes)} measured={total_measured_s}s "
            f"runtime={runtime} console={effective_console} sha={repo_sha} "
            f"prewarm={args.prewarm} ({prewarm_reason}) warmup={args.warmup}",
            file=sys.stderr,
        )
        print(f"[bench-mac] run_dir={run_dir}", file=sys.stderr)
        bg_browsers = detect_chromium_gpu_helpers()
        if bg_browsers:
            print(
                f"[bench-mac] warning: Chromium GPU helper active ({', '.join(bg_browsers)}); "
                "this can contend with WindowServer/CAMetalLayer nextDrawable and cause 300-980 ms present_wait_ms stalls — "
                "close the browser for clean A/B pacing",
                file=sys.stderr,
            )

        # Step 1: seed pipelines + offline host prebuild when needed.
        if cache_dir is not None and seed_pipelines is not None:
            seed_pipelines_if_needed(cache_dir, seed_pipelines)
        if args.prewarm == "always" and cache_dir is None:
            print(
                "[bench-mac] warning: --prewarm always requires --cache-dir (or HAYT_CACHE_DIR); skipping offline prewarm",
                file=sys.stderr,
            )
        if would_offline_prewarm and cache_dir is not None:
            should_prune = bool(args.prune_stale_cache) or (
                clone_cache_source is not None and "shader inputs changed" in prewarm_reason
            )
            if should_prune:
                pruned = prune_stale_cache_entries(cache_dir)
                if pruned:
                    print(
                        f"[bench-mac] pruned stale cache entries ({len(pruned)}): {', '.join(pruned)}",
                        file=sys.stderr,
                    )
            ok = run_offline_prewarm(
                hayt_cmd=hayt_cmd,
                repo=repo,
                game=game,
                profile=args.profile,
                run_dir=run_dir,
                cache_dir=cache_dir,
                base_env=extra_env,
            )
            if not ok:
                return 1
            markers_db = load_warm_markers(marker_file)
            markers_db["_prewarm"] = {
                "shader_inputs_digest": shader_inputs_digest,
                "updated_utc": utc_now_iso(),
                "repo_sha": repo_sha,
            }
            save_warm_markers(marker_file, markers_db)

        # Recompute warm key after any offline prewarm so newly populated shader dirs are seen.
        warm_key, _warm_key_payload = build_warm_key(
            track_path=track_path,
            console=effective_console,
            rays=rays_eff,
            hayt_metal4=metal4_eff,
            runtime=runtime,
            shader_dirs=cache_shader_dirs(cache_dir),
            shader_inputs_digest=shader_inputs_digest,
        )
        meta_template["cache_policy"]["warm_key"] = warm_key
        if args.warmup == "always":
            need_initial_warmup = args.max_warm_passes > 0
        elif args.warmup == "auto":
            need_initial_warmup = args.max_warm_passes > 0 and warm_key not in markers_db
        else:
            need_initial_warmup = False

        abort_on_gpu_error = not args.no_abort_on_gpu_error
        if args.max_live_gpu_gb > 0:
            max_live_gpu_bytes: int | None = int(args.max_live_gpu_gb * (1024 ** 3))
        else:
            host_ram = get_host_ram_bytes()
            max_live_gpu_bytes = int(host_ram * 0.80) if host_ram else None

        if args.spawn_shot_only and not args.no_spawn_shot:
            spawn_res = run_spawn_visual_check(
                hayt_cmd=hayt_cmd,
                repo=repo,
                game=game,
                profile=args.profile,
                runtime=runtime,
                run_dir=run_dir,
                extra_env=extra_env,
                startup_timeout=args.startup_timeout,
                visual_burst=args.visual_burst,
                visual_burst_stride=args.visual_burst_stride,
                visual_fg=args.visual_fg,
                cache_dir=cache_dir,
            )
            return 0 if spawn_res["ok"] else 1

        # Step 2: dedicated live warmup pass when track marker is absent (or --warmup always).
        warm_passes_done = 0
        if need_initial_warmup:
            warm_passes_done += 1
            warm_dir = run_dir / f"warmup-{warm_passes_done}"
            print(
                f"[bench-mac] running live warmup pass {warm_passes_done}/{args.max_warm_passes} -> {warm_dir}",
                file=sys.stderr,
                flush=True,
            )
            if not args.skip_gpu_mem_check:
                used = wait_for_gpu_memory()
                if used is not None and used >= GPU_MEM_LIMIT_BYTES:
                    mib = used // (1024 * 1024)
                    print(
                        f"error: GPU still holds {mib} MiB before warmup; aborting",
                        file=sys.stderr,
                    )
                    return 1
            _w_fin, w_err = execute_single_pass(
                hayt_cmd=hayt_cmd,
                repo=repo,
                game=game,
                profile=args.profile,
                runtime=runtime,
                mods_dir=mods_dir,
                passes=passes,
                pass_dir=warm_dir,
                extra_env=extra_env,
                meta_template=meta_template,
                startup_timeout=args.startup_timeout,
                pass_timeout=args.pass_timeout,
                pass_label=f"warmup-{warm_passes_done}",
                abort_on_gpu_error=abort_on_gpu_error,
                stall_timeout=args.stall_timeout,
                max_live_gpu_bytes=max_live_gpu_bytes,
                cache_dir=cache_dir,
            )
            if w_err:
                print(
                    f"[bench-mac] error: warmup pass failed/aborted (see {warm_dir}); aborting run",
                    file=sys.stderr,
                )
                return 1

        # Step 3: measured pass with self-healing cold-cache detection & retry.
        finished = False
        had_error = False
        scored: dict[str, Any] | None = None
        while True:
            if not args.skip_gpu_mem_check:
                used = wait_for_gpu_memory()
                if used is not None and used >= GPU_MEM_LIMIT_BYTES:
                    mib = used // (1024 * 1024)
                    print(
                        f"error: GPU still holds {mib} MiB before measured pass; aborting",
                        file=sys.stderr,
                    )
                    return 1

            finished, had_error = execute_single_pass(
                hayt_cmd=hayt_cmd,
                repo=repo,
                game=game,
                profile=args.profile,
                runtime=runtime,
                mods_dir=mods_dir,
                passes=passes,
                pass_dir=run_dir,
                extra_env=extra_env,
                meta_template=meta_template,
                startup_timeout=args.startup_timeout,
                pass_timeout=args.pass_timeout,
                pass_label="measured",
                abort_on_gpu_error=abort_on_gpu_error,
                stall_timeout=args.stall_timeout,
                max_live_gpu_bytes=max_live_gpu_bytes,
                visual_shots=args.visual_shots,
                visual_capture=args.visual_capture,
                visual_burst=max(1, min(16, args.visual_burst)),
                visual_burst_stride=max(1, min(60, args.visual_burst_stride)),
                visual_interval=max(0.0, float(args.visual_interval)),
                visual_fg=args.visual_fg,
                cache_dir=cache_dir,
            )
            scored = run_scorer_json(run_dir)
            cache_info = (scored or {}).get("cache") or {}
            is_warm = bool(cache_info.get("warm"))
            if is_warm or args.warmup == "off" or had_error or not finished:
                break
            if warm_passes_done >= args.max_warm_passes:
                break
            warm_passes_done += 1
            archive_dir = run_dir / f"warmup-cold-{warm_passes_done}"
            reasons = ", ".join(cache_info.get("cold_reasons") or ["unknown"])
            print(
                f"[bench-mac] measured pass was COLD ({reasons}); archiving to {archive_dir} "
                f"and retrying ({warm_passes_done}/{args.max_warm_passes})...",
                file=sys.stderr,
                flush=True,
            )
            archive_run_artifacts(run_dir, archive_dir)

        if SCORER.is_file():
            subprocess.run([sys.executable, str(SCORER), str(run_dir)], check=False)

        spawn_ok = True
        if args.spawn_shot and not args.no_spawn_shot and finished and not had_error:
            if not args.skip_gpu_mem_check:
                used = wait_for_gpu_memory()
                if used is not None and used >= GPU_MEM_LIMIT_BYTES:
                    mib = used // (1024 * 1024)
                    print(
                        f"error: GPU still holds {mib} MiB before spawn shot; aborting",
                        file=sys.stderr,
                    )
                    return 1
            spawn_res = run_spawn_visual_check(
                hayt_cmd=hayt_cmd,
                repo=repo,
                game=game,
                profile=args.profile,
                runtime=runtime,
                run_dir=run_dir,
                extra_env=extra_env,
                startup_timeout=args.startup_timeout,
                visual_burst=args.visual_burst,
                visual_burst_stride=args.visual_burst_stride,
                visual_fg=args.visual_fg,
                cache_dir=cache_dir,
            )
            spawn_ok = bool(spawn_res["ok"])

        cache_info = (scored or {}).get("cache") or {}
        is_warm = bool(cache_info.get("warm"))
        if finished and not had_error and is_warm:
            post_key, post_payload = build_warm_key(
                track_path=track_path,
                console=effective_console,
                rays=rays_eff,
                hayt_metal4=metal4_eff,
                runtime=runtime,
                shader_dirs=cache_shader_dirs(cache_dir),
                shader_inputs_digest=shader_inputs_digest,
            )
            markers_db = load_warm_markers(marker_file)
            markers_db["_prewarm"] = {
                "shader_inputs_digest": shader_inputs_digest,
                "updated_utc": utc_now_iso(),
                "repo_sha": repo_sha,
            }
            markers_db[post_key] = {
                "updated_utc": utc_now_iso(),
                "repo_sha": repo_sha,
                "run_dir": str(run_dir),
                "cache": cache_info,
                "key_payload": post_payload,
            }
            save_warm_markers(marker_file, markers_db)
            print(f"[bench-mac] recorded warm marker: {marker_file} ({post_key})", file=sys.stderr)

        if had_error or not finished or not spawn_ok:
            return 1
        if not is_warm and not args.allow_cold:
            reasons = ", ".join(cache_info.get("cold_reasons") or ["unknown"])
            print(
                f"[bench-mac] COLD_CACHE_ERROR: final measured pass is still cold ({reasons}). "
                "Pass --allow-cold to accept it or increase --max-warm-passes.",
                file=sys.stderr,
            )
            return 2
        print(
            f"[bench-mac] Submit to MetalWatch: ./target/release/hayt bench report {run_dir} --open",
            file=sys.stderr,
        )
        return 0
    finally:
        if cloned_root is not None and not args.keep_cloned_cache:
            shutil.rmtree(cloned_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
