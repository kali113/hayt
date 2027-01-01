#!/usr/bin/env python3
"""Times shader preparation's pipeline creation with and without
MTLDevice.shouldMaximizeConcurrentCompilation, with generated shaders only.

    python3 tools/metal/prewarm-compile/bench.py [--pipelines 600] [--reps 5] [--threads 18]
    python3 tools/metal/prewarm-compile/bench.py --check    # are cold runs really cold?

Builds the Metal bridge twice into a temporary folder: as it is ("new"), and from a copy without the line that
sets the property ("old"). Each run is its own process with an empty HAYT_METAL_CACHE and shaders no run has
compiled before (a random constant in their code). Runs alternate old new new old ... . Needs the Metal
toolchain (`xcrun metal`). Quit other apps first: compiler service CPU and memory are read from all
MTLCompilerService processes. HAYT_METAL_COMPILER_JOBS is passed on to the bridge; other HAYT_* are not.
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LINE = "device.shouldMaximizeConcurrentCompilation = YES;"


def run(*command, **kwargs):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, **kwargs)
    if done.returncode:
        sys.exit(f"failed: {' '.join(map(str, command))}\n{done.stdout}{done.stderr}")
    return done


def build(tmp):
    """The bridge as it is, and from a copy without the one line."""
    old_root = tmp / "old-tree"
    for folder in ("bridge", "tools"):
        shutil.copytree(ROOT / folder, old_root / folder, symlinks=True)
    init = old_root / "bridge/metal/bridge-init.h"
    text = init.read_text()
    if text.count(LINE) != 1:
        sys.exit(f"expected exactly one '{LINE}' in bridge-init.h")
    init.write_text(text.replace(LINE, "(void)0;"))
    bridges = {}
    for arm, tree in (("new", ROOT), ("old", old_root)):
        run("sh", tree / "tools/macos/build-metal-bridge.sh", tmp / arm, "none")
        bridges[arm] = tmp / arm / "arm64-unix/hayt_metal.dylib"
    return bridges


def build_harness(tmp):
    metal = ROOT / "bridge/metal"
    wanted = re.compile(r"^(#define HAYT_BRIDGE_ABI_VERSION |#define ABI |struct (init_args|pipeline_args|"
                        r"vertex_input|archive_stats_args) \{.*\};)")
    types = []
    for name in ("bridge-config.h", "bridge-preamble.h", "bridge-pipelines.h", "bridge-resources.h"):
        lines = iter((metal / name).read_text().splitlines())
        for line in lines:
            if wanted.match(line):
                types.append(line)
            elif line == "struct graphics_args {":
                types.append(line)
                for line in lines:
                    types.append(line)
                    if line == "};":
                        break
    (tmp / "bench-types.h").write_text("\n".join(types) + "\n")
    run("/usr/bin/clang", "-arch", "arm64", "-O2", "-fobjc-arc", "-Wall", "-Werror", "-I", tmp,
        ROOT / "tools/metal/prewarm-compile/harness.m", "-framework", "Foundation", "-framework", "Metal",
        "-o", tmp / "harness")
    return tmp / "harness"


def body(rng, seed, statements):
    """Arithmetic on x, y, z, w that the compiler cannot fold; `seed` makes the code one of a kind."""
    out = []
    names = "xyzw"
    for i in range(statements):
        a, b, c = rng.sample(names, 3)
        k = rng.uniform(0.5, 1.5)
        out.append(rng.choice((
            f"{a} = fma({b}, {c}, {a}) * {k:.6f}f;",
            f"{a} += sin({b} * {k:.6f}f) * sqrt(fabs({c}) + 1.0f);",
            f"{a} = select({b}, {c}, {a} > {k:.6f}f) + {b} / (fabs({c}) + {k:.6f}f);",
            f"{a} = fract({a} * {b} + exp(-fabs({c}))) + {k:.6f}f;",
            f"if ({a} > {b}) {{ {c} += {a} * {k:.6f}f; }} else {{ {c} -= {b}; }}",
        )))
        if i % 16 == 7:
            out.append(f"for (uint i{i} = 0; i{i} < n; i{i}++) {{ {a} += data[(uint(fabs({b})) + i{i}) & 1023] * {c}; }}")
    out.append(f"x += float({seed}u ^ n) * 1e-9f;")
    return "\n    ".join(out)


def source(kind, index, seed):
    # The shape (length and operations) depends on the index alone, so every run compiles the same work.
    rng = random.Random(f"{kind}-{index}")
    statements = rng.choice((48, 96, 96, 192, 192, 384))
    code = body(rng, seed, statements)
    head = "#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 p [[position]]; float4 c; };\n"
    if kind == "cs":
        return head + f"""kernel void bench_main(device float *data [[buffer(0)]], uint id [[thread_position_in_grid]]) {{
    uint n = id & 7;
    float x = data[id & 1023], y = data[(id + 1) & 1023], z = data[(id + 2) & 1023], w = data[(id + 3) & 1023];
    {code}
    data[id & 1023] = x + y + z + w;
}}
"""
    if kind == "vs":
        return head + f"""vertex V bench_main(const device float *data [[buffer(0)]], uint id [[vertex_id]]) {{
    uint n = id & 3;
    float x = data[id & 1023], y = data[(id + 1) & 1023], z = data[(id + 2) & 1023], w = data[(id + 3) & 1023];
    {code}
    return V {{float4(x, y, z, 1.0f), float4(w, z, y, x)}};
}}
"""
    return head + f"""fragment float4 bench_main(V in [[stage_in]], const device float *data [[buffer(0)]]) {{
    uint n = uint(fabs(in.p.x)) & 3;
    float x = in.c.x, y = in.c.y, z = in.c.z, w = in.c.w;
    {code}
    return float4(x, y, z, w);
}}
"""


def payloads(folder, pipelines, seed):
    """One HAIR payload per stage, the envelope the bridge takes: magic, three lengths, entry, reflection, MTLB."""
    folder.mkdir()
    compute = pipelines // 2
    wanted = [("cs", i) for i in range(compute)]
    wanted += [(kind, i) for i in range(pipelines - compute) for kind in ("vs", "fs")]

    def one(item):
        kind, index = item
        src, lib = folder / f"{kind}-{index}.metal", folder / f"{kind}-{index}.metallib"
        src.write_text(source(kind, index, seed))
        run("xcrun", "metal", "-std=metal3.1", "-mmacosx-version-min=15.0", "-o", lib, src)
        entry = b"bench_main"
        reflection = b'{"tg_size":[64,1,1]}' if kind == "cs" else b"{}"
        mtlb = lib.read_bytes()
        (folder / f"{kind}-{index}.hair").write_bytes(
            b"HAIR" + struct.pack("<III", len(entry), len(reflection), len(mtlb)) + entry + reflection + mtlb)
        src.unlink()
        lib.unlink()

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(one, wanted))


def services():
    """{pid: (CPU seconds, resident MB)} of every MTLCompilerService."""
    found = {}
    for line in run("/bin/ps", "-axo", "pid=,time=,rss=,comm=").stdout.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4 and fields[3].endswith("MTLCompilerService"):
            seconds = 0.0
            for part in fields[1].split(":"):
                seconds = seconds * 60 + float(part)
            found[int(fields[0])] = (seconds, int(fields[2]) / 1024)
    return found


def swap_mb():
    return float(re.search(r"used = ([\d.]+)M", run("/usr/sbin/sysctl", "vm.swapusage").stdout).group(1))


def measure(harness, bridge, folder, cache, pipelines, threads):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HAYT_", "MTL_")) or k == "HAYT_METAL_COMPILER_JOBS"}
    env["HAYT_METAL_CACHE"] = str(cache)
    cache.mkdir()
    start = services()
    last = {pid: cpu for pid, (cpu, _) in start.items()}
    peak = {"mb": 0.0, "count": 0}
    stop = threading.Event()

    def watch():
        while True:
            now = services()
            for pid, (cpu, _) in now.items():
                last[pid] = max(cpu, last.get(pid, 0.0))
            peak["mb"] = max(peak["mb"], sum(mb for _, mb in now.values()))
            peak["count"] = max(peak["count"], len(now))
            if stop.wait(0.2):
                return

    watcher = threading.Thread(target=watch)
    swapped = swap_mb()
    watcher.start()
    try:
        done = subprocess.run([str(harness), str(bridge), str(folder), str(pipelines), str(threads)],
                              capture_output=True, text=True, env=env)
    finally:
        stop.set()
        watcher.join()
    if done.returncode:
        sys.exit(f"harness failed ({done.returncode})\n{done.stdout}{done.stderr}")
    result = json.loads(done.stdout.splitlines()[-1])
    result["jobs_line"] = next((l for l in done.stderr.splitlines() if "compiler XPC jobs" in l), "")
    result["service_cpu_s"] = sum(cpu - start.get(pid, (0.0, 0))[0] for pid, cpu in last.items())
    result["service_peak_mb"] = peak["mb"]
    result["services"] = peak["count"]
    result["swap_mb"] = swap_mb() - swapped
    result["per_s"] = result["made"] / result["wall_s"]
    return result


def show(label, r):
    print(f"{label:<12} wall {r['wall_s']:7.2f} s  {r['per_s']:6.1f}/s  summed build {r['build_s']:7.1f} s  "
          f"CPU self {r['self_cpu_s']:.1f} + service {r['service_cpu_s']:.1f} s  "
          f"service peak {r['service_peak_mb']:.0f} MB x{r['services']}  self {r['self_rss_mb']:.0f} MB  "
          f"swap {r['swap_mb']:+.0f} MB  Metal tasks {r['tasks']}  mtl4={r['mtl4']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipelines", type=int, default=600, help="half compute, half render (default 600)")
    parser.add_argument("--reps", type=int, default=5, help="runs of each arm (default 5)")
    parser.add_argument("--threads", default=str(os.cpu_count()),
                        help="comma list; preparation uses one per core (default)")
    parser.add_argument("--check", action="store_true", help="same shaders twice, then new ones")
    args = parser.parse_args()
    counts = [int(t) for t in args.threads.split(",")]
    base = random.SystemRandom().randrange(1 << 30)
    with tempfile.TemporaryDirectory(prefix="hayt-prewarm-bench.") as name:
        tmp = Path(name).resolve()
        print("building both bridges and the harness", file=sys.stderr)
        bridges = build(tmp)
        harness = build_harness(tmp)
        if args.check:
            plan = [("first", "new", counts[0], 0), ("same again", "new", counts[0], 0), ("fresh", "new", counts[0], 1)]
        else:
            plan = []
            for threads in counts:
                for rep in range(args.reps):
                    for arm in (("old", "new") if rep % 2 == 0 else ("new", "old")):
                        plan.append((f"{arm} t{threads}", arm, threads, len(plan)))
        # All offline compiles first, so that none of them runs beside a timed process.
        sets = sorted({p[3] for p in plan})
        print(f"generating {len(sets)} shader sets of {args.pipelines} pipelines", file=sys.stderr)
        for s in sets:
            payloads(tmp / f"set{s}", args.pipelines, (base + s) % (1 << 32))
        time.sleep(0 if args.check else 10)
        results = {}
        jobs_line = ""
        for number, (label, arm, threads, s) in enumerate(plan):
            r = measure(harness, bridges[arm], tmp / f"set{s}", tmp / f"cache{number}", args.pipelines, threads)
            jobs_line = r["jobs_line"]
            show(label, r)
            results.setdefault(label, []).append(r)
        print(jobs_line)
        if args.check:
            ratio = results["same again"][0]["build_s"] / results["first"][0]["build_s"]
            cold = results["fresh"][0]["build_s"] / results["first"][0]["build_s"]
            print(f"summed build time against the first run: same shaders {ratio:.2f}x, new shaders {cold:.2f}x")
            print("new shaders should cost about 1x. Same shaders far below 1x: a system cache answers repeats, which "
                  "the per-run constant avoids; about 1x: none answered")
            return
        for threads in counts:
            old, new = results[f"old t{threads}"], results[f"new t{threads}"]
            for key in ("wall_s", "per_s", "service_cpu_s", "service_peak_mb", "swap_mb"):
                o, n = (statistics.median(r[key] for r in runs) for runs in (old, new))
                spread = "  ".join(f"{arm} {min(r[key] for r in runs):.1f}..{max(r[key] for r in runs):.1f}"
                                   for arm, runs in (("old", old), ("new", new)))
                change = f"{(n / o - 1) * 100:+.1f}%" if o else "n/a"
                print(f"t{threads} median {key:<16} old {o:9.2f}  new {n:9.2f}  {change:>7}  ({spread})")


if __name__ == "__main__":
    main()
