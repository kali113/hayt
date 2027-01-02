#!/bin/sh
# Every `HAYT_*` variable the Metal bridge reads is either an on/off switch, read so that `=0` is off, or listed here
# with what it holds. The run resolver exports every setting, so a switch that only asks whether it is set is on in
# every run that has `=0`. A new variable fails this until it is one or the other.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

python3 -I - "$root" "$tmp/check.c" <<'PY'
import pathlib, re, sys

# Not on/off: a number, a path, a name or more than two values. Each has its own parser.
VALUED = """
ARM64_TRANSLATOR CACHE_DIR COMPUTE_AT FRAME_AT DISCORD_CLIENT_ID DRAIN_GPU DUALSENSE_USB_DETAIL
DUALSENSE_LIGHT EXCHANGE_DXIL FG_MULTIPLIER FG_PACING FIDELITYFX_METALFX FPS_CAP FRAME_BUDGET FRAME_DIR FRAME_RATE FSR4 FSR4_MODE
HDR_PAPER_WHITE HDR_SHADOWS HELD_LIMIT_MIB KEYMAP LEAN_SHADERS METAL_ARCHIVE_SHARD_MB METAL_AS_HEAP_MB
METAL_BUDGET_GB METAL_BUF_HEAP_MB METAL_CACHE METAL_CAPTURE METAL_COMPILER_JOBS METAL_CONCURRENT_PIPES
METAL_CONCURRENT_RUN METAL_CONTENTION_RELIEF METAL_DIRECT_INDIRECT_COMPUTE METAL_DRAWABLE METAL_FRAME_LEVELS
METAL_FRAME_SHOTS METAL_FRAME_SHOTS_AT METAL_FWD_PROGRESS METAL_GPU_TIMES METAL_GPU_TIMES_ROWS METAL_GRID_LAYERS METAL_HITCH_MS
METAL_HUD_SCALE METAL_ICB_DRAWS METAL_KEEP_HEAPS METAL_MESH_N00 METAL_PRESENT_FILTER METAL_RAY_START
METAL_RESIDENCY_KEEP METAL_SERIAL_COMPUTE METAL_TEX_HEAP_MB METALFX_CALM METALFX_FG METALFX_FG_FLOW_DIV
METALFX_FG_MV_SCALE METALFX_FG_ON_STEP METALFX_FG_REVERSE_Z METALFX_FG_SETTLE METALFX_FG_SETTLE_UNSPLIT
METALFX_FG_SHADOWS METALFX_FG_SPACING METALFX_FG_UI_SPLIT METALFX_JITTER_SIGN METALFX_MV_SIGN METALFX_PREWARM
METALFX_RIM METALFX_SHARPNESS METALFX_SOFT_LIGHT METALFX_TEMPORAL_CLAMP METALFX_TEMPORAL_CLAMP METALFX_UNCOVERED MTL4_BLIT_COALESCE MTL4_RT_LANE MTL4_RT_M3
MTL4_SLOW_MS MTL4_TEST_QUEUE_REPLACE MTL4_WAIT_SECS PREWARM REDSTONE_NEURAL REDSTONE_NEURAL_SPEC REDSTONE_ROOT
RES_REMOVE_LONG_MS RES_REMOVE_SLICE SCENE_CAPTURE_AT SCENE_CAPTURE_DIR TRACKPAD_BEHAVIOR VISUAL_SHOT_DIR VISUAL_SHOT_TRIGGER WIRE_OVERLAY_DARK
WIRE_OVERLAY_KNEE
""".split()
# Read as text first and then asked `hayt_value_off`, in the file named.
BY_VALUE = {"METAL_MTL4_COMPILER": "mtl4-pipeline.h"}
# Handed to a function that compares with "1"; those functions have tests of their own.
VALUED += "DUALSENSE_EARLY_BRAKE DUALSENSE_BRAKE_RETRY METAL_RT_INDEX_BATCH".split()
# A number, and opt-ins of the M1/M2 path and the ray lanes that compare with "1" where they are read.
VALUED += "M4_RT_SIDE METAL_MESH_PULL_AHEAD METAL_MESH_PULL_MB METAL_PULL_ONE_ENC MTL4_RT_M3_LEAN".split()
VALUED = {"HAYT_" + k for k in VALUED}
BY_VALUE = {"HAYT_" + k: f for k, f in BY_VALUE.items()}

bridge = pathlib.Path(sys.argv[1]) / "bridge" / "metal"
reads = {}  # name -> {(how, file)}
for path in sorted(bridge.iterdir()):
    if path.suffix not in (".h", ".m", ".mm", ".c", ".cpp") or path.name.startswith("test-"):
        continue
    text = re.sub(r"//.*", "", path.read_text(errors="replace"))
    for how, name in re.findall(r'\b(getenv|hayt_env_is_1|hayt_env_on|hayt_env_unless_off|hayt_cfg_parse_fps_env|capture_frame_number)\(\s*"(HAYT_\w+)"', text):
        reads.setdefault(name, set()).add((how, path.name))

# These two are on or off where set and fall back to the chip where not.
TRI = {"HAYT_METAL_NATIVE_LOD_BIAS", "HAYT_METAL_AMBIENT_OCCLUSION_UNROLL"}
wrong, rows = [], []
for name, how in sorted(reads.items()):
    kinds = {h for h, _ in how}
    helpers = kinds & {"hayt_env_is_1", "hayt_env_on", "hayt_env_unless_off"}
    if name in BY_VALUE:
        if "hayt_value_off" not in (bridge / BY_VALUE[name]).read_text():
            wrong.append(f"{name}: {BY_VALUE[name]} does not ask hayt_value_off")
    elif len(helpers) > 1:
        wrong.append(f"{name}: one reader has it off unless asked for, another on unless turned off")
    elif kinds - helpers and name not in VALUED and not (helpers and name in TRI):
        wrong.append(f"{name}: read by {sorted(how)}; use env-switch.h, or list what it holds")
    elif helpers:
        rows.append((name, min(helpers)))
wrong += [f"{name}: listed and no longer read" for name in sorted((VALUED | set(BY_VALUE)) - set(reads))]
if wrong:
    sys.exit("env-switches:\n" + "\n".join(wrong))

rows = [f'    {{"{n}", {h}, {int(h == "hayt_env_unless_off")}}},' for n, h in rows]
pathlib.Path(sys.argv[2]).write_text("""#include <stdio.h>
#include "env-switch.h"
static const struct { const char *name; int (*read)(const char *); int unset; } switches[] = {
""" + "\n".join(rows) + """
};
int main(void)
{
    static const char *off[] = {"0", "", "off", "false", "OFF"};
    int bad = 0, n = sizeof switches / sizeof *switches;
    for (int i = 0; i < n; i++) {
        const char *name = switches[i].name;
        unsetenv(name);
        if (switches[i].read(name) != switches[i].unset) bad++, printf("%s: unset\\n", name);
        for (unsigned k = 0; k < sizeof off / sizeof *off; k++) {
            setenv(name, off[k], 1);
            if (switches[i].read(name) != 0) bad++, printf("%s=%s is on\\n", name, off[k]);
        }
        setenv(name, "1", 1);
        if (switches[i].read(name) != 1) bad++, printf("%s=1 is off\\n", name);
    }
    printf("env-switches: %d switches, %d wrong\\n", n, bad);
    return bad != 0;
}
""")
PY
/usr/bin/clang -Wall -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
