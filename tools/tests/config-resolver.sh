#!/bin/sh
# End-to-end Tier 3 verification of `hayt config` and `hayt doctor`.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

CLI_BIN="${CLI_BIN:-$REPO/target/debug/hayt}"
if [ ! -x "$CLI_BIN" ]; then
    CARGO_INCREMENTAL=0 cargo build -p hayt-cli
fi

# 1. List all 12 declarative profiles.
profiles=$("$CLI_BIN" config profiles)
for p in default 16gb-safe max-fps-720p max-fps-1080p performance-1080p-rt series-s-1080p-rt seriesx-1440p-rt seriesx-1440p-high-rt seriesx-1440p-pro-rt seriesx-4k-rt seriesx-4k-pro-rt bench-seriesx-1440p-nofg; do
    printf '%s\n' "$profiles" | grep -qx "$p" || { echo "missing profile: $p" >&2; exit 1; }
done

# 1b. Fanless MacBook Air default profile (16 GB & 32 GB) thermal-steady verification.
json_air16=$("$CLI_BIN" config --effective --profile default --host gpu=apple10,ram=16,macos=27,runtime=mast,fsr4=1,redstone=1,fanless=1 --format json)
python3 - "$json_air16" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
v = data["env"]
assert v.get("HAYT_OUTPUT") == "1280x720", v.get("HAYT_OUTPUT")
assert v.get("HAYT_UPSCALER_MODE") == "performance", v.get("HAYT_UPSCALER_MODE")
assert v.get("HAYT_FRAME_RATE") == "20", v.get("HAYT_FRAME_RATE")
assert v.get("HAYT_REDSTONE_NEURAL") == "3", v.get("HAYT_REDSTONE_NEURAL")
assert v.get("HAYT_FRAME_BUDGET", "") == "", v.get("HAYT_FRAME_BUDGET")
assert not data.get("fallbacks"), data.get("fallbacks")
PY
json_air32=$("$CLI_BIN" config --effective --profile default --host gpu=apple10,ram=32,macos=27,runtime=mast,fsr4=1,redstone=1,fanless=1 --format json)
python3 - "$json_air32" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
v = data["env"]
assert v.get("HAYT_RAYS") == "1", v.get("HAYT_RAYS")
assert v.get("HAYT_UPSCALER_MODE") == "performance", v.get("HAYT_UPSCALER_MODE")
assert v.get("HAYT_FRAME_RATE") == "20", v.get("HAYT_FRAME_RATE")
assert v.get("HAYT_REDSTONE_NEURAL") == "3", v.get("HAYT_REDSTONE_NEURAL")
assert not data.get("fallbacks"), data.get("fallbacks")
PY

# 2. Apple 7 / 16 GB safety clamp & macOS 26 fallback JSON verification.
json_a7=$("$CLI_BIN" config --effective --profile 16gb-safe --host gpu=apple7,ram=16,macos=15,runtime=crossarch,fsr4=0 --format json)
python3 - "$json_a7" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert "effective_hash" in data and len(data["effective_hash"]) == 8
assert "intent_hash" in data and len(data["intent_hash"]) == 8
assert data["manifest"].startswith("hayt-run: ")
v = data["env"]
assert v.get("HAYT_RAYS") == "0", f"expected HAYT_RAYS=0 on 16gb-safe, got {v.get('HAYT_RAYS')}"
assert v.get("HAYT_METALFX_FG") == "0", f"expected FG=0 on macOS 15, got {v.get('HAYT_METALFX_FG')}"
assert v.get("HAYT_AGX_FAST_VALU") == "0", f"expected AGX_FAST_VALU=0 on apple7, got {v.get('HAYT_AGX_FAST_VALU')}"
assert v.get("HAYT_DSTORAGE_MEMCACHE") == "0", f"expected MEMCACHE=0 on 16GB, got {v.get('HAYT_DSTORAGE_MEMCACHE')}"
assert v.get("HAYT_DSTORAGE_MEMCACHE_ZLIB") == "0", f"expected MEMCACHE_ZLIB=0 on 16GB, got {v.get('HAYT_DSTORAGE_MEMCACHE_ZLIB')}"
assert v.get("HAYT_DSTORAGE_MEMCACHE_MB") == "0", f"expected 0MB memcache on 16GB, got {v.get('HAYT_DSTORAGE_MEMCACHE_MB')}"
assert v.get("HAYT_DSTORAGE_MEMCACHE_ZLIB_MB") == "0", f"expected 0MB zlib memcache on 16GB, got {v.get('HAYT_DSTORAGE_MEMCACHE_ZLIB_MB')}"
mem = data.get("memory_estimate")
assert isinstance(mem, dict), f"missing memory_estimate: {data}"
for key in ("low_mb", "high_mb", "overflow_mb", "working_set_mb", "effective_budget_mb", "host_ram_mb", "status", "headline", "advice", "breakdown"):
    assert key in mem, f"missing memory_estimate.{key}: {mem}"
assert mem["low_mb"] <= mem["high_mb"] and mem["working_set_mb"] > 0
assert mem["status"] in ("comfortable", "tight", "risky", "exceeds"), mem["status"]
assert isinstance(mem["breakdown"], list) and len(mem["breakdown"]) >= 2
PY
json_m26=$("$CLI_BIN" config --effective --profile 16gb-safe --host gpu=apple7,ram=16,macos=26,runtime=crossarch,fsr4=0 --format json)
python3 - "$json_m26" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert any(fb.get("key") == "HAYT_METAL_MTL4_COMPILER" for fb in data.get("fallbacks", [])), data.get("fallbacks")
PY

# 3. Apple 9 / 64 GB / macOS 27 Series X 1440p RT & Pro RT env format.
env_a9=$("$CLI_BIN" config --effective --profile seriesx-1440p-rt --host gpu=apple9,ram=64,macos=27,runtime=crossarch,fsr4=1 --format env)
printf '%s\n' "$env_a9" | grep -q "HAYT_OUTPUT='2560x1440'"
printf '%s\n' "$env_a9" | grep -q "HAYT_METALFX_FG_SETTLE='1'"
for pro in seriesx-1440p-pro-rt seriesx-4k-pro-rt; do
    env_pro=$("$CLI_BIN" config --effective --profile "$pro" --host gpu=apple9,ram=64,macos=27,runtime=mast,fsr4=0 --format env)
    printf '%s\n' "$env_pro" | grep -q "HAYT_PRO_LOOK='1'"
    printf '%s\n' "$env_pro" | grep -q "HAYT_FULL_REFLECTIONS='1'"
    env_pro_off=$(HAYT_FULL_REFLECTIONS=0 "$CLI_BIN" config --effective --profile "$pro" --host gpu=apple9,ram=64,macos=27,runtime=mast,fsr4=0 --format env)
    printf '%s\n' "$env_pro_off" | grep -q "HAYT_PRO_LOOK='1'"
    printf '%s\n' "$env_pro_off" | grep -q "HAYT_FULL_REFLECTIONS='0'"
done

# 4. TOML format.
"$CLI_BIN" config --effective --profile default --format toml >/dev/null

# 4b. Hardware-adaptive `default` profile across GPU families, chip tiers, RAM, and cooling.
python3 - "$CLI_BIN" <<'PY'
import json, subprocess, sys
cli = sys.argv[1]
cases = [
    ("gpu=apple7,ram=32,macos=27,runtime=mast,tier=max,fanless=0", "series-s", "1920x1080", "0", "0", "max", False, "0.3", "0.3", "0.5"),
    ("gpu=apple10,ram=16,macos=27,runtime=mast,tier=base,fanless=1", "series-s", "1280x720", "0", "0", "base", True, "0.3", "0.3", "0.5"),
    ("gpu=apple10,ram=16,macos=27,runtime=mast,tier=base,fanless=0", "series-s", "1920x1080", "0", "0", "base", False, "0.4", "0.4", "0.6"),
    ("gpu=apple9,ram=24,macos=27,runtime=mast,tier=base,fanless=1", "series-s", "1280x720", "0", "0", "base", True, "0.4", "0.4", "0.6"),
    ("gpu=apple10,ram=24,macos=27,runtime=mast,tier=base,fanless=1", "series-s", "1280x720", "1", "0", "base", True, "0.5", "0.5", "0.7"),
    ("gpu=apple10,ram=24,macos=27,runtime=mast,tier=base,fanless=0", "series-s", "1920x1080", "1", "0", "base", False, "0.5", "0.5", "0.7"),
    ("gpu=apple9,ram=24,macos=27,runtime=mast,tier=pro,fanless=0", "series-s", "1920x1080", "1", "0", "pro", False, "0.5", "0.5", "0.7"),
    ("gpu=apple10,ram=24,macos=27,runtime=mast,tier=pro,fanless=0", "series-x", "1920x1080", "1", "1", "pro", False, "0.5", "0.5", "0.7"),
    ("gpu=apple9,ram=64,macos=27,runtime=mast,tier=max,fanless=0", "series-x", "2560x1440", "1", "1", "max", False, "1.0", "1.0", "1.0"),
]
for host, exp_console, exp_out, exp_rays, exp_v4k, exp_tier, exp_fanless, exp_crowd, exp_traffic, exp_draw in cases:
    raw = subprocess.check_output(
        [cli, "config", "--effective", "--profile", "default", "--host", host, "--format", "json"],
        text=True,
    )
    data = json.loads(raw)
    v = data["env"]
    h = data["host"]
    assert h.get("chip_tier") == exp_tier, f"{host}: expected tier={exp_tier}, got {h}"
    assert h.get("fanless") is exp_fanless, f"{host}: expected fanless={exp_fanless}, got {h}"
    assert v.get("HAYT_CONSOLE") == exp_console, f"{host}: expected console={exp_console}, got {v.get('HAYT_CONSOLE')}"
    assert v.get("HAYT_OUTPUT") == exp_out, f"{host}: expected output={exp_out}, got {v.get('HAYT_OUTPUT')}"
    assert v.get("HAYT_RAYS") == exp_rays, f"{host}: expected rays={exp_rays}, got {v.get('HAYT_RAYS')}"
    assert v.get("HAYT_VIRTUAL_4K_UI") == exp_v4k, f"{host}: expected v4k={exp_v4k}, got {v.get('HAYT_VIRTUAL_4K_UI')}"
    assert v.get("HAYT_CROWD_DENSITY") == exp_crowd, f"{host}: expected crowd={exp_crowd}, got {v.get('HAYT_CROWD_DENSITY')}"
    assert v.get("HAYT_TRAFFIC_DENSITY") == exp_traffic, f"{host}: expected traffic={exp_traffic}, got {v.get('HAYT_TRAFFIC_DENSITY')}"
    assert v.get("HAYT_DRAW_SCALE") == exp_draw, f"{host}: expected draw={exp_draw}, got {v.get('HAYT_DRAW_SCALE')}"
PY

# 5. --strict rejects typo with Levenshtein suggestion.
if err=$(HAYT_OUTPUTT=1920x1080 "$CLI_BIN" config --effective --strict 2>&1); then
    echo "expected --strict to fail on HAYT_OUTPUTT" >&2
    exit 1
fi
printf '%s\n' "$err" | grep -q 'HAYT_OUTPUT' || { echo "missing HAYT_OUTPUT suggestion in: $err" >&2; exit 1; }

# 6. --allow-var permits explicit opt-in under --strict.
HAYT_EXPERIMENTAL_FOO=1 "$CLI_BIN" config --effective --strict --allow-var HAYT_EXPERIMENTAL_FOO --format env | grep -q "HAYT_EXPERIMENTAL_FOO='1'"

# 7. `hayt doctor --json` produces valid JSON.
doc_json=$("$CLI_BIN" doctor --json)
python3 - "$doc_json" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
for key in ("host", "gpu_family", "ram_gb", "arm64_wine", "mast_version", "mast_needs_upgrade", "fsr4_installed", "redstone_installed", "low_power_mode", "chromium_gpu_helpers"):
    assert key in d, f"missing doctor key {key}: {d}"
assert isinstance(d["redstone_installed"], bool), f"expected bool redstone_installed: {d}"
assert isinstance(d["mast_needs_upgrade"], bool), f"expected bool mast_needs_upgrade: {d}"
PY

# 8. Fast Safe Mode (`--safe`) preserves shader_hash and reverts soaking defaults.
norm_a9=$("$CLI_BIN" config --effective --profile seriesx-1440p-rt --host gpu=apple9,ram=64,macos=27,runtime=mast,fsr4=1,redstone=1 --format json)
safe_a9=$("$CLI_BIN" config --effective --profile seriesx-1440p-rt --host gpu=apple9,ram=64,macos=27,runtime=mast,fsr4=1,redstone=1 --safe --format json)
python3 - "$norm_a9" "$safe_a9" <<'PY'
import json, sys
n = json.loads(sys.argv[1])
s = json.loads(sys.argv[2])
assert n["shader_hash"] == s["shader_hash"], f"Fast --safe changed shader_hash: {n['shader_hash']} vs {s['shader_hash']}"
assert s["safe_mode"] == "fast", s.get("safe_mode")
assert s["env"].get("HAYT_METAL_CANONICAL_SPANS") == "0"
assert s["env"].get("HAYT_METAL_LAZY_RESIDENCY") == "0"
assert s["env"].get("HAYT_METALFX_FG") == "0"
PY

# 9. `hayt diagnose --json`, `--symptom water`, `--issue`, `workaround`, and confirmed `cache reset`.
DIAG_TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-diag-test.XXXXXX")"
trap 'rm -rf "$DIAG_TMP"' EXIT

cat >"$DIAG_TMP/redstone.log" <<'EOF'
hayt-run: profile=default intent=11111111 effective=22222222 | host=apple9/64g/macos27/arm64-mast
hayt_metal: Redstone FG failed to initialize (unsupported size)
EOF
diag_rs=$("$CLI_BIN" diagnose "$DIAG_TMP/redstone.log" --host gpu=apple9,ram=64,macos=27,runtime=mast,redstone=1 --json)
python3 - "$diag_rs" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["confidence"] == "pinpointed", d
assert d["candidates"][0]["id"] == "redstone-to-metalfx", d["candidates"][0]
assert d["candidates"][0]["env_overrides"].get("HAYT_METALFX_FG") == "1"
PY

cat >"$DIAG_TMP/cache.log" <<'EOF'
hayt-run: profile=default intent=11111111 effective=22222222 | host=apple10/16g/macos27/arm64-mast
hayt_metal: MTLBinaryArchive load failed: corrupt binary archive
EOF
diag_cache=$("$CLI_BIN" diagnose "$DIAG_TMP/cache.log" --host gpu=apple10,ram=16,macos=27,runtime=mast --json)
python3 - "$diag_cache" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["confidence"] == "pinpointed", d
c0 = d["candidates"][0]
assert c0["id"] == "bypass-cache" and c0["cache_bypass"] is True and c0["requires_confirmation"] is True, c0
assert "Are you sure" in (c0.get("confirmation_prompt") or ""), c0
PY

diag_water=$("$CLI_BIN" diagnose "$DIAG_TMP/redstone.log" --host gpu=apple7,ram=16,macos=27,runtime=mast --symptom water --json)
python3 - "$diag_water" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert any(c["env_overrides"].get("HAYT_METAL_CANONICAL_SPANS") == "0" for c in d["candidates"]), d["candidates"]
PY

# Hermetic workaround add -> list --json -> config apply -> remove
WA_FILE="$DIAG_TMP/workarounds.toml"
HAYT_WORKAROUNDS_FILE="$WA_FILE" "$CLI_BIN" workaround add HAYT_METAL_CANONICAL_SPANS=0 --reason "water test" >/dev/null
wa_json=$(HAYT_WORKAROUNDS_FILE="$WA_FILE" "$CLI_BIN" workaround list --json)
python3 - "$wa_json" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert len(d["workarounds"]) == 1 and d["workarounds"][0]["key"] == "HAYT_METAL_CANONICAL_SPANS", d
PY
wa_cfg=$(HAYT_WORKAROUNDS_FILE="$WA_FILE" "$CLI_BIN" config --effective --host gpu=apple9,ram=64,macos=27,runtime=mast --format json)
python3 - "$wa_cfg" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["env"].get("HAYT_METAL_CANONICAL_SPANS") == "0", d["env"].get("HAYT_METAL_CANONICAL_SPANS")
assert d["sources"].get("HAYT_METAL_CANONICAL_SPANS", "").startswith("workaround:"), d["sources"]
PY
HAYT_WORKAROUNDS_FILE="$WA_FILE" "$CLI_BIN" workaround remove HAYT_METAL_CANONICAL_SPANS >/dev/null

# Confirmed cache reset: refuses non-interactively without --yes, succeeds with --yes and preserves saves
mkdir -p "$DIAG_TMP/cache/shaders/b1" "$DIAG_TMP/cache/pipelines" "$DIAG_TMP/cache/saves"
printf 'x' >"$DIAG_TMP/cache/shaders/b1/a.air"
printf 'y' >"$DIAG_TMP/cache/pipelines/p.bin"
printf 'save' >"$DIAG_TMP/cache/saves/slot0.sav"
if "$CLI_BIN" cache reset --dir "$DIAG_TMP/cache" </dev/null >/dev/null 2>&1; then
    echo "expected cache reset without --yes to refuse non-interactively" >&2
    exit 1
fi
test -f "$DIAG_TMP/cache/shaders/b1/a.air"
"$CLI_BIN" cache reset --dir "$DIAG_TMP/cache" --yes >/dev/null
test ! -d "$DIAG_TMP/cache/shaders"
test ! -d "$DIAG_TMP/cache/pipelines"
test -f "$DIAG_TMP/cache/saves/slot0.sav"

echo "config-resolver: PASS (12 profiles, fanless Air defaults, Apple 7/9 clamps, Pro RT auto-follow, JSON/TOML/env, --strict, --allow-var, doctor --json, safe mode, diagnose, workarounds, confirmed cache reset)"
