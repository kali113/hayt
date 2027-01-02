#!/bin/sh
# Hermetic unit tests for tools/macos/pgo-build.sh (syntax, status JSON, profile detection, stale check, finish guard).
set -eu

script_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$script_dir/../.." && pwd)"
pgo="$root/tools/macos/pgo-build.sh"

sh -n "$pgo"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-pgo-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

state_dir="$tmp/state"
pgo_tmp="$tmp/tmp-pgo"
search_dir="$tmp/saves"
mkdir -p "$state_dir" "$pgo_tmp/bridge" "$pgo_tmp/native" "$search_dir/container1/hayt/saves"

run_pgo() {
    HAYT_PGO_ROOT="$root" \
    HAYT_PGO_STATE_DIR="$state_dir" \
    HAYT_PGO_TMP_DIR="$pgo_tmp" \
    HAYT_PGO_SEARCH_DIRS="$search_dir" \
        sh "$pgo" "$@"
}

# 1. Idle state when no state.json exists
out_idle="$(run_pgo status --json)"
python3 - "$out_idle" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["state"] == "idle", d
assert isinstance(d["available"], bool), d
assert d["recorded_count"] == 0, d
assert d["recorded_profiles"] == {"guest": False, "bridge": False, "native": False}, d
PY

# 2. Recording state with ONLY native.profraw must stay "recording" (not ready_to_finish)
git_head="$(git -C "$root" rev-parse --short=12 HEAD 2>/dev/null || true)"
ver="$(awk '/^\[workspace\.package\]/{w=1;next}/^\[/{w=0}w && /^[[:space:]]*version[[:space:]]*=/{sub(/^[^"]*"/,"");sub(/".*$/,"");print;exit}' "$root/Cargo.toml")"
now="$(date +%s)"
started=$((now - 10))
cat > "$state_dir/state.json" <<EOF
{
  "phase": "recording",
  "git_head": "$git_head",
  "version": "$ver",
  "started_at": $started,
  "completed_at": 0
}
EOF
printf 'native-bytes' > "$pgo_tmp/native/native.profraw"

out_rec="$(run_pgo status --json)"
python3 - "$out_rec" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["state"] == "recording", f"native-only must stay recording: {d}"
assert d["recorded_profiles"]["native"] is True, d
assert d["recorded_profiles"]["guest"] is False, d
assert d["recorded_count"] == 1, d
PY

# 3. Finish must fail cleanly before rebuilding if guest profile is missing
if err_msg="$(run_pgo finish 2>&1)"; then
    echo "expected finish without guest profraw to fail" >&2
    exit 1
fi
printf '%s' "$err_msg" | grep -q "No play session recording found yet"

# 4. Adding non-empty pgo-guest.profraw transitions to ready_to_finish
printf 'guest-bytes' > "$search_dir/container1/hayt/saves/pgo-guest.profraw"
printf 'bridge-bytes' > "$pgo_tmp/bridge/bridge.profraw"
out_ready="$(run_pgo status --json)"
python3 - "$out_ready" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["state"] == "ready_to_finish", f"expected ready_to_finish: {d}"
assert d["recorded_profiles"] == {"guest": True, "bridge": True, "native": True}, d
assert d["recorded_count"] == 3, d
PY

# 5. Stale state when saved_head or saved_version mismatches current repo
cat > "$state_dir/state.json" <<EOF
{
  "phase": "optimized",
  "git_head": "000000000000",
  "version": "$ver",
  "started_at": $started,
  "completed_at": $now
}
EOF
out_stale="$(run_pgo status --json)"
python3 - "$out_stale" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["state"] == "stale", f"expected stale on head mismatch: {d}"
PY

cat > "$state_dir/state.json" <<EOF
{
  "phase": "optimized",
  "git_head": "$git_head",
  "version": "0.0.1-old",
  "started_at": $started,
  "completed_at": $now
}
EOF
out_stale_ver="$(run_pgo status --json)"
python3 - "$out_stale_ver" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["state"] == "stale", f"expected stale on version mismatch: {d}"
PY

echo "pgo-build.sh tests OK"
