#!/bin/sh
# The console instruction probes (`emit::semantics_tests`) as Direct-AIR on the Mac's GPU, twice: with the
# exact float switches a title gets on Apple family 10, and with none. The probes' denormal inputs check the
# AGX rule those switches rest on.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-semantics.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal "$ROOT/tools/tests/semantics-metal.m" -o "$TMP/run"
cd "$ROOT"
if ! /usr/sbin/system_profiler SPDisplaysDataType 2>/dev/null | grep -q "Chipset Model: Apple"; then
    echo "semantics-metal: SKIPPED, NOT CHECKED: no Apple GPU here (virtual or headless Mac)"
    exit 0
fi
export HAYT_SEMANTICS_RUNNER="$TMP/run"
cargo test -p hayt-shader --locked --lib emit::semantics_tests "$@"
HAYT_SEMANTICS_PLAIN=1 cargo test -p hayt-shader --locked --lib emit::semantics_tests "$@"
