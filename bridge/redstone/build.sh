#!/bin/sh
# Validate a converted local AMD Redstone folder (or check converter readiness).
#   sh bridge/redstone/build.sh --check [FOLDER]
#   sh bridge/redstone/build.sh [FOLDER] [OUT.o]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
default_root="$HOME/Library/Application Support/Hayt/redstone"

check=0
if [ "${1:-}" = "--check" ]; then
    check=1
    shift
fi

folder="${1:-${HAYT_REDSTONE_ROOT:-$default_root}}"
out="${2:-}"

python3 -E -s -B - "$here" "$folder" <<'PY'
import sys
from pathlib import Path

here = Path(sys.argv[1])
folder = Path(sys.argv[2])
sys.path.insert(0, str(here))
import setup as rs

if not rs.moeglich():
    print("redstone: converter files missing in bridge/redstone", file=sys.stderr)
    sys.exit(1)
if not folder.is_dir():
    print(f"redstone: folder not installed: {folder}", file=sys.stderr)
    sys.exit(1)
state = rs.pruefen(folder)
if state != "gut":
    print(f"redstone: folder check failed ({state}): {folder}", file=sys.stderr)
    sys.exit(1)
if not rs.bereit(folder):
    print(f"redstone: folder is not GPU-verified yet: {folder}", file=sys.stderr)
    sys.exit(1)
print(f"redstone: ok ({folder})")
PY

if [ "$check" = 1 ]; then
    exit 0
fi

if [ -n "$out" ]; then
    metal_dir="$repo/bridge/metal"
    if [ ! -f "$metal_dir/redstone-glue.h" ]; then
        echo "redstone: bridge/metal/redstone-glue.h not found" >&2
        exit 1
    fi
    /usr/bin/clang++ -arch arm64 -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=15.0 \
        -I"$metal_dir" -x objective-c++ -c "$metal_dir/redstone-glue.h" -o "$out"
    echo "redstone: compiled $out"
fi
