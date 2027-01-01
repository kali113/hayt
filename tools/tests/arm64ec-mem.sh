#!/bin/sh
# Checks bridge/arm64ec/mem.c on this Mac against macOS's own functions: every length to 400 bytes at every
# alignment, overlapping both ways, with unreadable memory right behind. With `time`, times it under Wine against
# Wine's ucrtbase.dll (needs WINE, a native ARM64 Wine, and WINEPREFIX; run on a quiet Mac).
#   sh tools/tests/arm64ec-mem.sh [time]
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/arm64ec-mem.XXXXXX")"
trap 'rm -rf "$work"' EXIT
src="$ROOT/bridge/arm64ec/mem.c"
if [ "${1:-}" = time ]; then
    : "${WINE:?set WINE to a native ARM64 wine}" "${WINEPREFIX:?set WINEPREFIX}"
    "$ROOT/tools/macos/arm64ec-cc.sh" -O2 -fno-builtin -Wno-gnu-statement-expression "-DNAME(n)=ours_##n" -c "$src" -o "$work/ours.o"
    "$ROOT/tools/macos/arm64ec-cc.sh" -O2 -fno-builtin "$ROOT/tools/tests/arm64ec-mem-bench.c" "$work/ours.o" -o "$work/bench.exe"
    WINEDEBUG=-all "$WINE" "$work/bench.exe"
    exit 0
fi
clang -arch arm64 -O2 -Wall -Wno-gnu-statement-expression -fno-builtin "-DNAME(n)=ours_##n" -c "$src" -o "$work/ours.o"
clang -arch arm64 -O2 -Wall -fno-builtin "$ROOT/tools/tests/arm64ec-mem-test.c" "$work/ours.o" -o "$work/test"
"$work/test"
