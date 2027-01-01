#!/bin/sh
# The flow's finest search (bridge/metal/fg-settle-source.h) against the same search worked out on the processor, on made-up pairs
# of pictures. `fg-still.sh timing BASE_COMMIT` instead times it against the shader of that commit, on the GPU.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
set -- "${1:-verify}" "${2:-}"
before=
if [ "$1" = timing ]; then
    git -C "$ROOT" show "${2:?usage: fg-still.sh timing BASE_COMMIT}:bridge/metal/fg-settle-source.h" |
        sed -n '/^static NSString \*const FG_FLOW_SOURCE/,/^    @"";/p' | sed '1s/FG_FLOW_SOURCE/original/' > "$TMP/before.h"
    before="-DBEFORE -I$TMP"
fi
xcrun clang -O2 -fobjc-arc -Wall -Werror -framework Foundation -framework Metal -I"$ROOT/bridge/metal" $before \
    "$ROOT/tools/tests/fg-still.m" -o "$TMP/fg-still"
"$TMP/fg-still" "$1"
