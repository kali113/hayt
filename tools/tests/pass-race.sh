#!/bin/sh
# Random pass sequences through the bridge's command stream, on both command
# queues, each compared byte for byte with the same commands run one at a time
# (pass-race.m). Fixed seeds; for a long run:
#   PASS_RACE_SEED=1000 PASS_RACE_CASES=100000 PASS_RACE_SECONDS=55 PASS_RACE_REPS=16 sh tools/tests/pass-race.sh
# PASS_RACE_QUEUE=4 or 3 runs one queue, PASS_RACE_BIN keeps the built test there.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-pass-race.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct view_args /p; /^struct new_buffer_args /p; /^struct placed_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT/bridge/metal/heap-pools.h" "$ROOT/bridge/metal/direct-textures.h"
    # The stream's command kinds, as the bridge numbers them.
    echo 'enum {'
    awk '/^    K_DISPATCH = 1,/{on=1} on && /^};/{exit} on{sub(/\/\/.*/, ""); print}' "$ROOT/bridge/metal/bridge-pipelines.h"
    echo '};'
    printf '#include "%s"\n' "$ROOT/tools/tests/pass-race.m"
} > "$TMP/test.m"

BIN="${PASS_RACE_BIN:-$TMP/test}"
/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -fobjc-arc -O2 -Wall -Wno-unused-function \
    -framework Foundation -framework Metal "$TMP/test.m" -o "$BIN"

# The product's settings on Apple family 10 that reach the stream.
export HAYT_METAL_NO_CACHE=1 HAYT_METAL_TBDR_DONTCARE=1 HAYT_MTL4_PASS_MERGE=1 HAYT_MTL4_COMPUTE_LOOKAHEAD=1 \
    HAYT_MTL4_BLIT_COALESCE=2 HAYT_METAL_SERIAL_COMPUTE=pipeline HAYT_MTL4_CLAMP_BARRIER=1 HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3

status=0
for queue in ${PASS_RACE_QUEUE:-4 3}; do
    metal4=1; [ "$queue" = 3 ] && metal4=0
    echo "pass-race: HAYT_METAL4_CMD=$metal4"
    HAYT_METAL4_CMD=$metal4 "$BIN" "$DYLIB" || status=1
done
exit $status
