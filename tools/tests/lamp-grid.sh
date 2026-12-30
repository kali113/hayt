#!/bin/sh
# Which passes get layers for their drawings and which pipelines may be sent to them (bridge/metal/lamp-grid.h,
# HAYT_METAL_GRID_LAYERS), and that the program file and the bridge mean the same bit with APART. Plain C, any host.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
"${CC:-clang}" -std=gnu11 -Wall -Werror -Ibridge/metal -x c - -o "$work/test" <<'C'
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
#include "lamp-grid.h"
static int of(u64 w, u64 h, u64 samples, u64 layers, int at)
{
    u64 o[52] = {0};
    if (at >= 0) o[at] = 7;
    o[48] = w; o[49] = h; o[50] = samples; o[51] = layers;
    return lamp_layers_of(o);
}
int main(int argc, char **argv)
{
    const int want = atoi(argv[1]);
    int bad = argc != 2;
#define IS(what, n) do { const int got = (what); if (got != (n)) { printf("%s is %d, not %d\n", #what, got, (n)); bad = 1; } } while (0)
    IS(of(40, 23, 1, 1, -1), want);
    IS(of(40, 23, 0, 0, -1), want);
    IS(of(128, 256, 1, 1, -1), want);
    for (int i = 0; i < 8; i++) IS(of(40, 23, 1, 1, 5 * i), 0);     // a target
    IS(of(40, 23, 1, 1, 40), 0);                                    // depth
    IS(of(40, 23, 1, 1, 44), 0);                                    // stencil
    IS(of(40, 23, 4, 1, -1), 0);
    IS(of(40, 23, 1, 6, -1), 0);                                    // the title has layers of its own
    IS(of(0, 23, 1, 1, -1), 0);
    IS(of(160, 256, 1, 1, -1), 0);                                  // 40 tiles
    IS(of(1280, 720, 1, 1, -1), 0);
    IS(lamp_layers_may(APART | 1), want > 0);
    IS(lamp_layers_may(1), 0);
    IS(lamp_layers_may(APART | 2), 0);
    IS(lamp_layers_may(APART | 3), 0);
    return bad;
}
C
env -u HAYT_METAL_GRID_LAYERS "$work/test" 0
for one in 0:0 1:0 -3:0 x:0 :0 2:2 16:16 900:64; do HAYT_METAL_GRID_LAYERS=${one%:*} "$work/test" "${one#*:}"; done
here=$(sed -n 's/^#define APART (1ull << \([0-9]*\)).*/\1/p' bridge/metal/lamp-grid.h)
[ -n "$here" ] && [ "$here" = "$(sed -n 's/^pub const APART: u64 = 1 << \([0-9]*\);/\1/p' crates/hayt-metal-bridge/src/bridge.rs)" ] || { echo "APART is another bit in bridge.rs"; exit 1; }
echo "Lamp grid layers: checks passed"
