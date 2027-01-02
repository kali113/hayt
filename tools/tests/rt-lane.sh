#!/bin/sh
# Verify HAYT_MTL4_RT_LANE mode parsing, opcode parity, and fence rotation.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-lane.XXXXXX")"
trap 'rm -f "$tmp/check.m" "$tmp/check"; rmdir "$tmp"' EXIT

# Verify opcode parity between Rust stream.rs and Metal bridge-pipelines.h.
grep -q 'RtLane = 52,' "$root/crates/hayt-gpu/src/metal/stream.rs"
grep -q 'RtJoin = 53,' "$root/crates/hayt-gpu/src/metal/stream.rs"
grep -q 'K_RT_LANE = 52,' "$root/bridge/metal/bridge-pipelines.h"
grep -q 'K_RT_JOIN = 53,' "$root/bridge/metal/bridge-pipelines.h"
grep -q 'fn mark_pass_traces(' "$root/crates/hayt-gpu/src/metal/stream.rs"
grep -q 'if ((header >> 32) & 1) { M4_LANE_JOIN();' "$root/bridge/metal/mtl4-cmd-submit.h"
grep -q 'if ((nh >> 32) & 1) merged_traces = 1;' "$root/bridge/metal/mtl4-cmd-submit.h"

cat > "$tmp/check.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
static id<MTLDevice> device;
static _Atomic u64 rl_n[4];
#define HAYT_HAVE_MTL4 1
#include "rt-lane.h"

int main(void)
{
    @autoreleasepool {
        // Mode parsing rules.
        assert(rl_mode_parse(NULL) == 0);
        assert(rl_mode_parse("") == 0);
        assert(rl_mode_parse("0") == 0);
        assert(rl_mode_parse("1") == 1);
        assert(rl_mode_parse("2") == 2);
        assert(rl_mode_parse("yes") == 1);

        // Exercise rl_next rotation across > RL_FENCES (300) encoders in wide mode (2).
        setenv("HAYT_MTL4_RT_LANE", "2", 1);
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "rt-lane: no Metal device; mode parsing and opcode parity passed\n");
            return 0;
        }
        assert(rl_mode() == 2);
        rl_reset_for_gen(1);
        assert(rl_fence != nil && rl_empty != nil);

        id<MTLFence> main_fence = [device newFence];
        id<MTLFence> render_fence = [device newFence];
        id<MTLFence> first_main = nil;
        id<MTLFence> wrapped_main = nil;
        id<MTLFence> prev_main = nil;
        for (int i = 0; i < 300; i++) {
            id<MTLFence> cur = rl_next(&main_fence, 0);
            assert(cur != nil && cur == main_fence);
            if (i == 0) first_main = cur;
            if (i == RL_FENCES) wrapped_main = cur;
            if (prev_main) assert(cur != prev_main);
            prev_main = cur;
            id<MTLFence> rcur = rl_next(&render_fence, 1);
            assert(rcur != nil && rcur == render_fence && rcur != cur);
        }
        assert(first_main == wrapped_main);

        // Generation change resets rings and recreates lane fences.
        id<MTLFence> old_fence = rl_fence;
        rl_reset_for_gen(2);
        assert(rl_fence != nil && rl_fence != old_fence && rl_gen == 2 && rl_armed == 0);
        assert(rl_ring[0][0] == nil && rl_ring[1][0] == nil);

        RL_N(0);
        assert(atomic_load(&rl_n[0]) == 1);

        fprintf(stderr, "rt-lane: ok (mode parse, opcode parity, 300-encoder fence rotation)\n");
        return 0;
    }
}
OBJC

if [ "$(uname -s)" = "Darwin" ]; then
    /usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function \
        -I"$root/bridge/metal" "$tmp/check.m" -framework Foundation -framework Metal -o "$tmp/check"
    "$tmp/check"
else
    echo "rt-lane: opcode parity ok (non-Darwin host)"
fi
