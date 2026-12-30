#!/bin/sh
# Synthetic Metal 4 test for opt-in HAYT_MTL4_CLAMP_BARRIER=1:
# verifies ~80,000 indirect dispatches run with exact clamped group counts
# and compares GPU overhead with encoder-split vs intra-encoder barrier.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-clamp-barrier.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef uint64_t u64;
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct new_buffer_args /p' \
        "$ROOT/bridge/metal/bridge-config.h" "$ROOT/bridge/metal/bridge-preamble.h" "$ROOT/bridge/metal/bridge-pipelines.h" "$ROOT/bridge/metal/bridge-resources.h"
    cat <<'OBJC'
enum { K_DISPATCH = 1, K_BARRIER = 2, K_COPY = 3, K_INDIRECT = 21, MOST = 4096 };
static NSString *const SOURCE = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"static uint work(uint v, uint n) { for (uint i = 0; i < n; i++) { v ^= v << 13; v ^= v >> 17; v ^= v << 5; } return v; }\n"
"struct Make { device uint *args; device uint *want; uint seed, slow, records, stride, allow_over; };\n"
"kernel void make(constant Make &a [[buffer(2)]]) {\n"
"    uint v = work(a.seed, a.slow), sum = 0;\n"
"    for (uint r = 0; r < a.records; r++) {\n"
"        v = v * 1664525u + 1013904223u;\n"
"        uint n = 1 + (v >> 8) % 61;\n"
"        bool over = a.allow_over != 0 && (v >> 24) % 16 == 0;\n"
"        device uint *o = a.args + r * a.stride;\n"
"        o[0] = over ? 2048 : n; o[1] = over ? 1024 : 1; o[2] = 1;\n"
"        sum += over ? 0 : n;\n"
"    }\n"
"    *a.want = sum;\n"
"}\n"
"struct Tally { device atomic_uint *ran; uint slow; };\n"
"kernel void tally(constant Tally &a [[buffer(2)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {\n"
"    if (t == 0) atomic_fetch_add_explicit(a.ran, work(g + 1, a.slow) ? 1u : 2u, memory_order_relaxed);\n"
"}\n";
struct make { u64 args, want; uint32_t seed, slow, records, stride, allow_over, pad; };
struct tally { u64 ran; uint32_t slow, pad; };

static uint32_t (**calls)(void *);
static u64 stream[1 << 18], words, random_state = 88172645463325252ull;
static uint8_t arguments[1 << 22];
static size_t used;

static uint32_t roll(uint32_t n)
{
    random_state ^= random_state << 13; random_state ^= random_state >> 7; random_state ^= random_state << 17;
    return (uint32_t)((random_state >> 11) % n);
}
static u64 keep(const void *bytes, size_t n)
{
    if (used + n + 16 > sizeof arguments) abort();
    memcpy(arguments + used, bytes, n);
    u64 at = (u64)(uintptr_t)(arguments + used);
    used += (n + 15) & ~15ull;
    return at;
}
static void put(u64 kind, const u64 *operands, u64 n)
{
    if (words + n + 1 > sizeof stream / 8) abort();
    stream[words++] = kind | (n + 1) << 16;
    for (u64 i = 0; i < n; i++) stream[words++] = operands[i];
}
static void barrier(void) { put(K_BARRIER, NULL, 0); }
static void copy_buf(u64 src, u64 src_off, u64 dst, u64 dst_off, u64 len)
{
    put(K_COPY, (u64[]){ src, src_off, dst, dst_off, len }, 5);
}
static void dispatch(u64 pipeline, const void *bytes, size_t n)
{
    put(K_DISPATCH, (u64[]){ pipeline, 0, 0, keep(bytes, n), n, 1, 1, 1, 1, 1, 1 }, 11);
}
static void indirect(u64 pipeline, u64 buffer, u64 offset, u64 stride, u64 records, const void *bytes, size_t n)
{
    put(K_INDIRECT, (u64[]){ 2, buffer, offset, stride, records, 0, 0, 65535, pipeline, 0, 0, keep(bytes, n), n, 8, 1, 1 }, 16);
}
static void run(void)
{
    struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
    if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", s.bad); exit(3); }
    struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
    if (calls[8](&w) || w.done < s.serial) { fprintf(stderr, "the GPU did not finish\n"); exit(3); }
    words = 0;
    used = 0;
}
static struct new_buffer_args buffer(u64 len)
{
    struct new_buffer_args b = { .len = len };
    if (calls[16](&b) || !b.ok) { fprintf(stderr, "no buffer\n"); exit(3); }
    return b;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> probe = MTLCreateSystemDefaultDevice();
        if (!probe || ![probe supportsFamily:MTLGPUFamilyApple7]) {
            puts("clamp-barrier: no Apple Silicon Metal device (paravirtual/headless); skipping");
            return 0;
        }
        if (@available(macOS 26.0, *)) {
            if (![probe newMTL4CommandQueue]) {
                puts("clamp-barrier: Metal 4 unavailable on this host; skipping");
                return 0;
            }
        } else {
            puts("clamp-barrier: macOS 26+ required for Metal 4; skipping");
            return 0;
        }
        const int direct_mode = (argc == 3 && strcmp(argv[2], "--direct") == 0);
        void *lib = (argc == 2 || direct_mode) ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "no bridge: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns, .flags = 1 };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "init: %s\n", init.err); return 2; }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE options:nil error:&error];
        id<MTLComputePipelineState> make = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"make"] error:&error] : nil;
        id<MTLComputePipelineState> tally[2] = { nil, nil };
        for (int i = 0; make && i < 2; i++) tally[i] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"tally"] error:&error];
        if (!make || !tally[0] || !tally[1]) { NSLog(@"%@", error); return 2; }
        const u64 makes = (u64)(uintptr_t)(__bridge void *)make;
        const u64 tallies[2] = { (u64)(uintptr_t)(__bridge void *)tally[0], (u64)(uintptr_t)(__bridge void *)tally[1] };
        const struct new_buffer_args args = buffer(MOST * 128), staging = buffer(MOST * 128), want = buffer(MOST * 4), ran = buffer(MOST * 4);

        u64 checked = 0, wrong = 0;
        for (int round = 0; round < 60 && !wrong; round++) {
            memset((void *)(uintptr_t)want.cpu, 0, MOST * 4);
            memset((void *)(uintptr_t)ran.cpu, 0, MOST * 4);
            const int slow = round % 3;
            const uint32_t most = round < 9 ? 6u << round : 1500;
            uint32_t n = 0;
            while (n < most) {
                const uint32_t first = n, batch = 1 + roll(6);
                uint32_t records[6], stride[6];
                for (uint32_t i = 0; i < batch; i++, n++) {
                    records[i] = direct_mode ? 1 : (roll(6) ? 1 : 2 + roll(3));
                    stride[i] = roll(2) ? 3 : 8;
                    if (direct_mode && (roll(4) == 0)) {
                        uint32_t cnt = 1 + roll(61);
                        uint32_t *st = (uint32_t *)(uintptr_t)(staging.cpu + n * 128);
                        st[0] = cnt; st[1] = 1; st[2] = 1;
                        ((uint32_t *)(uintptr_t)want.cpu)[n] = cnt;
                        copy_buf(staging.handle, n * 128, args.handle, n * 128, 12);
                    } else {
                        struct make m = { args.gpu + n * 128, want.gpu + n * 4, roll(1u << 30) + 1, slow == 2 && !roll(4) ? roll(20000) : slow ? roll(200) : 0, records[i], stride[i], direct_mode ? 0u : 1u, 0u };
                        dispatch(makes, &m, sizeof m);
                    }
                }
                barrier();
                for (uint32_t i = 0; i < batch; i++) {
                    struct tally t = { ran.gpu + (first + i) * 4, roll(5) ? 0 : roll(2000), 0 };
                    indirect(tallies[roll(2)], args.handle, (first + i) * 128, stride[i] * 4, records[i], &t, sizeof t);
                }
                if (roll(3)) barrier();
            }
            run();
            const uint32_t *w = (const uint32_t *)(uintptr_t)want.cpu, *r = (const uint32_t *)(uintptr_t)ran.cpu;
            for (uint32_t i = 0; i < n; i++, checked++)
                if (r[i] != w[i] && wrong++ < 4) fprintf(stderr, "round %d, dispatch %u: %u groups ran, the arguments say %u\n", round, i, r[i], w[i]);
        }
        if (wrong || atomic_load(&errors)) {
            fprintf(stderr, "%llu of %llu indirect dispatches ran the wrong number of groups, %llu GPU errors\n", wrong, checked, atomic_load(&errors));
            return 1;
        }

        for (uint32_t i = 0; i < MOST; i++) memcpy((void *)(uintptr_t)(args.cpu + i * 128), (uint32_t[]){ 1, 1, 1 }, 12);
        double least = 1e9;
        for (int round = 0; round < 20; round++) {
            for (uint32_t i = 0; i < 1000; i++) {
                struct tally t = { ran.gpu + i * 4, 0, 0 };
                indirect(tallies[0], args.handle, i * 128, 12, 1, &t, sizeof t);
                if (i & 1) barrier();
            }
            const u64 before = atomic_load(&gpu_ns);
            run();
            for (int i = 0; i < 1000 && atomic_load(&gpu_ns) == before; i++) usleep(100);
            least = fmin(least, (atomic_load(&gpu_ns) - before) / 1e6);
        }
        printf("%llu indirect dispatches ran as their arguments say; 1,000 small ones take %.2f ms on the GPU (%s)\n", checked, least, init.name);
        return 0;
    }
}
OBJC
} > "$TMP/clamps.m"
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -framework Foundation -framework Metal "$TMP/clamps.m" -o "$TMP/clamps"

for on in 0 1; do
    HAYT_METAL4_CMD=1 HAYT_METAL_DIRECT_INDIRECT_COMPUTE=0 HAYT_METAL_SERIAL_COMPUTE=0 HAYT_METAL_GPU_TIMES=1 \
        HAYT_METAL_NO_CACHE=1 HAYT_MTL4_CLAMP_BARRIER=$on \
        "$TMP/clamps" "$DYLIB" > "$TMP/log" 2>&1 || {
        cat "$TMP/log"
        echo "clamp-barrier.sh: failed with HAYT_MTL4_CLAMP_BARRIER=$on" >&2
        exit 1
    }
    if grep -q 'skipping' "$TMP/log"; then
        cat "$TMP/log"
        exit 0
    fi
    grep -q 'Metal 4 command path active' "$TMP/log"
    if grep -qE 'mtl4 .* failed|MTL4CommandQueueError' "$TMP/log"; then
        cat "$TMP/log"
        exit 1
    fi
    printf 'HAYT_MTL4_CLAMP_BARRIER=%s: ' "$on"
    grep 'indirect dispatches ran' "$TMP/log"
done

HAYT_METAL4_CMD=1 HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3 HAYT_METAL_SERIAL_COMPUTE=0 HAYT_METAL_GPU_TIMES=1 \
    HAYT_METAL_CPU_TIMES=1 HAYT_METAL_NO_CACHE=1 HAYT_MTL4_CLAMP_BARRIER=1 \
    "$TMP/clamps" "$DYLIB" --direct > "$TMP/log" 2>&1 || {
    cat "$TMP/log"
    echo "clamp-barrier.sh: failed with direct mode (HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3, HAYT_MTL4_CLAMP_BARRIER=1)" >&2
    exit 1
}
if grep -q 'skipping' "$TMP/log"; then
    cat "$TMP/log"
    exit 0
fi
grep -q 'Metal 4 command path active' "$TMP/log"
if grep -qE 'mtl4 .* failed|MTL4CommandQueueError|[1-9][0-9]* encoders ended for a direct one' "$TMP/log"; then
    cat "$TMP/log"
    exit 1
fi
printf 'DIRECT=3 CLAMP_BARRIER=1: '
grep 'indirect dispatches ran' "$TMP/log"
