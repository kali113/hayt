#!/bin/sh
# Synthetic Metal 4 test for opt-in HAYT_MTL4_INDIRECT_COMPACT=1:
# verifies zero-size direct skips, counted multi-record trims, and that a
# GPU-written indirect buffer in the same CB is never falsely skipped.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-ind-compact.XXXXXX")"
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
enum { K_DISPATCH = 1, K_BARRIER = 2, K_INDIRECT = 21 };
static NSString *const SOURCE = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct WriteArgs { device uint *args; uint x, y, z; };\n"
"kernel void write_args(constant WriteArgs &a [[buffer(2)]]) {\n"
"    a.args[0] = a.x; a.args[1] = a.y; a.args[2] = a.z;\n"
"}\n"
"struct Tally { device atomic_uint *ran; };\n"
"kernel void tally(constant Tally &a [[buffer(2)]], uint t [[thread_index_in_threadgroup]]) {\n"
"    if (t == 0) atomic_fetch_add_explicit(a.ran, 1u, memory_order_relaxed);\n"
"}\n";
struct write_args { u64 args; uint32_t x, y, z, pad; };
struct tally { u64 ran; };

static uint32_t (**calls)(void *);
static u64 stream[1 << 12], words;
static uint8_t arg_mem[1 << 14];
static size_t arg_used;

static u64 keep(const void *bytes, size_t n)
{
    memcpy(arg_mem + arg_used, bytes, n);
    u64 at = (u64)(uintptr_t)(arg_mem + arg_used);
    arg_used += (n + 15) & ~15ull;
    return at;
}
static void put(u64 kind, const u64 *ops, u64 n)
{
    stream[words++] = kind | (n + 1) << 16;
    for (u64 i = 0; i < n; i++) stream[words++] = ops[i];
}
static void indirect(u64 pipe, u64 buf, u64 off, u64 stride, u64 recs, u64 cnt_buf, u64 cnt_off, const void *b, size_t n)
{
    put(K_INDIRECT, (u64[]){ 2, buf, off, stride, recs, cnt_buf, cnt_off, 65535, pipe, 0, 0, keep(b, n), n, 8, 1, 1 }, 16);
}
static void dispatch(u64 pipe, const void *b, size_t n)
{
    put(K_DISPATCH, (u64[]){ pipe, 0, 0, keep(b, n), n, 1, 1, 1, 1, 1, 1 }, 11);
}
static void submit_and_wait(void)
{
    struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
    if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", s.bad); exit(3); }
    struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
    if (calls[8](&w) || w.done < s.serial) { fprintf(stderr, "GPU wait failed\n"); exit(3); }
    words = 0;
    arg_used = 0;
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
        (void)argc;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("indirect-compact: no Apple Silicon Metal device; skipping");
            return 0;
        }
        if (@available(macOS 26.0, *)) {
            if (![dev newMTL4CommandQueue]) {
                puts("indirect-compact: Metal 4 unavailable; skipping");
                return 0;
            }
        } else {
            puts("indirect-compact: macOS 26+ required; skipping");
            return 0;
        }
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        calls = dlsym(lib, "__wine_unix_call_funcs");
        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:SOURCE options:nil error:&err];
        if (!sl) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String ?: "?"); return 2; }
        id<MTLComputePipelineState> p_write = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"write_args"] error:&err];
        id<MTLComputePipelineState> p_tally = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"tally"] error:&err];
        if (!p_write || !p_tally) { fprintf(stderr, "pipeline failed\n"); return 2; }

        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns, .flags = 1 };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        const struct new_buffer_args ind = buffer(4096);
        const struct new_buffer_args cnt = buffer(64);
        const struct new_buffer_args out = buffer(64);
        u64 h_ind = ind.handle, h_cnt = cnt.handle;
        u64 p_w = (u64)(uintptr_t)(__bridge void *)p_write;
        u64 p_t = (u64)(uintptr_t)(__bridge void *)p_tally;

        uint32_t *a = (uint32_t *)(uintptr_t)ind.cpu;
        memset(a, 0, 4096);
        // slot 0: (0,1,1) zero direct; slot 1: (5,1,1) nonzero direct; slot 2: (3,0,1) zero direct
        a[0] = 0; a[1] = 1; a[2] = 1;
        a[8] = 5; a[9] = 1; a[10] = 1;
        a[16] = 3; a[17] = 0; a[18] = 1;
        // slot 3 (offset 96): starts (0,1,1), GPU-updated in CB2 to (7,1,1)
        a[24] = 0; a[25] = 1; a[26] = 1;
        // counted records at offset 256 (stride 16): 8 slots, count=3 => 3+2+4 = 9
        for (uint32_t r = 0; r < 8; r++) {
            uint32_t *rec = a + 64 + r * 4;
            rec[0] = (r == 0) ? 3u : (r == 1) ? 2u : (r == 2) ? 4u : 99u;
            rec[1] = 1; rec[2] = 1;
        }
        ((uint32_t *)(uintptr_t)cnt.cpu)[0] = 3u;
        ((uint32_t *)(uintptr_t)out.cpu)[0] = 0u;

        struct tally ta = { .ran = out.gpu };
        // CB1: no prior GPU write -> slots 0 and 2 skipped, slot 1 runs (5), counted trims 8 -> 3 (9).
        indirect(p_t, h_ind, 0, 12, 1, 0, 0, &ta, sizeof ta);
        indirect(p_t, h_ind, 32, 12, 1, 0, 0, &ta, sizeof ta);
        indirect(p_t, h_ind, 64, 12, 1, 0, 0, &ta, sizeof ta);
        indirect(p_t, h_ind, 256, 16, 8, h_cnt, 0, &ta, sizeof ta);
        submit_and_wait();

        uint32_t cb1 = ((uint32_t *)(uintptr_t)out.cpu)[0];
        if (cb1 != 14u) { fprintf(stderr, "CB1 mismatch: got %u want 14\n", cb1); return 4; }

        // CB2: GPU writes slot 3 from (0,1,1) to (7,1,1) before indirect dispatch; MUST NOT skip!
        struct write_args wa = { .args = ind.gpu + 96, .x = 7, .y = 1, .z = 1 };
        dispatch(p_w, &wa, sizeof wa);
        put(K_BARRIER, NULL, 0);
        indirect(p_t, h_ind, 96, 12, 1, 0, 0, &ta, sizeof ta);
        submit_and_wait();

        uint32_t total = ((uint32_t *)(uintptr_t)out.cpu)[0];
        if (total != 21u || errors != 0) {
            fprintf(stderr, "CB2 mismatch: total=%u want 21 errors=%llu\n", total, (unsigned long long)errors);
            return 4;
        }
        printf("ok total=%u\n", total);
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wextra -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
env HAYT_METAL4_CMD=1 HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3 HAYT_MTL4_CLAMP_BARRIER=1 HAYT_MTL4_INDIRECT_COMPACT=0 HAYT_METAL_CPU_TIMES=1 \
    "$TMP/test" "$DYLIB" > "$TMP/off.out" 2> "$TMP/off.err"
env HAYT_METAL4_CMD=1 HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3 HAYT_MTL4_CLAMP_BARRIER=1 HAYT_MTL4_INDIRECT_COMPACT=1 HAYT_METAL_CPU_TIMES=1 \
    "$TMP/test" "$DYLIB" > "$TMP/on.out" 2> "$TMP/on.err"
diff -u "$TMP/off.out" "$TMP/on.out"
echo "indirect-compact: PASS ($(cat "$TMP/on.out"))"
