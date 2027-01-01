#!/bin/sh
# The indirect budget (bridge/metal/clamp-source.h) over a submission that holds several command lists, through the
# bridge's own command stream, on the Metal 4 command path and on the Metal 3 one. A submission's batches are joined
# from many lists, and each list has a budget of 2^27 threads of its own, as on the D3D12 path: a record of the
# second list must run after the first list has spent all of its budget, and one more record of the first must not.
# The dispatches that spend it have one thread a group, so the work is small. The count of records cut is on the
# HAYT_METAL_CPU_TIMES line. Skips without an Apple Silicon Metal device.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-indirect-budget.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "indirect-budget: no macOS; skipping"
    exit 0
fi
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
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef uint64_t u64;
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h
    sed -nE 's/^    (K_BARRIER|K_INDIRECT) = ([0-9]+),.*/enum { \1 = \2 };/p' "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
static u64 stream[1 << 8], words;
static uint32_t (**calls)(void *);
static struct new_buffer_args records, counters;
static u64 kernel_pipe;

static struct new_buffer_args buffer(void)
{
    struct new_buffer_args b = { .len = 65536 };
    if (calls[16](&b) || !b.ok) exit(2);
    memset((void *)(uintptr_t)b.cpu, 0, 65536);
    return b;
}
// ExecuteIndirect of `n` dispatch records at `at` for command list `list`, counting its threads in counter `c`.
static void execute(u64 list, u64 at, u64 n, u64 c)
{
    static u64 address[8];
    address[c] = counters.gpu + 4 * c;
    const u64 o[16] = { 2, records.handle, at, 16, n, 0, 0, 1u << 20 | list << 32, kernel_pipe, 0, 0,
                        (u64)(uintptr_t)&address[c], 8, 1, 1, 1 };
    stream[words++] = K_INDIRECT | 17 << 16;
    for (int i = 0; i < 16; i++) stream[words++] = o[i];
    stream[words++] = K_BARRIER | 1 << 16;
}
static void run(void)
{
    struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
    if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); exit(3); }
    struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
    if (calls[8](&w) || w.done < s.serial) { fprintf(stderr, "the GPU did not finish\n"); exit(3); }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("indirect-budget: no Apple Silicon Metal device; skipping");
            return 0;
        }
        void *lib = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void count(constant ulong *a [[buffer(2)]]) {\n"
            "    atomic_fetch_add_explicit((device atomic_uint *)a[0], 1, memory_order_relaxed);\n"
            "}\n" options:nil error:&err];
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"count"] error:&err];
        if (!p) { NSLog(@"%@", err); return 2; }
        kernel_pipe = (u64)(uintptr_t)(__bridge_retained void *)p;
        records = buffer();
        counters = buffer();
        uint32_t *r = (uint32_t *)(uintptr_t)records.cpu;
        // At 0: two records of 2^20 groups, 2^26 threads of the budget each. At 64: two of 4 groups.
        const uint32_t groups[] = { 1 << 20, 4 };
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < 2; i++) { uint32_t *d = r + k * 16 + i * 4; d[0] = groups[k]; d[1] = d[2] = 1; }

        execute(1, 0, 2, 0);  // the first list spends its whole budget
        execute(1, 64, 1, 1); // one record more of it is cut
        execute(2, 64, 2, 2); // the second list has a budget of its own
        run();
        const uint32_t *got = (const uint32_t *)(uintptr_t)counters.cpu;
        if (got[0] != 1u << 21 || got[1] != 0 || got[2] != 8 || errors) {
            fprintf(stderr, "threads run: %u (wanted %u), %u (wanted 0), %u (wanted 8)\n", got[0], 1u << 21, got[1], got[2]);
            return 4;
        }
        // The count of records cut is read when the scratch buffer is used again, and printed every 5 s.
        for (int i = 0; i < 2; i++) {
            words = 0;
            execute(3, 64, 2, 3);
            run();
            sleep(6);
            run();
        }
        puts("indirect-budget: PASS");
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
for path in 1 0; do
    echo "indirect-budget: HAYT_METAL4_CMD=$path"
    HAYT_METAL4_CMD=$path HAYT_METAL_CPU_TIMES=1 HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB" 2>"$TMP/err" || { grep -v "cpu in calls" "$TMP/err" >&2; exit 1; }
    # The line gives the records cut since the one before it: one over the run.
    cut="$(sed -n 's/.*indirect records cut \([0-9]*\).*/\1/p' "$TMP/err" | awk '{ n += $1 } END { print n + 0 }')"
    [ "$cut" = 1 ] || { echo "indirect-budget: the stats line counts $cut records cut, wanted 1" >&2; exit 1; }
done
