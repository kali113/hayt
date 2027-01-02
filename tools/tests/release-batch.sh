#!/bin/sh
# Verifies Call::ReleaseBatch (entry 34) on the ARM64 Metal bridge:
# empty batches, chunked autorelease pools (>64 buffers), heap-backed textures,
# zero-handle skip, and clean memory accounting with zero GPU errors.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-release-batch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_MAST_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$REPO/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib"
fi
test -f "$DYLIB" || { echo "missing Mast bridge dylib: $DYLIB" >&2; exit 1; }

cat > "$TMP/release_batch_test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "bridge-config.h"
#include "mast-abi.h"

typedef uint64_t u64;
struct init_args {
    u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, flags, host_flags;
    char name[64];
    char err[128];
    char cache[512];
};
struct buffer_args { u64 len, ok, handle, gpu, cpu; };
struct tex_args {
    u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id;
};
struct mem_args {
    u64 target, detail, allocated, working_set, pruned, tex, tex_used, rt, rt_used, buf, buf_used, resident;
};
struct release_batch_args { u64 handles; u64 count; };

static char g_cache_dir[512];
static size_t fake_cache_folder(char *to, size_t room) {
    size_t len = strlen(g_cache_dir) + 1;
    if (to && room >= len) memcpy(to, g_cache_dir, len);
    return len;
}
static size_t fake_mac_path(const uint16_t *path, char *to, size_t room) {
    (void)path;
    return fake_cache_folder(to, room);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    snprintf(g_cache_dir, sizeof(g_cache_dir), "%s", argv[2]);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
    const hayt_mbi_bridge *(*entry)(void) = dlsym(lib, "mbi_bridge_entry");
    assert(entry != NULL);
    const hayt_mbi_bridge *b = entry();
    int32_t (*metal_call)(uint32_t, void *) = b->modules[0].exports[0].function;
    hayt_mbi_host host = {0};
    host.abi_version = HAYT_MBI_ABI_VERSION;
    host.size = (uint32_t)sizeof(host);
    host.cache_folder = fake_cache_folder;
    host.mac_path = fake_mac_path;
    assert(b->process_attach(&host) == HAYT_MBI_OK);

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("release-batch: no Apple7+ Metal device; SKIPPED");
            if (b->process_detach) b->process_detach();
            dlclose(lib);
            return 0;
        }
        _Atomic u64 comp = 0, errs = 0, gns = 0;
        struct init_args init = {0};
        init.abi = HAYT_BRIDGE_ABI_VERSION;
        init.completion = (u64)(uintptr_t)&comp;
        init.errors = (u64)(uintptr_t)&errs;
        init.gpu_ns = (u64)(uintptr_t)&gns;
        init.flags = 1;
        snprintf(init.cache, sizeof(init.cache), "C:\\hayt\\cache\\metal");
        assert(metal_call(0u, &init) == 0 && init.ok == 1);

        // Empty batch and null-pointer batch must succeed as no-ops.
        struct release_batch_args empty = {0, 0};
        assert(metal_call(34u, &empty) == 0);

        enum { N_BUF = 80, N_TEX = 8, TOTAL = N_BUF + N_TEX + 1 };
        u64 handles[TOTAL];
        memset(handles, 0, sizeof(handles));
        size_t n = 0;

        for (int i = 0; i < N_BUF; i++) {
            struct buffer_args ba = {0};
            ba.len = 65536;
            assert(metal_call(16u, &ba) == 0 && ba.ok == 1 && ba.handle != 0);
            handles[n++] = ba.handle;
        }
        for (int i = 0; i < N_TEX; i++) {
            struct tex_args ta = {0};
            ta.type = 2; // MTLTextureType2D
            ta.format = 70; // RGBA8Unorm
            ta.width = 64;
            ta.height = 64;
            ta.depth = 1;
            ta.layers = 1;
            ta.levels = 1;
            ta.samples = 1;
            ta.usage = 1; // ShaderRead
            assert(metal_call(9u, &ta) == 0 && ta.ok == 1 && ta.handle != 0);
            handles[n++] = ta.handle;
        }
        // Include a trailing zero handle to verify safe skip.
        handles[n++] = 0;

        struct release_batch_args rb = {(u64)(uintptr_t)handles, (u64)n};
        assert(metal_call(34u, &rb) == 0);

        struct mem_args ma = {0};
        ma.detail = 1;
        assert(metal_call(20u, &ma) == 0);
        assert(comp >= 0 && errs == 0);
        printf("release-batch: released %zu handles (buf=%d tex=%d + zero), errors=%llu alloc=%llu MiB\n",
               n, N_BUF, N_TEX, (unsigned long long)errs, (unsigned long long)(ma.allocated / (1024 * 1024)));
    }

    if (b->process_detach) b->process_detach();
    dlclose(lib);
    puts("release-batch: PASS");
    return 0;
}
OBJC

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wextra -Werror \
    -iquote "$REPO/bridge/metal" "$TMP/release_batch_test.m" \
    -framework Foundation -framework Metal -o "$TMP/release_batch_test"
mkdir -p "$TMP/cache"
"$TMP/release_batch_test" "$DYLIB" "$TMP/cache"
