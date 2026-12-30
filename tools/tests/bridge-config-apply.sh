#!/bin/sh
# Verifies Call::Configure (entry 31, ABI 43) in the compiled ARM64 Metal bridge
# AND verifies that g_bridge_cfg overrides getenv() when HAYT_* env vars are unset.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-bridge-cfg-apply.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$REPO/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

# 1. dlopen test against the real compiled bridge Call::Configure (entry 31).
cat > "$TMP/dlopen_test.c" <<'C'
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "bridge-config.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    uint32_t (**calls)(void *) = dlsym(lib, "__wine_unix_call_funcs");
    assert(calls != NULL);

    // Wrong version -> rejected (ok == 0).
    struct hayt_bridge_config bad_ver;
    memset(&bad_ver, 0, sizeof(bad_ver));
    bad_ver.version = 999;
    bad_ver.size_bytes = sizeof(bad_ver);
    bad_ver.ok = 7;
    calls[31](&bad_ver);
    assert(bad_ver.ok == 0);

    // Wrong size -> rejected (ok == 0).
    struct hayt_bridge_config bad_size;
    memset(&bad_size, 0, sizeof(bad_size));
    bad_size.version = HAYT_BRIDGE_CONFIG_VERSION;
    bad_size.size_bytes = 8;
    bad_size.ok = 7;
    calls[31](&bad_size);
    assert(bad_size.ok == 0);

    // Valid config -> accepted (ok == 1).
    struct hayt_bridge_config good;
    memset(&good, 0, sizeof(good));
    good.version = HAYT_BRIDGE_CONFIG_VERSION;
    good.size_bytes = sizeof(good);
    good.metal4_cmd = 1;
    good.mtl4_blit_coalesce = 2;
    good.residency_part = 1;
    good.residency_detach = 1;
    good.buf_heap_mb = 64;
    good.tex_heap_mb = 64;
    calls[31](&good);
    assert(good.ok == 1);

    dlclose(lib);
    puts("bridge-config-apply (dlopen entry 31): PASS");
    return 0;
}
C
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror \
    -iquote "$REPO/bridge/metal" "$TMP/dlopen_test.c" -o "$TMP/dlopen_test"
"$TMP/dlopen_test" "$DYLIB"

# 2. Standalone header test verifying g_bridge_cfg overrides unset HAYT_* env vars.
cat > "$TMP/override_test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint64_t u64;
#define HAYT_HAVE_MTL4 0

static id<MTLDevice> device;
static id<MTLResidencySet> residency;
static _Atomic u64 keep_ns, keep_n, keep_worst;
static _Atomic u64 rs_ns[4], rs_n[4];
static unsigned long drained_adds, drained_removes;
static u64 drained_bytes;
static u64 now_ns(void) { return 0; }
static int ct_on(void) { return 0; }
static int res_queue_on(void) { return 0; }
static int commit_lines_on(void) { return 0; }
static int keep_ms(void) { return 0; }
static int detach_on(void) { return 0; }
static u64 commit_begin(void) { return 0; }
static void commit_took(u64 b, const char *w) { (void)b; (void)w; }
static void pace_residency(id<MTLResidencySet> s) { (void)s; }

#include "bridge-config.h"
#include "residency-sets.h"

int main(void) {
    @autoreleasepool {
        assert(getenv("HAYT_METAL_RESIDENCY_PARTITION") == NULL);
        struct hayt_bridge_config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.version = HAYT_BRIDGE_CONFIG_VERSION;
        cfg.size_bytes = sizeof(cfg);
        cfg.residency_part = 1;
        assert(hayt_bridge_cfg_apply(&cfg) == 1);
        assert(res_partition_on() == 1);
        assert(res_bucket_count() == 3);
        puts("bridge-config-apply (g_bridge_cfg override with clean env): PASS");
        return 0;
    }
}
OBJC
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -iquote "$REPO/bridge/metal" -x objective-c "$TMP/override_test.m" \
    -framework Foundation -framework Metal -o "$TMP/override_test"
env -i PATH=/usr/bin:/bin "$TMP/override_test"
