#!/bin/sh
# Verifies display-bars.h policy, Call::Nop ABI 43 query (entry 1), and
# Call::WindowDisplay pre-init display enumeration/epoch (entry 32, ops 1 & 2)
# against the compiled ARM64 Metal bridge.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-window-display-abi.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$REPO/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

cat > "$TMP/test_display_abi.c" <<'C'
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "bridge-config.h"
#include "display-bars.h"

typedef uint64_t u64;
struct display_screen {
    u64 display_id, builtin, main, x, y, width, height, scale_milli, refresh_milli, variable;
    char uuid[40];
    char name[64];
};
#define DISPLAY_SCREENS 8
struct window_display_args {
    u64 native, bars, seen, native_now, busy, capable, ok, op, epoch, count;
    struct display_screen screens[DISPLAY_SCREENS];
};
_Static_assert(sizeof(struct display_screen) == 184, "display_screen size");
_Static_assert(sizeof(struct window_display_args) == 10 * 8 + 8 * 184, "window_display_args size");

int main(int argc, char **argv) {
    assert(argc == 2);

    // 1. display-bars.h unit checks
    assert(bars_hide_app_wide(0, 1, 0, 1) == 0);
    assert(bars_hide_app_wide(1, 1, 1, 1) == 0);
    assert(bars_hide_app_wide(1, 1, 0, 1) == 1);
    assert(bars_hide_app_wide(1, 2, 0, 1) == 0);
    assert(bars_hide_app_wide(1, 2, 0, 0) == 1);
    assert(bars_raise_window_for_mast(1, 2, 0, 1, 0, 1) == 0);
    assert(bars_raise_window_for_mast(1, 2, 0, 1, 1, 0) == 0);
    assert(bars_raise_window_for_mast(1, 1, 0, 1, 1, 1) == 0);
    assert(bars_raise_window_for_mast(1, 2, 0, 1, 1, 1) == 1);
    assert(bars_raise_window_for_mast(1, 2, 0, 0, 1, 1) == 0);
    assert(bars_raise_window_for_mast(1, 2, 1, 1, 1, 1) == 0);
    assert(bars_raise_window_for_mast(0, 2, 0, 1, 1, 1) == 0);

    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    uint32_t (**calls)(void *) = dlsym(lib, "__wine_unix_call_funcs");
    assert(calls != NULL);

    // 2. Entry 1 (nop): NULL is a no-op; non-NULL writes HAYT_BRIDGE_ABI_VERSION (43).
    assert(calls[1](NULL) == 0);
    u64 abi = 0;
    assert(calls[1](&abi) == 0);
    assert(abi == HAYT_BRIDGE_ABI_VERSION);
    assert(abi == 43u);

    // 3. Entry 32 (window_display) op 1 (list displays) works pre-init without a device/layer.
    struct window_display_args list;
    memset(&list, 0, sizeof(list));
    list.op = 1;
    assert(calls[32](&list) == 0);
    assert(list.ok == 1);
    assert(list.count <= DISPLAY_SCREENS);
    for (u64 i = 0; i < list.count; i++) {
        assert(list.screens[i].uuid[0] != '\0');
        assert(list.screens[i].name[0] != '\0');
        assert(list.screens[i].refresh_milli > 0);
    }

    // 4. Entry 32 op 2 (epoch query) works pre-init.
    struct window_display_args ep;
    memset(&ep, 0, sizeof(ep));
    ep.op = 2;
    assert(calls[32](&ep) == 0);
    assert(ep.ok == 1);

    // 5. Entry 32 op 0 before make_layer returns ok == 0 cleanly.
    struct window_display_args mode;
    memset(&mode, 0, sizeof(mode));
    mode.op = 0;
    assert(calls[32](&mode) == 0);
    assert(mode.ok == 0);

    printf("window-display-abi: PASS (ABI %llu, %llu displays enumerated pre-init)\n",
           (unsigned long long)abi, (unsigned long long)list.count);
    return 0;
}
C

/usr/bin/clang -Wall -Werror -I"$REPO/bridge/metal" "$TMP/test_display_abi.c" -o "$TMP/test_display_abi"
"$TMP/test_display_abi" "$DYLIB"
