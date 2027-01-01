#!/bin/sh
# The look at the window's size while the title presents (`refit_layer`, bridge/metal/bridge-init.h): a main thread
# that is busy holds the presenting thread for 100 ms at most and once, and the look is still done later. No window,
# no GPU.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-window-look.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
[ "$(uname)" = Darwin ] || { echo "window-look: no macOS; skipping"; exit 0; }
# The function `present` calls for the look.
look="$(sed -n 's/^ *if (a->refit | atomic_exchange(&refit_now, 0)) \([a-z_]*\)();.*/\1/p' "$ROOT/bridge/metal/bridge-present.h")"
[ -n "$look" ] || { echo "window-look: present's look is not where it was" >&2; exit 1; }
{
    cat <<'OBJC'
#import <Foundation/Foundation.h>
#include <assert.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
static _Atomic int looks;
static CGSize fit_layer_main(void) { assert(NSThread.isMainThread); atomic_fetch_add(&looks, 1); return CGSizeZero; }
OBJC
    # With what a look that waits through `hayt_on_main_thread` would need.
    echo 'static struct { void (*on_main_thread)(dispatch_block_t); } *macdrv;'
    sed -n '/^static void hayt_on_main_thread(/,/^}/p' "$ROOT/bridge/metal/bridge-init.h"
    sed -n "/^static [A-Za-z]* $look(void)$/,/^}/p" "$ROOT/bridge/metal/bridge-init.h"
    echo "#define LOOK() ((void)$look())"
    cat <<'OBJC'
static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }
int main(void)
{
    static _Atomic int step;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        // The main thread is busy: one wait with an end, and none while that look is still to come.
        double t = now();
        LOOK();
        double first = now() - t;
        t = now();
        for (int i = 0; i < 100; i++) LOOK();
        double more = now() - t;
        assert(atomic_load(&looks) == 0);
        assert(first > 0.09 && first < 2 && more < 0.05);
        atomic_store(&step, 1);
        // It is free again: the late look is done, and the next one is waited for.
        dispatch_sync(dispatch_get_main_queue(), ^{});
        assert(atomic_load(&looks) == 1);
        LOOK();
        assert(atomic_load(&looks) == 2);
        printf("window-look: PASS (busy main thread: %.0f ms, then %.3f ms for 100 more)\n", first * 1e3, more * 1e3);
        exit(0);
    });
    double t = now();
    while (!atomic_load(&step)) { assert(now() - t < 10); usleep(1000); }
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 5, false);
    puts("window-look: the look was never done");
    return 1;
}
OBJC
} > "$TMP/test.m"
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function -x objective-c "$TMP/test.m" \
    -framework Foundation -framework CoreGraphics -o "$TMP/test"
"$TMP/test"
