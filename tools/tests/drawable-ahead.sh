#!/bin/sh
# HAYT_METAL_DRAWABLE_AHEAD without a window, a GPU or title files. Everywhere: the rules (bridge/metal/drawable-ahead.h).
# On a Mac also the code that follows them, with a made-up layer and display: order, drops, waits, delay and leaks.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-drawable-ahead.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Wextra -Werror -I"$root/bridge/metal" -x c -o "$tmp/rules" - <<'C'
#include <assert.h>
#include <stdio.h>
#include "drawable-ahead.h"
int main(void)
{
    // Straight frames alone: presented at once, whatever the display does.
    DrawableAhead a = {0};
    for (unsigned long long n = 1; n <= 5; n++) {
        assert(da_straight(&a) == n && da_present(&a, n) && !da_straight_made(&a, n));
        da_done(&a, n, 1);
    }
    // A finished frame waits for the display: no late one, until it is seen or the display says nothing for long.
    assert(!da_may_late(&a, 1.01) && da_may_late(&a, 1.06));
    da_seen(&a, 5);
    assert(da_may_late(&a, 1.01));
    // A late frame gets a drawable once the GPU is done with it; there is one at a time.
    assert(da_late(&a, 0) == 6 && !da_may_late(&a, 2) && da_next(&a) == -1);
    assert(!da_made(&a, 6, 1) && da_next(&a) == 0 && da_has_ready(&a));
    da_copying(&a, 0);
    assert(da_next(&a) == -1);
    // A straight frame waits for its copy, and so does the straight one behind; both in order.
    assert(da_straight(&a) == 7 && !da_present(&a, 7) && !da_straight_made(&a, 7) && !da_due(&a));
    assert(da_straight(&a) == 8 && !da_present(&a, 8));
    da_end(&a, 6);
    assert(da_due(&a) == 7 && da_due(&a) == 8 && !da_due(&a) && !a.drops);
    // A straight frame that is done passes a late one without a drawable; what comes of that one later changes nothing.
    assert(da_late(&a, 1) == 9 && da_straight(&a) == 10 && !da_present(&a, 10));
    assert(!da_made(&a, 9, 1) && da_straight_made(&a, 10) == 2 && a.drops == 1);
    assert(da_due(&a) == 10 && !da_made(&a, 9, 1) && da_next(&a) == -1 && !da_open(&a));
    // A newer late frame drops an older one, and does not go before a straight one that still waits.
    da_late(&a, 0); da_late(&a, 1);
    assert(!da_made(&a, 11, 1) && da_made(&a, 12, 1) == 1 && da_next(&a) == 1);
    da_copying(&a, 1);
    assert(da_straight(&a) == 13 && !da_present(&a, 13) && da_late(&a, 0) == 14 && !da_made(&a, 14, 1) && da_next(&a) == -1);
    da_end(&a, 12);
    assert(da_due(&a) == 13 && da_next(&a) == 0);
    // One that failed on the GPU is given up, and holds nobody.
    da_copying(&a, 0); da_end(&a, 14);
    assert(da_late(&a, 0) == 15 && da_made(&a, 15, 0) == 1 && !da_open(&a) && da_straight(&a) == 16 && da_present(&a, 16));
    puts("drawable-ahead: the rules PASS");
}
C
"$tmp/rules"
[ "$(uname -s)" = Darwin ] || exit 0
os="$(sw_vers -productVersion)"
sdk="$(xcrun --sdk macosx --show-sdk-version)"
if [ "${os%%.*}" -lt 26 ] || [ "${sdk%%.*}" -lt 26 ]; then
    echo "drawable-ahead: the presenter needs macOS and SDK 26 or newer; skipping the rest"
    exit 0
fi
/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function \
    -I"$root/bridge/metal" "$root/tools/tests/drawable-ahead.m" \
    -framework AppKit -framework Metal -framework QuartzCore -o "$tmp/test"
"$tmp/test"
