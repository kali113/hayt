#!/bin/sh
# HAYT_METALFX_FG_FACTOR=3 without a display and without title files: when a frame has room for two made pictures, the clock
# its pictures go by, and on a Mac the projection at one and two thirds against pictures computed for those times.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-thirds.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Werror -I. -x c -o "$tmp/clock" - -lm <<'C'
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "bridge/metal/fg-thirds.h"
#define NEAR(a, b) (fabs((a) - (b)) < 1e-9)
static int after(FGThirdsGate *g, int frames, int able, double dt, double refresh)
{
    int on = g->on;
    for (int i = 0; i < frames; i++) on = fg_thirds_gate(g, able, dt, refresh);
    return on;
}
static void gate(void)
{
    // Three refreshes a frame: 30 and 40 frames a second at 120 Hz and not 60; at 60 Hz 20 and not 30.
    FGThirdsGate g = {0};
    assert(!after(&g, FG_THIRDS_AFTER - 1, 1, 1 / 30.0, 1 / 120.0) && after(&g, 1, 1, 1 / 30.0, 1 / 120.0));
    g = (FGThirdsGate){0}; assert(after(&g, 100, 1, 1 / 40.0, 1 / 120.0));
    g = (FGThirdsGate){0}; assert(!after(&g, 100, 1, 1 / 60.0, 1 / 120.0));
    g = (FGThirdsGate){0}; assert(!after(&g, 100, 1, 1 / 30.0, 1 / 60.0));
    g = (FGThirdsGate){0}; assert(after(&g, 100, 1, 1 / 20.0, 1 / 60.0));
    // No settle step, no known display, no frame time: one picture.
    g = (FGThirdsGate){0}; assert(!after(&g, 100, 0, 1 / 30.0, 1 / 120.0));
    g = (FGThirdsGate){0}; assert(!after(&g, 100, 1, 1 / 30.0, 0));
    g = (FGThirdsGate){0}; assert(!after(&g, 100, 1, NAN, 1 / 120.0));
    // One frame out of line (a cut) changes nothing. Around the limit it does not go back and forth.
    g = (FGThirdsGate){0}; after(&g, 8, 1, 1 / 30.0, 1 / 120.0);
    for (int i = 0; i < 50; i++) assert(after(&g, 7, 0, 1 / 30.0, 1 / 120.0) && after(&g, 1, 1, 1 / 30.0, 1 / 120.0));
    int changes = 0, was = 1;
    for (int i = 0; i < 1000; i++) { int on = fg_thirds_gate(&g, 1, i % 40 < 20 ? 0.0238 : 0.0252, 1 / 120.0); changes += on != was; was = on; }
    assert(!changes);
    // The title gets faster: back to one picture.
    assert(!after(&g, FG_THIRDS_AFTER, 1, 1 / 60.0, 1 / 120.0));
}
int main(void) {
    gate();
    const double dt = 1 / 30.0;
    double due[3], last = 0;
    FGThirdsClock c = {0};
    // Even frames: evenly spaced, in order, and no delay beyond the lead.
    for (int n = 0; n < 300; n++) {
        double ready = 100 + n * dt;
        fg_thirds_plan(&c, ready, dt, 3, due);
        assert(NEAR(due[0], ready + FG_THIRDS_LEAD) && NEAR(due[1] - due[0], dt / 3) && NEAR(due[2] - due[1], dt / 3));
        assert(!last || NEAR(due[0] - last, dt / 3));
        last = due[2];
    }
    // Frames that come up to 3 ms early or late: never before they are ready, always in order, the wait bounded, and no
    // step further from a third of the frame than the lateness itself.
    srand(7);
    c = (FGThirdsClock){0}; last = 0;
    for (int n = 0; n < 3000; n++) {
        double ready = 200 + n * dt + 0.006 * ((double)rand() / RAND_MAX - 0.5);
        fg_thirds_plan(&c, ready, dt, 3, due);
        assert(due[0] >= ready + FG_THIRDS_LEAD - 1e-9 && due[0] - ready < FG_THIRDS_LEAD + 0.010);
        assert(!last || (due[0] > last && fabs(due[0] - last - dt / 3) < 0.0061));
        last = due[2];
    }
    // A hitch of 200 ms: the clock moves back, and the delay is not kept.
    fg_thirds_plan(&c, 400, dt, 3, due); fg_thirds_plan(&c, 400.2, dt, 3, due);
    assert(NEAR(due[0], 400.2 + FG_THIRDS_LEAD));
    // A wait of a whole frame left behind, then a frame that comes early: no picture is due before the one before it, and
    // the wait is gone within a second.
    c = (FGThirdsClock){.next = 450 + FG_THIRDS_LEAD + dt}; last = 0;
    for (int n = 0; n < 30; n++) {
        double ready = 450 + n * dt - (n == 3 ? 0.007 : 0);
        fg_thirds_plan(&c, ready, dt, 3, due);
        assert(!last || due[0] - last > dt / 3 * 0.6);
        last = due[2];
    }
    assert(due[0] - (450 + 29 * dt) < FG_THIRDS_LEAD + FG_THIRDS_SLACK + dt / 3);
    // Such a wait, and one picture alone after three (a cut): not due with the last of them.
    c = (FGThirdsClock){0};
    fg_thirds_plan(&c, 480, dt, 3, due); last = due[2];
    fg_thirds_plan(&c, 480 - 2 * dt, dt, 1, due);
    assert(due[0] - last > dt / 3 * 0.6);
    // A frame time that halves at once (60 a second after 30): the wait goes back towards the slack within four seconds.
    c = (FGThirdsClock){0};
    fg_thirds_plan(&c, 500, dt, 3, due);
    for (int n = 1; n < 240; n++) { fg_thirds_plan(&c, 500 + n / 60.0, 1 / 60.0, 3, due); assert(due[2] - due[0] < 1 / 60.0); }
    assert(due[0] - (500 + 239 / 60.0) < FG_THIRDS_LEAD + FG_THIRDS_SLACK + 0.002);
    // Far ahead (the title's clock stood still): afresh. One made picture, or none, spread over the frame as well.
    c = (FGThirdsClock){.next = 900};
    fg_thirds_plan(&c, 600, dt, 2, due);
    assert(NEAR(due[0], 600 + FG_THIRDS_LEAD) && NEAR(due[1] - due[0], dt / 2));
    fg_thirds_plan(&c, 600 + dt, dt, 1, due);
    assert(NEAR(due[0], 600 + dt + FG_THIRDS_LEAD) && NEAR(c.next, due[0] + dt));
    // Frame times no title has do not stretch a frame over seconds.
    c = (FGThirdsClock){0}; fg_thirds_plan(&c, 1, 9, 3, due); assert(due[2] < 1.2);
    c = (FGThirdsClock){0}; fg_thirds_plan(&c, 1, NAN, 3, due); assert(isfinite(due[2]) && due[2] < 1.1);
    assert(!fg_thirds_stale(1.0, 1.0, dt, 3) && !fg_thirds_stale(1.010, 1.0, dt, 3) && fg_thirds_stale(1.012, 1.0, dt, 3));
    puts("FG thirds: gate and clock passed");
}
C
"$tmp/clock"
if ! command -v sw_vers >/dev/null 2>&1 || [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 26 ]; then
    echo 'FG thirds: the projection needs macOS 26 or newer, not run'
    exit 0
fi
for shape in ADAPTIVE BALANCED; do for third in 1 2; do
    /usr/bin/clang -O3 -Wall -Wextra -Werror -fobjc-arc "-D$shape" "-DTHIRD=$third" -mmacosx-version-min=26.0 \
        -framework Metal -framework MetalFX -framework Foundation tools/metal/fg-projection/probe.m -o "$tmp/probe"
    "$tmp/probe" 0 > "$tmp/log" 2>&1 || { cat "$tmp/log" >&2; exit 1; }
    grep 'case=[16] rev=1 method=motion' "$tmp/log"
done; done
echo 'FG thirds checks passed'
