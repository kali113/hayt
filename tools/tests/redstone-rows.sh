#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# HAYT_REDSTONE_FG_FACTOR=3 and 4 without a Mac, a display or AMD's files: how many pictures a frame has room for (bridge/metal/fg-rows.h), at which times they stand, the clock that shows them, the same
# through a made-up screen with the three pictures that a window has to go round, and how long both networks may take on the Neural Engine then.
set -eu
here="$(cd "$(dirname "$0")/../../bridge/metal" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-redstone-rows.XXXXXX")"
trap 'rm -r "$work"' EXIT
cat > "$work/test.c" <<'C'
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "fg-rows.h"
#include "redstone-spare.h"
#define NEAR(a, b) (fabs((a) - (b)) < 1e-9)

static int after(FGRowGate *g, int frames, int most, int able, double dt, double refresh)
{
    int made = 1;
    for (int i = 0; i < frames; i++) made = fg_row_gate(g, most, able, dt, refresh);
    return made;
}
static int settles(int most, double fps, double hz) { FGRowGate g = {0}; return after(&g, 100, most, 1, 1 / fps, 1 / hz); }
static void gate(void)
{
    // As many as the display has refreshes for, and never more than asked for.
    assert(settles(3, 30, 120) == 3 && settles(3, 40, 120) == 2 && settles(3, 60, 120) == 1 && settles(3, 24, 120) == 3);
    assert(settles(2, 30, 120) == 2 && settles(2, 15, 120) == 2 && settles(9, 15, 120) == 3);
    assert(settles(3, 30, 60) == 1 && settles(3, 20, 60) == 2 && settles(3, 15, 60) == 3);
    // Nothing is known, or the last frame could not have more than one.
    FGRowGate g = {0};
    assert(after(&g, 100, 3, 0, 1 / 30.0, 1 / 120.0) == 1 && after(&g, 100, 3, 1, 1 / 30.0, 0) == 1 && after(&g, 100, 3, 1, NAN, 1 / 120.0) == 1);
    // After eight frames in a row and not before. One frame out of line changes nothing.
    g = (FGRowGate){0};
    assert(after(&g, FG_THIRDS_AFTER - 1, 3, 1, 1 / 30.0, 1 / 120.0) == 1 && after(&g, 1, 3, 1, 1 / 30.0, 1 / 120.0) == 3);
    for (int i = 0; i < 50; i++) assert(after(&g, 7, 3, 0, 1 / 30.0, 1 / 120.0) == 3 && after(&g, 1, 3, 1, 1 / 30.0, 1 / 120.0) == 3);
    // Straight from three to two, and to one, and back.
    assert(after(&g, 8, 3, 1, 1 / 38.0, 1 / 120.0) == 2 && after(&g, 8, 3, 1, 1 / 60.0, 1 / 120.0) == 1 && after(&g, 8, 3, 1, 1 / 38.0, 1 / 120.0) == 2 && after(&g, 8, 3, 1, 1 / 30.0, 1 / 120.0) == 3);
    // Eight that ask for more, some for two and some for three: two, which all of them had room for. The same on the way down.
    g = (FGRowGate){0};
    int made = 1;
    for (int i = 0; i < 8; i++) made = fg_row_gate(&g, 3, 1, i % 2 ? 1 / 30.0 : 1 / 38.0, 1 / 120.0);
    assert(made == 2);
    g = (FGRowGate){ .made = 3 };
    for (int i = 0; i < 8; i++) made = fg_row_gate(&g, 3, 1, i % 2 ? 1 / 60.0 : 1 / 38.0, 1 / 120.0);
    assert(made == 2);
    // Some that ask for more and some for fewer are no eight in a row.
    g = (FGRowGate){ .made = 2 };
    for (int i = 0; i < 100; i++) assert(fg_row_gate(&g, 3, 1, i % 2 ? 1 / 30.0 : 1 / 60.0, 1 / 120.0) == 2);
    // Around a limit it does not go back and forth.
    g = (FGRowGate){0};
    after(&g, 8, 3, 1, 1 / 30.0, 1 / 120.0);
    for (int i = 0; i < 1000; i++) assert(fg_row_gate(&g, 3, 1, i % 40 < 20 ? 0.0318 : 0.0342, 1 / 120.0) == 3);
}
static void times(void)
{
    assert(NEAR(fg_row_time(0, 1), 0.5) && fg_row_middle(0, 1));
    assert(NEAR(fg_row_time(0, 2), 1 / 3.0) && NEAR(fg_row_time(1, 2), 2 / 3.0) && !fg_row_middle(0, 2) && !fg_row_middle(1, 2));
    assert(NEAR(fg_row_time(0, 3), 0.25) && NEAR(fg_row_time(1, 3), 0.5) && NEAR(fg_row_time(2, 3), 0.75) && !fg_row_middle(0, 3) && fg_row_middle(1, 3) && !fg_row_middle(2, 3));
}
static void even(int made)
{
    const double dt = 1 / 30.0;
    double due[FG_ROW_MOST + 1], last = 0;
    FGThirdsClock c = {0};
    srand(5);
    for (int n = 0; n < 3000; n++) {
        const double ready = 100 + n * dt + 0.006 * ((double)rand() / RAND_MAX - 0.5);
        // A cut or a late picture now and then: the real one alone.
        const int count = n % 97 == 50 ? 1 : made + 1;
        fg_thirds_plan(&c, ready, dt, count, due);
        assert(due[0] >= ready + FG_THIRDS_LEAD - 1e-9 && due[0] - ready < FG_THIRDS_LEAD + 0.012);
        for (int i = 1; i < count; i++) assert(NEAR(due[i] - due[i - 1], dt / count));
        assert(!last || due[0] > last);
        last = due[count - 1];
    }
}
// The presenter's own loop (fg_present_thirds) against a screen of `hz`: a picture is asked for when it is next and there is one that is neither on the screen nor waiting for it. Returns how many showed for
// each rendered one; none may come ahead of the one before it, and no real one may be missing.
static double screen(int made, double fps, double hz, double networks, double *worst)
{
    const double dt = 1 / fps, step = 1 / hz;
    enum { N = 600 };
    double on[3] = { 0, 0, 0 };                      // when the last three came to the screen
    double free_at = 0, slots[2] = { 0, 0 };
    int shows = 0;
    FGThirdsClock c = {0};
    srand(11);
    *worst = 0;
    for (int n = 0; n < N; n++) {
        const double called = 10 + n * dt + 0.002 * ((double)rand() / RAND_MAX);
        assert(slots[n % 2] < called + 0.050);       // the title would wait for one of the presenter's two sets longer than that, and lose the frame
        double now = fmax(fmax(called, slots[n % 2]) + networks, free_at), due[FG_ROW_MOST + 1];
        fg_thirds_plan(&c, now, dt, made + 1, due);
        for (int i = 0; i <= made; i++) {
            if (i < made && fg_thirds_stale(now, due[i], dt, made + 1)) continue;
            now = fmax(now, on[(shows + 1) % 3]);    // the one before the last leaves the screen when the last one comes to it
            const double at = ceil(fmax(fmax(now + 0.001, due[i]), on[(shows + 2) % 3] + 0.5 * step) / step) * step;
            if (shows > 40) *worst = fmax(*worst, fabs(at - on[(shows + 2) % 3] - dt / (made + 1)));
            assert(at > on[(shows + 2) % 3]);
            on[shows % 3] = at;
            shows++;
        }
        free_at = slots[n % 2] = now + 0.001;
    }
    return (double)shows / N;
}
int main(void)
{
    gate();
    times();
    even(2);
    even(3);
    double worst;
    const struct { int made; double fps, hz, networks; } all[] = { { 3, 30, 120, 0.006 }, { 3, 30, 120, 0.020 }, { 3, 28, 120, 0.020 }, { 2, 40, 120, 0.006 }, { 2, 38, 120, 0.015 }, { 3, 15, 60, 0.020 }, { 2, 20, 60, 0.010 } };
    for (unsigned i = 0; i < sizeof all / sizeof *all; i++) {
        const double shown = screen(all[i].made, all[i].fps, all[i].hz, all[i].networks, &worst);
        printf("redstone-rows: %dx at %.0f a second on %.0f Hz, ready after %.0f ms: %.3f shown for each rendered one, gaps at most %.1f ms from even\n", all[i].made + 1, all[i].fps, all[i].hz, all[i].networks * 1e3, shown, worst * 1e3);
        assert(shown > all[i].made + 0.98 && worst < 2.01 / all[i].hz);
    }
    // Over the Neural Engine with pictures of our own there is more time for both networks, but never as much as a picture takes.
    for (double took = 0.016; took < 0.1; took += 0.001) assert(rs_spare_late(took) > rs_spare(took) && rs_spare_late(took) < took - 0.006);
    puts("redstone-rows: right");
    return 0;
}
C
"${CC:-cc}" -std=c11 -O1 -Wall -Wextra -Werror -Wno-unused-function -I"$here" "$work/test.c" -o "$work/test" -lm
"$work/test"
