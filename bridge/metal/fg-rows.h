// SPDX-License-Identifier: GPL-3.0-or-later
// HAYT_REDSTONE_FG_FACTOR=3 or 4: how many pictures AMD Redstone makes between two rendered ones on this display, and at which times. fg-thirds.h has the clock they go by.
// Plain C, so that tools/tests/redstone-rows.sh can try it without a Mac. All times are seconds.
// After earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt. Not measured by Hayt on any chip.
#pragma once
#include <math.h>
#include "fg-thirds.h"

enum { FG_ROW_MOST = 3 };

typedef struct {
    int made; // 0: as 1
    int run, near; // frames in a row that ask for more (or for fewer), and the least change that any of them asked for
} FGRowGate;

// `most`: 2 or 3 made pictures at the most. `able`: the last frame could have that many. `dt`: smoothed time of a rendered frame, `refresh`: the display's shortest interval, 0 unknown. Each picture needs a
// refresh of its own, the rendered one as well: 4x at 120 Hz up to 30 rendered frames a second, 3x up to 40. The limits for more and for fewer lie apart, as a change of the presenter costs a frame.
static int fg_row_gate(FGRowGate *g, int most, int able, double dt, double refresh)
{
    if (most > FG_ROW_MOST) most = FG_ROW_MOST;
    if (g->made < 1) g->made = 1;
    int want = 1;
    if (able && refresh > 0 && isfinite(dt))
        for (want = most; want > 1; want--)
            if (dt >= (want + 1) * refresh * (want <= g->made ? 0.94 : 0.98)) break;
    if (want < 1) want = 1;
    if (want == g->made || (g->run && (want > g->made) != (g->near > g->made))) g->run = 0;
    if (want == g->made) return g->made;
    if (!g->run || (want > g->made ? want < g->near : want > g->near)) g->near = want;
    if (++g->run >= FG_THIRDS_AFTER) {
        g->made = g->near;
        g->run = 0;
    }
    return g->made;
}

// When picture `i` of `made` stands between the two rendered ones, 0 to 1. The networks make the one at a half; the others come out of it.
static double fg_row_time(int i, int made) { return (i + 1.0) / (made + 1.0); }
static int fg_row_middle(int i, int made) { return 2 * (i + 1) == made + 1; }
