// HAYT_METALFX_FG_FACTOR=3: whether a rendered frame has room for two made pictures on this display, and when each of its
// pictures is due. After earlier GPL-3.0-or-later projects (see NOTICE), measured there on Apple family 10 (an M5 Pro) only.
// Plain C, so that tools/tests/fg-thirds.sh can try it without a Mac. All times are seconds on one clock.
#pragma once
#include <math.h>

enum { FG_THIRDS_AFTER = 8 }; // frames in a row that must ask for a change before it is made

typedef struct {
    int on, run;
} FGThirdsGate;

// `able`: the last frame could have two made pictures (the settle step made its one, or both). `dt`: smoothed time of a
// rendered frame, `refresh`: the display's shortest interval, 0 unknown. Three pictures need three refreshes: 40 frames a
// second or fewer at 120 Hz, 20 at 60 Hz. The two limits lie apart, as a change of the presenter costs a frame.
static int fg_thirds_gate(FGThirdsGate *g, int able, double dt, double refresh)
{
    int room = able && refresh > 0 && isfinite(dt) && dt >= 3 * refresh * (g->on ? 0.94 : 0.98);
    g->run = room != g->on ? g->run + 1 : 0;
    if (g->run >= FG_THIRDS_AFTER) {
        g->on = room;
        g->run = 0;
    }
    return g->on;
}

typedef struct {
    double next; // when the next frame's first picture is due if it comes in time; 0: start afresh
    double step; // from the last picture of the frame before to `next`
} FGThirdsClock;

// From now to the first picture. Its copy waits on the GPU behind the title's next frame: with 2 ms one first picture in
// ten came a step of the display late (M5 Pro, 30 rendered frames a second at 22 ms of GPU each).
#define FG_THIRDS_LEAD 0.006
#define FG_THIRDS_SLACK 0.003 // what a picture may come early by and be left alone, against uneven frame times

// Fills due[0..count) for a frame whose `count` pictures (made ones, then the real one) are ready at `ready`, spread evenly
// over `dt`. A late frame moves the clock back at once. One that comes early keeps the cadence, and the wait for it shrinks
// by a thirtieth each time. A longer wait, such as a hitch leaves behind, shrinks by a third of a step each time: gone
// within a second, and no picture is due before the one shown last (the display would drop one of the two).
static void fg_thirds_plan(FGThirdsClock *c, double ready, double dt, int count, double *due)
{
    if (!(dt > 0.004)) dt = 0.004;
    if (dt > 0.125) dt = 0.125;
    if (count < 1) count = 1;
    double soonest = ready + FG_THIRDS_LEAD, start = c->next, step = dt / count;
    if (!(start > soonest)) start = soonest;
    else if (start > soonest + 0.5) start = soonest; // no wait of ours: the clock itself jumped
    else if (start > soonest + FG_THIRDS_SLACK) {
        double more = start - soonest - FG_THIRDS_SLACK;
        // (of the shorter step: one picture after three would otherwise be due with the last of them)
        start -= more > step ? (c->step > 0 && c->step < step ? c->step : step) / 3 : more / 30;
    }
    for (int i = 0; i < count; i++) due[i] = start + i * step;
    c->next = start + count * step;
    c->step = step;
}

// A made picture whose time has gone by a whole step only delays those after it.
static int fg_thirds_stale(double now, double due, double dt, int count) { return now > due + dt / count; }
