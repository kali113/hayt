#!/bin/sh
# A stick that macOS makes the D-pad (System Settings, Game Controllers) stays a stick for the title
# (bridge/metal/dualsense-sticks.h). Plain C: no controller, no Metal, any host.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/test"; rmdir "$work"' EXIT
"${CC:-clang}" -std=c11 -Wall -Werror -Ibridge/metal -x c - -o "$work/test" -lm <<'C'
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include "dualsense-sticks.h"

enum { UP = 1, DOWN = 2, LEFT = 4, RIGHT = 8 };
static StickTurn turn;
static double sticks[4];
static uint64_t buttons;

// macOS says the larger value of a stick at x, y and the D-pad.
static void on_one(float v[4], float x, float y, int dpad)
{
    const float s[4] = { fmaxf(y, 0), fmaxf(-y, 0), fmaxf(-x, 0), fmaxf(x, 0) };
    for (int i = 0; i < 4; i++) v[i] = dpad >> i & 1 ? 1 : s[i];
}
// The left stick is on the D-pad, which is the D-pad as well.
static int both(float x, float y, int dpad)
{
    float v[4];
    on_one(v, x, y, dpad);
    sticks[0] = 0.3f; sticks[1] = 0;            // where it was when somebody changed the setting: it says that for good
    sticks[2] = -0.5f; sticks[3] = 0.25f;
    buttons = 1 | 4;
    for (int i = 0; i < 4; i++) if (v[i] > 0.5f) buttons |= 64ull << i;
    return stick_stays(&turn, 1, v, true, NULL, false, sticks, &buttons);
}
static bool has(float x, float y, int dpad)
{
    return fabs(sticks[0] - x) < 1e-6f && fabs(sticks[1] - y) < 1e-6f && sticks[2] == -0.5f && sticks[3] == 0.25f &&
           (buttons & 5) == 5 && (int)(buttons >> 6) == dpad;
}

int main(void)
{
    assert(both(0, 0, 0) == 1 && has(0, 0, 0));
    assert(both(0.3f, -0.15f, 0) == 0 && has(0.3f, -0.15f, 0));     // a little way
    both(1, 0, 0); assert(has(1, 0, 0));                            // to its end, and held there
    both(1, 0, 0); assert(has(1, 0, 0));
    both(-1, 0, 0); assert(has(-1, 0, 0));                          // from one end to the other
    both(0.02f, 0.01f, 0); assert(has(0.02f, 0.01f, 0));            // let go
    both(0.02f, 0.01f, RIGHT); assert(has(0, 0, RIGHT));
    both(0.02f, 0.01f, UP | RIGHT); assert(has(0, 0, UP | RIGHT));
    both(0.02f, 0.01f, UP); assert(has(0, 0, UP));
    both(0.4f, 0, UP); assert(has(0.4f, 1, 0));                     // the thumb has gone on to the stick
    both(0, 0, 0); assert(has(0, 0, 0));

    // The right stick and the D-pad have changed places: each is alone.
    float dpad[4], stick[4];
    on_one(dpad, 0, 0, DOWN | LEFT);
    on_one(stick, 0, 1, 0);
    sticks[0] = 0.1f; sticks[1] = 0.2f; sticks[2] = -0.7071f; sticks[3] = -0.7071f;
    buttons = 64;                                                   // the stick's own "up", as the D-pad's element says it
    assert(stick_stays(&turn, 2, stick, false, dpad, false, sticks, &buttons) == 1);
    assert(sticks[0] == (double)0.1f && sticks[1] == (double)0.2f && !sticks[2] && sticks[3] == 1 && buttons >> 6 == (DOWN | LEFT));

    // macOS says so and does not do it: after four values that only a stick has, nothing is turned round any more.
    turn = (StickTurn){0};
    int said = 0;
    const float nothing[4] = {0};
    for (int i = 0; i < 8; i++) {
        sticks[0] = 0.15f + 0.05f * (float)i; sticks[1] = 0;
        buttons = 128;
        const int news = stick_stays(&turn, 1, nothing, true, NULL, false, sticks, &buttons);
        if (news == 2) said++;
        assert((i < 4) == !(sticks[0] > 0 && buttons == 128));
    }
    assert(said == 1);
    // The setting is taken out and put back: a new one.
    sticks[0] = 0.5f;
    assert(!stick_stays(&turn, 0, nothing, true, NULL, false, sticks, &buttons) && sticks[0] == 0.5f);
    assert(stick_stays(&turn, 1, nothing, true, NULL, false, sticks, &buttons) == 1 && !sticks[0]);
    puts("Sticks that macOS makes the D-pad: checks passed");
    return 0;
}
C
"$work/test"
