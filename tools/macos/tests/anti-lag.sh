#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Anti-lag (tools/metal/bridge/anti-lag.h and anti-lag-glue.h): how long a title is held ahead of its look at the controller. A title of three steps, the
# bridge and the graphics chip run in a time of their own, five minutes of it in a moment, with nothing on the screen and nothing on the real chip.
set -eu
cd "$(dirname "$0")/../../.."
check=$(mktemp "${TMPDIR:-/tmp}/hayt-anti-lag.XXXXXX")
trap 'rm -f "$check"' EXIT
clang -std=c11 -D_DARWIN_C_SOURCE -O1 -Wall -Werror -Wno-unused-function -DAL_TEST -x c -o "$check" - <<'C'
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
typedef int NTSTATUS;
static double T;                        // the time it is
static u64 now_ns(void) { return (u64)llround(T * 1e9); }
static void until(double then);
static void al_sleep(double seconds) { until(T + seconds); }
#include "bridge/metal/anti-lag.h"
#include "bridge/metal/anti-lag-glue.h"

static int bad;
static void is(int right, const char *what) { if (!right) { bad++; printf("wrong: %s\n", what); } }
static void near(double got, double want, double off, const char *what) { if (!(fabs(got - want) <= off)) { bad++; printf("wrong: %s: %.3f ms and not %.3f\n", what, got * 1e3, want * 1e3); } }
static unsigned seed;
static double noise(void)               // -1 to 1, mostly near 0
{
    double sum = 0;
    for (int i = 0; i < 4; i++) { seed = seed * 1664525u + 1013904223u; sum += (seed >> 8) / 16777216.0 - .5; }
    return sum / 2;
}

// The title looks at the controller and works out the world, records the picture, and hands it over: three threads, each of which waits for the one behind
// it to take what it has made. `clock`: its own (0: none). `chip`: what the graphics chip takes for the title's work, `pair`: for the made picture and the
// real one. `rough`: how much all of it changes from picture to picture. `hitch`: once in so many the world takes 30 ms more.
typedef struct { double world, record, clock, chip, pair, rough; int hitch; } Title;
typedef struct { int n, wrong; double look, apart; } Side;              // look: from the look at the controller to the chip being done
enum { PARTS = 9, MOST = 20000 };
enum { LOOK, WORLD, RECORD, BEGIN, HANDS, PART, READY, PRESENT, PAIR };
typedef struct { double at, from; int what; unsigned nr, part; u64 which; } Event;
static Event line[256];
static int lines;
static void comes(Event e)
{
    if (lines == 256) abort();
    int i = lines++;
    for (; i > 0 && line[i - 1].at < e.at; i--) line[i] = line[i - 1];  // the next one is the last
    line[i] = e;
}
static Title title;
static struct Picture { double asked, went, world, recorded, begun, ready, presented, to, slack, closed[PARTS]; int taken; } all[MOST + 2];
static double chip, bridge, tick;       // when each is free; the last tick of the clock
static unsigned tick_nr, count;
static Side side[2];
static void record(unsigned k)          // may the second step begin with picture k?
{
    struct Picture *p = &all[k], *b = &all[k - 1];
    if (p->recorded || !p->world || (k > 1 && !b->begun)) return;
    p->recorded = fmax(p->world, k > 1 ? fmax(b->begun + .002, b->closed[PARTS - 1]) : 0);
    comes((Event){ .at = p->recorded, .what = RECORD, .nr = k });
}
static void hand_over(unsigned k)       // may the third?
{
    struct Picture *p = &all[k];
    if (p->taken || !p->closed[0] || (k > 1 && !all[k - 1].presented)) return;
    p->taken = 1;
    comes((Event){ .at = fmax(p->recorded + .0002, k > 1 ? all[k - 1].presented + .00005 : 0), .what = BEGIN, .nr = k });
}
static void handle(Event e)
{
    const unsigned k = e.nr;
    struct Picture *p = &all[k];
    switch (e.what) {
    case LOOK:
        p->asked = T;
        anti_lag(&(struct anti_lag_args){ .what = 2, .picture = tick_nr, .tick = (int64_t)llround((tick - T) * 1e9), .apart = (u64)llround(title.clock * 1e9) });
        p->went = T;
        comes((Event){ .at = T + title.world * (1 + title.rough * noise()) + (title.hitch && k % title.hitch == 0 ? .03 : 0), .what = WORLD, .nr = k });
        break;
    case WORLD: p->world = T; record(k); break;
    case RECORD: {
        const double takes = title.record * (1 + title.rough * noise());
        for (int i = 0; i < PARTS; i++) p->closed[i] = T + takes * (i ? (double)i / (PARTS - 1) : .05);
        if (k < MOST) comes((Event){ .at = T + .0005, .what = LOOK, .nr = k + 1 });
        hand_over(k);
        break;
    }
    case BEGIN: p->begun = T; p->slack = 1; record(k + 1); comes((Event){ .at = fmax(T, p->closed[0]), .what = HANDS, .nr = k }); break;
    case HANDS: {
        static double work;
        if (!e.part) {
            anti_lag(&(struct anti_lag_args){ .what = 0, .picture = k, .ago = (u64)llround((T - p->closed[0]) * 1e9) });
            work = title.chip * (1 + title.rough * .5 * noise());
        }
        p->slack = fmin(p->slack, T - p->closed[e.part]);
        al_takes(0);
        const u64 which = al_part();
        const double from = fmax(chip, T + (chip < T ? .0006 : .0001));
        chip = from + work / PARTS;
        comes((Event){ .at = chip, .what = PART, .nr = k, .which = which, .from = from });
        if (e.part + 1 < PARTS) comes((Event){ .at = fmax(T + .0002, p->closed[e.part + 1]), .what = HANDS, .nr = k, .part = e.part + 1 });
        else comes((Event){ .at = T + .0001, .what = READY, .nr = k });
        break;
    }
    case PART: al_part_over(e.which, e.from, T, 1); break;
    case READY:
        p->ready = T;
        if (title.clock > 0) {          // it ticks on a grid; a picture that comes late goes at once
            tick += title.clock;
            if (tick < T) tick += floor((T - tick) / title.clock) * title.clock;
            tick_nr = k;
        }
        comes((Event){ .at = title.clock > 0 ? fmax(T, tick) : T, .what = PRESENT, .nr = k });
        break;
    case PRESENT: {
        if (k > 1 && !all[k - 1].to) { comes((Event){ .at = T + .0002, .what = PRESENT, .nr = k }); break; }       // the chip gets one ahead at most
        anti_lag(&(struct anti_lag_args){ .what = 1, .picture = k, .ago = (u64)llround((T - p->ready) * 1e9), .tick = (int64_t)llround((tick - T) * 1e9), .apart = title.clock > 0, .slack = (u64)llround(p->slack * 1e9) });
        p->presented = T;
        al_presents(++count, k);
        al_got(k, now_ns(), now_ns() + 200000);
        al_sends(k, 0);
        al_sends(k, 1);
        const double from = fmax(chip + .0001, T + (chip < T ? .0008 : .0003));
        chip = from + title.pair;
        comes((Event){ .at = chip, .what = PAIR, .nr = k, .which = count, .from = from });
        hand_over(k + 1);
        break;
    }
    case PAIR: {
        p->to = T;
        al_pair_over('g', e.which, e.from, T - .0003, 1);
        al_pair_over('p', e.which, T - .0003, T, 1);
        int settled;
        Side *s = &side[al_side(T, &settled)];
        if (k < 300 || !settled) break;
        s->n++;
        s->look += T - p->went;
        s->apart += T - all[k - 1].to;
        s->wrong += !al_test_off && (al_titles[k % AL_RING].nr != k || fabs(al_titles[k % AL_RING].origin - p->went) > 1e-6);
        break;
    }
    }
}
static void until(double then)
{
    while (lines && line[lines - 1].at <= then) { const Event e = line[--lines]; T = fmax(T, e.at); handle(e); }
    T = fmax(T, then);
}
// Five minutes, held and not held in turn, ten seconds each. `least`: so much later at least it looks, in seconds; `cost`: so much of its speed at most
static void compare(const char *name, Title t, double least, double most, double cost)
{
    title = t;
    seed = 7;
    lines = 0;
    count = tick_nr = 0;
    memset(all, 0, sizeof all);
    memset(side, 0, sizeof side);
    memset(&al_state, 0, sizeof al_state);
    memset(al_ring, 0, sizeof al_ring);
    memset(al_titles, 0, sizeof al_titles);
    memset(al_looks, 0, sizeof al_looks);
    al_look_n = al_aheads = al_presented = al_nr = 0;
    chip = bridge = tick = T += 100;
    const double end = T + 300;
    comes((Event){ .at = T, .what = LOOK, .nr = 1 });
    // First without being held, then held.
    al_test_off = 1;
    const double half = T + (end - T) / 2;
    while (lines && T < half) until(line[lines - 1].at);
    al_test_off = 0;
    while (lines && T < end) until(line[lines - 1].at);
    const double off = side[0].look / side[0].n, on = side[1].look / side[1].n, rate = side[0].n / side[0].apart, lost = 1 - side[1].n / side[1].apart / rate;
    printf("%-46s %4.1f pictures/s, from the look to done %5.1f ms, with anti-lag %5.1f, %+.1f %% pictures\n", name, rate, off * 1e3, on * 1e3, -lost * 1e2);
    if (off - on < least || off - on > most) { bad++; printf("wrong: %s: %.1f ms less and not %.0f to %.0f\n", name, (off - on) * 1e3, least * 1e3, most * 1e3); }
    if (lost > cost) { bad++; printf("wrong: %s: costs %.1f %% and not at most %.1f\n", name, lost * 1e2, cost * 1e2); }
    if (side[0].wrong + side[1].wrong > (side[0].n + side[1].n) / 100) { bad++; printf("wrong: %s: %d looks of %d with the wrong picture\n", name, side[0].wrong + side[1].wrong, side[0].n + side[1].n); }
}

int main(void)
{
    // Always on; the test's al_test_off gives the unheld baseline to compare with.
    // Two of three parts side by side, the second over before the first: 6 ms are covered, not 9
    ALFrame f = { .nr = 5, .origin = .9, .asked = .9, .parts = 3, .part = { { .950, .951, .952, 1.000, 1.004 }, { .951, .952, .953, 1.001, 1.003 }, { .952, .953, .954, 1.004, 1.006 } } };
    near(al_work(&f, 0), .006, 1e-9, "parts side by side count once");
    near(al_work(&f, 1.002), .004, 1e-9, "and only behind the pair before");
    // A part that the chip had to wait for leaves no room, however long the chip took to begin; the pair behind it follows at once
    ALFrame g = { .nr = 5, .asked = .9, .origin = .9, .ready = .980, .called = 1.0, .got = 1.0, .sent = 1.0005, .from = 1.0206, .to = 1.0246, .parts = 2, .part = { { .950, .950, .9501, .9502, .960 }, { .9999, 1.0, 1.0001, 1.0006, 1.0206 } } };
    near(al_room(&g, .9400), 0, 2e-4, "a part the chip waited for leaves no room");
    g.part[0] = (ALPart){ .950, .950, .9501, .9502, 1.000 };
    g.part[1] = (ALPart){ .9799, .9800, .9801, 1.0001, 1.0206 };
    near(al_room(&g, .9400), 0, 2e-4, "the first part is what the chip waited for");
    g.part[0].from = .9700;
    near(al_room(&g, .9695), .0195, 6e-4, "the room up to when the chip was free");

    // The title's clock is what everything waits for: two pictures less stand in line, and none is lost
    compare("clock 30, chip 26 ms, title 25 ms", (Title){ .016, .009, 1 / 30., .022, .0044, .1, 0 }, .050, .064, .002);
    compare("clock 60, chip 13 ms, title 10 ms", (Title){ .006, .004, 1 / 60., .010, .003, .1, 0 }, .025, .034, .002);
    // The chip is
    compare("chip 32 ms, title 25 ms", (Title){ .016, .009, 0, .028, .0044, .1, 0 }, .060, .090, .015);
    compare("chip 32 ms, title 25 ms, rough", (Title){ .016, .009, 0, .028, .0044, .3, 0 }, .060, .090, .015);
    compare("clock 30, chip 38 ms, title 25 ms", (Title){ .016, .009, 1 / 30., .034, .0044, .1, 0 }, .070, .110, .015);
    compare("clock 30, chip 66 ms, title 30 ms", (Title){ .020, .010, 1 / 30., .060, .006, .1, 0 }, .140, .200, .015);
    // The title is: nothing to win, and nothing may be lost
    compare("chip 15 ms, title 39 ms", (Title){ .030, .009, 0, .012, .003, .1, 0 }, -.001, .002, .002);
    // Hitches of its own: no reason to be careful
    compare("clock 30, chip 30 ms, a hitch in 40", (Title){ .016, .009, 1 / 30., .026, .0044, .1, 40 }, .045, .064, .006);

    // After a gap everything known is forgotten, and the lines of the log count no picture with what an older one has left behind
    compare("clock 30, chip 30 ms, before a gap", (Title){ .016, .009, 1 / 30., .026, .0044, .1, 0 }, .045, .064, .002);
    memset(al_ring, 0, sizeof al_ring);
    memset(al_sums, 0, sizeof al_sums);
    const unsigned had = al_state.needs, nr = al_state.nr + 1;
    const double from = al_state.from + .25;
    al_ring[nr % AL_RING] = (struct al_picture){ .f = { .nr = nr, .from = from, .to = from + .004, .parts = 1 }, .closed = 1 };
    al_titles[nr % AL_RING] = (struct al_title){ .nr = nr, .asked = from - .06, .origin = from - .05, .ready = from - .03, .settled = 1 };
    al_settle();
    is(had && !al_state.needs && al_state.nr == nr && !al_sums[0].n && !al_sums[1].n, "a picture after a gap is not counted");

    // A picture handed over in many small groups (HAYT_EARLY_SUBMIT) is known whole up to AL_PARTS, each part by its own number; one part more and it is not
    memset(al_ring, 0, sizeof al_ring);
    al_presents(1, 700);
    al_takes(0);
    for (int i = 0; i < AL_PARTS; i++) al_part_over(al_part(), T + i * 1e-5, T + (i + 1) * 1e-5, 1);
    const ALFrame *many = &al_ring[701 % AL_RING].f;
    is(AL_PARTS > 150 && many->parts == AL_PARTS && !many->lost, "a picture of many parts is known whole");
    near(al_work(many, T), AL_PARTS * 1e-5, 1e-9, "and all of its parts count");
    is(al_part() == 0 && many->lost, "a part too many is told");

    // Nothing is held before enough is known, after a gap, or with a picture that is not whole
    ALState s;
    memset(&s, 0, sizeof s);
    is(al_hold(&s, 1, 1, NULL, 0) == 0, "nothing is known at first");
    for (unsigned k = 1; k <= 60; k++) {
        ALFrame p = { .nr = k, .asked = k * .035 - .05, .origin = k * .035 - .05, .ready = k * .035 - .03, .called = k * .035 - .001, .got = k * .035 - .001, .sent = k * .035 - .0005, .from = k * .035, .made = k * .035 + .003, .to = k * .035 + .004, .parts = 1,
                      .part = { { k * .035 - .035, k * .035 - .035, k * .035 - .0345, k * .035 - .030, k * .035 - .0001 } } };
        is(al_done(&s, &p) == (k > 1), "every picture but the first teaches something");
    }
    is(al_knows(&s), "sixty pictures are enough");
    is(al_hold(&s, 67, 61 * .035, NULL, 0) == 0, "too far ahead of what is known");
    const unsigned needs = s.needs;
    ALFrame p = { .nr = 61, .from = 61 * .035, .to = 61 * .035 + .004, .lost = 1 };
    is(!al_done(&s, &p) && s.needs == needs && s.nr == 61, "nothing is learned of a picture that is not whole");
    p = (ALFrame){ .nr = 75, .from = 75 * .035, .to = 75 * .035 + .004 };
    is(!al_done(&s, &p) && !al_knows(&s) && al_hold(&s, 76, 75 * .035 + .001, NULL, 0) == 0, "after a gap it learns anew");
    if (bad) return 1;
    puts("Anti-lag checks passed");
    return 0;
}
C
"$check"
