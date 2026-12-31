// drawable-ahead.h: with frame generation off, who shows which frame when the window's drawables are fetched off the
// presenting thread (HAYT_METAL_DRAWABLE_AHEAD). Plain C, no Metal and no locks: drawable-ahead-show.h does the work
// and holds the lock, tools/tests/drawable-ahead.sh runs this on any system.
//
// A drawable is fetched ahead of the frame that needs it. When it is there, the frame is drawn straight into it: no
// copy, no wait, no delay (DA_STRAIGHT). When it is not, the frame goes into a picture of the bridge's own, and is
// copied into the first drawable that comes once the GPU is done with it (DA_LATE). Rules:
// - Frames are shown in their order. A straight frame's present waits while an older late one is being copied.
// - Nothing queues up. There is one late frame at a time, and none while a finished frame still waits for the display:
//   then the title is ahead of the display and waits for a drawable, as nextDrawable made it. Drawing on would only make
//   every later frame older by the time it is seen, and draw frames nobody sees.
// - A frame the GPU is done with drops every older one that still has no drawable.
#pragma once
#include <stdint.h>

enum { DA_SLOTS = 2, DA_HELD_BACK = 8 };
#define DA_SHOWN_WITHIN 0.05 // s; a finished frame the display never reports holds nobody up longer
enum { DA_FREE, DA_MAKING, DA_READY, DA_COPYING };

typedef struct {
    unsigned long long last;                                    // the newest frame's number; they start at 1
    struct { unsigned long long nr; int state; } late[DA_SLOTS]; // by slot
    unsigned long long back[DA_HELD_BACK];                      // straight frames whose present waits, oldest first
    int backs;
    unsigned long long done, seen;                              // the newest frame drawn and presented, and on the display
    double done_at;
    unsigned long long straights, copies, drops;
} DrawableAhead;

// Frame `nr` is drawn and presented; `now` in seconds.
static void da_done(DrawableAhead *a, unsigned long long nr, double now)
{
    if (nr <= a->done) return;
    a->done = nr;
    a->done_at = now;
}
// The display has shown frame `nr`, and with it every older one.
static void da_seen(DrawableAhead *a, unsigned long long nr) { if (nr > a->seen) a->seen = nr; }

static unsigned long long da_straight(DrawableAhead *a)
{
    a->straights++;
    return ++a->last;
}
static unsigned long long da_late(DrawableAhead *a, unsigned slot)
{
    a->late[slot].nr = ++a->last;
    a->late[slot].state = DA_MAKING;
    return a->last;
}
static int da_slot_of(const DrawableAhead *a, unsigned long long nr)
{
    for (int i = 0; i < DA_SLOTS; i++) if (nr && a->late[i].state != DA_FREE && a->late[i].nr == nr) return i;
    return -1;
}
static int da_open(const DrawableAhead *a)
{
    int n = 0;
    for (int i = 0; i < DA_SLOTS; i++) n += a->late[i].state != DA_FREE;
    return n;
}
// Whether a frame without a drawable may be drawn into a picture of our own now. 0: the title waits for a drawable.
static int da_may_late(const DrawableAhead *a, double now)
{
    return !da_open(a) && (a->done <= a->seen || now - a->done_at > DA_SHOWN_WITHIN);
}
// The late frames older than `nr` that no drawable was given to. The caller gives up what they hold.
static unsigned da_drop_before(DrawableAhead *a, unsigned long long nr)
{
    unsigned gone = 0;
    for (int i = 0; i < DA_SLOTS; i++) {
        if ((a->late[i].state != DA_MAKING && a->late[i].state != DA_READY) || a->late[i].nr >= nr) continue;
        a->late[i].state = DA_FREE;
        gone |= 1u << i;
        a->drops++;
    }
    return gone;
}
// One late frame is over: dropped, failed, or its copy is done.
static void da_end(DrawableAhead *a, unsigned long long nr)
{
    const int i = da_slot_of(a, nr);
    if (i >= 0) a->late[i].state = DA_FREE;
}
// The GPU is done with late frame `nr`. Returns the slots to give up (its own, if it failed).
static unsigned da_made(DrawableAhead *a, unsigned long long nr, int well)
{
    const int i = da_slot_of(a, nr);
    if (i < 0 || a->late[i].state != DA_MAKING) return 0;       // given up since
    if (!well) {
        a->late[i].state = DA_FREE;
        return 1u << i;
    }
    a->late[i].state = DA_READY;
    return da_drop_before(a, nr);
}
// The GPU is done with straight frame `nr`: it has its drawable, so it passes all older ones without.
static unsigned da_straight_made(DrawableAhead *a, unsigned long long nr) { return da_drop_before(a, nr); }

static int da_older_open(const DrawableAhead *a, unsigned long long nr)
{
    for (int i = 0; i < DA_SLOTS; i++) if (a->late[i].state != DA_FREE && a->late[i].nr < nr) return 1;
    return 0;
}
// Straight frame `nr` is with the GPU. 1: present it now; 0: once da_due names it.
static int da_present(DrawableAhead *a, unsigned long long nr)
{
    if ((!a->backs && !da_older_open(a, nr)) || a->backs == DA_HELD_BACK) return 1;
    a->back[a->backs++] = nr;
    return 0;
}
// The next held-back straight frame that may be presented; 0: none.
static unsigned long long da_due(DrawableAhead *a)
{
    if (!a->backs || da_older_open(a, a->back[0])) return 0;
    const unsigned long long nr = a->back[0];
    a->backs--;
    for (int i = 0; i < a->backs; i++) a->back[i] = a->back[i + 1];
    return nr;
}
// The slot whose frame gets the next drawable; -1: none.
static int da_next(const DrawableAhead *a)
{
    int slot = -1;
    for (int i = 0; i < DA_SLOTS; i++)
        if (a->late[i].state == DA_READY && (slot < 0 || a->late[i].nr > a->late[slot].nr)) slot = i;
    return slot >= 0 && a->backs && a->back[0] < a->late[slot].nr ? -1 : slot;
}
static int da_has_ready(const DrawableAhead *a)
{
    for (int i = 0; i < DA_SLOTS; i++) if (a->late[i].state == DA_READY) return 1;
    return 0;
}
static void da_copying(DrawableAhead *a, int slot)
{
    a->late[slot].state = DA_COPYING;
    a->copies++;
}
