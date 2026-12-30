// Ray structures built beside the drawing that follows them, on the Metal 4 path and Apple family 10 (M5) alone.
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE); their author measured a gain on one M5, we have not.
//
// Structure builds, refits, copies and size writes stood in the one order every encoder keeps (mtl4_fence), so all that
// followed them waited, though the first ray comes much later. A run of commands the stream marks RL_BESIDE goes into a
// compute encoder of its own: it waits like any other (for all before it, the rays of earlier frames that still read a
// structure it refits among it) but updates rl_fence in place of mtl4_fence, so what follows does not wait for it.
//
// What does wait (M4_LANE_JOIN in mtl4-cmd-submit.h, which ends the open encoder and starts one that waits for rl_fence
// and updates mtl4_fence, so that everything after it is covered):
//   - a dispatch whose program may be given a structure: every one not marked RL_NO_RAYS;
//   - a structure command not marked RL_BESIDE (its geometry is title memory, which the title may write meanwhile);
//   - a copy marked RL_READS (a compacted size on its way to title memory);
//   - the view of a top level (K_RT_VIEW).
// A draw cannot wait inside its pass: a submission with a pass marked RL_READS (a draw whose program may trace) waits
// at its start, and nothing is built beside from then on. The same after a queue was replaced or a command buffer
// failed: all is encoded in the one order, as before. Every other family ignores the marks and is encoded as before.
#ifndef HAYT_RT_LANE_H
#define HAYT_RT_LANE_H
// (hayt_family is hayt-family.h's, which the bridge has before this.)

// Header bits of the stream's commands, above their kind and length (crates/hayt-gpu/src/metal/stream.rs).
#define RL_BESIDE  (1ull << 32) // a structure command that may run beside
#define RL_NO_RAYS (1ull << 33) // a dispatch of a program that is given no structure
#define RL_READS   (1ull << 34) // a copy that reads what structure commands write; a pass with a draw that may trace

// Under submit_lock.
static id<MTLFence> rl_fence;      // updated by the encoders that run beside, each after it waited for it
static int rl_armed;               // one of them has updated it, and nothing in the one order has waited since
static int rl_draws_trace;         // a draw may trace: nothing is built beside any more
static _Atomic int rl_failed;      // a command buffer failed: the same
static u64 rl_runs, rl_waits;      // encoders that ran beside, and waits for them

// A submission has a pass with a draw that may trace: nothing is built beside from here on.
static void rl_draw_traces(void)
{
    if (!rl_draws_trace) fprintf(stderr, "hayt_metal: a draw may trace rays: ray structures are built in the list's order from now on\n");
    rl_draws_trace = 1;
}

// Whether this submission may put structure work beside. `generation`: the queue's (1 until one is replaced).
static int rl_usable(uint32_t generation)
{
    static int family = -1;
    if (family < 0) family = hayt_family(device) == 1010;
    if (generation != 1) rl_armed = 0; // the queue before is gone, and its encoders with it
    if (!family || generation != 1 || rl_draws_trace || atomic_load(&rl_failed)) return 0;
    if (!rl_fence) rl_fence = [device newFence];
    return rl_fence != nil;
}

static void rl_note(u64 *count, const char *what)
{
    if ((*count)++ % 20000 == 0) fprintf(stderr, "hayt_metal: ray structures beside the drawing: %llu %s\n", (unsigned long long)*count, what);
}
#endif
