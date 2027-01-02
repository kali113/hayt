// Async Metal 4 ray-tracing structure lane (HAYT_MTL4_RT_LANE).
//
// On the Metal 4 command path, acceleration-structure builds, updates, and copies
// marked with K_RT_LANE run in a compute encoder that updates `rl_fence` instead
// of `mtl4_fence`, allowing subsequent non-tracing encoders to overlap them.
// Any dispatch/indirect dispatch or K_PASS flagged with header bit 32 (including merged passes),
// K_RT_JOIN, K_RT_VIEW, K_DRAIN, unmarked structure work, or the next lane encoder waits on `rl_fence`.
//
// Modes:
//   0 / unset: disabled; structures build in stream order.
//   1: narrow lane; only builds/copies touching layer memory run beside the list.
//   2: wide lane; decode/position passes and companion dispatches join the lane,
//      main-order encoders rotate fences (`rl_ring`), and empty compute encoders
//      step past occupied queue slots so later work overlaps long lane encoders.
//
// Adapted from Silica commit f2c12ec8 (GPL-3.0-or-later; see NOTICE).
#pragma once

#if HAYT_HAVE_MTL4

enum {
    RL_PARTS = 32,
    RL_FENCES = 256,
};

// Guarded by submit_lock.
static id<MTLFence> rl_fence;
static uint32_t rl_gen;
static int rl_armed;
static id<MTLFence> rl_empty;
static uint32_t rl_places;
static int rl_adjacent;
static id<MTLFence> rl_ring[2][RL_FENCES];
static uint32_t rl_at[2];

#define RL_N(i) atomic_fetch_add_explicit(&rl_n[i], 1, memory_order_relaxed)

static int rl_mode_parse(const char *e)
{
    if (!e || !*e || !strcmp(e, "0")) return 0;
    if (!strcmp(e, "2")) return 2;
    return 1;
}

static int rl_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("HAYT_MTL4_RT_LANE");
        mode = rl_mode_parse(e);
        if (mode) {
            fprintf(stderr, "hayt_metal: ray tracing structures build beside drawing (HAYT_MTL4_RT_LANE=%s)\n", e);
        }
    }
    return mode;
}

static void rl_reset_for_gen(uint32_t gen)
{
    if (!rl_mode()) return;
    if (rl_fence && rl_gen == gen) return;
    rl_gen = gen;
    rl_fence = [device newFence];
    rl_empty = [device newFence];
    rl_armed = 0;
    rl_places = 0;
    rl_adjacent = 0;
    for (int k = 0; k < 2; k++) {
        for (int i = 0; i < RL_FENCES; i++) rl_ring[k][i] = nil;
    }
}

// Returns the fence an encoder in the main order should update (and subsequent
// encoders should wait on). In wide mode (2), rotates through `rl_ring[which]`
// so a later fence update never blocks behind a long-running lane encoder.
static id<MTLFence> rl_next(id<MTLFence> __strong *fence, int which)
{
    if (rl_mode() != 2) return *fence;
    uint32_t i = rl_at[which]++ % RL_FENCES;
    if (!rl_ring[which][i]) rl_ring[which][i] = [device newFence];
    if (rl_ring[which][i]) *fence = rl_ring[which][i];
    return *fence;
}

#endif // HAYT_HAVE_MTL4
