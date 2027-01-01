// Pulled mesh passes beside the drawing before them (HAYT_METAL_PULL_OVERLAP), Metal 4 command path, Apple GPU families
// 7 and 8 (M1, M2), which run mesh programs as compute ahead of their pass (HAYT_METAL_MESH_PULL).
//
// A compute encoder waits for all drawing before it (`mtl4_rfence`) and all compute and copies (`mtl4_fence`). The
// kernels of a pulled pass read buffers and write one half of the scratch ring, and nothing else, so of the drawing
// they need only what wrote those buffers and what still reads that half. The recorder (list/metal/pull.rs) knows the
// first and marks the block of kernels:
//
//   PULL_BEGIN  the block's first barrier. PULL_SIDE: the half of the ring its pass draws from.
//   PULL_AHEAD  since the last block without this bit, in the same stream, no draw wrote a buffer or a view, and no
//               kernel here reads a texture. Never on a stream's first block, nor on two neighbours with the same half.
//   PULL_END    the block's last barrier.
//
// With PULL_AHEAD the block's encoder waits for `mtl4_fence` and for the pass that last drew from its half (a fence of
// each half, updated by that pass), not for `mtl4_rfence`. It leaves `mtl4_rfence` to be waited for, so whatever comes
// after it and waited for all drawing still does. Its own pass waits for `mtl4_fence`, as every pass does.
//
// Anything else that asks for a compute encoder (a picture kept for frame generation, a title dispatch) ends the
// block's encoder first and gets one of its own, with every wait. The pass's own indirect records are clamped in the
// block's encoder: they are buffers too.
//
// The Metal 3 path takes the marks for plain barriers, and so does this path where the block joins an open encoder.
//
// Plain C: tools/tests/mesh-pull-overlap.sh runs these rules against a model of the fences. After ZverDVD's
// VICTORY_METAL_MESH_PULL_AHEAD (GPL-3.0-or-later; see NOTICE), the idea alone.
#pragma once

enum {
    PULL_BEGIN = 1 << 11,
    PULL_AHEAD = 1 << 12,
    PULL_SIDE = 1 << 13,
    PULL_END = 1 << 14,
    PULL_MARKS = PULL_BEGIN | PULL_AHEAD | PULL_SIDE | PULL_END,
};

// What one submission knows; zeroed at its start, `drawing` -1.
struct pull_order {
    int known;      // a block that waited for everything has been seen in this submission
    int open;       // a compute encoder opened now is the block's
    int ahead;      // the open compute encoder is one that did not wait for all drawing
    int side;       // the half the block writes
    int drawing;    // the half the next (or open) render pass reads, or -1
    unsigned armed; // the halves whose fence a pass updated since all drawing was last waited for
    int was_render, was_barred; // what stood before the block: the last encoder drew; a barrier among draws is owed
};

// The block's first barrier, with no render encoder open and no compute encoder that is itself `ahead`. `may`: this
// queue has the halves' fences and its passes keep to `mtl4_rfence`. 1: the block runs ahead and its barrier is spent.
static inline int pull_begin(struct pull_order *p, u64 marks, int encoder_open, int may, int was_render, int was_barred)
{
    const int side = (marks & PULL_SIDE) != 0;
    p->drawing = may ? side : -1;
    if (!may || !(marks & PULL_AHEAD) || !p->known || encoder_open) {
        p->open = 0;
        p->known = 1;
        return 0;
    }
    p->open = 1;
    p->side = side;
    p->was_render = was_render;
    p->was_barred = was_barred;
    return 1;
}

// A compute encoder opens: which drawing it waits for, beside `mtl4_fence`. Bit 0: all of it, bit 1: the pass that last
// read the block's half.
static inline int pull_opens(struct pull_order *p, int drawing_armed)
{
    p->ahead = p->open;
    if (p->ahead) return p->armed >> p->side & 1 ? 2 : 0;
    p->armed = 0;
    return drawing_armed ? 1 : 0;
}

// A render encoder ends: the half whose fence it updates, or -1.
static inline int pull_drawn(struct pull_order *p)
{
    const int side = p->drawing;
    p->drawing = -1;
    if (side >= 0) p->armed |= 1u << side;
    return side;
}
