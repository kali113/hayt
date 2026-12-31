// HAYT_METALFX_FG_FAST_GATE (on; 0 turns it off): no made picture while the whole picture moves too fast to make one well.
// Pure C, tested by tools/tests/fg-fast-gate.sh. The idea and the first limits come from an earlier GPL-3.0-or-later project
// (see NOTICE).
//
// wmMotionRisk (projected.h) looks at 96 x 54 places of each rendered frame's motion. FG_FAST: more than half of them moved
// further than 1/20 of the picture's width since the frame before (128 of 2560 pixels). FG_BRISK: more than 3/80 (96).
// Half of the places, so that a car passing by or a road running out under a still sky keeps its made pictures: only a turning
// camera moves the whole picture. Places without a usable motion count as still.
// The answer comes back when the GPU is done with the frame, so the first picture or two of a turn may still be made.
#ifndef HAYT_FG_FAST_GATE_H
#define HAYT_FG_FAST_GATE_H
#include <stdint.h>

enum { FG_RISK = 1u, FG_FAST = 2u, FG_BRISK = 4u }; // the bits of wmMotionRisk's word
enum { FG_FAST_CALM = 3 };                          // so many calm frames in a row before pictures are made again

// `left`: calm frames still wanted, 0 while pictures are made. Returns what is left after a frame with this word.
static inline unsigned fg_fast_next(unsigned left, uint32_t word)
{
    if (word & FG_FAST) return FG_FAST_CALM;
    if (!left) return 0;
    return word & FG_BRISK ? FG_FAST_CALM : left - 1;
}
#endif
