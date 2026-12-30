// SPDX-License-Identifier: GPL-3.0-or-later
// AMD's frame generation ("Redstone") beside Apple's: all the bridge knows of it. Its model and its programs are never part
// of this repository: bridge/redstone/install.sh makes ~/Library/Application Support/Hayt/redstone on each Mac.
// Without that folder nothing here does anything. redstone-glue.h has the other side. Every call is under the bridge's submit lock.
#pragma once
#import <Metal/Metal.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Configure from reserved[0] of hayt_bridge_config:
//   low byte (& 0xff): kind (0/1 = MetalFX, 2 = AMD Redstone)
//   byte 1 ((>> 8) & 0xff): math (0 = auto, 1 = m5, 2 = simd [M3/M4], 3 = simd32 [M1/M2])
//   byte 2 ((>> 16) & 0xff): 1 = both networks may be calculated by the Neural Engine, where Setup found it right and in time on this Mac
//   byte 3 ((>> 24) & 0xff): 3 or 4 = so many pictures shown for each of the title's, where the display has room for them (fg-rows.h); anything else = 2
void redstone_configure(uint64_t mode);
// How many pictures that asks for: 2, 3 or 4.
int redstone_pictures(void);
// Whether reserved[0] asks for AMD Redstone.
int redstone_asked(void);
// Its files exist in ~/Library/Application Support/Hayt/redstone and this Mac can run them; else `why` says what is missing.
int redstone_there(id<MTLDevice> device, char *why, size_t room);

// Its own depth and motion, taken from the upscale's: near / distance for a near plane of 0.1, and pixels of the render size. Textures 0 depth,
// 1 motion, 2 depth out (R32Float), 3 motion out (RG16Float), buffer 0 the arguments, threadgroups of 8 x 8. Nil until the program is made.
struct redstone_take { uint32_t w, h; float mv_sx, mv_sy, z_scale, z_bias; };
id<MTLComputePipelineState> redstone_take_program(int depth_is_r32f);
struct redstone_take redstone_take_args(uint32_t w, uint32_t h, float mv_sx, float mv_sy, float near_plane, float far_plane, int reversed);

// 1 ready for pictures of this format and size, 0 being made in the background, -1 refused (`why`).
int redstone_ready(MTLPixelFormat format, uint64_t w, uint64_t h, uint64_t in_w, uint64_t in_h, char *why, size_t room);

// The list of whole wires below: this many at most.
enum { REDSTONE_WIRES = 131072, REDSTONE_WIRES_BYTES = 16 + REDSTONE_WIRES * 8 };
struct redstone_picture {
    __unsafe_unretained id<MTLTexture> now, before, depth, motion, out;
    __unsafe_unretained id<MTLTexture> depth_before;   // the `depth` of the last call that did not return -1. Nil: overwritten since, or AMD's own last step is wanted
    __unsafe_unretained id<MTLFence> fence;      // waited for before all of it, updated behind it
    float fov;                                   // vertical, in degrees
    int reset;                                   // nothing before this one counts
    // Every pixel of a wire, for a wire thinner than a pixel is in depth and motion only in places: the size of an indirect call of 64 threads each,
    // how many there are, then x | y << 16 in pixels of `now` and the title's depth of each. They are written into `depth` and `motion`, as part of
    // the world that stands still. `take` turns that depth into ours. Nil: none.
    __unsafe_unretained id<MTLBuffer> wires;
    struct redstone_take take;
};
// 1: `out` gets the picture between `before` and `now`. 0: `now` begins a history, there is none this time. -1: nothing was encoded (`why`).
// `before` has to be the `now` of the last call.
int redstone_make(id<MTLCommandBuffer> commands, const struct redstone_picture *picture, char *why, size_t room);

// The same picture with both networks on the Neural Engine, in three acts of the graphics chip, so that the title can go on meanwhile (redstone-turn.h, redstone-late.h).
// Whether the last size made ready can do that here.
int redstone_neural(void);
// What both networks took there in Setup's test, at the pace of a title (s). 0: nobody measured it.
double redstone_neural_takes(void);
// Act 0 into `commands`, as redstone_make, and with the same answer; after a 1 `*to` is this picture until redstone_let_go. One picture at a time: the next act 0, or the
// next redstone_make, comes when act 2 is done or was left out.
struct redstone_ahead;
int redstone_ahead(id<MTLCommandBuffer> commands, const struct redstone_picture *picture, struct redstone_ahead **to, char *why, size_t room);
// Whether act 2 looks at the depth and the motion too (our own last step, 1280x720 -> 1920x1080 alone). They are the next picture's by then: so whoever goes on meanwhile copies
// all three behind act 0, and says where the copies are. Without that act 2 needs the ones of redstone_picture as they were.
int redstone_ahead_looks(const struct redstone_ahead *of);
void redstone_ahead_keeps(struct redstone_ahead *of, id<MTLTexture> depth, id<MTLTexture> depth_before, id<MTLTexture> motion);
// Act 1 or 2 into a command buffer of any queue, which is committed when the network ahead of it is done. `fence`: as in redstone_picture, or nil. 0: refused (`why`).
int redstone_act(struct redstone_ahead *of, int act, id<MTLCommandBuffer> commands, id<MTLFence> fence, char *why, size_t room);
// Calculates network 0 (when act 0 is done) or 1 (when act 1 is), on the thread that calls. 0: it failed (`why`). Not under the submit lock.
int redstone_network(struct redstone_ahead *of, int which, char *why, size_t room);
void redstone_let_go(struct redstone_ahead *of);

// Pictures at other times than the middle, out of the one that the networks made (redstone-times.h).
// 1 it can, for pictures of this format and size, 0 not yet (the first question has it made in the background), -1 never.
int redstone_times_ready(MTLPixelFormat format, uint64_t w, uint64_t h);
// Writes the picture at `t` (0 to 1) between `before` and `now` into `out`, which is like `middle`: the `out` of the last redstone_make, or of the last act 2 of `of` (NULL: the first of these). Behind that
// in the same command buffer. `fence`: waited for before and updated behind it. 0: nothing was put in (`why`).
int redstone_times(id<MTLCommandBuffer> commands, struct redstone_ahead *of, float t, id<MTLTexture> before, id<MTLTexture> now, id<MTLTexture> middle, id<MTLTexture> out,
                   id<MTLFence> fence, char *why, size_t room);

// How many of the points looked at fit the camera's movement as it was found, 0 to 1, a few pictures ago.
float redstone_camera_share(void);
// How it computes on this Mac, for the log.
const char *redstone_way(void);

#ifdef __cplusplus
}
#endif
