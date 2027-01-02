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
//   byte 0 (& 0xff): kind (0/1 = MetalFX, 2 = AMD Redstone)
//   byte 1 ((>> 8) & 0xff): math (0 = auto, 1 = m5, 2 = simd [M3/M4], 3 = simd32 [M1/M2])
//   byte 2 ((>> 16) & 0xff): multiplier (0/2 = 2x, 3 = 3x, 4 = 4x)
//   byte 3 ((>> 24) & 0xff): pacing (0/1 = even pacing on, 2 = off)
//   byte 4 ((>> 32) & 0xff): neural (0 = off, 1 = on, 2 = force, 3 = worker)
void redstone_configure(uint64_t mode);
// Whether reserved[0] asks for AMD Redstone.
int redstone_asked(void);
// Configured frame generation multiplier for Redstone (2, 3, or 4; 4 when adaptive auto mode is active).
int redstone_multiplier(void);
// 1: target-Hz adaptive fractional Redstone FG (HAYT_FG_MULTIPLIER=auto).
int redstone_adaptive(void);
// Whether even pacing is enabled for Redstone (1 = on, 0 = off).
int redstone_pacing_enabled(void);
// Neural Engine mode: 0 = off, 1 = on, 2 = force (ignore pacing gate), 3 = worker (out-of-process arm64).
int redstone_neural_asked(void);
// 1: ANE backend is loaded and ready for the last redstone_ready() size.
int redstone_neural(void);
// Setup's paced time for both networks (seconds), or 0 if unavailable.
double redstone_neural_takes(void);
// Its files exist in ~/Library/Application Support/Hayt/redstone (or HAYT_REDSTONE_ROOT) and this Mac can run them; else `why` says what is missing.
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
// Intermediate-time synthesis (redstone-times.h) for 3x/4x Redstone:
// 1 ready, 0 compiling in background, -1 refused.
int redstone_times_ready(MTLPixelFormat format, uint64_t w, uint64_t h);
// Encodes the picture at `t` (0..1) from `before`, `now`, and `middle` (from redstone_make or ANE act 2) into `out`.
// `from_neural` != 0 reads zero-scratch ANE shares from `neural_shares` IOSurface instead of GPU scratch.
// Returns 1 on success, 0 on failure (`why`).
int redstone_times_ex(id<MTLCommandBuffer> commands, float t, id<MTLTexture> before, id<MTLTexture> now,
                      id<MTLTexture> middle, id<MTLTexture> out, id<MTLFence> fence, int from_neural, char *why, size_t room);
int redstone_times(id<MTLCommandBuffer> commands, float t, id<MTLTexture> before, id<MTLTexture> now,
                   id<MTLTexture> middle, id<MTLTexture> out, id<MTLFence> fence, char *why, size_t room);
// 6-DOF positional late-warp extrapolation (now -> T + t_extra, 0-frame holdback):
// returns 1 on success, 0 if skipped/fresh, -1 on failure (`why`).
int redstone_extrapolate(id<MTLCommandBuffer> commands, const struct redstone_picture *picture, float t_extra, char *why, size_t room);
// Async Neural Engine split API (act 0 -> net 0 -> act 1 -> net 1 -> act 2).
struct redstone_ahead;
int redstone_ahead(id<MTLCommandBuffer> commands, const struct redstone_picture *picture, struct redstone_ahead **ahead, char *why, size_t room);
int redstone_act(struct redstone_ahead *ahead, int act, id<MTLCommandBuffer> commands, id<MTLFence> fence, char *why, size_t room);
int redstone_network(struct redstone_ahead *ahead, int which, char *why, size_t room);
void redstone_let_go(struct redstone_ahead *ahead);
// How many of the points looked at fit the camera's movement as it was found, 0 to 1, a few pictures ago.
float redstone_camera_share(void);
// How it computes on this Mac, for the log.
const char *redstone_way(void);

#ifdef __cplusplus
}
#endif
