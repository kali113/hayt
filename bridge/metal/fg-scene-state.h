// What fg-scene.h keeps between passes, shared by the Metal 3 and the Metal 4 presenter.
#pragma once

static id<MTLTexture> fg_scene_cover;     // the layer's alpha for the scene in fg_curr_color
static u64 fg_scene_cw, fg_scene_ch, fg_scene_cfmt, fg_scene_cusage;
static id<MTLTexture> fg_scene_cover_spare;   // two more to go round while the Neural Engine still reads one
static u64 fg_scene_csw, fg_scene_csh, fg_scene_csfmt, fg_scene_csusage;
static id<MTLTexture> fg_scene_cover_spare2;
static u64 fg_scene_cs2w, fg_scene_cs2h, fg_scene_cs2fmt, fg_scene_cs2usage;
static const void *fg_scene_target;       // this frame's scene, compared only
static id<MTLTexture> fg_scene_layer;     // the layer cleared after it
static BOOL fg_scene_taken, fg_scene_shown;
static struct { NSUInteger w, h; MTLPixelFormat format; BOOL pq; } fg_scene_out; // the last picture presented
static id<MTLComputePipelineState> fg_scene_pso;
static BOOL fg_scene_failed;
