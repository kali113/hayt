// SPDX-License-Identifier: GPL-3.0-or-later
// Two or three pictures of AMD Redstone between two real ones (HAYT_REDSTONE_FG_FACTOR=3 or 4), for the Metal 4 presenter (mtl4-fx.h). The networks make the one in the middle, as ever. The others come out
// of that and the two real ones on the graphics chip (redstone-times.h), behind its last step and in the same order: the third act where the Neural Engine calculates, the one order of the chip where it does
// not. With two of them they stand at a third and at two thirds, and the middle is calculated and not shown. Each gets the HUD by itself. fg-rows.h says how many there are, and the deferred presenter
// (fg-presenter.h) gives each its time, and leaves out one that comes too late. Under submit_lock.
// After earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt. Not measured by Hayt on any chip.
#pragma once

static BOOL rs_row_able;                            // the last frame could have more than one. Of the presenting thread
static int rs_row_broken;                           // a picture at another time was refused: one is made from now on
static __strong id<MTLTexture> rs_row_out[RL_MORE], rs_row_work;     // the pictures behind the first one, and where one is made ahead of its HUD
static u64 rs_row_out_is[RL_MORE][4], rs_row_work_is[4];

static id<MTLTexture> rs_row_texture(__strong id<MTLTexture> *t, u64 *is, NSUInteger w, NSUInteger h, MTLPixelFormat format, MTLTextureUsage usage, NSMutableArray *retain)
{
    return mfx_ensure_private_tex(t, &is[0], &is[1], &is[2], &is[3], w, h, format, usage, retain);
}
// What `n` pictures behind the first one are drawn to: the place's own over the Neural Engine, for the next picture may begin while they are still drawn from. NO: no memory
static BOOL rs_row_targets(struct rl_place *place, unsigned n, NSUInteger w, NSUInteger h, MTLPixelFormat format, MTLPixelFormat net, MTLTextureUsage usage, NSMutableArray *retain,
                           __strong id<MTLTexture> *more)
{
    if (rs_row_broken || !rs_row_texture(&rs_row_work, rs_row_work_is, w, h, net, usage, retain)) return NO;
    for (unsigned i = 0; i < n; i++) {
        more[i] = place ? rs_row_texture(&place->more[i], place->more_is[i], w, h, format, usage | MTLTextureUsageRenderTarget, retain)
                        : rs_row_texture(&rs_row_out[i], rs_row_out_is[i], w, h, format, usage | MTLTextureUsageRenderTarget, retain);
        if (!more[i]) return NO;
    }
    return YES;
}
// All of them into `to`, in the order they show. `cb` has the last step of the middle one behind it. `hud`: puts the HUD over a picture that stands at `t`. Returns how many there are.
static unsigned rs_row_put(id<MTLCommandBuffer> cb, id<MTLFence> fence, struct redstone_ahead *way, unsigned made, id<MTLTexture> before, id<MTLTexture> now, id<MTLTexture> middle,
                           __strong id<MTLTexture> const *to, void (^hud)(id<MTLTexture> from, id<MTLTexture> into, float t))
{
    for (unsigned i = 0; i < made; i++) {
        const float t = (float)fg_row_time((int)i, (int)made);
        id<MTLTexture> from = middle;
        if (!fg_row_middle((int)i, (int)made)) {
            char why[256] = "";
            from = rs_row_work;
            if (!redstone_times(cb, way, t, before, now, middle, rs_row_work, fence, why, sizeof why)) {
                rs_row_broken = 1;
                fprintf(stderr, "hayt_metal: AMD Redstone makes one picture between every two from now on: %s\n", why);
                hud(middle, to[0], 0.5f);
                return 1;
            }
        }
        hud(from, to[i], t);
    }
    return made;
}
