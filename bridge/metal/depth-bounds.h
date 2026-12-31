// The depth bounds test (OMSetDepthBounds): a sample is dropped where the depth already in the buffer is outside
// [min, max]. Metal has it from Apple family 10 (M5) on, in both of its render encoders, with macOS 26. On an older
// GPU, macOS or SDK nothing here touches the encoder, and the draws run without the test as they did before.
// Always on where Metal has it (no switch).
//
// The recorder (crates/hayt-gpu/src/list/metal.rs) sends K_DEPTH_BOUNDS only when the bounds change within a pass, and
// 0..1 for a pipeline without the test: a title that never asks for it sends none.
#pragma once
#include <string.h>

// The bounds as K_DEPTH_BOUNDS carries them (min | max << 32, float bits, within 0..1): 0..1, an encoder's own state.
#define DEPTH_BOUNDS_OFF 0x3f80000000000000ull

// Whether nothing passes: min above max, which D3D12 defines as a test that always fails and Metal does not allow.
static inline int depth_bounds_none(u64 bounds)
{
    float lo, hi;
    const uint32_t l = (uint32_t)bounds, h = (uint32_t)(bounds >> 32);
    memcpy(&lo, &l, 4);
    memcpy(&hi, &h, 4);
    return !(lo <= hi);
}

#ifdef __OBJC__
static int depth_bounds_on(void)
{
    static int on = -1;
    if (on < 0) {
        int has = 0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) has = gpu_family >= 1010;
#endif
        fprintf(stderr, "hayt_metal: the title uses the depth bounds test: %s (Apple family %d)\n",
                has ? "on" : "not on this GPU, macOS or SDK; its draws run without it", gpu_family - 1000);
        on = has;
    }
    return on;
}

// Brings a render encoder (Metal 3 or 4: the same methods) from bounds `*now` to `next`. Bounds nothing passes put a
// depth-stencil state whose compare is never in the place of `state`, the pipeline's own; the next bounds put it back.
static void depth_bounds_set(id encoder, u64 *now, u64 next, id<MTLDepthStencilState> state)
{
    if (*now == next || !depth_bounds_on()) return;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (depth_bounds_none(next)) {
            static id<MTLDepthStencilState> never;
            if (!never) {
                MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
                d.depthCompareFunction = MTLCompareFunctionNever;
                never = [device newDepthStencilStateWithDescriptor:d];
            }
            [(id<MTLRenderCommandEncoder>)encoder setDepthStencilState:never];
        } else {
            float lo, hi;
            const uint32_t l = (uint32_t)next, h = (uint32_t)(next >> 32);
            memcpy(&lo, &l, 4);
            memcpy(&hi, &h, 4);
            if (depth_bounds_none(*now)) [(id<MTLRenderCommandEncoder>)encoder setDepthStencilState:state];
            [(id<MTLRenderCommandEncoder>)encoder setDepthTestMinBound:lo maxBound:hi];
        }
        *now = next;
    }
#else
    (void)encoder; (void)state;
#endif
}
#endif
