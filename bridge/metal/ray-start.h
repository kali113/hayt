// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// What a program that traces rays starts behind, on chips that lose work there (Apple family 9: M3 and M4).
//
// On an M4 Pro every hang that could be placed began at a program that traces rays. A test without the game stood still 23
// times: 16 times an encoder of a few microseconds had run right ahead of the rays, 3 times two small passes that draw, and
// never one that traced rays itself, though a quarter of all starts were like that. So once the GPU has lost an order,
// nothing short runs right ahead of rays any more: the encoder that is open is ended ahead of them, with a program of one
// thread at its end that takes some 100 us, and rays that begin behind a pass that draws get such an encoder of its own in
// between. 191 of 207 losses in the logs of these chips came within ten minutes of another one, so who has none pays
// nothing. It costs about 0.4 ms a picture. Not proven: how often a chip stops before and behind the line in the log says
// whether it helps. No barrier is left out, there is only more waiting. Metal 4 command path.
//
// HAYT_METAL_RAY_START: 0 never, 1 once an order was lost (HardwarePolicy on Apple family 9), 2 from the start on.
// Changed for Hayt from earlier GPL-3.0-or-later projects (see NOTICE).
// Which compute pipelines trace rays: TRACES_RAYS and RAYS_BIND_BIT (bridge-preamble.h).

static _Atomic int ray_start_lost;
static int ray_start_set(void)
{
    static int n = -1;
    if (n < 0) { const char *e = getenv("HAYT_METAL_RAY_START"); n = e ? atoi(e) : 0; if (n < 0 || n > 2) n = 0; }
    return n;
}
static inline int ray_start_now(void)
{
    const int n = ray_start_set();
    return n == 2 || (n == 1 && atomic_load_explicit(&ray_start_lost, memory_order_relaxed));
}
// The GPU has lost an order. Any thread.
static void ray_start_error(u64 serial)
{
    if (ray_start_set() != 1 || atomic_exchange(&ray_start_lost, 1)) return;
    fprintf(stderr, "hayt_metal: submission %llu was lost: from here on nothing short runs right ahead of ray tracing, until the title "
                    "is started again (HAYT_METAL_RAY_START)\n", serial);
}
// The program that takes its time, on the encoder's argument table: slot 0 is another one behind it. submit_lock held.
// 0: there is none, and rays start as before.
static int ray_start_step(id<MTL4ComputeCommandEncoder> encoder, id<MTL4ArgumentTable> table) API_AVAILABLE(macos(26.0))
{
    static id<MTLComputePipelineState> slow;
    static id<MTLBuffer> word;
    static int asked;
    if (!asked) {
        asked = 1;
        NSError *e = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void ray_start(device uint *word [[buffer(0)]]) {\n"
            "    uint x = word[0] | 1;\n"
            "    for (uint i = 0; i < 8192; i++) x = (x * 1664525u + 1013904223u) ^ (x >> 7);\n"
            "    word[0] = x;\n"
            "}\n" options:nil error:&e];
        id<MTLFunction> function = [library newFunctionWithName:@"ray_start"];
        slow = function ? [device newComputePipelineStateWithFunction:function error:&e] : nil;
        word = [device newBufferWithLength:16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!slow || !word) {
            fprintf(stderr, "hayt_metal: HAYT_METAL_RAY_START: the small program did not build, so rays start as before: %s\n",
                    e.localizedDescription.UTF8String ?: "?");
            slow = nil;
        } else {
            make_resident(word);
        }
    }
    if (!slow) return 0;
    [encoder setComputePipelineState:slow];
    [table setAddress:word.gpuAddress atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return 1;
}
