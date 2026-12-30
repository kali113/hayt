// Offscreen composition ownership and late drawable presentation for Metal 4 FG.
#pragma once
#include "fg-thirds.h"
#include "fg-rows.h"

static void note_present_error(NSError *error);

enum { FG_PRESENT_SLOTS = 2, FG_PRESENT_MADE = 0, FG_PRESENT_REAL = 1,
       FG_PRESENT_LATER = 2, FG_PRESENT_LAST = 3, FG_PRESENT_PICTURES = 4 }; // LATER, LAST: the second and the third made picture, with room for them (fg-thirds.h, fg-rows.h)
// The made pictures in the order they show.
static const unsigned fg_present_order[FG_ROW_MOST] = { FG_PRESENT_MADE, FG_PRESENT_LATER, FG_PRESENT_LAST };
enum { FG_SLOT_WAIT_MS = 50, FG_PRESENTER_STALL_MS = 500 };

struct fg_present_surface {
    NSUInteger width, height;
    MTLPixelFormat format;
    NSInteger window;
    uint32_t display;
    u64 refresh_ns; // of a fixed display, else 0
    u64 fastest_ns; // the shortest interval of any display
    BOOL supported, suspended;
    BOOL thirds; // as `supported`, on a display of variable rate too: every picture is given its own time
};

@interface HaytFGPresent : NSObject {
@public
    NSUInteger slot;
    u64 epoch;
    u64 frame;
    BOOL trace;
    unsigned row; // room for so many made pictures, each with its own time; 0: the ordinary pair
    CAMetalLayer *surface;
    id<MTLTexture> picture[FG_PRESENT_PICTURES];
    id<MTLResidencySet> residency;
    id<MTLRenderPipelineState> copy;
    dispatch_group_t users;
    dispatch_semaphore_t ready[FG_PRESENT_PICTURES];
    BOOL composed[FG_PRESENT_PICTURES]; // Published by signaling ready.
}
@end
@implementation HaytFGPresent
@end

struct fg_present_slot {
    id<MTLTexture> picture[FG_PRESENT_PICTURES];
    id<MTLResidencySet> residency;
    BOOL busy;
};
static struct fg_present_slot fg_present_slots[FG_PRESENT_SLOTS];
static struct fg_present_surface fg_present_surface;
static os_unfair_lock fg_present_lock = OS_UNFAIR_LOCK_INIT;
static dispatch_semaphore_t fg_present_available;
static id fg_present_copy_queue; // Dedicated Metal 4 queue, used only by the serial worker.
static u64 fg_present_epoch = 1;
static BOOL fg_present_active, fg_present_failed;
static unsigned fg_present_copies; // Committed on the copy queue, including prior epochs.
static u64 fg_present_exhausted_since; // Present caller only.
static FGThirdsClock fg_present_clock; // The serial worker's.
static double fg_present_last_due; // When the last picture given a time is shown. Written by the worker, under the state lock.

static BOOL fg_present_fixed(double fastest, double slowest)
{
    return isfinite(fastest) && isfinite(slowest) && fastest > 0
        && slowest >= fastest && slowest - fastest <= fastest * 0.01;
}

static BOOL fg_display_vrr_or_high_hz(double fastest, double slowest, NSInteger max_fps)
{
    BOOL vrr = isfinite(fastest) && isfinite(slowest) && fastest > 0 && slowest > fastest * 1.05;
    BOOL high_hz = (isfinite(fastest) && fastest > 0 && fastest <= (1.0 / 115.0)) || max_fps >= 115;
    return vrr || high_hz;
}

static void fg_present_invalidate_surface(void)
{
    os_unfair_lock_lock(&fg_present_lock);
    fg_present_epoch++;
    fg_present_surface.supported = fg_present_surface.thirds = NO;
    os_unfair_lock_unlock(&fg_present_lock);
}

static void fg_present_update_surface(CAMetalLayer *camera, NSWindow *window, BOOL transitioning)
{
    NSScreen *screen = window.screen;
    double fastest = screen.minimumRefreshInterval, slowest = screen.maximumRefreshInterval;
#ifdef HAYT_HAVE_FG_DISPLAY_VRR_ATOM
    NSScreen *cap_screen = screen ?: NSScreen.mainScreen;
    double cap_fastest = cap_screen ? cap_screen.minimumRefreshInterval : 0.0;
    double cap_slowest = cap_screen ? cap_screen.maximumRefreshInterval : 0.0;
    NSInteger cap_max_fps = (cap_screen && [cap_screen respondsToSelector:@selector(maximumFramesPerSecond)])
        ? cap_screen.maximumFramesPerSecond : 0;
    atomic_store_explicit(&fg_display_vrr_high_hz,
                          fg_display_vrr_or_high_hz(cap_fastest, cap_slowest, cap_max_fps) ? 1 : 0,
                          memory_order_relaxed);
#endif
    NSNumber *display = screen.deviceDescription[@"NSScreenNumber"];
    CGSize size = camera.drawableSize;
    struct fg_present_surface next = {
        .width = (NSUInteger)size.width, .height = (NSUInteger)size.height,
        .format = camera.pixelFormat, .window = window.windowNumber, .display = display.unsignedIntValue,
        .refresh_ns = fg_present_fixed(fastest, slowest) ? (u64)llround(fastest * 1e9) : 0,
        .fastest_ns = isfinite(fastest) && fastest > 0 ? (u64)llround(fastest * 1e9) : 0,
    };
    // A covered fullscreen window can remain visible while its drawable pool stops recycling.
    next.suspended = window && (!window.visible || window.miniaturized
        || !(window.occlusionState & NSWindowOcclusionStateVisible));
    next.thirds = !transitioning && !next.suspended
        && camera.displaySyncEnabled && camera.allowsNextDrawableTimeout
        && !camera.presentsWithTransaction && next.window > 0
        && next.width && next.height && next.display && next.fastest_ns
        && (next.format == MTLPixelFormatBGRA8Unorm || next.format == MTLPixelFormatBGR10A2Unorm);
    next.supported = next.thirds && next.refresh_ns;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface old = fg_present_surface;
    if (old.width != next.width || old.height != next.height || old.format != next.format
        || old.window != next.window || old.display != next.display || old.refresh_ns != next.refresh_ns
        || old.fastest_ns != next.fastest_ns || old.thirds != next.thirds || old.supported != next.supported || old.suspended != next.suspended)
        fg_present_epoch++;
    fg_present_surface = next;
    os_unfair_lock_unlock(&fg_present_lock);
}

// Slot sets are bound to composition command buffers. Keep their retirement
// independent of the bridge's deferred residency cache.
static void fg_present_clear_residency(id<MTLResidencySet> set)
{
    [set removeAllAllocations];
    [set commit];
}

// Retire cached textures outside the state lock. A busy pair belongs exclusively
// to its frame until both composition and final-copy feedback have arrived.
static void fg_present_retire_unused(void)
{
    id<MTLResidencySet> retired[FG_PRESENT_SLOTS] = {};
    os_unfair_lock_lock(&fg_present_lock);
    if (!fg_present_active) {
        for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) {
            if (fg_present_slots[i].busy) continue;
            retired[i] = fg_present_slots[i].residency;
            fg_present_slots[i].residency = nil;
            for (unsigned k = 0; k < FG_PRESENT_PICTURES; k++) fg_present_slots[i].picture[k] = nil;
        }
    }
    os_unfair_lock_unlock(&fg_present_lock);
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++)
        fg_present_clear_residency(retired[i]);
}

static BOOL fg_present_live_locked(HaytFGPresent *job)
{
    return fg_present_active && job->epoch == fg_present_epoch;
}

static BOOL fg_present_stop(BOOL failed)
{
    os_unfair_lock_lock(&fg_present_lock);
    BOOL was_active = fg_present_active;
    if (was_active) fg_present_epoch++;
    fg_present_active = NO;
    fg_present_failed |= failed;
    // A picture that waits for its time would otherwise come after the inline one that follows it.
    BOOL drained = fg_present_copies == 0 && CACurrentMediaTime() >= fg_present_last_due;
    os_unfair_lock_unlock(&fg_present_lock);
    if (was_active) fg_present_retire_unused();
    return drained;
}

static void fg_present_fail_job(HaytFGPresent *job, NSString *reason, BOOL permanent)
{
    os_unfair_lock_lock(&fg_present_lock);
    BOOL live = fg_present_live_locked(job);
    if (live) {
        fg_present_epoch++;
        fg_present_active = NO;
        if (permanent) fg_present_failed = YES;
        else fg_present_surface.supported = fg_present_surface.thirds = NO; // Re-evaluate on the next surface update.
    }
    os_unfair_lock_unlock(&fg_present_lock);
    if (live) {
        fprintf(stderr, "hayt_metal: FG presenter %s, returning to inline presentation\n", reason.UTF8String);
        fg_present_retire_unused();
    }
}

static BOOL fg_present_live(HaytFGPresent *job)
{
    os_unfair_lock_lock(&fg_present_lock);
    BOOL live = fg_present_live_locked(job);
    os_unfair_lock_unlock(&fg_present_lock);
    return live;
}

static id<MTLRenderPipelineState> fg_present_copy_pipeline(MTLPixelFormat format)
{
    static id<MTLLibrary> library;
    static id<MTLRenderPipelineState> pipelines[2];
    NSUInteger index = format == MTLPixelFormatBGR10A2Unorm;
    if (pipelines[index]) return pipelines[index];
    NSError *error = nil;
    if (!library) {
        // Input is already in the layer's pixel encoding, including PQ for HDR.
        library = [device newLibraryWithSource:@
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "vertex float4 vertex_copy(uint i [[vertex_id]]) {"
            "  return float4((i & 1) ? 3 : -1, (i & 2) ? -3 : 1, 0, 1);"
            "}\n"
            "fragment float4 fragment_copy(float4 p [[position]], texture2d<float> image [[texture(0)]]) {"
            "  return image.read(uint2(p.xy));"
            "}" options:nil error:&error];
    }
    if (library) {
        MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"vertex_copy"];
        desc.fragmentFunction = [library newFunctionWithName:@"fragment_copy"];
        desc.colorAttachments[0].pixelFormat = format;
        pipelines[index] = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    }
    if (error)
        fprintf(stderr, "hayt_metal: FG presenter copy pipeline: %s\n", error.localizedDescription.UTF8String);
    return pipelines[index];
}

static void fg_present_release(NSUInteger index, u64 epoch)
{
    id<MTLResidencySet> retired = nil;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_slot *slot = &fg_present_slots[index];
    if (!fg_present_active || epoch != fg_present_epoch) {
        retired = slot->residency;
        slot->residency = nil;
        for (unsigned k = 0; k < FG_PRESENT_PICTURES; k++) slot->picture[k] = nil;
    }
    slot->busy = NO;
    os_unfair_lock_unlock(&fg_present_lock);
    fg_present_clear_residency(retired);
    dispatch_semaphore_signal(fg_present_available);
}

// Whether this frame has room for two made pictures. `able`: see fg_thirds_gate. Present caller only.
static BOOL fg_present_thirds_room(BOOL able, double dt)
{
    static FGThirdsGate gate;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface geometry = fg_present_surface;
    BOOL usable = geometry.thirds && !fg_present_failed;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!usable) { // Covered, or the display is changing: the ordinary path right away.
        gate = (FGThirdsGate){0};
        return NO;
    }
    BOOL was = gate.on, on = fg_thirds_gate(&gate, able, dt, geometry.fastest_ns * 1e-9);
    static unsigned said;
    if (was != on && said++ < 24)
        fprintf(stderr, "hayt_metal: FG factor 3: %s (%.1f ms a rendered frame, display %.1f Hz)\n",
                on ? "two pictures between every two" : "one picture between every two", dt * 1e3, 1e9 / geometry.fastest_ns);
    return on;
}

// The same for AMD Redstone, which makes up to `most` pictures (fg-rows.h): how many this frame has room for.
static int fg_present_row_room(int most, BOOL able, double dt)
{
    static FGRowGate gate;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface geometry = fg_present_surface;
    BOOL usable = geometry.thirds && !fg_present_failed;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!usable) {
        gate = (FGRowGate){0};
        return 1;
    }
    int was = gate.made > 1 ? gate.made : 1, made = fg_row_gate(&gate, most, able, dt, geometry.fastest_ns * 1e-9);
    static unsigned said;
    if (was != made && said++ < 24)
        fprintf(stderr, "hayt_metal: AMD Redstone %dx: %d made between every two (%.1f ms a rendered frame, display %.1f Hz)\n",
                made + 1, made, dt * 1e3, 1e9 / geometry.fastest_ns);
    return made;
}

// Called before submit_lock and before any drawable request. A full pool is
// backpressure, not permission for a later inline frame to overtake this pair.
// `row`: 2 or 3 made pictures that each get a time of their own, 0: the ordinary pair.
static HaytFGPresent *fg_present_acquire_for(CAMetalLayer *camera, MTLPixelFormat format, u64 frame,
                                            BOOL want_fg, BOOL trace, unsigned row, BOOL *drop)
{
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface geometry = fg_present_surface;
    u64 epoch = fg_present_epoch;
    BOOL enabled = (want_fg || fg_present_active) && !fg_present_failed
        && (geometry.supported || (row && geometry.thirds)) && geometry.format == format;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!enabled) {
        // Don't move acquisition back to the submit worker while the window is covered.
        *drop = geometry.suspended;
        fg_present_exhausted_since = 0;
        return nil;
    }

    static dispatch_once_t once;
    dispatch_once(&once, ^{
#if __has_include(<Metal/MTL4CommandQueue.h>)
        if (@available(macOS 26.0, *))
            fg_present_copy_queue = [device newMTL4CommandQueue];
#endif
        fg_present_available = dispatch_semaphore_create(FG_PRESENT_SLOTS);
    });
    id<MTLRenderPipelineState> copy = fg_present_copy_queue ? fg_present_copy_pipeline(format) : nil;
    if (!copy) {
        fg_present_stop(YES);
        return nil;
    }

    u64 started = now_ns();
    if (dispatch_semaphore_wait(fg_present_available,
                                dispatch_time(DISPATCH_TIME_NOW, FG_SLOT_WAIT_MS * NSEC_PER_MSEC))) {
        if (!fg_present_exhausted_since) fg_present_exhausted_since = started;
        if (now_ns() - fg_present_exhausted_since >= FG_PRESENTER_STALL_MS * NSEC_PER_MSEC) {
            // nextDrawable can outlast the watchdog while the window is changing.
            // Cancel this batch but keep its slots owned until the worker and GPU retire.
            fg_present_stop(NO);
            fg_present_exhausted_since = 0;
        }
        *drop = YES;
        return nil;
    }
    fg_present_exhausted_since = 0;

    os_unfair_lock_lock(&fg_present_lock);
    if (epoch != fg_present_epoch || fg_present_failed) {
        os_unfair_lock_unlock(&fg_present_lock);
        dispatch_semaphore_signal(fg_present_available);
        *drop = YES;
        return nil;
    }
    NSUInteger index = 0;
    while (fg_present_slots[index].busy) index++;
    struct fg_present_slot *slot = &fg_present_slots[index];
    slot->busy = YES;
    BOOL announce = !fg_present_active;
    fg_present_active = YES;
    os_unfair_lock_unlock(&fg_present_lock);

    if (slot->picture[0].width != geometry.width || slot->picture[0].height != geometry.height
        || slot->picture[0].pixelFormat != format || (row && !slot->picture[fg_present_order[row - 1]])) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                          width:geometry.width height:geometry.height mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> made = [device newTextureWithDescriptor:d];
        id<MTLTexture> real = [device newTextureWithDescriptor:d];
        id<MTLTexture> later = row > 1 ? [device newTextureWithDescriptor:d] : nil;
        id<MTLTexture> last = row > 2 ? [device newTextureWithDescriptor:d] : nil;
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = row ? row + 1 : 2;
        rd.label = @"Hayt FG composition pair";
        id<MTLResidencySet> pair_set = [device newResidencySetWithDescriptor:rd error:nil];
        if (!made || !real || (row > 1 && !later) || (row > 2 && !last) || !pair_set) {
            fg_present_stop(YES);
            fg_present_release(index, epoch);
            return nil;
        }
        fg_present_clear_residency(slot->residency);
        [pair_set addAllocation:made];
        [pair_set addAllocation:real];
        if (later) [pair_set addAllocation:later];
        if (last) [pair_set addAllocation:last];
        [pair_set commit];
        slot->residency = pair_set;
        slot->picture[FG_PRESENT_MADE] = made;
        slot->picture[FG_PRESENT_REAL] = real;
        slot->picture[FG_PRESENT_LATER] = later;
        slot->picture[FG_PRESENT_LAST] = last;
    }

    HaytFGPresent *job = [HaytFGPresent new];
    job->slot = index;
    job->epoch = epoch;
    job->frame = frame;
    job->trace = trace;
    job->row = row;
    job->surface = camera;
    for (unsigned k = 0; k < FG_PRESENT_PICTURES; k++) job->picture[k] = slot->picture[k];
    job->residency = slot->residency;
    job->copy = copy;
    job->users = dispatch_group_create();
    dispatch_group_enter(job->users); // Producer has yet to submit composition.
    for (unsigned k = 0; k < FG_PRESENT_PICTURES; k++) job->ready[k] = dispatch_semaphore_create(0);
    if (announce)
        fprintf(stderr, "hayt_metal: Metal 4 deferred FG presenter active (%d slots, %.2f Hz)\n",
                FG_PRESENT_SLOTS, 1e9 / geometry.fastest_ns);
    return job;
}

static HaytFGPresent *fg_present_acquire(CAMetalLayer *camera, MTLPixelFormat format, u64 frame,
                                        BOOL want_fg, BOOL trace, BOOL *drop)
{
    return fg_present_acquire_for(camera, format, frame, want_fg, trace, 0, drop);
}

static void fg_present_composed(HaytFGPresent *job, unsigned image, BOOL ok)
{
    job->composed[image] = ok;
    dispatch_semaphore_signal(job->ready[image]);
    dispatch_group_leave(job->users);
}

static BOOL fg_present_wait(HaytFGPresent *job, unsigned image)
{
    u64 start = now_ns();
    while (fg_present_live(job)) {
        if (dispatch_semaphore_wait(job->ready[image], dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_MSEC)) == 0)
            return job->composed[image];
        if (now_ns() - start >= FG_PRESENTER_STALL_MS * NSEC_PER_MSEC) {
            fg_present_fail_job(job, @"composition timed out", YES);
            return NO;
        }
    }
    return NO;
}

#if __has_include(<Metal/MTL4CommandQueue.h>)
static id<MTL4ArgumentTable> fg_present_encode_copy(id<MTL4CommandBuffer> cb, id<MTLRenderPipelineState> pipeline,
                                                   id<MTLTexture> picture, id<MTLTexture> dst) API_AVAILABLE(macos(26.0))
{
    MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
    desc.maxTextureBindCount = 1;
    id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:desc error:nil];
    if (!table) return nil;
    [table setTexture:picture.gpuResourceID atIndex:0];
    // Only the private image is sampled. A framebuffer-only drawable is a render attachment.
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    pass.colorAttachments[0].texture = dst;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) return nil;
    [enc setRenderPipelineState:pipeline];
    [enc setArgumentTable:table atStages:MTLRenderStageFragment];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    return table;
}

static void fg_present_commit(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb, MTL4CommitOptions *options,
                              id<MTLDrawable> drawable, double hold, double when) API_AVAILABLE(macos(26.0))
{
    const id<MTL4CommandBuffer> buffers[] = {cb};
    // Acquisition alone does not order the GPU against display use. Bracket
    // all writes on this queue and signal exactly once before requesting presentation.
    [queue waitForDrawable:drawable];
    [queue commit:buffers count:1 options:options];
    [queue signalDrawable:drawable];
    if (when > 0) [drawable presentAtTime:when];
    else if (hold > 0) [drawable presentAfterMinimumDuration:hold];
    else [drawable present];
}

static BOOL fg_present_show_mtl4(HaytFGPresent *job, unsigned image, double hold, double when) API_AVAILABLE(macos(26.0))
{
    if (!fg_present_live(job)) return NO;
    id<CAMetalDrawable> drawable = [job->surface nextDrawable];
    if (!fg_present_live(job)) return NO;

    id<MTLTexture> picture = job->picture[image], dst = drawable.texture;
    if (!dst || dst.width != picture.width || dst.height != picture.height || dst.pixelFormat != picture.pixelFormat) {
        fg_present_fail_job(job, drawable ? @"drawable geometry changed" : @"could not acquire a drawable", NO);
        return NO;
    }
    id<MTL4CommandQueue> queue = fg_present_copy_queue;
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    id<MTLResidencySet> layer_set = job->surface.residencySet;
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    if (!allocator || !cb || !layer_set || !options) {
        fg_present_fail_job(job, @"could not allocate the drawable copy", YES);
        return NO;
    }
    [cb beginCommandBufferWithAllocator:allocator];
    [cb useResidencySet:job->residency];
    [cb useResidencySet:layer_set];
    id<MTL4ArgumentTable> table = fg_present_encode_copy(cb, job->copy, picture, dst);
    [cb endCommandBuffer];
    if (!table) {
        fg_present_fail_job(job, @"could not encode the drawable copy", YES);
        return NO;
    }

    // Invalidation and final submission are serialized. A potentially blocking
    // nextDrawable, an event wait, or a call to AppKit never holds this lock.
    os_unfair_lock_lock(&fg_present_lock);
    BOOL live = fg_present_live_locked(job);
    if (live) {
        fg_present_copies++;
        if (when > 0) fg_present_last_due = when;
        // Metal 4 doesn't retain encoded resources. Keep the slot, both residency
        // sets and the per-copy encoding objects alive through GPU feedback.
        dispatch_group_enter(job->users);
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> done) {
            (void)allocator;
            (void)cb;
            (void)table;
            (void)layer_set;
            (void)drawable;
            if (done.error) {
                fg_present_fail_job(job, done.error.localizedDescription ?: @"copy failed", YES);
                note_present_error(done.error);
            }
            os_unfair_lock_lock(&fg_present_lock);
            fg_present_copies--;
            os_unfair_lock_unlock(&fg_present_lock);
            dispatch_group_leave(job->users);
        }];
        const u64 al_frame = job->frame;
        [drawable addPresentedHandler:^(id<MTLDrawable> d) { al_shown(al_frame, image == FG_PRESENT_REAL, d.presentedTime); }];
        if (job->trace) pace_display(drawable, job->frame, image != FG_PRESENT_REAL);
        fg_present_commit(queue, cb, options, drawable, hold, when);
    }
    os_unfair_lock_unlock(&fg_present_lock);
    return live;
}
#endif

// `hold`: seconds the picture before stays at least, `when`: the time to show it at; 0 for neither.
static BOOL fg_present_show(HaytFGPresent *job, unsigned image, double hold, double when)
{
#if __has_include(<Metal/MTL4CommandQueue.h>)
    if (@available(macOS 26.0, *)) return fg_present_show_mtl4(job, image, hold, when);
#endif
    return NO;
}

// Not before a picture that still waits for its time, as the last one of a frame with two made pictures may; else 0.
static double fg_present_after_due(void)
{
    return CACurrentMediaTime() < fg_present_last_due ? fg_present_last_due + 0.002 : 0;
}

static void fg_present_pair(HaytFGPresent *job, BOOL made, double hold)
{
    // This runs only after the producer has submitted the rendered picture.
    BOOL shown_made = made && fg_present_wait(job, FG_PRESENT_MADE)
                           && fg_present_show(job, FG_PRESENT_MADE, 0, fg_present_after_due());
    if (fg_present_wait(job, FG_PRESENT_REAL))
        fg_present_show(job, FG_PRESENT_REAL, shown_made ? hold : 0, shown_made ? 0 : fg_present_after_due());
    fg_present_clock = (FGThirdsClock){0};
    dispatch_group_leave(job->users); // Worker may no longer add copies.
}

// The same with room for two or three made pictures; `made` of them were composed. A layer has three drawables at most, one of them
// on the screen, so each is asked for only when its picture is next. presentAfterMinimumDuration is no use for these: it
// rounds each wait up to the display's next step. `fresh`: the history started over.
static void fg_present_thirds(HaytFGPresent *job, unsigned made, double dt, BOOL fresh)
{
    unsigned images[FG_PRESENT_PICTURES];
    int count = 0;
    for (unsigned i = 0; i < made; i++)
        if (fg_present_wait(job, fg_present_order[i])) images[count++] = fg_present_order[i];
    if (fg_present_wait(job, FG_PRESENT_REAL)) images[count++] = FG_PRESENT_REAL;
    if (fresh) fg_present_clock = (FGThirdsClock){0};
    if (count) {
        double due[FG_PRESENT_PICTURES], ready = CACurrentMediaTime();
        fg_thirds_plan(&fg_present_clock, ready, dt, count, due);
        if (job->trace)
            fprintf(stderr, "pace32 thirds frame=%llu made=%u ready_ns=%llu due_ns=%llu dt_us=%.0f\n",
                    job->frame, made, (u64)(ready * 1e9), (u64)(due[count - 1] * 1e9), dt * 1e6);
        for (int i = 0; i < count; i++) {
            if (images[i] != FG_PRESENT_REAL && fg_thirds_stale(CACurrentMediaTime(), due[i], dt, count)) continue;
            if (!fg_present_show(job, images[i], 0, due[i])) break;
        }
    }
    if (!fg_present_live(job)) fg_present_clock = (FGThirdsClock){0};
    dispatch_group_leave(job->users); // Worker may no longer add copies.
}

static void fg_present_producer_done(HaytFGPresent *job)
{
    // The producer, worker, and GPU users overlap. Keeping the group nonempty
    // until submission ends prevents retirement between registering GPU users.
    dispatch_group_notify(job->users, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        for (unsigned k = 0; k < FG_PRESENT_PICTURES; k++) job->picture[k] = nil;
        job->residency = nil;
        fg_present_release(job->slot, job->epoch);
    });
    dispatch_group_leave(job->users);
}
