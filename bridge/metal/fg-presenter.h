// Offscreen composition ownership and late drawable presentation for Metal 4 FG.
#pragma once
#include <pthread.h>
#import <QuartzCore/QuartzCore.h>
#include "fg-pacing.h"
#include "fg-thirds.h"

static void note_present_error(NSError *error);
static void da_kick(void);  // drawable-ahead-show.h, at the end

enum {
    FG_PRESENT_SLOTS = 2,
    FG_PRESENT_MADE = 0,
    FG_PRESENT_REAL = 1,
    FG_PRESENT_MADE_1 = 2,
    FG_PRESENT_MADE_2 = 3,
    FG_PRESENT_MAX_MADE = 3,
    FG_PRESENT_MAX_IMAGES = 4,
};
enum { FG_SLOT_WAIT_MS = 50, FG_PRESENTER_STALL_MS = 500 };

static inline unsigned fg_present_made_slot(unsigned i)
{
    return i == 0 ? FG_PRESENT_MADE : (FG_PRESENT_MADE_1 + i - 1);
}

struct fg_present_surface {
    NSUInteger width, height;
    MTLPixelFormat format;
    NSInteger window;
    uint32_t display;
    u64 refresh_ns;
    double least_s;
    double fine_s;
    BOOL supported, vrr_supported, suspended;
};

@interface HaytFGPresent : NSObject {
@public
    NSUInteger slot;
    u64 epoch;
    u64 frame;
    BOOL trace;
    BOOL paced_redstone;
    BOOL thirds; // room for two made pictures of MetalFX's settle step (fg-thirds.h)
    double called_s;
    double held_s;
    double gpu_given_s;
    double gpu_begun_s;
    double gpu_ready_s;
    unsigned capacity;
    int hud_fg_kind;
    CAMetalLayer *surface;
    id<MTLTexture> picture[FG_PRESENT_MAX_IMAGES];
    id<MTLResidencySet> residency;
    id<MTLRenderPipelineState> copy;
    dispatch_group_t users;
    dispatch_semaphore_t ready[FG_PRESENT_MAX_IMAGES];
    BOOL composed[FG_PRESENT_MAX_IMAGES]; // Published by signaling ready.
    u64 ahead;   // frame generation is off: the frame's number in drawable-ahead.h
    BOOL handed; // its composition went to the GPU, so fg_present_composed will come
    BOOL spaced; // spaced pairs (HAYT_METALFX_FG_SPACING): shown_at, once set, gets both display times
    void (^shown_at)(double time, BOOL is_real);
}
@end
@implementation HaytFGPresent
@end

struct fg_present_slot {
    id<MTLTexture> picture[FG_PRESENT_MAX_IMAGES];
    id<MTLResidencySet> residency;
    unsigned capacity;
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
static double fg_present_last_at; // When the last picture given a time is shown. Written by the worker, under the state lock.
static FGThirdsClock fg_present_clock; // The serial worker's.
static _Atomic u64 fg_present_row_shown;
static _Atomic u64 fg_present_row_dropped_late;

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
    fg_present_surface.supported = NO;
    fg_present_surface.vrr_supported = NO;
    os_unfair_lock_unlock(&fg_present_lock);
    da_kick();
}

static void fg_present_surface_rates(double *least_s, double *fine_s)
{
    os_unfair_lock_lock(&fg_present_lock);
    if (least_s) *least_s = fg_present_surface.least_s;
    if (fine_s) *fine_s = fg_present_surface.fine_s;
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
    BOOL fixed = fg_present_fixed(fastest, slowest);
    double least_s = (isfinite(fastest) && fastest > 0) ? fastest : 0.0;
    double fine_s = fixed ? least_s : (least_s > 0 ? least_s * 0.5 : 0.0);
    struct fg_present_surface next = {
        .width = (NSUInteger)size.width, .height = (NSUInteger)size.height,
        .format = camera.pixelFormat, .window = window.windowNumber, .display = display.unsignedIntValue,
        .refresh_ns = fixed ? (u64)llround(fastest * 1e9) : 0,
        .least_s = least_s,
        .fine_s = fine_s,
    };
    // A covered fullscreen window can remain visible while its drawable pool stops recycling.
    next.suspended = window && (!window.visible || window.miniaturized
        || !(window.occlusionState & NSWindowOcclusionStateVisible));
    BOOL base_ok = !transitioning && !next.suspended
        && camera.displaySyncEnabled && camera.allowsNextDrawableTimeout
        && !camera.presentsWithTransaction && next.window > 0
        && next.width && next.height && next.display
        && (next.format == MTLPixelFormatBGRA8Unorm || next.format == MTLPixelFormatBGR10A2Unorm);
    next.supported = base_ok && next.refresh_ns != 0;
    next.vrr_supported = base_ok && next.least_s > 0.0;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface old = fg_present_surface;
    if (old.width != next.width || old.height != next.height || old.format != next.format
        || old.window != next.window || old.display != next.display || old.refresh_ns != next.refresh_ns
        || fabs(old.least_s - next.least_s) > 1e-6 || fabs(old.fine_s - next.fine_s) > 1e-6
        || old.supported != next.supported || old.vrr_supported != next.vrr_supported
        || old.suspended != next.suspended)
        fg_present_epoch++;
    fg_present_surface = next;
    os_unfair_lock_unlock(&fg_present_lock);
    da_kick();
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
            fg_present_slots[i].capacity = 0;
            for (unsigned j = 0; j < FG_PRESENT_MAX_IMAGES; j++)
                fg_present_slots[i].picture[j] = nil;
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
    BOOL drained = fg_present_copies == 0 && CACurrentMediaTime() >= fg_present_last_at;
    if (drained) fg_present_last_at = 0.0;
    os_unfair_lock_unlock(&fg_present_lock);
    if (was_active) {
        fg_present_retire_unused();
        da_kick();
    }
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
        else {
            fg_present_surface.supported = NO; // Re-evaluate on the next surface update.
            fg_present_surface.vrr_supported = NO;
        }
    }
    os_unfair_lock_unlock(&fg_present_lock);
    if (live) {
        fprintf(stderr, "hayt_metal: FG presenter %s, returning to inline presentation\n", reason.UTF8String);
        fg_present_retire_unused();
        da_kick();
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
    static pthread_mutex_t making = PTHREAD_MUTEX_INITIALIZER; // the drawable fetcher makes it too
    NSUInteger index = format == MTLPixelFormatBGR10A2Unorm;
    pthread_mutex_lock(&making);
    if (pipelines[index]) {
        pthread_mutex_unlock(&making);
        return pipelines[index];
    }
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
    id<MTLRenderPipelineState> made = pipelines[index];
    pthread_mutex_unlock(&making);
    return made;
}

static void fg_present_release(NSUInteger index, u64 epoch)
{
    id<MTLResidencySet> retired = nil;
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_slot *slot = &fg_present_slots[index];
    if (!fg_present_active || epoch != fg_present_epoch) {
        retired = slot->residency;
        slot->residency = nil;
        slot->capacity = 0;
        for (unsigned j = 0; j < FG_PRESENT_MAX_IMAGES; j++)
            slot->picture[j] = nil;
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
    BOOL usable = geometry.vrr_supported && !fg_present_failed;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!usable) { // Covered, or the display is changing: the ordinary path right away.
        gate = (FGThirdsGate){0};
        return NO;
    }
    BOOL was = gate.on, on = fg_thirds_gate(&gate, able, dt, geometry.least_s);
    static unsigned said;
    if (was != on && said++ < 24)
        fprintf(stderr, "hayt_metal: FG factor 3: %s (%.1f ms a rendered frame, display %.1f Hz)\n",
                on ? "two pictures between every two" : "one picture between every two", dt * 1e3, 1.0 / geometry.least_s);
    return on;
}

// The copy queue, the slots and the pipeline, made on first use. nil: no copies here.
static id<MTLRenderPipelineState> fg_present_ready_to_copy(MTLPixelFormat format)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
#if __has_include(<Metal/MTL4CommandQueue.h>)
        if (@available(macOS 26.0, *))
            fg_present_copy_queue = [device newMTL4CommandQueue];
#endif
        fg_present_available = dispatch_semaphore_create(FG_PRESENT_SLOTS);
    });
    return fg_present_copy_queue ? fg_present_copy_pipeline(format) : nil;
}

static HaytFGPresent *fg_present_fill(CAMetalLayer *camera, MTLPixelFormat format, u64 frame, unsigned max_made,
                                      BOOL trace, struct fg_present_surface geometry, u64 epoch,
                                      id<MTLRenderPipelineState> copy, double called_s, double held_s, BOOL *drop);

// Called before submit_lock and before any drawable request. A full pool is
// backpressure, not permission for a later inline frame to overtake this pair.
static HaytFGPresent *fg_present_acquire_n(CAMetalLayer *camera, MTLPixelFormat format, u64 frame,
                                          BOOL want_fg, unsigned max_made, BOOL allow_vrr,
                                          BOOL trace, BOOL *drop, double *out_held_s)
{
    os_unfair_lock_lock(&fg_present_lock);
    struct fg_present_surface geometry = fg_present_surface;
    u64 epoch = fg_present_epoch;
    BOOL geom_ok = allow_vrr ? geometry.vrr_supported : geometry.supported;
    BOOL enabled = (want_fg || fg_present_active) && !fg_present_failed
        && geom_ok && geometry.format == format;
    os_unfair_lock_unlock(&fg_present_lock);
    if (!enabled) {
        // Don't move acquisition back to the submit worker while the window is covered.
        *drop = geometry.suspended;
        fg_present_exhausted_since = 0;
        return nil;
    }

    id<MTLRenderPipelineState> copy = fg_present_ready_to_copy(format);
    if (!copy) {
        fg_present_stop(YES);
        return nil;
    }

    double called_s = CACurrentMediaTime();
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
    double held_s = fmax(0.0, CACurrentMediaTime() - called_s);
    if (out_held_s) *out_held_s = held_s;
    fg_present_exhausted_since = 0;
    return fg_present_fill(camera, format, frame, max_made, trace, geometry, epoch, copy, called_s, held_s, drop);
}

// The caller took a slot from fg_present_available. `max_made` 0: room for the rendered picture alone.
static HaytFGPresent *fg_present_fill(CAMetalLayer *camera, MTLPixelFormat format, u64 frame, unsigned max_made,
                                      BOOL trace, struct fg_present_surface geometry, u64 epoch,
                                      id<MTLRenderPipelineState> copy, double called_s, double held_s, BOOL *drop)
{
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

    unsigned need_imgs = (max_made > 1) ? FG_PRESENT_MAX_IMAGES : (max_made ? 2 : 1);
    unsigned first = need_imgs == 1 ? FG_PRESENT_REAL : 0, end = need_imgs == 1 ? FG_PRESENT_REAL + 1 : need_imgs;
    BOOL size_mismatch = slot->picture[FG_PRESENT_REAL].width != geometry.width
        || slot->picture[FG_PRESENT_REAL].height != geometry.height
        || slot->picture[FG_PRESENT_REAL].pixelFormat != format;
    if (size_mismatch || slot->capacity < need_imgs) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                          width:geometry.width height:geometry.height mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> imgs[FG_PRESENT_MAX_IMAGES] = {};
        BOOL alloc_ok = YES;
        for (unsigned j = first; j < end; j++) {
            imgs[j] = (!size_mismatch && slot->picture[j]) ? slot->picture[j] : [device newTextureWithDescriptor:d];
            if (!imgs[j]) alloc_ok = NO;
        }
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = need_imgs;
        rd.label = (need_imgs > 2) ? @"Hayt FG composition row" : @"Hayt FG composition pair";
        id<MTLResidencySet> pair_set = [device newResidencySetWithDescriptor:rd error:nil];
        if (!alloc_ok || !pair_set) {
            fg_present_stop(YES);
            fg_present_release(index, epoch);
            return nil;
        }
        fg_present_clear_residency(slot->residency);
        for (unsigned j = 0; j < FG_PRESENT_MAX_IMAGES; j++) {
            if (imgs[j]) [pair_set addAllocation:imgs[j]];
            slot->picture[j] = imgs[j];
        }
        [pair_set commit];
        slot->residency = pair_set;
        slot->capacity = need_imgs;
    }

    HaytFGPresent *job = [HaytFGPresent new];
    job->slot = index;
    job->epoch = epoch;
    job->frame = frame;
    job->trace = trace;
    job->called_s = called_s;
    job->held_s = held_s;
    job->capacity = slot->capacity;
    job->surface = camera;
    job->residency = slot->residency;
    job->copy = copy;
    job->users = dispatch_group_create();
    dispatch_group_enter(job->users); // Producer has yet to submit composition.
    for (unsigned j = 0; j < FG_PRESENT_MAX_IMAGES; j++) {
        if (!slot->picture[j]) continue;
        job->picture[j] = slot->picture[j];
        job->ready[j] = dispatch_semaphore_create(0);
    }
    if (announce && max_made)
        fprintf(stderr, "hayt_metal: Metal 4 deferred FG presenter active (%d slots, %.2f Hz%s, up to %ux)\n",
                FG_PRESENT_SLOTS, geometry.least_s > 0 ? 1.0 / geometry.least_s : 0.0,
                geometry.refresh_ns ? "" : " VRR", slot->capacity);
    return job;
}

static HaytFGPresent *fg_present_acquire(CAMetalLayer *camera, MTLPixelFormat format, u64 frame,
                                        BOOL want_fg, BOOL trace, BOOL *drop)
{
    return fg_present_acquire_n(camera, format, frame, want_fg, 1, NO, trace, drop, NULL);
}

static void da_composed(HaytFGPresent *job, BOOL ok);
static void fg_present_composed(HaytFGPresent *job, unsigned image, BOOL ok)
{
    if (job->ahead) da_composed(job, ok);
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

static void fg_present_commit_at(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb, MTL4CommitOptions *options,
                                 id<MTLDrawable> drawable, double hold, double at_time) API_AVAILABLE(macos(26.0))
{
    const id<MTL4CommandBuffer> buffers[] = {cb};
    // Acquisition alone does not order the GPU against display use. Bracket
    // all writes on this queue and signal exactly once before requesting presentation.
    [queue waitForDrawable:drawable];
    [queue commit:buffers count:1 options:options];
    [queue signalDrawable:drawable];
    if (at_time > 0) [drawable presentAtTime:at_time];
    else if (hold > 0) [drawable presentAfterMinimumDuration:hold];
    else [drawable present];
}

static void fg_present_commit(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb, MTL4CommitOptions *options,
                              id<MTLDrawable> drawable, double hold) API_AVAILABLE(macos(26.0))
{
    fg_present_commit_at(queue, cb, options, drawable, hold, 0.0);
}

// Copies the picture into `drawable` and presents it. NO: nothing went to the GPU. `on_done`: the copy is over on the GPU.
static BOOL fg_present_copy_mtl4(HaytFGPresent *job, unsigned image, id<CAMetalDrawable> drawable, double hold,
                                 double at_time, void (^on_shown)(double), void (^on_done)(void)) API_AVAILABLE(macos(26.0));

static BOOL fg_present_show_mtl4_at(HaytFGPresent *job, unsigned image, double hold, double at_time,
                                   double deadline, void (^on_shown)(double), double *out_got) API_AVAILABLE(macos(26.0))
{
    // Drain autoreleased CAMetalDrawables before returning so a late-skipped
    // generated frame releases its drawable immediately instead of pinning it
    // until fg_present_row() returns (which would exhaust CAMetalLayer's 3-drawable pool).
    @autoreleasepool {
        if (!fg_present_live(job)) return NO;
        BOOL is_made = (image != FG_PRESENT_REAL);
        if (is_made && deadline > 0 && CACurrentMediaTime() > deadline) {
            atomic_fetch_add_explicit(&fg_present_row_dropped_late, 1, memory_order_relaxed);
            return NO;
        }
        id<CAMetalDrawable> drawable = [job->surface nextDrawable];
        double got_s = CACurrentMediaTime();
        if (out_got) *out_got = got_s;
        if (!fg_present_live(job)) return NO;
        if (is_made && deadline > 0 && got_s > deadline) {
            atomic_fetch_add_explicit(&fg_present_row_dropped_late, 1, memory_order_relaxed);
            return NO;
        }

        return fg_present_copy_mtl4(job, image, drawable, hold, at_time, on_shown, nil);
    }
}

static BOOL fg_present_copy_mtl4(HaytFGPresent *job, unsigned image, id<CAMetalDrawable> drawable, double hold,
                                 double at_time, void (^on_shown)(double), void (^on_done)(void))
{
    BOOL is_made = (image != FG_PRESENT_REAL);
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
        double present_at = at_time;
        if (present_at > 0) {
            if (fg_present_last_at > 0 && present_at < fg_present_last_at + 0.002)
                present_at = fg_present_last_at + 0.002;
            fg_present_last_at = present_at;
        } else {
            fg_present_last_at = 0.0;
        }
        fg_present_copies++;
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
            if (on_done) on_done();
            dispatch_group_leave(job->users);
        }];
        if (on_shown) {
            void (^cb_shown)(double) = [on_shown copy];
            [drawable addPresentedHandler:^(id<MTLDrawable> d) { cb_shown(d.presentedTime); }];
        }
        const u64 al_frame = job->frame;
        [drawable addPresentedHandler:^(id<MTLDrawable> d) { al_shown(al_frame, !is_made, d.presentedTime); }];
        if (job->trace) pace_display(drawable, job->frame, is_made);
        fg_present_commit_at(queue, cb, options, drawable, hold, present_at);
    }
    os_unfair_lock_unlock(&fg_present_lock);
    return live;
}

static BOOL fg_present_show_mtl4(HaytFGPresent *job, unsigned image, double hold) API_AVAILABLE(macos(26.0))
{
    return fg_present_show_mtl4_at(job, image, hold, 0.0, 0.0, nil, NULL);
}
#endif

static BOOL fg_present_show_at(HaytFGPresent *job, unsigned image, double hold, double at_time,
                               double deadline, void (^on_shown)(double), double *out_got)
{
#if __has_include(<Metal/MTL4CommandQueue.h>)
    if (@available(macOS 26.0, *))
        return fg_present_show_mtl4_at(job, image, hold, at_time, deadline, on_shown, out_got);
#endif
    return NO;
}

// Not before a picture that still waits for its time, as the last one of a frame with two made pictures may; else 0.
static double fg_present_after_due(void)
{
    return CACurrentMediaTime() < fg_present_last_at ? fg_present_last_at + 0.002 : 0;
}

static void fg_present_pair(HaytFGPresent *job, BOOL made, double hold)
{
    // This runs only after the producer has submitted the rendered picture.
    void (^at)(double, BOOL) = job->shown_at;
    job->shown_at = nil;
    void (^made_at)(double) = nil, (^real_at)(double) = nil;
    if (at) made_at = ^(double time) { at(time, NO); };
    BOOL shown_made = made && fg_present_wait(job, FG_PRESENT_MADE)
                           && fg_present_show_at(job, FG_PRESENT_MADE, 0, fg_present_after_due(), 0.0, made_at, NULL);
    if (at && shown_made) real_at = ^(double time) { at(time, YES); };
    if (fg_present_wait(job, FG_PRESENT_REAL))
        fg_present_show_at(job, FG_PRESENT_REAL, shown_made ? hold : 0, shown_made ? 0 : fg_present_after_due(), 0.0, real_at, NULL);
    fg_present_clock = (FGThirdsClock){0};
    dispatch_group_leave(job->users); // Worker may no longer add copies.
}

// The same with room for two made pictures; `made` of them were composed. A layer has three drawables at most, one of them
// on the screen, so each is asked for only when its picture is next. presentAfterMinimumDuration is no use for three: it
// rounds each wait up to the display's next step. `fresh`: the history started over.
static void fg_present_thirds(HaytFGPresent *job, unsigned made, double dt, BOOL fresh)
{
    unsigned images[FG_PRESENT_MAX_IMAGES];
    int count = 0;
    for (unsigned i = 0; i < made && i < 2; i++)
        if (fg_present_wait(job, fg_present_made_slot(i))) images[count++] = fg_present_made_slot(i);
    if (fg_present_wait(job, FG_PRESENT_REAL)) images[count++] = FG_PRESENT_REAL;
    if (fresh) fg_present_clock = (FGThirdsClock){0};
    if (count) {
        double due[FG_PRESENT_MAX_IMAGES], ready = CACurrentMediaTime();
        fg_thirds_plan(&fg_present_clock, ready, dt, count, due);
        if (job->trace)
            fprintf(stderr, "pace32 thirds frame=%llu made=%u ready_ns=%llu due_ns=%llu dt_us=%.0f\n",
                    job->frame, made, (u64)(ready * 1e9), (u64)(due[count - 1] * 1e9), dt * 1e6);
        for (int i = 0; i < count; i++) {
            if (images[i] != FG_PRESENT_REAL && fg_thirds_stale(CACurrentMediaTime(), due[i], dt, count)) continue;
            if (!fg_present_show_at(job, images[i], 0, due[i], 0.0, nil, NULL)) break;
        }
    }
    if (!fg_present_live(job)) fg_present_clock = (FGThirdsClock){0};
    dispatch_group_leave(job->users); // Worker may no longer add copies.
}

static void fg_present_row(HaytFGPresent *job, int made_count, const double *made_at,
                           const double *made_last, double real_at, double fallback_hold,
                           FGPair pair, void (^on_made_shown)(void),
                           void (^on_pair_done)(const FGPair *))
{
    __block FGPair done_pair = pair;
    __block os_unfair_lock done_lock = OS_UNFAIR_LOCK_INIT;
    __block int pending = 1; // Real frame callback.
    int shown_made = 0;
    double got_vals[FG_PRESENT_MAX_IMAGES] = {};
    double at_copy[FG_PRESENT_MAX_MADE] = {};
    double last_copy[FG_PRESENT_MAX_MADE] = {};
    int n_made = (made_count > FG_PRESENT_MAX_MADE) ? FG_PRESENT_MAX_MADE : (made_count > 0 ? made_count : 0);
    for (int i = 0; i < n_made; i++) {
        at_copy[i] = made_at ? made_at[i] : 0.0;
        last_copy[i] = made_last ? made_last[i] : 0.0;
    }

    void (^finish_one)(void) = ^{
        BOOL fire = NO;
        FGPair snap;
        os_unfair_lock_lock(&done_lock);
        if (--pending == 0) {
            if (done_pair.ready <= 0.0) {
                done_pair.ready = done_pair.got[0] > 0.0 ? done_pair.got[0]
                    : (done_pair.got[PLAN_MOST] > 0.0 ? done_pair.got[PLAN_MOST] : done_pair.called);
            }
            fire = YES;
            snap = done_pair;
        }
        os_unfair_lock_unlock(&done_lock);
        if (fire && on_pair_done) on_pair_done(&snap);
    };

    for (int i = 0; i < n_made; i++) {
        unsigned img = fg_present_made_slot((unsigned)i);
        if (!fg_present_wait(job, img)) continue;
        os_unfair_lock_lock(&done_lock);
        if (done_pair.ready <= 0.0 && job->gpu_ready_s > 0.0) {
            done_pair.given = job->gpu_given_s;
            done_pair.begun = job->gpu_begun_s;
            done_pair.ready = job->gpu_ready_s;
        }
        pending++;
        os_unfair_lock_unlock(&done_lock);
        double got_s = 0.0;
        int idx = i;
        BOOL committed = fg_present_show_at(job, img, 0.0, at_copy[i], last_copy[i], ^(double pt) {
            os_unfair_lock_lock(&done_lock);
            if (idx < PLAN_MOST) done_pair.was[idx] = pt;
            if (idx == 0) done_pair.shown_made = pt;
            os_unfair_lock_unlock(&done_lock);
            finish_one();
        }, &got_s);
        if (committed) {
            shown_made++;
            got_vals[i] = got_s;
            atomic_fetch_add_explicit(&fg_present_row_shown, 1, memory_order_relaxed);
            if (on_made_shown) on_made_shown();
        } else {
            finish_one();
        }
    }
    os_unfair_lock_lock(&done_lock);
    for (int i = 0; i < n_made && i < PLAN_MOST; i++) done_pair.got[i] = got_vals[i];
    os_unfair_lock_unlock(&done_lock);

    if (fg_present_wait(job, FG_PRESENT_REAL)) {
        os_unfair_lock_lock(&done_lock);
        if (done_pair.ready <= 0.0 && job->gpu_ready_s > 0.0) {
            done_pair.given = job->gpu_given_s;
            done_pair.begun = job->gpu_begun_s;
            done_pair.ready = job->gpu_ready_s;
        }
        os_unfair_lock_unlock(&done_lock);
        __block double got_real = 0.0;
        double hold = (real_at <= 0.0 && shown_made > 0) ? fallback_hold : 0.0;
        BOOL real_committed = fg_present_show_at(job, FG_PRESENT_REAL, hold, real_at, 0.0, ^(double pt) {
            os_unfair_lock_lock(&done_lock);
            done_pair.shown_real = pt;
            done_pair.got[PLAN_MOST] = got_real;
            os_unfair_lock_unlock(&done_lock);
            finish_one();
        }, &got_real);
        if (!real_committed) finish_one();
    } else {
        finish_one();
    }
    dispatch_group_leave(job->users); // Worker may no longer add copies.
}

static void da_given_up(HaytFGPresent *job);
static void fg_present_producer_done(HaytFGPresent *job)
{
    if (job->ahead && !job->handed) da_given_up(job);
    // The producer, worker, and GPU users overlap. Keeping the group nonempty
    // until submission ends prevents retirement between registering GPU users.
    dispatch_group_notify(job->users, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        for (unsigned j = 0; j < FG_PRESENT_MAX_IMAGES; j++)
            job->picture[j] = nil;
        job->residency = nil;
        fg_present_release(job->slot, job->epoch);
    });
    dispatch_group_leave(job->users);
}

#include "drawable-ahead-show.h"
