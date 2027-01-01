#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <assert.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

typedef unsigned long long u64;
static id<MTLDevice> device;
static void note_present_error(NSError *error) { assert(!error); }
static id mtl4_queue, mtl4_fg_queue, mtl4_disp_queue;
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void hf_sag(const char *format, ...) { (void)format; }
static int hf_an(void) { return 0; }
static void al_shown(u64 frame, int real, double time) { (void)frame; (void)real; (void)time; }
static void hf_zurueck(int place, int yes) { (void)place; (void)yes; }
static void zt_zurueck(u64 line, int yes) { (void)line; (void)yes; }
static int hf_letzter(void) { return -1; }
static u64 zt_letzter(void) { return 0; }

enum { SAMPLE_COUNT = 48 };
static _Atomic u64 shown[SAMPLE_COUNT + 1][2];
static void pace_display(id<MTLDrawable> drawable, u64 frame, int generated)
{
    [drawable addPresentedHandler:^(id<MTLDrawable> d) {
        atomic_store(&shown[frame][generated != 0], (u64)llround(d.presentedTime * 1e9));
    }];
}

#include "fg-presenter.h"
#include "handoff-gate.h"
#include "serial-present.h"

// Record the calls made by the real submission helper without needing a display.
@interface PresenterOrder : NSObject
@property unsigned step;
@property double hold;
@property double at;
@end
@implementation PresenterOrder
- (void)waitForDrawable:(id)drawable { assert(drawable == self && self.step == 0); self.step = 1; }
- (void)commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count options:(MTL4CommitOptions *)opts
{
    assert(self.step == 1 && count == 1 && buffers[0] && opts);
    self.step = 2;
}
- (void)signalDrawable:(id)drawable { assert(drawable == self && self.step == 2); self.step = 3; }
- (void)present { assert(self.step == 3 && self.hold == 0 && self.at == 0); self.step = 4; }
- (void)presentAfterMinimumDuration:(double)duration
{
    assert(self.step == 3 && self.hold > 0 && self.at == 0 && duration == self.hold);
    self.step = 4;
}
- (void)presentAtTime:(double)t
{
    assert(self.step == 3 && self.at > 0 && fabs(t - self.at) < 1e-9);
    self.step = 4;
}
@end

static void test_order(void)
{
    for (unsigned paced = 0; paced < 3; paced++) {
        PresenterOrder *order = [PresenterOrder new];
        order.hold = paced == 1 ? 0.01 : 0;
        order.at = paced == 2 ? 5 : 0;
        fg_present_commit_at((id)order, [device newCommandBuffer], [MTL4CommitOptions new], (id)order, order.hold, order.at);
        assert(order.step == 4);
    }
}

@interface PresenterTestLayer : CAMetalLayer
@end
static _Atomic unsigned drawable_calls;
static _Atomic bool deny_drawable;
static double drawable_sleep_until[4];
static dispatch_semaphore_t drawable_blocked, drawable_unblock;
@implementation PresenterTestLayer
- (id<CAMetalDrawable>)nextDrawable
{
    unsigned call = atomic_fetch_add(&drawable_calls, 1);
    if (atomic_load(&deny_drawable)) {
        dispatch_semaphore_signal(drawable_blocked);
        assert(dispatch_semaphore_wait(drawable_unblock, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0);
        return nil;
    }
    if (call < 4) {
        double until = drawable_sleep_until[call];
        while (until > 0.0 && CACurrentMediaTime() < until) usleep(1000);
    }
    return [super nextDrawable];
}
@end

@interface PresenterTestScreen : NSObject
@property double minimumRefreshInterval, maximumRefreshInterval;
@property NSDictionary *deviceDescription;
@end
@implementation PresenterTestScreen
@end
@interface PresenterTestWindow : NSObject
@property PresenterTestScreen *screen;
@property NSInteger windowNumber;
@property (getter=isVisible) BOOL visible;
@property (getter=isMiniaturized) BOOL miniaturized;
@property NSWindowOcclusionState occlusionState;
@end
@implementation PresenterTestWindow
@end

static void test_wait(dispatch_semaphore_t sem)
{
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0);
}

static void drain_slots(void)
{
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) test_wait(fg_present_available);
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) dispatch_semaphore_signal(fg_present_available);
}

static HaytFGPresent *acquire(CAMetalLayer *layer, u64 frame, BOOL trace)
{
    BOOL drop = NO;
    HaytFGPresent *job = fg_present_acquire(layer, layer.pixelFormat, frame, YES, trace, &drop);
    assert(job && !drop);
    return job;
}

static void queue_pair(HaytFGPresent *job, BOOL made, double hold)
{
    dispatch_group_enter(job->users);
    present_in_turn(nil, 0, 0, ^{ fg_present_pair(job, made, hold); });
    fg_present_producer_done(job);
}

static void test_copy_pixels(MTLPixelFormat format)
{
    enum { WIDTH = 16, HEIGHT = 16, COUNT = WIDTH * HEIGHT };
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                              width:WIDTH height:HEIGHT mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> source = [device newTextureWithDescriptor:d], target = [device newTextureWithDescriptor:d];
    uint32_t input[COUNT], output[COUNT];
    for (unsigned i = 0; i < COUNT; i++) input[i] = 0x9e3779b9u * i;
    MTLRegion region = MTLRegionMake2D(0, 0, WIDTH, HEIGHT);
    [source replaceRegion:region mipmapLevel:0 withBytes:input bytesPerRow:WIDTH * 4];
    id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    [set addAllocation:source];
    [set addAllocation:target];
    [set commit];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    [cb beginCommandBufferWithAllocator:allocator];
    [cb useResidencySet:set];
    id<MTL4ArgumentTable> table = fg_present_encode_copy(cb, fg_present_copy_pipeline(format), source, target);
    assert(table);
    [cb endCommandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        (void)allocator;
        (void)cb;
        (void)table;
        (void)set;
        assert(!feedback.error);
        dispatch_semaphore_signal(done);
    }];
    const id<MTL4CommandBuffer> buffers[] = {cb};
    [(id<MTL4CommandQueue>)fg_present_copy_queue commit:buffers count:1 options:options];
    test_wait(done);
    [target getBytes:output bytesPerRow:WIDTH * 4 fromRegion:region mipmapLevel:0];
    assert(memcmp(input, output, sizeof(input)) == 0);
}

// The factor is read when the pictures are acquired and again when they are composed. Another thread changes it in
// between: every made picture the second reading asks for must be there.
static _Atomic int test_factor;
static void *change_factor(void *to) { atomic_store(&test_factor, (int)(intptr_t)to); return NULL; }
static void test_factor_change(PresenterTestLayer *layer)
{
    for (int before = 2; before <= 4; before++)
        for (int after = 2; after <= 4; after++) {
            atomic_store(&test_factor, before);
            BOOL drop = NO;
            const int asked = atomic_load(&test_factor);
            HaytFGPresent *job = fg_present_acquire_n(layer, layer.pixelFormat, 0, YES, asked >= 3 ? asked - 1 : 1, YES, NO, &drop, NULL);
            assert(job && !drop);
            pthread_t other;
            assert(!pthread_create(&other, NULL, change_factor, (void *)(intptr_t)after));
            pthread_join(other, NULL);
            const int factor = fg_present_factor(job, atomic_load(&test_factor));
            assert(factor >= 2 && factor <= after);
            if (after <= before) assert(factor == after);
            for (int i = 0; i < factor - 1; i++) assert(job->picture[fg_present_made_slot((unsigned)i)]);
            fg_present_stop(NO);
            fg_present_producer_done(job);
            drain_slots();
        }
    puts("fg-presenter: a factor changed between acquiring and composing PASS");
}

static void test_state(PresenterTestLayer *layer)
{
    test_order();
    assert(fg_present_fixed(1.0 / 60, 1.0 / 60));
    assert(!fg_present_fixed(1.0 / 120, 1.0 / 48) && !fg_present_fixed(0, 0));
    PresenterTestScreen *screen = [PresenterTestScreen new];
    screen.minimumRefreshInterval = screen.maximumRefreshInterval = 1.0 / 60;
    screen.deviceDescription = @{ @"NSScreenNumber": @1 };
    PresenterTestWindow *window = [PresenterTestWindow new];
    window.windowNumber = 1;
    window.screen = screen;
    window.visible = YES;
    window.occlusionState = NSWindowOcclusionStateVisible;
    NSWindow *host = (NSWindow *)window;
    fg_present_update_surface(layer, host, NO);
    assert(fg_present_surface.supported);
    BOOL warmup_drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, NO, NO, &warmup_drop) && !warmup_drop);

    HaytFGPresent *old = acquire(layer, 0, NO);
    HaytFGPresent *second = acquire(layer, 0, NO);
    assert(old->slot != second->slot);
    id<MTLTexture> first = old->picture[0];
    id<MTLResidencySet> first_set = old->residency, second_set = second->residency;
    assert(first_set.allocationCount == 2 && second_set.allocationCount == 2);
    // Model GPU ownership remaining after the producer and presentation worker return.
    dispatch_group_t old_users = old->users;
    dispatch_group_enter(old_users);
    fg_present_producer_done(old);
    BOOL drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && drop);
    dispatch_group_leave(old_users);
    HaytFGPresent *reuse = acquire(layer, 0, NO);
    assert(reuse->picture[0] == first);

    fg_present_update_surface(layer, host, YES);
    assert(!fg_present_live(reuse) && !fg_present_live(second) && !fg_present_surface.supported);
    fg_present_producer_done(second);
    fg_present_producer_done(reuse);
    drain_slots();
    assert(first_set.allocationCount == 0 && second_set.allocationCount == 0);

    fg_present_update_surface(layer, host, NO);
    HaytFGPresent *resize = acquire(layer, 0, NO);
    layer.drawableSize = CGSizeMake(320, 180);
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_live(resize));
    fg_present_producer_done(resize);
    HaytFGPresent *hdr = acquire(layer, 0, NO);
    assert(hdr->picture[0].width == 320 && hdr->picture[1].height == 180);
    layer.pixelFormat = MTLPixelFormatBGR10A2Unorm;
    fg_present_invalidate_surface();
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_live(hdr));
    fg_present_producer_done(hdr);
    HaytFGPresent *hdr_new = acquire(layer, 0, NO);
    assert(hdr_new->picture[0].pixelFormat == MTLPixelFormatBGR10A2Unorm
        && hdr_new->copy != nil);
    test_copy_pixels(MTLPixelFormatBGRA8Unorm);
    test_copy_pixels(MTLPixelFormatBGR10A2Unorm);
    puts("fg-presenter: SDR and packed HDR copy readback is bit-exact");
    fg_present_stop(NO); // FG disabled / queue recreated.
    assert(!fg_present_live(hdr_new));
    fg_present_producer_done(hdr_new);
    drain_slots();

    layer.displaySyncEnabled = NO;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_surface.supported);
    layer.displaySyncEnabled = YES;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    screen.maximumRefreshInterval = 1.0 / 48;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_surface.supported);
    // A display of variable rate takes two made pictures all the same, in a row; an ordinary pair it does not take.
    assert(fg_present_surface.vrr_supported);
    drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && !drop);
    HaytFGPresent *three = fg_present_acquire_n(layer, layer.pixelFormat, 0, YES, 2, YES, NO, &drop, NULL);
    assert(three && !drop && three->picture[fg_present_made_slot(1)] && three->residency.allocationCount == three->capacity);
    // Two made pictures and the real one: no fourth texture of the output's size is held for nothing.
    assert(three->capacity == 3 && !three->picture[FG_PRESENT_MADE_2]);
    fg_present_producer_done(three);
    drain_slots();
    fg_present_stop(NO);
    test_factor_change(layer);
    screen.maximumRefreshInterval = 1.0 / 60;
    fg_present_update_surface(layer, host, NO);
    layer.allowsNextDrawableTimeout = NO;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_surface.supported);
    layer.allowsNextDrawableTimeout = YES;
    layer.presentsWithTransaction = YES;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_surface.supported);
    layer.presentsWithTransaction = NO;
    window.miniaturized = YES;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_surface.supported);
    window.miniaturized = NO;
    fg_present_update_surface(layer, host, NO);

    atomic_store(&deny_drawable, true);
    HaytFGPresent *failure = acquire(layer, 0, NO);
    dispatch_group_enter(failure->users);
    dispatch_group_enter(failure->users);
    queue_pair(failure, YES, 0.01167);
    // A ready rendered picture cannot bypass the pending generated picture.
    fg_present_composed(failure, FG_PRESENT_REAL, YES);
    assert(atomic_load(&drawable_calls) == 0);
    fg_present_composed(failure, FG_PRESENT_MADE, NO);
    test_wait(drawable_blocked);
    assert(atomic_load(&drawable_calls) == 1); // Failed generated work skips acquisition.
    // The producer can prepare another pair while the worker is in nextDrawable.
    HaytFGPresent *pending = acquire(layer, 0, NO);
    assert(pending->slot != failure->slot);
    dispatch_group_enter(pending->users);
    fg_present_composed(pending, FG_PRESENT_REAL, YES);
    queue_pair(pending, NO, 0);
    // A fully covered window can still report isVisible. Don't fall back to
    // inline or reuse either slot while the original drawable call is blocked.
    window.occlusionState = 0;
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_live(failure) && !fg_present_live(pending));
    drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && drop);
    window.occlusionState = NSWindowOcclusionStateVisible;
    fg_present_update_surface(layer, host, NO);
    // Expire the watchdog deterministically, including a stale in-flight request.
    fg_present_exhausted_since = now_ns() - FG_PRESENTER_STALL_MS * NSEC_PER_MSEC;
    drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && drop);
    assert(!fg_present_failed && !fg_present_active);
    assert(fg_present_slots[failure->slot].busy && fg_present_slots[pending->slot].busy);
    dispatch_semaphore_signal(drawable_unblock);
    drain_slots();
    assert(atomic_load(&drawable_calls) == 1); // Queued work from the old epoch never acquires.
    HaytFGPresent *resumed = acquire(layer, 0, NO);
    assert(fg_present_live(resumed));
    fg_present_invalidate_surface(); // Focus changed while the surface remained visible.
    fg_present_update_surface(layer, host, NO);
    assert(!fg_present_live(resumed));
    fg_present_producer_done(resumed);
    drain_slots();
    fg_present_stop(NO);
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) assert(!fg_present_slots[i].residency);
    fg_present_update_surface(layer, host, NO);
    HaytFGPresent *missing = acquire(layer, 0, NO);
    dispatch_group_enter(missing->users);
    queue_pair(missing, NO, 0);
    fg_present_composed(missing, FG_PRESENT_REAL, YES);
    test_wait(drawable_blocked);
    dispatch_semaphore_signal(drawable_unblock);
    drain_slots();
    assert(!fg_present_failed && !fg_present_surface.supported);
    fg_present_update_surface(layer, host, NO);
    HaytFGPresent *visible = acquire(layer, 0, NO);
    assert(fg_present_live(visible));
    fg_present_fail_job(visible, @"simulated copy failure", YES);
    fg_present_producer_done(visible);
    drain_slots();
    assert(fg_present_failed);
    fg_present_update_surface(layer, host, NO);
    drop = NO;
    assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && !drop);
    atomic_store(&deny_drawable, false);
    puts("fg-presenter: fixed/VRR, slots, fullscreen, resize, HDR, FG toggle, recovery, delay, drawable failure and retirement PASS");
}

static void compose(id<MTL4CommandQueue> queue, id<MTLTexture> texture,
                    HaytFGPresent *job, unsigned image)
{
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    [cb beginCommandBufferWithAllocator:allocator];
    if (job) [cb useResidencySet:job->residency];
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    pass.colorAttachments[0].texture = texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.12, image ? 0.32 : 0.46, 0.60, 1);
    [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
    [cb endCommandBuffer];
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    dispatch_group_enter(job->users);
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        (void)allocator;
        (void)cb;
        (void)texture;
        assert(fb.error == nil);
        fg_present_composed(job, image, YES);
    }];
    hg_hand(queue, cb, opts);
}

static void pump_until(dispatch_semaphore_t done)
{
    u64 until = now_ns() + 15 * NSEC_PER_SEC;
    while (dispatch_semaphore_wait(done, DISPATCH_TIME_NOW)) {
        assert(now_ns() < until);
        [NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.004]];
    }
    [NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.20]];
}

static NSScreen *fixed_screen(void)
{
    for (NSScreen *screen in NSScreen.screens)
        if (fg_present_fixed(screen.minimumRefreshInterval, screen.maximumRefreshInterval))
            return screen;
    return nil;
}

static void test_display(PresenterTestLayer *layer, NSUInteger width, NSUInteger height)
{
    NSScreen *screen = fixed_screen();
    if (!screen) {
        puts("fg-presenter: no fixed-refresh screen, skipping display measurement");
        return;
    }
    [NSApplication.sharedApplication setActivationPolicy:NSApplicationActivationPolicyAccessory];
    NSRect rect = NSMakeRect(screen.visibleFrame.origin.x + 30, screen.visibleFrame.origin.y + 30, 640, 360);
    NSWindow *window = [[NSWindow alloc] initWithContentRect:rect styleMask:NSWindowStyleMaskTitled
                                                    backing:NSBackingStoreBuffered defer:NO screen:screen];
    window.title = @"Hayt synthetic frame presentation";
    window.level = NSFloatingWindowLevel;
    window.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces
                              | NSWindowCollectionBehaviorFullScreenAuxiliary;
    [window setFrameOrigin:rect.origin];
    NSView *view = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 640, 360)];
    view.wantsLayer = YES;
    view.layer = layer;
    window.contentView = view;
    [NSApp finishLaunching];
    [window orderFrontRegardless];
    // AppKit publishes occlusion asynchronously, after ordering the window.
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:5];
    while (!(window.occlusionState & NSWindowOcclusionStateVisible)) {
        assert(deadline.timeIntervalSinceNow > 0);
        NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                           untilDate:[NSDate dateWithTimeIntervalSinceNow:0.01]
                                              inMode:NSDefaultRunLoopMode dequeue:YES];
        if (event) [NSApp sendEvent:event];
        [NSApp updateWindows];
    }
    layer.drawableSize = CGSizeMake(width, height);
    fg_present_update_surface(layer, window, NO);

    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    assert(queue && fg_present_surface.supported);
    mtl4_disp_queue = queue;
    [queue addResidencySet:layer.residencySet];
    id<MTLSharedEvent> producer = [device newSharedEvent];
    dispatch_queue_t producer_queue = dispatch_queue_create("hayt.test.producer", DISPATCH_QUEUE_SERIAL);
    const double refresh = screen.minimumRefreshInterval;
    const u64 base_ns = (u64)llround(2 * refresh * 1e9);
    const double hold = 2 * refresh * 0.35; // Metal 4 default delay ratio.
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    dispatch_async(producer_queue, ^{
        u64 due = now_ns();
        for (u64 frame = 1; frame <= SAMPLE_COUNT; frame++) { @autoreleasepool {
            u64 now = now_ns();
            if (due > now) usleep((useconds_t)((due - now) / 1000));
            due += base_ns;
            BOOL drop = NO;
            HaytFGPresent *job = fg_present_acquire(layer, layer.pixelFormat, frame, YES, YES, &drop);
            if (!job) continue;
            hg_wait(queue, producer, frame);
            compose(queue, job->picture[FG_PRESENT_MADE], job, FG_PRESENT_MADE);
            compose(queue, job->picture[FG_PRESENT_REAL], job, FG_PRESENT_REAL);
            queue_pair(job, YES, hold);
            // Exercise different producer/display phases over successive groups.
            usleep((useconds_t)(refresh * 1e6 * (frame / 12) / 4));
            producer.signaledValue = frame;
        }}
        drain_slots();
        dispatch_semaphore_signal(done);
    });
    pump_until(done);
    u64 previous = 0, first = 0;
    unsigned pairs = 0, presented = 0;
    for (u64 frame = 1; frame <= SAMPLE_COUNT; frame++) {
        u64 real = atomic_load(&shown[frame][0]), made = atomic_load(&shown[frame][1]);
        if (made && real) pairs++;
        for (unsigned i = 0; i < 2; i++) {
            u64 timestamp = i == 0 ? made : real;
            if (!timestamp) continue;
            assert(previous < timestamp);
            if (!first) first = timestamp;
            previous = timestamp;
            presented++;
        }
    }
    double fps = previous > first ? (presented - 1) * 1e9 / (previous - first) : 0;
    assert(pairs && !fg_present_failed);
    printf("fg-presenter: %.2f Hz display, %u/%u pairs, %u/%u presentation timestamps, %.1f displayed FPS\n",
           1 / refresh, pairs, SAMPLE_COUNT, presented, 2 * SAMPLE_COUNT, fps);

    // The worker must finish enqueuing a copy while its destination GPU queue is
    // held. Only the completion callback may make the output slot reusable.
    dispatch_semaphore_t verified = dispatch_semaphore_create(0);
    dispatch_async(producer_queue, ^{
        id<MTLSharedEvent> copy_gate = [device newSharedEvent];
        [(id<MTL4CommandQueue>)fg_present_copy_queue waitForEvent:copy_gate value:1];
        HaytFGPresent *copy_job = acquire(layer, 0, NO);
        HaytFGPresent *occupied = acquire(layer, 0, NO);
        compose(queue, copy_job->picture[FG_PRESENT_REAL], copy_job, FG_PRESENT_REAL);
        queue_pair(copy_job, NO, 0);
        dispatch_semaphore_t enqueued = dispatch_semaphore_create(0);
        present_in_turn(nil, 0, 0, ^{ dispatch_semaphore_signal(enqueued); });
        test_wait(enqueued);
        BOOL drop = NO;
        assert(!fg_present_acquire(layer, layer.pixelFormat, 0, YES, NO, &drop) && drop);
        assert(!fg_present_stop(NO)); // Inline must wait for the committed copy.
        copy_gate.signaledValue = 1;
        fg_present_producer_done(occupied);
        drain_slots();
        assert(fg_present_stop(NO));
        dispatch_semaphore_signal(verified);
    });
    pump_until(verified);
    puts("fg-presenter: real drawable copy holds its slot until GPU completion");
    fg_present_stop(NO);
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) assert(!fg_present_slots[i].residency);
    [window orderOut:nil];
}

static void test_vrr_high_hz(void)
{
    assert(!fg_display_vrr_or_high_hz(1.0 / 60.0, 1.0 / 60.0, 60));
    assert(!fg_display_vrr_or_high_hz(1.0 / 75.0, 1.0 / 75.0, 75));
    assert(fg_display_vrr_or_high_hz(1.0 / 120.0, 1.0 / 120.0, 120));
    assert(fg_display_vrr_or_high_hz(1.0 / 240.0, 1.0 / 48.0, 240));
    assert(fg_display_vrr_or_high_hz(1.0 / 120.0, 1.0 / 24.0, 120));
    assert(fg_display_vrr_or_high_hz(1.0 / 100.0, 1.0 / 48.0, 100));
    puts("fg-presenter: VRR/high-Hz detection passed");
}

static void test_multi_frame_row(PresenterTestLayer *layer)
{
    // Reset state left behind by test_state's simulated permanent failure.
    fg_present_stop(NO);
    os_unfair_lock_lock(&fg_present_lock);
    fg_present_failed = NO;
    os_unfair_lock_unlock(&fg_present_lock);
    atomic_store(&deny_drawable, false);
    atomic_store(&drawable_calls, 0);
    atomic_store(&fg_present_row_shown, 0);
    atomic_store(&fg_present_row_dropped_late, 0);
    layer.displaySyncEnabled = YES;
    layer.allowsNextDrawableTimeout = YES;
    layer.presentsWithTransaction = NO;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(320, 180);

    // 1. VRR 48-120 Hz ProMotion surface: vrr_supported YES, supported NO, exact rates.
    PresenterTestScreen *screen = [PresenterTestScreen new];
    screen.minimumRefreshInterval = 1.0 / 120.0;
    screen.maximumRefreshInterval = 1.0 / 48.0;
    screen.deviceDescription = @{ @"NSScreenNumber": @1 };
    PresenterTestWindow *window = [PresenterTestWindow new];
    window.windowNumber = 1;
    window.screen = screen;
    window.visible = YES;
    window.occlusionState = NSWindowOcclusionStateVisible;
    NSWindow *host = (NSWindow *)window;
    fg_present_invalidate_surface();
    fg_present_update_surface(layer, host, NO);
    assert(fg_present_surface.vrr_supported && !fg_present_surface.supported);
    double least_s = 0.0, fine_s = 0.0;
    fg_present_surface_rates(&least_s, &fine_s);
    assert(fabs(least_s - 1.0 / 120.0) < 1e-9);
    assert(fabs(fine_s - 1.0 / 240.0) < 1e-9);

    // 2. Acquire 2x first -> allocationCount == 2; then 4x -> allocationCount == 4.
    BOOL drop = NO;
    double held_s = -1.0;
    HaytFGPresent *job2 = fg_present_acquire_n(layer, layer.pixelFormat, 1, YES, 1, YES, NO, &drop, &held_s);
    assert(job2 && !drop && held_s >= 0.0);
    assert(job2->capacity == 2 && job2->residency.allocationCount == 2);
    assert(job2->picture[0] && job2->picture[1] && !job2->picture[2] && !job2->picture[3]);
    fg_present_stop(NO);
    fg_present_producer_done(job2);
    drain_slots();

    fg_present_update_surface(layer, host, NO);
    drop = NO;
    held_s = -1.0;
    HaytFGPresent *job4 = fg_present_acquire_n(layer, layer.pixelFormat, 1, YES, 3, YES, NO, &drop, &held_s);
    assert(job4 && !drop && held_s >= 0.0);
    assert(job4->capacity == 4 && job4->residency.allocationCount == 4);
    for (unsigned i = 0; i < 4; i++) assert(job4->picture[i]);
    fg_present_stop(NO);
    fg_present_producer_done(job4);
    drain_slots();
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) assert(!fg_present_slots[i].residency);

    // 3. fg_present_commit_at invokes presentAtTime: in exact order.
    PresenterOrder *order = [PresenterOrder new];
    order.at = CACurrentMediaTime() + 0.025;
    fg_present_commit_at((id)order, [device newCommandBuffer], [MTL4CommitOptions new], (id)order, 0.0, order.at);
    assert(order.step == 4);

    // 4. Expired deadline on generated image 0 skips nextDrawable for image 0
    //    while still presenting generated images 1, 2 and FG_PRESENT_REAL.
    fg_present_update_surface(layer, host, NO);
    drop = NO;
    HaytFGPresent *row_job = fg_present_acquire_n(layer, layer.pixelFormat, 2, YES, 3, YES, NO, &drop, NULL);
    assert(row_job && !drop && row_job->capacity == 4);
    for (unsigned i = 0; i < 4; i++) {
        dispatch_group_enter(row_job->users);
        fg_present_composed(row_job, i, YES);
    }
    double now = CACurrentMediaTime();
    double made_at[3] = { now + 0.008, now + 0.016, now + 0.024 };
    double made_last[3] = { now - 1.0, now + 5.0, now + 5.0 }; // image 0 expired
    FGPair pair = {};
    pair.n = 3;
    __block int made_shown_callbacks = 0;
    dispatch_group_enter(row_job->users);
    fg_present_row(row_job, 3, made_at, made_last, now + 0.032, 0.0, pair,
                   ^{ made_shown_callbacks++; }, nil);
    fg_present_producer_done(row_job);
    drain_slots();
    assert(!fg_present_failed);
    assert(atomic_load(&fg_present_row_dropped_late) == 1);
    assert(atomic_load(&fg_present_row_shown) == 2);
    assert(made_shown_callbacks == 2);
    assert(atomic_load(&drawable_calls) == 3); // images 1, 2 and real; image 0 skipped

    // 5. Three consecutive post-nextDrawable deadline expirations on a 3-drawable
    //    CAMetalLayer must release each skipped drawable immediately so FG_PRESENT_REAL
    //    does not self-deadlock on the layer's 1.0 s nextDrawable timeout.
    atomic_store(&fg_present_row_shown, 0);
    atomic_store(&fg_present_row_dropped_late, 0);
    atomic_store(&drawable_calls, 0);
    drop = NO;
    HaytFGPresent *late_job = fg_present_acquire_n(layer, layer.pixelFormat, 3, YES, 3, YES, NO, &drop, NULL);
    assert(late_job && !drop && late_job->capacity == 4);
    for (unsigned i = 0; i < 4; i++) {
        dispatch_group_enter(late_job->users);
        fg_present_composed(late_job, i, YES);
    }
    double now2 = CACurrentMediaTime();
    double made_at2[3] = { now2 + 0.051, now2 + 0.101, now2 + 0.151 };
    double made_last2[3] = { now2 + 0.050, now2 + 0.100, now2 + 0.150 };
    drawable_sleep_until[0] = now2 + 0.055;
    drawable_sleep_until[1] = now2 + 0.105;
    drawable_sleep_until[2] = now2 + 0.155;
    drawable_sleep_until[3] = 0.0;
    FGPair pair2 = {};
    pair2.n = 3;
    u64 t0 = now_ns();
    dispatch_group_enter(late_job->users);
    fg_present_row(late_job, 3, made_at2, made_last2, now2 + 0.250, 0.0, pair2, nil, nil);
    fg_present_producer_done(late_job);
    drain_slots();
    u64 elapsed_ns = now_ns() - t0;
    for (unsigned i = 0; i < 4; i++) drawable_sleep_until[i] = 0.0;
    assert(!fg_present_failed);
    assert(atomic_load(&fg_present_row_dropped_late) == 3);
    assert(atomic_load(&fg_present_row_shown) == 0);
    assert(atomic_load(&drawable_calls) == 4);
    assert(elapsed_ns < 700 * NSEC_PER_MSEC);

    fg_present_stop(NO);
    for (NSUInteger i = 0; i < FG_PRESENT_SLOTS; i++) assert(!fg_present_slots[i].residency);
    puts("fg-presenter: multi-frame row (VRR rates, 2x/4x slots, presentAtTime order, late deadline skip, late-drawable release) PASS");
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyMetal4]) {
            puts("fg-presenter: no Metal 4 device, skipping GPU checks");
            return 0;
        }
        drawable_blocked = dispatch_semaphore_create(0);
        drawable_unblock = dispatch_semaphore_create(0);
        PresenterTestLayer *layer = [PresenterTestLayer layer];
        layer.device = device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.displaySyncEnabled = YES;
        layer.maximumDrawableCount = 3;
        layer.drawableSize = CGSizeMake(640, 360);
        if (argc > 1 && !strcmp(argv[1], "--display"))
            test_display(layer, argc > 3 ? (NSUInteger)atoi(argv[2]) : 1280,
                                argc > 3 ? (NSUInteger)atoi(argv[3]) : 720);
        else {
            test_vrr_high_hz();
            test_state(layer);
            test_multi_frame_row(layer);
        }
    }
    return 0;
}
