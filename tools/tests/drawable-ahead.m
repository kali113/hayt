// The window's drawables fetched ahead (bridge/metal/drawable-ahead-show.h): its own code with a made-up layer, GPU and
// display. No window, no Metal device and no title files, so a virtual Mac runs it too.
// Call-to-screen times before and ahead are compared, so both must see the same made-up world: its waits end on time
// (macOS wakes a plain sleep about a fifth late, and by more or less from run to run) and its refreshes sit the same
// way to the title's start. A few ms more or less is else enough to move a case to the other side of the refresh rate.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <assert.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

typedef unsigned long long u64;
static id<MTLDevice> device;
static void note_present_error(NSError *error) { (void)error; }
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void al_shown(u64 frame, int real, double time) { (void)frame; (void)real; (void)time; }
static void pace_display(id<MTLDrawable> drawable, u64 frame, int made) { (void)drawable; (void)frame; (void)made; }

@class HaytFGPresent;
static BOOL test_copy(HaytFGPresent *job, id<CAMetalDrawable> to, void (^done)(void));
static id test_pipeline(MTLPixelFormat format);
#define DA_COPY test_copy
#define DA_PIPELINE test_pipeline
#include "fg-presenter.h"

#if __has_feature(objc_arc)
enum { COUNTS = 1 }; // objects go when nobody holds them, so what leaks can be counted
#else
enum { COUNTS = 0 };
#endif

@interface TestTexture : NSObject { @public NSUInteger w, h; MTLPixelFormat f; }
@end
@implementation TestTexture
- (NSUInteger)width { return w; }
- (NSUInteger)height { return h; }
- (MTLPixelFormat)pixelFormat { return f; }
@end
@interface TestSet : NSObject
@end
@implementation TestSet
- (void)addAllocation:(id)a { assert(a); }
- (void)removeAllAllocations {}
- (void)commit {}
@end
static NSUInteger want_w = 640, want_h = 360;
static TestTexture *test_texture(void)
{
    TestTexture *t = [TestTexture new];
    t->w = want_w; t->h = want_h; t->f = MTLPixelFormatBGRA8Unorm;
    return t;
}
static _Atomic int pictures_made;
@interface TestDevice : NSObject
@end
@implementation TestDevice
- (id)newTextureWithDescriptor:(id)d { (void)d; atomic_fetch_add(&pictures_made, 1); return test_texture(); }
- (id)newResidencySetWithDescriptor:(id)d error:(NSError **)e { (void)d; (void)e; return [TestSet new]; }
@end

// A sleep that ends on time: sleeps half of what is left over and over, so a late wake stays short of the end.
static void nap(double s)
{
    const double until = CACurrentMediaTime() + s;
    for (double left = s; left > 0; left = until - CACurrentMediaTime())
        if (left > 100e-6) usleep((useconds_t)(left * 0.5e6));
}

// The display: every refresh the oldest presented drawable comes on, and the one before goes back to the layer.
enum { POOL = 3, MOST = 4000 };
static pthread_mutex_t glass = PTHREAD_MUTEX_INITIALIZER;
static int out_there;                  // drawables of the layer that somebody has, the shown one included
static u64 waiting[MOST], numbers[MOST]; // presented, by frame
static int wait_in, wait_out;
static u64 last_shown, shown_count;
static double asked_at[MOST], shown_at[MOST];
static double refresh_s = 1.0 / 60;
static double grid_s; // the refreshes are whole ones after this
static _Atomic BOOL display_on, no_drawables;
static _Atomic int fetch_calls, on_title;
static pthread_t title_thread;
@interface TestDrawable : NSObject { @public u64 frame, nr; BOOL presented; TestTexture *image; }
@end
@implementation TestDrawable
- (id)texture { return image; }
- (void)present
{
    pthread_mutex_lock(&glass);
    assert(!presented && frame && wait_in < MOST);
    presented = YES;
    numbers[wait_in] = nr;
    waiting[wait_in++] = frame;
    pthread_mutex_unlock(&glass);
}
#if __has_feature(objc_arc)
- (void)dealloc
{
    if (presented) return;
    pthread_mutex_lock(&glass);
    out_there--;
    pthread_mutex_unlock(&glass);
}
#endif
@end
@interface TestLayer : NSObject
@end
@implementation TestLayer
- (id)nextDrawable
{
    atomic_fetch_add(&fetch_calls, 1);
    if (pthread_equal(pthread_self(), title_thread)) atomic_fetch_add(&on_title, 1);
    for (int i = 0; i < 4000; i++) {
        pthread_mutex_lock(&glass);
        const BOOL free_one = out_there < POOL && !atomic_load(&no_drawables);
        if (free_one) out_there++;
        pthread_mutex_unlock(&glass);
        if (free_one) {
            TestDrawable *d = [TestDrawable new];
            d->image = test_texture();
            return d;
        }
        usleep(250);
    }
    return nil;
}
@end
static void *display(void *arg)
{
    double next = grid_s;
    BOOL something = NO;
    while (atomic_load(&display_on)) {
        next += refresh_s;
        while (CACurrentMediaTime() < next) usleep(200);
        u64 nr = 0;
        pthread_mutex_lock(&glass);
        if (wait_out < wait_in) {
            nr = numbers[wait_out];
            const u64 frame = waiting[wait_out++];
            assert(frame > last_shown);        // never an older frame after a newer one, and none twice
            last_shown = frame;
            shown_at[frame] = CACurrentMediaTime();
            shown_count++;
            if (something) out_there--;
            something = YES;
        }
        pthread_mutex_unlock(&glass);
        if (nr) da_was_shown(nr);
    }
    pthread_mutex_lock(&glass);
    if (something) out_there--;
    pthread_mutex_unlock(&glass);
    return arg;
}

static id test_pipeline(MTLPixelFormat format)
{
    (void)format;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ fg_present_available = dispatch_semaphore_create(FG_PRESENT_SLOTS); });
    return [NSObject new];
}
static dispatch_queue_t gpu, copier;
static _Atomic int copies_well = 1;
static BOOL test_copy(HaytFGPresent *job, id<CAMetalDrawable> to, void (^done)(void))
{
    if (!atomic_load(&copies_well)) return NO;
    TestDrawable *d = (TestDrawable *)(id)to;
    d->frame = job->frame;
    d->nr = job->ahead;
    dispatch_group_enter(job->users);
    dispatch_async(copier, ^{
        nap(400e-6);
        [d present];
        done();
        dispatch_group_leave(job->users);
    });
    return YES;
}

static void set_surface(void)
{
    os_unfair_lock_lock(&fg_present_lock);
    fg_present_epoch++;
    fg_present_surface = (struct fg_present_surface){ .width = want_w, .height = want_h, .format = MTLPixelFormatBGRA8Unorm,
        .window = 1, .display = 1, .least_s = refresh_s, .supported = YES, .vrr_supported = YES };
    os_unfair_lock_unlock(&fg_present_lock);
    da_kick();
}

// One present of the title: `ahead` as the bridge does it, else nextDrawable on this thread as before. `drawing_us`: GPU time.
static void one_present(TestLayer *layer, u64 frame, BOOL ahead, unsigned drawing_us, dispatch_semaphore_t in_flight)
{
    @autoreleasepool {
        id<CAMetalDrawable> straight = nil;
        HaytFGPresent *job = nil;
        BOOL drop = NO;
        asked_at[frame] = CACurrentMediaTime();
        da_frame = 0;
        if (ahead) job = da_take((CAMetalLayer *)(id)layer, MTLPixelFormatBGRA8Unorm, frame, NO, &straight, &drop);
        else straight = (id)[layer nextDrawable];
        if (!job && !straight) {
            // Skipped, or this way is not open (the window gave nothing): the bridge then presents as before.
            (void)drop;
            dispatch_semaphore_signal(in_flight);
            return;
        }
        assert(!job || !straight);
        const u64 nr = da_frame;
        TestDrawable *d = (TestDrawable *)(id)straight;
        if (d) { d->frame = frame; d->nr = nr; }
        if (job) {
            assert(job->ahead && job->picture[FG_PRESENT_REAL] && !job->picture[FG_PRESENT_MADE]);
            dispatch_group_enter(job->users);
            job->handed = YES;
        }
        dispatch_async(gpu, ^{
            nap(drawing_us * 1e-6);
            if (job) fg_present_composed(job, FG_PRESENT_REAL, YES);
            else if (nr) {
                da_show(nr, (id<CAMetalDrawable>)(id)d);
                da_straight_over(nr, YES);
            } else [d present];
            dispatch_semaphore_signal(in_flight);
        });
        if (job) fg_present_producer_done(job);
    }
}

static int by_size(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
struct result { double wait_ms, wait_worst_ms, late_ms, fps, made_fps; u64 straights, copies, drops; };
static u64 frame_now;

// `phase`: where in a refresh the title starts.
static struct result play(TestLayer *layer, BOOL ahead, double phase, int frames, unsigned cpu_us, unsigned gpu_us, const char *what)
{
    static double waits[MOST], lates[MOST];
    pthread_t screen;
    wait_in = wait_out = 0;
    last_shown = shown_count = 0;
    frame_now = 0;
    assert(!COUNTS || out_there == 0);
    out_there = 0;
    atomic_store(&display_on, YES);
    const double start_s = CACurrentMediaTime() + 0.005;
    grid_s = start_s - phase * refresh_s;
    assert(!pthread_create(&screen, NULL, display, NULL));
    title_thread = pthread_self();
    dispatch_semaphore_t in_flight = dispatch_semaphore_create(2);
    const struct result was = { .straights = da.straights, .copies = da.copies, .drops = da.drops };
    if (ahead) set_surface();
    const int titles = atomic_load(&on_title);
    nap(start_s - CACurrentMediaTime());
    const double begun = CACurrentMediaTime();
    int n = 0;
    for (int i = 0; i < frames; i++) {
        nap(cpu_us * 1e-6);
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        const double from = CACurrentMediaTime();
        one_present(layer, ++frame_now, ahead, gpu_us, in_flight);
        waits[n++] = CACurrentMediaTime() - from;
    }
    const double took = CACurrentMediaTime() - begun;
    assert(!ahead || atomic_load(&on_title) == titles);
    usleep(150000);
    if (ahead) da_leave();
    usleep(30000);
    atomic_store(&display_on, NO);
    pthread_join(screen, NULL);
    int late = 0;
    for (u64 f = 20; f <= frame_now; f++) if (shown_at[f] > asked_at[f] && shown_at[f] >= begun) lates[late++] = shown_at[f] - asked_at[f];
    qsort(waits, n, sizeof *waits, by_size);
    qsort(lates, late, sizeof *lates, by_size);
    struct result r = { waits[n / 2] * 1e3, waits[n * 95 / 100] * 1e3, late ? lates[late / 2] * 1e3 : 0, shown_count / took, frames / took,
                        da.straights - was.straights, da.copies - was.copies, da.drops - was.drops };
    printf("drawable-ahead: %-26s %-6s wait %5.2f ms (95%%: %5.2f), call to screen %5.1f ms, %5.1f drawn and %5.1f shown a second, %llu straight, %llu copied, %llu dropped\n",
           what, ahead ? "ahead" : "before", r.wait_ms, r.wait_worst_ms, r.late_ms, r.made_fps, r.fps, r.straights, r.copies, r.drops);
    // Nothing is left behind: no job, no held drawable, every slot free, every drawable back.
    os_unfair_lock_lock(&fg_present_lock);
    assert(!da_open(&da) && !da.backs && !da_held && !da_fetching);
    for (int i = 0; i < DA_SLOTS; i++) assert(!da_job[i] && !fg_present_slots[i].busy);
    os_unfair_lock_unlock(&fg_present_lock);
    assert(!COUNTS || out_there == 0);
    return r;
}

static void test_changes(TestLayer *layer)
{
    // The size changes all the time, then frame generation goes on and off: no old size is shown, nothing leaks, no hang.
    pthread_t screen;
    wait_in = wait_out = 0;
    last_shown = shown_count = 0;
    out_there = 0;
    frame_now = 0;
    atomic_store(&display_on, YES);
    grid_s = CACurrentMediaTime();
    assert(!pthread_create(&screen, NULL, display, NULL));
    dispatch_semaphore_t in_flight = dispatch_semaphore_create(2);
    set_surface();
    for (int i = 0; i < 160; i++) {
        usleep(3000);
        if (COUNTS && i % 11 == 10) { // without counting, a drawable given back early never returns to the pool
            want_w = 640 + 16 * (i % 5);
            set_surface();
        }
        if (COUNTS && i % 37 == 36) da_leave();
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        one_present(layer, ++frame_now, YES, i % 3 ? 2000 : 9000, in_flight);
    }
    assert(shown_count > 40);
    // The copies stop working: each late frame is given up and the title goes on.
    atomic_store(&copies_well, 0);
    for (int i = 0; i < 20; i++) {
        if (!COUNTS) out_there = 0;
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        one_present(layer, ++frame_now, YES, 1000, in_flight);
    }
    atomic_store(&copies_well, 1);
    usleep(100000);
    if (!COUNTS) out_there = 0;
    // The window gives no drawables (covered): the title is never held longer than one slot wait, and it comes back.
    atomic_store(&no_drawables, YES);
    for (int i = 0; i < 14; i++) {
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        const double from = CACurrentMediaTime();
        one_present(layer, ++frame_now, YES, 500, in_flight);
        assert(CACurrentMediaTime() - from < 0.2);
    }
    atomic_store(&no_drawables, NO);
    usleep(1200000);
    set_surface();
    const u64 before = shown_count;
    for (int i = 0; i < 30; i++) {
        usleep(12000);
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        one_present(layer, ++frame_now, YES, 1000, in_flight);
    }
    usleep(100000);
    assert(shown_count > before + 10);
    da_leave();
    fg_present_stop(NO);
    usleep(100000);
    atomic_store(&display_on, NO);
    pthread_join(screen, NULL);
    os_unfair_lock_lock(&fg_present_lock);
    assert(!da_open(&da) && !da.backs && !da_held && !fg_present_failed);
    for (int i = 0; i < DA_SLOTS; i++) assert(!da_job[i] && !fg_present_slots[i].busy && !fg_present_slots[i].picture[FG_PRESENT_REAL]);
    os_unfair_lock_unlock(&fg_present_lock);
    assert(!COUNTS || out_there == 0);
    puts("drawable-ahead: resize, frame generation on and off, failed copies, a covered window: PASS");
}

int main(void)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    device = (id<MTLDevice>)(id)[TestDevice new];
    gpu = dispatch_queue_create("test.gpu", DISPATCH_QUEUE_SERIAL);
    copier = dispatch_queue_create("test.copy", DISPATCH_QUEUE_SERIAL);
    TestLayer *layer = [TestLayer new];
    // Each case with the title starting early and late in a refresh. `SOON`: the same frames, on the screen no later.
#define SOON (is.late_ms < was.late_ms + 3)
    for (int i = 0; i < 2; i++) {
        const double at = i ? 0.75 : 0.25;
        // The GPU sets the pace (45 a second on 60 Hz, two frames with it): next to no wait, no frame lost, no delay added.
        struct result was = play(layer, NO, at, 100, 2000, 22000, "GPU sets the pace");
        struct result is = play(layer, YES, at, 100, 2000, 22000, "GPU sets the pace");
        assert(is.wait_ms < was.wait_ms && is.copies > 20 && is.drops <= 5 && SOON);
        // The GPU is just too slow for the display.
        was = play(layer, NO, at, 120, 2000, 17500, "a little under the display");
        is = play(layer, YES, at, 120, 2000, 17500, "a little under the display");
        assert(is.drops <= 5 && SOON);
        // The title is about as fast as the display, or faster: held to it as before, straight into the drawable.
        was = play(layer, NO, at, 120, 2000, 14500, "as fast as the display");
        is = play(layer, YES, at, 120, 2000, 14500, "as fast as the display");
        assert(is.drops <= 5 && SOON);
        was = play(layer, NO, at, 150, 1000, 4000, "faster than the display");
        is = play(layer, YES, at, 150, 1000, 4000, "faster than the display");
        assert(is.drops <= 5 && SOON && is.fps > 45 && is.made_fps < 1.3 / refresh_s);
        // The title itself sets the pace.
        was = play(layer, NO, at, 90, 21000, 9000, "title sets the pace");
        is = play(layer, YES, at, 90, 21000, 9000, "title sets the pace");
        assert(is.straights > is.copies && SOON);
    }
    test_changes(layer);
    return 0;
}
