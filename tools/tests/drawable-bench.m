// HAYT_METAL_DRAWABLE_AHEAD=0 against the default, on this Mac's own display: the bridge's real present path (Metal 4,
// a real CAMetalLayer in a small window that takes no focus), with compute work for the title's GPU time and a busy wait
// for its CPU time. No title, no Wine. tools/tests/drawable-bench.sh builds it and runs one case and mode a process.
//
// Built with the bridge's source in it: present() and its statics are used as they are. The bridge reaches the window
// the way it does under a Mast host.
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
@class HaytFGPresent;
// The one hook: which drawable a late frame is copied into (the presenter's own test point).
static BOOL bench_copy(HaytFGPresent *job, id<CAMetalDrawable> to, void (^done)(void));
#define DA_COPY bench_copy
#define DA_PIPELINE fg_present_ready_to_copy
#include "bridge.m"
#include <objc/runtime.h>

enum { FRAMES = 20000, IDS = 1 << 16 };

static _Atomic u64 shown_bits[IDS]; // presentedTime by drawableID; BIT_NONE: the handler said 0
static u64 id_of_frame[FRAMES];
static __thread u64 taken_id;
#define BIT_NONE 1ull

// The late frames' drawables are given to them on the presenter's own thread: note which.
static BOOL bench_copy(HaytFGPresent *job, id<CAMetalDrawable> to, void (^done)(void))
{
    if (job->frame < FRAMES) id_of_frame[job->frame] = to.drawableID + 1;
    return da_copy_out(job, to, done);
}

// Which drawable present() takes on the presenting thread: it adds its presented handler there, also when the
// order to show it goes to the queue later and from another thread.
static void bench_note_hook(id<CAMetalDrawable> drawable)
{
    const SEL sel = @selector(addPresentedHandler:);
    Method m = class_getInstanceMethod(object_getClass(drawable), sel);
    assert(m);
    void (*was)(id, SEL, MTLDrawablePresentedHandler) = (void (*)(id, SEL, MTLDrawablePresentedHandler))method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^(id<MTLDrawable> self, MTLDrawablePresentedHandler h) {
        taken_id = self.drawableID + 1;
        was(self, sel, h);
    }));
}

@interface BenchLayer : CAMetalLayer
@end
@implementation BenchLayer
- (id<CAMetalDrawable>)nextDrawable
{
    id<CAMetalDrawable> d = [super nextDrawable];
    static dispatch_once_t once;
    if (d) dispatch_once(&once, ^{ bench_note_hook(d); });
    [d addPresentedHandler:^(id<MTLDrawable> shown) {
        const double at = shown.presentedTime;
        u64 bits = BIT_NONE;
        if (at > 0) memcpy(&bits, &at, sizeof bits);
        atomic_store(&shown_bits[shown.drawableID % IDS], bits);
    }];
    return d;
}
@end
@interface BenchView : NSView
@end
@implementation BenchView
- (CALayer *)makeBackingLayer { return [BenchLayer layer]; }
@end

static NSPanel *bench_window;
static BenchView *bench_view;
static void *bench_window_layer(hayt_mbi_hwnd hwnd)
{
    (void)hwnd;
    return (__bridge_retained void *)bench_view.layer;
}

// --- the title ---------------------------------------------------------------------------------------------------------
static id<MTLCommandQueue> load_queue;
static id<MTLComputePipelineState> load_pipeline;
static id<MTLBuffer> load_buffer;
static id<MTLSharedEvent> load_event, done_event;
static dispatch_semaphore_t in_flight;
static MTLSharedEventListener *listener;
static double loops = 2000, gpu_seen_ms[FRAMES];
static _Atomic int gpu_count;

static void load_init(void)
{
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void spin(device float *out [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]])\n"
        "{ float v = float(i) * 1e-3f; for (uint k = 0; k < n; k++) v = fma(v, 0.999f, 0.5f); out[i] = v; }\n";
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    load_pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"spin"] error:&error];
    assert(load_pipeline);
    load_queue = [device newCommandQueue];
    load_buffer = [device newBufferWithLength:65536 * 4 options:MTLResourceStorageModePrivate];
    load_event = [device newSharedEvent];
    done_event = [device newSharedEvent];
    listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:
        dispatch_queue_create("bench.done", dispatch_queue_attr_make_with_qos_class(0, QOS_CLASS_USER_INTERACTIVE, 0))];
}

// One frame's GPU work, about `ms` long; `adapt`: steer the loop count to it (while warming up only).
static void load_submit(u64 value, double ms, double base_ms, BOOL adapt)
{
    id<MTLCommandBuffer> cb = [load_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    const uint32_t n = (uint32_t)(loops * ms / base_ms);
    [e setComputePipelineState:load_pipeline];
    [e setBuffer:load_buffer offset:0 atIndex:0];
    [e setBytes:&n length:sizeof n atIndex:1];
    [e dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [cb encodeSignalEvent:load_event value:value];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        const double took = (done.GPUEndTime - done.GPUStartTime) * 1e3;
        const int i = atomic_fetch_add(&gpu_count, 1);
        if (i < FRAMES) gpu_seen_ms[i] = took;
        if (adapt && took > 0.05) {
            double r = ms / took;
            r = r < 0.5 ? 0.5 : r > 2 ? 2 : r;
            loops *= 1 + 0.25 * (r - 1);
        }
    }];
    [cb commit];
}

static int by_size(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pick(double *v, int n, double at) { if (!n) return 0; const int i = (int)(at * (n - 1) + 0.5); return v[i]; }
static unsigned roll_state = 12345;
static double roll(void) { roll_state = roll_state * 1103515245u + 12345u; return (roll_state >> 8 & 0xffff) / 65535.0; }

static void spin_ms(double ms)
{
    const double until = CACurrentMediaTime() + ms * 1e-3;
    while (CACurrentMediaTime() < until) {}
}

static BOOL window_seen(void)
{
    __block BOOL seen = NO;
    dispatch_sync(dispatch_get_main_queue(), ^{
        const CGDirectDisplayID d = [bench_window.screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue];
        seen = (bench_window.occlusionState & NSWindowOcclusionStateVisible) && !CGDisplayIsAsleep(d);
    });
    return seen;
}

static void title_run(const char *name, double cpu_ms, double gpu_ms, BOOL jitter, double warm_s, double measure_s, const char *mode)
{
    static double started[FRAMES], called[FRAMES], blocked[FRAMES], limited[FRAMES];
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    struct init_args ia = { .abi = ABI, .flags = 1 };
    static u64 words[3][64];
    ia.completion = (u64)(uintptr_t)words[0];
    ia.errors = (u64)(uintptr_t)words[1];
    ia.gpu_ns = (u64)(uintptr_t)words[2];
    init(&ia);
    if (!ia.ok) { printf("result case=%s mode=%s status=no-init\n", name, mode); fflush(stdout); _exit(2); }
    struct layer_args la = { .hwnd = 1 };
    make_layer(&la);
    if (!la.ok || !mtl4_fx_is_ready) { printf("result case=%s mode=%s status=no-metal4-present %s\n", name, mode, la.err); fflush(stdout); _exit(2); }
    load_init();
    in_flight = dispatch_semaphore_create(2);
    usleep(300000);

    int frame = 0, first = 0;
    u64 before_counts[3] = {0}, value = 0;
    int unseen = 0;
    const double begun = CACurrentMediaTime();
    while (frame < FRAMES - 1) @autoreleasepool {
        const double now = CACurrentMediaTime();
        if (!first && now - begun >= warm_s) {
            first = frame + 1;
            before_counts[0] = da.straights; before_counts[1] = da.copies; before_counts[2] = da.drops;
            atomic_store(&gpu_count, 0);
        }
        if (first && now - begun >= warm_s + measure_s) break;
        if (frame % 60 == 30 && !window_seen()) unseen++;
        frame++;
        double cpu = cpu_ms, gpu = gpu_ms;
        if (jitter) {
            cpu *= 0.6 + 0.8 * roll();
            gpu *= 0.6 + 0.8 * roll();
            if (roll() < 1.0 / 30) gpu *= 2.5;
        }
        started[frame] = CACurrentMediaTime();
        spin_ms(cpu);
        const double at_limit = CACurrentMediaTime();
        dispatch_semaphore_wait(in_flight, DISPATCH_TIME_FOREVER);
        limited[frame] = (CACurrentMediaTime() - at_limit) * 1e3;
        value++;
        load_submit(value, gpu, gpu_ms, !first);
        // As for the title's own work: the present's orders go after it through the bridge's gate.
        hg_wait((id<MTL4CommandQueue>)mtl4_disp_queue, load_event, value);
        // A new window is not seen at once; the title asks for its size again when it changes.
        struct present_args pa = { .frame = (u64)frame, .refit = !first && frame % 10 == 1 };
        taken_id = 0;
        called[frame] = CACurrentMediaTime();
        present(&pa);
        blocked[frame] = (CACurrentMediaTime() - called[frame]) * 1e3;
        if (taken_id) id_of_frame[frame] = taken_id; // a late frame's is set by its copy
        hg_tell((id<MTL4CommandQueue>)mtl4_disp_queue, done_event, value);
        [done_event notifyListener:listener atValue:value block:^(id<MTLSharedEvent> ev, u64 v) {
            (void)ev; (void)v;
            dispatch_semaphore_signal(in_flight);
        }];
    }
    const int last = frame;
    usleep(400000);

    static double lat[FRAMES], gap[FRAMES], at[FRAMES], v[FRAMES];
    int shown = 0, unshown = 0, none = 0;
    for (int f = first; f <= last; f++) {
        if (!id_of_frame[f]) { none++; continue; }
        const u64 bits = atomic_load(&shown_bits[(id_of_frame[f] - 1) % IDS]);
        if (bits <= BIT_NONE) { unshown++; continue; }
        double t;
        memcpy(&t, &bits, sizeof t);
        at[shown] = t;
        lat[shown++] = (t - started[f]) * 1e3;
    }
    qsort(at, shown, sizeof *at, by_size);
    int gaps = 0;
    double sum = 0, squares = 0;
    for (int i = 1; i < shown; i++) { gap[gaps] = (at[i] - at[i - 1]) * 1e3; sum += gap[gaps]; squares += gap[gaps] * gap[gaps]; gaps++; }
    const double mean = gaps ? sum / gaps : 0, sd = gaps ? sqrt(fmax(0, squares / gaps - mean * mean)) : 0;
    qsort(gap, gaps, sizeof *gap, by_size);
    qsort(lat, shown, sizeof *lat, by_size);
    const int n = last - first + 1;
    const double fps = shown > 1 ? (shown - 1) / (at[shown - 1] - at[0]) : 0;
    const char *status = "ok";
    const BOOL ahead_ran = da.straights + da.copies > before_counts[0] + before_counts[1];
    if (unseen || !window_seen()) status = "INVALID-window-covered-or-display-asleep";
    else if (shown < 10 || unshown > n / 5) status = "INVALID-presentedTime-is-0";
    else if (ahead_ran != (strcmp(mode, "ahead") == 0)) status = "INVALID-wrong-present-path";
    memcpy(v, blocked + first, n * sizeof *v); qsort(v, n, sizeof *v, by_size);
    const double b50 = pick(v, n, 0.5), b95 = pick(v, n, 0.95);
    memcpy(v, limited + first, n * sizeof *v); qsort(v, n, sizeof *v, by_size);
    const double l50 = pick(v, n, 0.5);
    const int g = atomic_load(&gpu_count) < FRAMES ? atomic_load(&gpu_count) : FRAMES;
    qsort(gpu_seen_ms, g, sizeof *gpu_seen_ms, by_size);
    printf("result case=%s mode=%s status=%s fps=%.2f block=%.2f block95=%.2f limit=%.2f sd=%.2f p95=%.2f p99=%.2f "
           "lat=%.2f lat95=%.2f dropped=%d skipped=%d straight=%llu copied=%llu replaced=%llu gpu=%.2f frames=%d\n",
           name, mode, status, fps, b50, b95, l50, sd, pick(gap, gaps, 0.95), pick(gap, gaps, 0.99),
           pick(lat, shown, 0.5), pick(lat, shown, 0.95), unshown + none, none,
           da.straights - before_counts[0], da.copies - before_counts[1], da.drops - before_counts[2], pick(gpu_seen_ms, g, 0.5), n);
    fflush(stdout);
    _exit(0);
}

// drawable-bench CASE CPU_MS GPU_MS JITTER WARM_S MEASURE_S, or `drawable-bench display`.
int main(int argc, char **argv)
{
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        const char *pick_screen = getenv("BENCH_SCREEN");
        NSArray<NSScreen *> *screens = NSScreen.screens;
        if (!screens.count) { printf("no display\n"); return 2; }
        const NSUInteger which = pick_screen ? (NSUInteger)atoi(pick_screen) : 0;
        NSScreen *screen = screens[which < screens.count ? which : 0];
        const double least = screen.minimumRefreshInterval, most = screen.maximumRefreshInterval;
        if (argc == 2) {
            printf("display: %s, %ld Hz at most, refresh %.2f to %.2f ms (%s)\n", screen.localizedName.UTF8String,
                   (long)screen.maximumFramesPerSecond, least * 1e3, most * 1e3,
                   most > least * 1.01 ? "variable" : "fixed");
            printf("refresh_ms=%.4f\n", 1e3 / screen.maximumFramesPerSecond);
            return 0;
        }
        assert(argc == 7);
        setenv("HAYT_METAL4_CMD", "1", 1);
        setenv("HAYT_METALFX_FG", "0", 1);
        setenv("HAYT_METAL_NO_CACHE", "1", 1);
        setenv("HAYT_METAL_NO_APP_NAP", "1", 1);
        setenv("HAYT_METAL_FPS_OVERLAY", "0", 1);
        const char *ahead = getenv("HAYT_METAL_DRAWABLE_AHEAD");
        const char *mode = ahead && !strcmp(ahead, "0") ? "before" : "ahead";

        const BOOL full = getenv("BENCH_FULL") != NULL;
        const NSRect area = screen.visibleFrame;
        const NSRect frame = full ? screen.frame : NSMakeRect(NSMaxX(area) - 660, NSMaxY(area) - 380, 640, 360);
        bench_window = [[NSPanel alloc] initWithContentRect:frame
            styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel backing:NSBackingStoreBuffered defer:NO];
        bench_window.level = full ? NSScreenSaverWindowLevel : NSStatusWindowLevel;
        bench_window.hidesOnDeactivate = NO;
        bench_window.ignoresMouseEvents = YES;
        bench_window.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;
        bench_view = [[BenchView alloc] initWithFrame:NSMakeRect(0, 0, frame.size.width, frame.size.height)];
        bench_view.wantsLayer = YES;
        bench_view.layer.contentsScale = screen.backingScaleFactor;
        bench_window.contentView = bench_view;
        [bench_window orderFrontRegardless];

        static hayt_mbi_host host = { .abi_version = HAYT_MBI_ABI_VERSION, .size = sizeof(hayt_mbi_host) };
        host.window_layer = (void *(*)(hayt_mbi_hwnd))bench_window_layer;
        g_mast_host = &host;
        NSThread *title = [[NSThread alloc] initWithBlock:^{
            title_run(argv[1], atof(argv[2]), atof(argv[3]), atoi(argv[4]), atof(argv[5]), atof(argv[6]), mode);
        }];
        title.qualityOfService = NSQualityOfServiceUserInteractive;
        [title start];
        [NSApp run];
    }
    return 0;
}
