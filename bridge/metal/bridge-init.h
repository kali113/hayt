// Part of Hayt's ARM64 Metal bridge (bridge-init.h); included in order by bridge.m.
#pragma once
#include "env-switch.h"
#include "mast-bridge.h"
#include "cpu-tier.h"
// Does a native MTLSamplerDescriptor.lodBias reach explicit-gradient samples? Asked of the GPU, once: it is not a
// fixed property of a GPU family (dropped on one Apple 10 by report, applied on one Apple 10, M5 Pro, macOS 27.3.1,
// as measured). A level-1 gradient with bias +1 reads level 2 if the bias is applied. 1: applied, 0: dropped, -1: no answer.
static int grad_takes_native_bias(void)
{
    static int answer = -2;
    if (answer != -2) return answer;
    answer = -1;
#if HAYT_HAVE_MTL4
    if (@available(macOS 26.0, *)) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:4 height:4 mipmapped:YES];
        id<MTLTexture> t = [device newTextureWithDescriptor:td];
        const uint8_t value[3] = { 128, 0, 255 };
        for (NSUInteger level = 0; t && level < 3; level++) {
            uint8_t texels[16];
            memset(texels, value[level], sizeof texels);
            [t replaceRegion:MTLRegionMake2D(0, 0, 4 >> level, 4 >> level) mipmapLevel:level withBytes:texels bytesPerRow:4 >> level];
        }
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.mipFilter = MTLSamplerMipFilterNearest;
        sd.lodBias = 1.0f;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:sd];
        // The Metal version the translated shaders declare.
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_2;
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "kernel void probe(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *out [[buffer(0)]]) {\n"
             "  *out = t.sample(s, float2(0.5), gradient2d(float2(0.5, 0), float2(0, 0.5))).x;\n"
             "}\n" options:options error:&error];
        id<MTLFunction> f = [lib newFunctionWithName:@"probe"];
        id<MTLComputePipelineState> pipeline = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
        id<MTLBuffer> out = [device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        if (t && s && pipeline && out) {
            *(float *)out.contents = -1.0f;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipeline];
            [e setTexture:t atIndex:0];
            [e setSamplerState:s atIndex:0];
            [e setBuffer:out offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            float got = *(float *)out.contents;
            if (cb.status == MTLCommandBufferStatusCompleted) answer = got == 1.0f ? 1 : got == 0.0f ? 0 : -1;
        }
        if (answer < 0)
            fprintf(stderr, "hayt_metal: no answer on whether gradient samples take the sampler's LOD bias (%s); "
                            "the shaders add every bias\n", error ? error.localizedDescription.UTF8String : "probe failed");
    }
#endif
    return answer;
}

static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        // HAYT_METAL_NO_APP_NAP=1: a process activity for the game's process (App Nap off for it alone, not a system
        // setting): macOS logs "Set AppNap state ... cpu:Y" for wine in the runs that fall into the slow state
        // (docs/SLOW-RUNS.md). The activity lives as long as the process. play-main-mac.sh sets it for the native backend.
        static id nap_activity;
        int want_no_nap = 0;
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            want_no_nap = g_bridge_cfg.no_app_nap != 0;
        } else
#endif
        {
            want_no_nap = hayt_env_on("HAYT_METAL_NO_APP_NAP");
        }
        if (!nap_activity && want_no_nap) {
            nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical reason:@"Hayt frame loop"];
            fprintf(stderr, "hayt_metal: App Nap off for this process (HAYT_METAL_NO_APP_NAP)\n");
        }
        // Under the same switch, but only in the game: shader preparation (flag 2) needs no short timers.
        static int tier_set;
        if (!tier_set && want_no_nap && !(a->flags & 2)) {
            tier_set = 1;
            kern_return_t kr = cpu_tier_best();
            if (kr == KERN_SUCCESS) fprintf(stderr, "hayt_metal: best CPU tier for this process (HAYT_METAL_NO_APP_NAP)\n");
            else fprintf(stderr, "hayt_metal: no CPU tier for this process: %s\n", mach_error_string(kr));
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            // Shader preparation only (never while the title runs): let Metal's compiler take
            // every core. Without this it limits how many pipelines it compiles at once.
            if (a->flags & 2) {
                if (@available(macOS 13.3, *)) device.shouldMaximizeConcurrentCompilation = YES;
            }
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            drain_shared_ev = [device newSharedEvent];
            fence = [device newFence];
            if (residency_init_sets()) {
                residency_attach_m3_queue(queue);
                static int atexit_registered = 0;
                if (!atexit_registered) {
                    atexit_registered = 1;
                    atexit(mtl4_atexit_cleanup);
                }
                if (keep_ms() > 1) { pthread_t th; if (!pthread_create(&th, NULL, keep_worker, NULL)) pthread_detach(th); }
            }
            a->cache[sizeof a->cache - 1] = 0;
            if (g_mast_host) {
                const char *mc = getenv("HAYT_METAL_CACHE");
                if (mc && mc[0] == '/') {
                    strncpy(a->cache, mc, sizeof(a->cache) - 1);
                    a->cache[sizeof(a->cache) - 1] = 0;
                } else {
                    mast_resolve_cache_path(a->cache, a->cache, sizeof(a->cache));
                }
            }
            prebuild_init_flag = (a->flags & 2) != 0;
            init_cache(a->cache, !(a->flags & 1));
            mtl4_cmd_init();
#if HAYT_HAVE_MFX_FG
            if (@available(macOS 26.0, *)) {
                fg_project_enabled = hayt_env_is_1("HAYT_METALFX_FG_PROJECT") && gpu_family >= 1009;
                const char *ui_split_raw = getenv("HAYT_METALFX_FG_UI_SPLIT");
#ifdef HAYT_BRIDGE_CONFIG_VERSION
                if (g_bridge_cfg_set) ui_split_raw = g_bridge_cfg.fg_ui_split ? "1" : "0";
#endif
                fg_ui_split_enabled = fg_ui_split_env(fg_project_enabled, ui_split_raw);
            }
#endif
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        u64 hflags = 0;
#if defined(__aarch64__)
        hflags |= 1ull;
#endif
        int translated = 0;
        size_t tlen = sizeof(translated);
        if (sysctlbyname("sysctl.proc_translated", &translated, &tlen, NULL, 0) == 0 && translated == 1)
            hflags |= 2ull;
        // Bit 3: the sampler's own bias does not reach gradient samples, so the shader adds it. Measured here.
        int grad_bias = native_lod_bias_on() ? grad_takes_native_bias() : -1;
        if (native_lod_bias_on() && grad_bias < 0)
            native_lod_bias_unproven = 1;
        if (native_lod_bias_on()) {
            hflags |= 4ull;
            if (grad_bias == 0)
                hflags |= 8ull;
        }
        a->host_flags = hflags;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: timed no-op with a null argument, or ABI query with a u64 output.
static NTSTATUS nop(void *p)
{
    if (p) *(u64 *)p = ABI;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;

static void hayt_on_main_thread(dispatch_block_t block)
{
    if ([NSThread isMainThread]) {
        block();
    } else if (macdrv && macdrv->on_main_thread) {
        macdrv->on_main_thread(block);
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}
#define HAYT_HAVE_ON_MAIN_THREAD 1

static NSWindow *disp_window_for_layer_main(void);

// HAYT_METAL_RETINA=1 (off unless set). The backing scale of the screen the layer's window
// is on (2 on Retina displays). winemac leaves the Metal layer at its default scale of 1, so on a 2x display the drawable
// had half the window's pixels in each direction and the system scaled the presented picture up a second time, which
// made it soft. On the main thread.
static CGFloat window_scale(void)
{
    static int retina = -1;
    if (retina < 0) {
        retina = hayt_env_on("HAYT_METAL_RETINA");
    }
    if (!retina) return layer.contentsScale;
    if (g_mast_host && g_mast_hwnd && !metal_view) {
        // Prefer the NSWindow's native backingScaleFactor over Mast's window_info.backing_scale:
        // on notched MacBooks in fullscreen, Mast aspect-fits the Win32 client height below the
        // notch and reports the shrunk pixel-per-point ratio (e.g. 1.93 instead of 2.0).
        NSWindow *mw = disp_window_for_layer_main();
        if (mw && mw.backingScaleFactor >= 1.0)
            return mw.backingScaleFactor;
        if (g_mast_host->window_info) {
            hayt_mbi_window w;
            memset(&w, 0, sizeof(w));
            w.size = (uint32_t)sizeof(w);
            if (g_mast_host->window_info(g_mast_hwnd, &w) == HAYT_MBI_OK && w.backing_scale >= 1.0)
                return (CGFloat)w.backing_scale;
        }
    }
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

#include "fg-presenter.h"
static void disp_presenter_surface_main(void);

static _Atomic CGSize hud_window_points; // written on the main thread, read by the presenting one
#if defined(__aarch64__)
static void sync_arm64_metal_view(void *mv_ptr);
#endif

// On Mast, MastWindowView insets MastLayer horizontally to keep the Win32 client aspect ratio
// (e.g. 1470x956) inside a shorter fullscreen content area below a MacBook display notch
// (1470x923), windowboxing a 16:9 picture with side bars. Hayt's own present pass fits the
// picture aspect ratio into the drawable, so expand MastLayer to fill its superlayer.
static void sync_mast_metal_layer_main(void)
{
    if (!g_mast_host || !layer) return;
    CALayer *sup = layer.superlayer;
    if (!sup) return;
    CGRect sb = sup.bounds;
    if (sb.size.width < 1.0 || sb.size.height < 1.0) return;
    unsigned int mask = kCALayerWidthSizable | kCALayerHeightSizable;
    if (layer.autoresizingMask != mask) layer.autoresizingMask = mask;
    if (!CGRectEqualToRect(layer.frame, sb)) {
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        layer.frame = sb;
        [CATransaction commit];
    }
}

// The layer's size in pixels from its bounds and its window's scale, on the main thread; set as its drawable size when
// it differs (the window was resized, or moved to a screen of another scale).
static CGSize fit_layer_main(void)
{
    // Triple-buffered drawables prevent 2-drawable nextDrawable stalls with
    // async Metal 4 presentation (and frame interpolation holds two at a time).
    if (layer.maximumDrawableCount < 3)
        layer.maximumDrawableCount = 3;
#if defined(__aarch64__)
    sync_arm64_metal_view(metal_view);
#endif
    sync_mast_metal_layer_main();
    CGSize points = layer.bounds.size;
    hud_window_points = points;
    CGFloat scale = window_scale();
    if (layer.contentsScale != scale) layer.contentsScale = scale;
    CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
    // HAYT_METAL_DRAWABLE=<W>x<H>: a probe that forces the drawable size (the window system scales it to the window), to
    // measure the cost of the present filters at the size of a bigger display.
    static int forced_w = -1, forced_h;
    if (forced_w < 0) { forced_w = 0; const char *e = getenv("HAYT_METAL_DRAWABLE"); int w, h; if (e && sscanf(e, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) { forced_w = w; forced_h = h; } }
    if (forced_w > 0) pixels = CGSizeMake(forced_w, forced_h);
    if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize)) {
        fg_present_invalidate_surface();
        layer.drawableSize = pixels;
    }
    disp_presenter_surface_main();
    return layer.drawableSize;
}

static CGSize fit_layer(void)
{
    __block CGSize size;
    hayt_on_main_thread(^{
        size = fit_layer_main();
    });
    return size;
}

// The look at the window's size while the title presents waits 100 ms for the main thread at most. With no end to the
// wait a title can stand still for good (seen in WinMac after a return to its full-screen window: the presenting thread
// was in this look). One look at a time is asked for; a late one is done when the main thread gets to it.
static void refit_layer(void)
{
    if (NSThread.isMainThread) {
        fit_layer_main();
        return;
    }
    static _Atomic int asked;
    if (atomic_exchange(&asked, 1)) return;
    dispatch_semaphore_t fitted = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_main_queue(), ^{
        fit_layer_main();
        atomic_store(&asked, 0);
        dispatch_semaphore_signal(fitted);
    });
    static _Atomic int said;
    if (dispatch_semaphore_wait(fitted, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC))
        && atomic_fetch_add(&said, 1) < 10)
        fprintf(stderr, "hayt_metal: the main thread did not look at the window's size within 100 ms; going on without it\n");
}

// Mouse look through AppKit (`HAYT_MOUSE_PAD`, on unless 0): clicking inside the game window hides the cursor and
// frees it from the pointer
// (CGAssociateMouseAndMouseCursorPosition), so event.deltaX/deltaY give relative motion with no screen edge; F6,
// Option+Esc or the window losing the focus give it back. Plain Esc goes to the title (its pause menu). Buttons while
// captured: bit 0 left, bit 1 right, bit 2 middle (entry 23 hands them out).
//
// `HAYT_TRACKPAD_PRESSURE=1` (original Mac work): the Force Touch trackpad's click pressure as well. AppKit sends
// NSEventTypePressure events between a click's mouse down and up on a Force Touch trackpad, with `pressure` 0..1 and
// `stage` (1 the click, 2 the force click); a plain mouse sends none. The monitor keeps the last pressure and stage of
// the click held and whether this click had any. `HAYT_TRACKPAD_BEHAVIOR` picks the views' pressure configuration:
// `generic` (the default: one stage, no force-click step, pressure across the whole range), `default` (the system's:
// stage 2 at the force click, with its haptic step), `accelerator`.
static os_unfair_lock mouse_lock = OS_UNFAIR_LOCK_INIT;
static double mouse_dx, mouse_dy, mouse_scroll_y;
static uint32_t mouse_held, mouse_pressed;
static int mouse_captured, mouse_cursor_hidden, mouse_monitor_installed;
static __weak NSWindow *mouse_window;
// The click held now: its last pressure (0..1), stage, and whether a pressure event came since its mouse down.
// `press_capable`: the click's mouse down came from a pressure device (its associatedEventsMask has
// NSEventMaskPressure; a plain mouse's has not).
static double press_pressure;
static int press_stage, press_seen, press_capable;
static u64 press_downs;
static u64 press_events;

static int mouse_pad_enabled(void)
{
    static int on = -1;
    if (on < 0) on = hayt_env_unless_off("HAYT_MOUSE_PAD");
    return on;
}

static int trackpad_pressure_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        on = hayt_env_on("HAYT_TRACKPAD_PRESSURE");
    }
    return on;
}

static NSPressureConfiguration *pressure_config(void)
{
    static NSPressureConfiguration *config;
    if (!config) {
        const char *b = getenv("HAYT_TRACKPAD_BEHAVIOR");
        NSPressureBehavior behavior = NSPressureBehaviorPrimaryGeneric;
        if (b && !strcmp(b, "default")) behavior = NSPressureBehaviorPrimaryDefault;
        else if (b && !strcmp(b, "accelerator")) behavior = NSPressureBehaviorPrimaryAccelerator;
        else if (b && !strcmp(b, "click")) behavior = NSPressureBehaviorPrimaryClick;
        config = [[NSPressureConfiguration alloc] initWithPressureBehavior:behavior];
        fprintf(stderr, "hayt_metal: trackpad pressure on (HAYT_TRACKPAD_PRESSURE=1), behavior %s\n", b && *b ? b : "generic");
    }
    return config;
}

// On the main thread: the pressure configuration on every view of the window, so whichever takes the click has it.
static void set_pressure_config_main(NSView *view)
{
    if (!view) return;
    view.pressureConfiguration = pressure_config();
    for (NSView *sub in view.subviews) set_pressure_config_main(sub);
}

static void set_mouse_captured_main(int on)
{
    if (on && !mouse_captured) {
        mouse_captured = 1;
        CGAssociateMouseAndMouseCursorPosition(false);
        if (!mouse_cursor_hidden) {
            [NSCursor hide];
            mouse_cursor_hidden = 1;
        }
    } else if (!on && mouse_captured) {
        mouse_captured = 0;
        CGAssociateMouseAndMouseCursorPosition(true);
        if (mouse_cursor_hidden) {
            [NSCursor unhide];
            mouse_cursor_hidden = 0;
        }
        os_unfair_lock_lock(&mouse_lock);
        mouse_dx = 0.0;
        mouse_dy = 0.0;
        mouse_scroll_y = 0.0;
        mouse_held = 0;
        mouse_pressed = 0;
        press_pressure = 0.0;
        press_stage = 0;
        press_seen = 0;
        press_capable = 0;
        os_unfair_lock_unlock(&mouse_lock);
    }
}

// A captured click's mouse down: a new press unless the other trigger's button is held already.
static void press_down(NSEvent *event, uint32_t bit, int pressure)
{
    int capable = pressure && (event.associatedEventsMask & NSEventMaskPressure) != 0;
    os_unfair_lock_lock(&mouse_lock);
    if (bit != 4u && !(mouse_held & 3u)) {
        press_pressure = 0.0;
        press_stage = 0;
        press_seen = 0;
        press_capable = capable;
    }
    mouse_held |= bit;
    mouse_pressed |= bit;
    u64 n = bit != 4u ? ++press_downs : 0;
    os_unfair_lock_unlock(&mouse_lock);
    if (pressure && n && n <= 5)
        fprintf(stderr, "hayt_metal: click %llu (button %u): associatedEventsMask 0x%llx, pressure device %d\n",
            (unsigned long long)n, bit, (unsigned long long)event.associatedEventsMask, capable);
}

static int hud_key_monitor_installed;
static void fps_overlay_toggle_hotkey(void);
static int visual_shot_trigger_hotkey(void);
static void sc_hotkey(void);
static void install_hud_key_monitor_main(void)
{
    if (hud_key_monitor_installed) return;
    hud_key_monitor_installed = 1;
    [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^NSEvent *(NSEvent *event) {
        if (!event.isARepeat) {
            NSEventModifierFlags mods = event.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagControl | NSEventModifierFlagOption | NSEventModifierFlagShift);
            if (event.keyCode == 101 && mods == 0) { // F9: toggle FPS HUD
                fps_overlay_toggle_hotkey();
                return nil;
            }
            if (event.keyCode == 100 && mods == 0) { // F8: capture this scene (scene-capture.h)
                sc_hotkey();
                return nil;
            }
            // Shift+F9 or Option+Shift+S (MacBook-friendly): trigger local 6-frame visual snap burst when armed.
            if ((event.keyCode == 101 && mods == NSEventModifierFlagShift)
                || (event.keyCode == 1 && mods == (NSEventModifierFlagOption | NSEventModifierFlagShift))) {
                if (visual_shot_trigger_hotkey()) {
                    return nil;
                }
            }
        }
        return event;
    }];
}

static NSWindow *disp_window_for_layer_main(void);
static __weak NSWindow *mouse_observed_window;

static void observe_mouse_window_main(NSWindow *win, int pressure)
{
    if (!win) return;
    mouse_window = win;
    if (mouse_observed_window == win) return;
    mouse_observed_window = win;
    if (pressure) set_pressure_config_main(win.contentView);
    [[NSNotificationCenter defaultCenter] addObserverForName:NSWindowDidResignKeyNotification
                                                      object:win
                                                       queue:[NSOperationQueue mainQueue]
                                                  usingBlock:^(__unused NSNotification *note) {
                                                      set_mouse_captured_main(0);
                                                  }];
}

static void install_mouse_monitor_main(void)
{
    if (mouse_monitor_installed || !mouse_pad_enabled()) return;
    mouse_monitor_installed = 1;
    int pressure = trackpad_pressure_enabled();
    NSWindow *win = disp_window_for_layer_main();
    observe_mouse_window_main(win, pressure);
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:NSApplicationDidResignActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    set_mouse_captured_main(0);
                }];
    NSEventMask mask = NSEventMaskMouseMoved
        | NSEventMaskLeftMouseDragged
        | NSEventMaskRightMouseDragged
        | NSEventMaskOtherMouseDragged
        | NSEventMaskLeftMouseDown
        | NSEventMaskLeftMouseUp
        | NSEventMaskRightMouseDown
        | NSEventMaskRightMouseUp
        | NSEventMaskOtherMouseDown
        | NSEventMaskOtherMouseUp
        | NSEventMaskScrollWheel
        | NSEventMaskKeyDown;
    if (pressure) mask |= NSEventMaskPressure;
    fprintf(stderr, "hayt_metal: mouse look monitor on (window %s, pressure %d)\n", win ? "found" : "not yet", pressure);
    [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *event) {
        NSWindow *gw = mouse_window;
        if (!gw) {
            gw = disp_window_for_layer_main();
            if (gw) observe_mouse_window_main(gw, pressure);
        }
        NSEventType type = event.type;
        if (type == NSEventTypePressure) {
            double pr = event.pressure;
            int stage = (int)event.stage;
            os_unfair_lock_lock(&mouse_lock);
            int first = !press_seen;
            if (mouse_captured && (mouse_held & 3u)) {
                if (isfinite(pr)) press_pressure = pr < 0 ? 0 : pr > 1 ? 1 : pr;
                press_stage = stage;
                press_seen = 1;
            }
            u64 n = ++press_events;
            os_unfair_lock_unlock(&mouse_lock);
            if (n <= 3 || (first && mouse_captured)) fprintf(stderr, "hayt_metal: pressure event %llu: pressure %.3f stage %d captured %d held %u\n",
                (unsigned long long)n, pr, stage, mouse_captured, mouse_held);
            return event;
        }
        if (type == NSEventTypeKeyDown) {
            unsigned short kc = event.keyCode;
            const char *layout = getenv("HAYT_KEYMAP");
            unsigned short capture_key = layout && !strcasecmp(layout, "xbox") ? 100 : 97; // F8 or F6
            if (kc == 53 && (event.modifierFlags & NSEventModifierFlagOption)) { // Option+Esc releases capture (plain Esc opens pause menu)
                if (mouse_captured) set_mouse_captured_main(0);
            } else if (kc == capture_key) {
                if (mouse_captured) {
                    set_mouse_captured_main(0);
                } else if (gw && gw.isKeyWindow && NSApp.isActive) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeLeftMouseUp || type == NSEventTypeRightMouseUp || type == NSEventTypeOtherMouseUp) {
            // Button 3 / 4 (back, forward) are bits 8 / 16.
            uint32_t bit = type == NSEventTypeLeftMouseUp ? 1u : type == NSEventTypeRightMouseUp ? 2u
                : event.buttonNumber == 3 ? 8u : event.buttonNumber == 4 ? 16u : 4u;
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~bit;
            if (!(mouse_held & 3u)) {
                press_pressure = 0.0;
                press_stage = 0;
                press_seen = 0;
                press_capable = 0;
            }
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeLeftMouseDown) {
            if (mouse_captured) {
                if (pressure) [pressure_config() set];
                press_down(event, 1u, pressure);
            } else if (gw && event.window == gw && gw.isKeyWindow && NSApp.isActive) {
                NSView *cv = gw.contentView;
                NSPoint pt = cv ? [cv convertPoint:event.locationInWindow fromView:nil] : NSZeroPoint;
                if (cv && NSPointInRect(pt, cv.bounds)) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeRightMouseDown || type == NSEventTypeOtherMouseDown) {
            if (mouse_captured) {
                uint32_t bit = type == NSEventTypeRightMouseDown ? 2u
                    : event.buttonNumber == 3 ? 8u : event.buttonNumber == 4 ? 16u : 4u;
                if (pressure && bit == 2u) [pressure_config() set];
                press_down(event, bit, pressure);
            }
            return event;
        }
        if (!mouse_captured) return event;
        if (gw && (!gw.isKeyWindow || !NSApp.isActive)) {
            set_mouse_captured_main(0);
            return event;
        }
        if (type == NSEventTypeScrollWheel) {
            if (event.momentumPhase == NSEventPhaseNone) {
                double sy = event.scrollingDeltaY;
                if (isfinite(sy) && sy != 0.0) {
                    os_unfair_lock_lock(&mouse_lock);
                    mouse_scroll_y += sy;
                    os_unfair_lock_unlock(&mouse_lock);
                }
            }
            return event;
        }
        double dx = event.deltaX;
        double dy = event.deltaY;
        if (isfinite(dx) && isfinite(dy) && (dx != 0.0 || dy != 0.0)) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_dx += dx;
            mouse_dy += dy;
            os_unfair_lock_unlock(&mouse_lock);
        }
        return event;
    }];
}

// Leave title-bar dragging and double clicks to the window.
@interface HaytTitleView : NSView
@end

@implementation HaytTitleView
- (NSView *)hitTest:(NSPoint)point { return nil; }

- (void)resizeForWindow:(NSNotification *)note
{
    NSWindow *window = self.window;
    if (!window) return;
    CGFloat left = NSMinX([self convertRect:self.bounds toView:nil]);
    CGFloat width = MAX(0, window.frame.size.width - left - 16);
    [self setFrameSize:NSMakeSize(width, self.frame.size.height)];
}
@end

// Keep Wine's window title for the Window menu and accessibility. Display it
// beside the traffic lights, including any subsequent frame statistics.
static void install_left_title(NSWindow *window)
{
    if (!(window.styleMask & NSWindowStyleMaskTitled)) return;

    NSTextField *label = [NSTextField labelWithString:window.title];
    label.font = [NSFont titleBarFontOfSize:0];
    label.alignment = NSTextAlignmentLeft;
    label.lineBreakMode = NSLineBreakByTruncatingTail;
    [label bind:NSValueBinding toObject:window withKeyPath:@"title" options:nil];
    [label sizeToFit];

    NSTitlebarAccessoryViewController *accessory = [NSTitlebarAccessoryViewController new];
    accessory.layoutAttribute = NSLayoutAttributeLeft;
    HaytTitleView *container = [[HaytTitleView alloc] initWithFrame:NSMakeRect(
        0, 0, label.frame.size.width + 12, label.frame.size.height)];
    [label setFrameOrigin:NSMakePoint(6, 0)];
    label.autoresizingMask = NSViewWidthSizable | NSViewMinYMargin | NSViewMaxYMargin;
    [container addSubview:label];
    accessory.view = container;
    [window addTitlebarAccessoryViewController:accessory];
    window.titleVisibility = NSWindowTitleHidden;
    [NSNotificationCenter.defaultCenter addObserver:container selector:@selector(resizeForWindow:)
        name:NSWindowDidResizeNotification object:window];
    [container resizeForWindow:nil];
}

#include "hdr.h"
#include "display-control.h"
#include "layer-hud.h"


// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
// HAYT_METAL_PRESENT_FILTER=nearest (default) | linear | metalfx: how the title's output plane is scaled to the drawable.
// metalfx is Apple's spatial scaler (MTLFXSpatialScaler), used only when the drawable is at least as big as the plane in both
// directions (it cannot shrink); otherwise the present stays nearest. The plane is copied into the scaler's own tracked texture
// first, behind the title's fence, because the scaler's encoder cannot wait on a fence.
// What the environment asks for; the settings menu changes `present_filter_mode` while the title runs (entry 18).
static int present_filter_env(void)
{
    const char *e = getenv("HAYT_METAL_PRESENT_FILTER");
    return !e ? 0 : !strcmp(e, "linear") ? 1 : !strcmp(e, "metalfx") ? 2 : 0;
}
static int present_filter_mode = -1;
static int present_filter(void)
{
    if (present_filter_mode < 0) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            present_filter_mode = (int)g_bridge_cfg.present_filter;
        } else
#endif
        {
            present_filter_mode = present_filter_env();
        }
        if (present_filter_mode) fprintf(stderr, "hayt_metal: present filter %s\n", present_filter_mode == 1 ? "linear" : "metalfx");
    }
    return present_filter_mode;
}
static id<MTLFXSpatialScaler> fx_scaler;
static id<MTLTexture> fx_in, fx_out;
static NSUInteger fx_iw, fx_ih, fx_ow, fx_oh;
static MTLPixelFormat fx_ifmt, fx_ofmt;
static int fx_failed;
static id<MTLTexture> fx_prepare(id<MTLTexture> plane, MTLPixelFormat format, NSUInteger width, NSUInteger height)
{
    if (fx_failed || plane.width > width || plane.height > height) return nil;
    if (fx_scaler && fx_iw == plane.width && fx_ih == plane.height && fx_ow == width && fx_oh == height &&
        fx_ifmt == plane.pixelFormat && fx_ofmt == format)
        return fx_out;
    fx_scaler = nil; fx_in = nil; fx_out = nil;
    if (![MTLFXSpatialScalerDescriptor supportsDevice:device]) { fx_failed = 1; fprintf(stderr, "hayt_metal: MetalFX spatial scaler not supported here\n"); return nil; }
    MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
    d.inputWidth = plane.width; d.inputHeight = plane.height;
    d.outputWidth = width; d.outputHeight = height;
    d.colorTextureFormat = plane.pixelFormat; d.outputTextureFormat = format;
    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
    id<MTLFXSpatialScaler> s = [d newSpatialScalerWithDevice:device];
    if (!s) { fx_failed = 1; fprintf(stderr, "hayt_metal: MetalFX spatial scaler refused %lux%lu format %lu -> %lux%lu format %lu\n", (unsigned long)plane.width, (unsigned long)plane.height, (unsigned long)plane.pixelFormat, (unsigned long)width, (unsigned long)height, (unsigned long)format); return nil; }
    MTLTextureDescriptor *ti = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:plane.pixelFormat width:plane.width height:plane.height mipmapped:NO];
    ti.storageMode = MTLStorageModePrivate; ti.usage = s.colorTextureUsage | MTLTextureUsageShaderRead;
    MTLTextureDescriptor *to = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
    to.storageMode = MTLStorageModePrivate; to.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
    fx_in = [device newTextureWithDescriptor:ti]; fx_out = [device newTextureWithDescriptor:to];
    if (!fx_in || !fx_out) { fx_failed = 1; fx_in = nil; fx_out = nil; return nil; }
    fx_scaler = s; fx_iw = plane.width; fx_ih = plane.height; fx_ow = width; fx_oh = height; fx_ifmt = plane.pixelFormat; fx_ofmt = format;
    fprintf(stderr, "hayt_metal: MetalFX spatial scaler %lux%lu -> %lux%lu\n", (unsigned long)fx_iw, (unsigned long)fx_ih, (unsigned long)fx_ow, (unsigned long)fx_oh);
    return fx_out;
}

// `HAYT_METALFX_FG=1`: a frame between every two the title presents, made by
// MTLFXFrameInterpolator from the depth and motion vectors of the temporal upscale.
// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`HAYT_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
// The environment asks for it, whether or not this Mac has it (the settings menu's "default", entry 18).
static int mfx_fg_env;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

#if HAYT_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 4
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static _Atomic u64 rs_stat_slot_drop;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_spare_color;
static u64 fg_spare_w, fg_spare_h, fg_spare_fmt, fg_spare_usage;
static id<MTLTexture> fg_spare2_color;
static u64 fg_spare2_w, fg_spare2_h, fg_spare2_fmt, fg_spare2_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static float fg_snap_near = 0.1f, fg_snap_far = 1000.0f, fg_snap_fov = 60.0f, fg_snap_dt = 0.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
// AMD Redstone snapshots (R32Float linear depth + RG16Float pixel motion), HUD state, and working textures.
#include "redstone-hud.h"
#include "redstone-marks.h"
#include "fg-neural.h"
static RsHudState rs_hud;
static id<MTLCommandQueue> hayt_rs_queue;
static id<MTLCommandQueue> hayt_rs_queue_ensure(id<MTLDevice> dev)
{
    if (!hayt_rs_queue && dev) {
        hayt_rs_queue = [dev newCommandQueueWithMaxCommandBufferCount:16];
        hayt_rs_queue.label = @"hayt.redstone";
    }
    return hayt_rs_queue;
}
static id<MTLTexture> rs_depth[4];
static u64 rs_depth_w[4], rs_depth_h[4], rs_depth_fmt[4], rs_depth_usage[4];
static u64 rs_depth_no[4], rs_depth_count, rs_depth_used;
static int rs_turn;
static id<MTLTexture> rs_motion[3];
static u64 rs_motion_w[3], rs_motion_h[3], rs_motion_fmt[3], rs_motion_usage[3];
static int rs_motion_turn;
static id<MTLBuffer> rs_wires;
static int rs_wires_valid;
static u64 rs_wires_w, rs_wires_h;
static id<MTLBuffer> rs_ensure_wires(void)
{
    if (rs_wires) return rs_wires;
    rs_wires = [device newBufferWithLength:REDSTONE_WIRES_BYTES
                                   options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (rs_wires) make_resident(rs_wires);
    return rs_wires;
}
static id<MTLTexture> rs_out;
static u64 rs_out_w, rs_out_h, rs_out_fmt, rs_out_usage;
static id<MTLTexture> rs_out_extra[2];
static u64 rs_out_extra_w[2], rs_out_extra_h[2], rs_out_extra_fmt[2], rs_out_extra_usage[2];
static id<MTLTexture> rs_between_net[3];
static u64 rs_between_w[3], rs_between_h[3], rs_between_fmt[3], rs_between_usage[3];
static FGPlan rs_fg_plan;
static os_unfair_lock rs_fg_plan_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLTexture> rs_work_cur, rs_work_prev, rs_work_spare, rs_work_out;
static u64 rs_work_cw, rs_work_ch, rs_work_cfmt, rs_work_cusage;
static u64 rs_work_pw, rs_work_ph, rs_work_pfmt, rs_work_pusage;
static u64 rs_work_sw, rs_work_sh, rs_work_sfmt, rs_work_susage;
static u64 rs_work_ow, rs_work_oh, rs_work_ofmt, rs_work_ousage;
static int rs_work_prev_valid;
static RsHudMode rs_prev_hud_mode = RS_HUD_UNKNOWN;
static int rs_need_history_reset = 1;
#include "fg-scene-state.h"
static void rs_fg_scene_next(id<MTLTexture> src, BOOL pq)
{
    fg_scene_target = NULL;
    fg_scene_layer = nil;
    fg_scene_taken = fg_scene_shown = NO;
    if (!src) return;
    fg_scene_out.w = src.width;
    fg_scene_out.h = src.height;
    fg_scene_out.format = src.pixelFormat;
    fg_scene_out.pq = pq && (src.pixelFormat == MTLPixelFormatRGB10A2Unorm || src.pixelFormat == MTLPixelFormatBGR10A2Unorm);
}
// With UI split on, fg_curr_color is filled just before a final UI draw.
// Keep the target alive until present verifies that it really was displayed.
static id<MTLTexture> fg_composite_target;
static MTLTextureUsage fg_ui_color_extra_usage;
static BOOL fg_prev_split, fg_was_projected;
// Start on MetalFX and require six quiet snapshots before returning to
// projection. Both paths keep the scene colour pair up to date.
static _Atomic unsigned fg_motion_hold = 6;
static void fg_motion_result(BOOL fast)
{
    if (fast) {
        atomic_store(&fg_motion_hold, 6);
    } else {
        unsigned left = atomic_load(&fg_motion_hold);
        if (left) atomic_compare_exchange_strong(&fg_motion_hold, &left, left - 1);
    }
}
#include "fg-fast-gate.h"
static _Atomic unsigned fg_fast_left;
static BOOL fg_fast_gate_on(void)
{
    static int on = -1;
    if (on < 0) { on = hayt_env_unless_off("HAYT_METALFX_FG_FAST_GATE"); }
    return on;
}
// What wmMotionRisk said of a rendered frame; `ok`: the GPU finished it.
static void fg_motion_word(BOOL ok, uint32_t word)
{
    fg_motion_result(!ok || (word & FG_RISK));
    if (!ok) return;
    unsigned left = atomic_load(&fg_fast_left);
    while (!atomic_compare_exchange_weak(&fg_fast_left, &left, fg_fast_next(left, word))) {}
}
// Whether this frame goes without a made picture. The caller holds submit_lock.
static BOOL fg_too_fast(void)
{
    // Without projection nobody measures (Apple families 7 and 8): never too fast, and nothing old stays in force.
    BOOL fast = fg_fast_gate_on() && fg_project_enabled && !fg_project_failed && atomic_load(&fg_fast_left);
    static BOOL was;
    static unsigned said;
    if (fast != was && said < 16) {
        said++;
        fprintf(stderr, "hayt_metal: FG fast gate: %s\n", fast ? "the whole picture moves too fast, rendered frames only" : "making frames again");
    }
    was = fast;
    return fast;
}
#include "fg-split-repeat.h"
static void fg_drop_projection(void)
{
    fg_composite_target = nil;
    fg_project_ready = fg_prev_split = fg_was_projected = NO;
}
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static u64 fg_prev_gpu_ns;
static int fg_prev_gpu_valid;
static FGSpacingLoad fg_spacing_load;

static void fg_timing_seed(void)
{
    fg_prev_time_ns = now_ns();
    if (gpu_word) {
        fg_prev_gpu_ns = atomic_load_explicit(gpu_word, memory_order_relaxed);
        fg_prev_gpu_valid = 1;
    } else {
        fg_prev_gpu_ns = 0;
        fg_prev_gpu_valid = 0;
    }
    fg_ema_dt = 1.0 / 30.0;
    spacing_load_reset(&fg_spacing_load);
}

static double fg_sample_gpu_s(void)
{
    if (!gpu_word) return -1.0;
    u64 now_gpu = atomic_load_explicit(gpu_word, memory_order_relaxed);
    double gpu_s = (fg_prev_gpu_valid && now_gpu >= fg_prev_gpu_ns)
        ? (double)(now_gpu - fg_prev_gpu_ns) * 1e-9 : (1.0 / 30.0);
    fg_prev_gpu_ns = now_gpu;
    fg_prev_gpu_valid = 1;
    return gpu_s;
}
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_snap_pso[2]; // 0 = depth2d, 1 = r32f
static int fg_snap_pso_failed;

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init_once(void)
{
#if HAYT_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    // F10 can enable interpolation after an FG-off launch. The motion guard
    // needs its kernel before it can release the initial six-frame hold.
    if (mfx_fg_ok && fg_project_enabled) fg_project_compile(device);
    const char *fg = getenv("HAYT_METALFX_FG");
    int fg_requested = (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0);
    int want_redstone = (fg && (strcasecmp(fg, "redstone") == 0 || strcasecmp(fg, "amd-redstone") == 0 || strcmp(fg, "2") == 0));
#ifdef HAYT_BRIDGE_CONFIG_VERSION
    if (g_bridge_cfg_set) {
        fg_requested = g_bridge_cfg.fg_enabled != 0;
        redstone_configure(g_bridge_cfg.reserved[0]);
        want_redstone = redstone_asked();
    }
#endif
    if (want_redstone) {
        char rs_why[256] = "";
        if (redstone_there(device, rs_why, sizeof rs_why)) {
            mfx_redstone_ok = 1;
            mfx_redstone_enabled = 1;
            mfx_fg_enabled = 1;
            mfx_fg_env = 2;
            unsigned lim_fps = hayt_cfg_frame_rate();
            unsigned cap_fps = hayt_cfg_fps_cap();
            if (lim_fps || cap_fps) {
                fprintf(stderr, "hayt_metal: AMD Redstone frame generation enabled (multiplier=%s, pacing=%s, limit=%u, cap=%u)\n",
                        redstone_adaptive() ? "auto" : (redstone_multiplier() == 4 ? "4x" : redstone_multiplier() == 3 ? "3x" : "2x"),
                        redstone_pacing_enabled() ? "even" : "legacy", lim_fps, cap_fps);
            } else {
                fprintf(stderr, "hayt_metal: AMD Redstone frame generation enabled (multiplier=%s, pacing=%s)\n",
                        redstone_adaptive() ? "auto" : (redstone_multiplier() == 4 ? "4x" : redstone_multiplier() == 3 ? "3x" : "2x"),
                        redstone_pacing_enabled() ? "even" : "legacy");
            }
            return;
        }
        fprintf(stderr, "hayt_metal: AMD Redstone unavailable (%s); falling back to MetalFX\n", rs_why);
        mfx_redstone_ok = 0;
        mfx_redstone_enabled = 0;
        fg_requested = 1;
    }
    if (fg_requested) {
        mfx_fg_env = 1;
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *mvs = getenv("HAYT_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "hayt_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "hayt_metal: HAYT_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    } else {
        fprintf(stderr, "hayt_metal: frame generation not asked for (HAYT_METALFX_FG is %s; use `hayt run --fg on` to enable)\n",
                fg && fg[0] ? fg : "off/unset");
    }
}

// Read once, at the first present or temporal upscale.
static void mfx_fg_init(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{ mfx_fg_init_once(); });
}

// Why frame generation makes no frame, said once for each reason (a log used to show nothing at all for most).
static void fg_idle(unsigned reason, const char *why)
{
    static _Atomic unsigned said;
    if (atomic_fetch_or(&said, 1u << reason) & (1u << reason)) return;
    fprintf(stderr, "hayt_metal: frame generation makes no frame: %s\n", why);
}

struct fg_snap_args { uint32_t w, h; float mv_sx, mv_sy; uint32_t depth_rev, clean; };

// HAYT_METALFX_FG_CLEAN (a switch so that the two can be compared; the settings menu changes it while the title
// runs, entry 18): frame interpolation gets the motion
// vectors mended by the pass below and the title's own camera planes, field of view and frame time. Off, it gets the
// motion vectors as the title wrote them and the fixed camera it had before (near 0.1, far 1000, 60 degrees).
static int fg_clean_env(void)
{
    return hayt_env_on("HAYT_METALFX_FG_CLEAN");
}
static int fg_clean_on = -1;
static int fg_clean(void)
{
    if (fg_clean_on < 0) fg_clean_on = fg_clean_env();
    return fg_clean_on;
}
// HAYT_METALFX_FG_HITCH_SKIP (default off; "1" enables): bail out of
// `afterMinimumDuration:` hold on moderate frame hitches (>1.35x EMA and >50 ms)
// and skip encoding an interpolated frame on severe hitches (>2.0x EMA and >80 ms).
static int fg_hitch_skip_on(void)
{
    static int v = -1;
    if (v < 0) {
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            v = g_bridge_cfg.fg_hitch_skip != 0 ? 1 : 0;
        } else
#endif
        {
            v = (hayt_env_is_1("HAYT_METALFX_FG_HITCH_SKIP")) ? 1 : 0;
        }
    }
    return v;
}
// HAYT_METALFX_FG_SKY_DILATE (default off; "1" opts out and restores
// foreground 3x3 dilation onto far-plane sky pixels in clean mode 1).
static int mfx_fg_sky_dilate_enabled(void)
{
    static int v = -1;
    if (v < 0) {
        v = (hayt_env_is_1("HAYT_METALFX_FG_SKY_DILATE")) ? 1 : 0;
    }
    return v;
}

// Gated by `clean`, the switch above. There is no explicit interpolate command; only the interpolation at the
// present.
// Combined single-pass compute pipeline for MetalFX Frame Interpolation:
// converts/copies active-rect depth into R32Float, inpaints non-finite and
// out-of-screen sentinel motion vectors (e.g. -10000.0) from the closest-depth
// valid neighbor (7x7). Mode 2 preserves all valid motion. Mode 1 also
// dilates foreground motion over a 3x3 neighborhood.
static id<MTLComputePipelineState> mfx_fg_snap_pipeline(int depth_is_r32f)
{
    int idx = depth_is_r32f ? 1 : 0;
    if (fg_snap_pso[idx] || fg_snap_pso_failed || !device) return fg_snap_pso[idx];
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgSnapArgs { uint w; uint h; float mv_sx; float mv_sy; uint depth_rev; uint clean; };\n"
        @"static inline bool mv_is_bad(float4 mv, FgSnapArgs a) {\n"
        @"    float2 px = mv.xy * float2(a.mv_sx, a.mv_sy);\n"
        @"    return !isfinite(mv.x) || !isfinite(mv.y)\n"
        @"        || fabs(mv.x) > 4096.0f || fabs(mv.y) > 4096.0f\n"
        @"        || fabs(px.x) > float(a.w) || fabs(px.y) > float(a.h);\n"
        @"}\n"
        @"static inline bool depth_is_closer(float cand, float cur, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (cand > cur) : (cand < cur);\n"
        @"}\n"
        @"static inline bool depth_is_far_sky(float d, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (d <= 1e-6f) : (d >= 1.0f - 1e-6f);\n"
        @"}\n"
        @"static inline float read_depth(depth2d<float, access::read> d, uint2 p) { return d.read(p); }\n"
        @"static inline float read_depth(texture2d<float, access::read> d, uint2 p) { return d.read(p).r; }\n"
        @"#if FG_TILED\n"
        @"// One 16x16 dispatch group plus a three-pixel halo. Repeated edge\n"
        @"// candidates cannot change the first winner of a strict depth test.\n"
        @"constant uint tileCount = 22 * 22;\n"
        @"static inline uint2 tile_pixel(uint2 origin, int i, constant FgSnapArgs &a) {\n"
        @"    int2 p = int2(origin) + int2(i % 22, i / 22) - 3;\n"
        @"    return uint2(clamp(p, int2(0), int2(a.w, a.h) - 1));\n"
        @"}\n"
        @"template<int radius>\n"
        @"static inline int nearest(threadgroup const float *tile, int center, float best, uint rev) {\n"
        @"    int winner = -1;\n"
        @"    #pragma unroll\n"
        @"    for (int y = -radius; y <= radius; y++) {\n"
        @"        #pragma unroll\n"
        @"        for (int x = -radius; x <= radius; x++) {\n"
        @"            int i = center + y * 22 + x;\n"
        @"            float z = tile[i];\n"
        @"            bool closer = depth_is_closer(z, best, rev);\n"
        @"            best = select(best, z, closer);\n"
        @"            winner = select(winner, i, closer);\n"
        @"        }\n"
        @"    }\n"
        @"    return winner;\n"
        @"}\n"
        @"#else\n"
        @"constant uint tileCount = 1;\n"
        @"template<bool motion_first, typename Depth>\n"
        @"static inline float4 repair(Depth src_d, texture2d<float, access::read> src_m,\n"
        @"                           constant FgSnapArgs &a, uint2 gid, bool bad, float best_d, float4 best_m) {\n"
        @"    int rad = bad ? 3 : 1;\n"
        @"    int x0 = max(0, int(gid.x) - rad);\n"
        @"    int x1 = min(int(a.w) - 1, int(gid.x) + rad);\n"
        @"    int y0 = max(0, int(gid.y) - rad);\n"
        @"    int y1 = min(int(a.h) - 1, int(gid.y) + rad);\n"
        @"    for (int ny = y0; ny <= y1; ny++) {\n"
        @"        for (int nx = x0; nx <= x1; nx++) {\n"
        @"            uint2 np = uint2(uint(nx), uint(ny));\n"
        @"            float4 nm;\n"
        @"            if (motion_first) {\n"
        @"                nm = src_m.read(np);\n"
        @"                if (mv_is_bad(nm, a)) continue;\n"
        @"            }\n"
        @"            float nd = read_depth(src_d, np);\n"
        @"            if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"            if (!motion_first) {\n"
        @"                nm = src_m.read(np);\n"
        @"                if (mv_is_bad(nm, a)) continue;\n"
        @"            }\n"
        @"            best_d = nd;\n"
        @"            best_m = nm;\n"
        @"        }\n"
        @"    }\n"
        @"    return best_m;\n"
        @"}\n"
        @"#endif\n"
        @"template<typename Depth>\n"
        @"static inline void snapshot(Depth src_d, texture2d<float, access::read> src_m,\n"
        @"                            texture2d<float, access::write> dst_d, texture2d<float, access::write> dst_m,\n"
        @"                            constant FgSnapArgs &a, uint2 gid, threadgroup float *tile) {\n"
        @"    uint clean_mode = a.clean & 3u;\n"
        @"    bool skip_sky_dilate = (a.clean & 4u) != 0u;\n"
        @"#if FG_TILED\n"
        @"    uint2 local = gid % 16u, origin = gid - local;\n"
        @"    if (clean_mode != 0u) {\n"
        @"        // All lanes, including padding on the last group, must reach the barrier.\n"
        @"        for (uint i = local.y * 16 + local.x; i < tileCount; i += 256) {\n"
        @"            uint2 p = tile_pixel(origin, i, a);\n"
        @"            float z = read_depth(src_d, p);\n"
        @"            bool skip = !isfinite(z) || mv_is_bad(src_m.read(p), a);\n"
        @"            tile[i] = skip ? (a.depth_rev != 0u ? -FLT_MAX : FLT_MAX) : z;\n"
        @"        }\n"
        @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"#endif\n"
        @"    if (gid.x >= a.w || gid.y >= a.h) return;\n"
        @"    float d0 = read_depth(src_d, gid);\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = src_m.read(gid);\n"
        @"    if (clean_mode == 0u) { dst_m.write(m0, gid); return; }\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        // Vote before valid lanes return. In a solid patch of invalid motion,
        // reject sentinels before fetching depth. Else skip motion reads for
        // neighbors that cannot win. Both paths keep the same tie order.
        @"#if !FG_TILED\n"
        @"    bool motion_first = simd_all(bad);\n"
        @"#endif\n"
        @"    if (!bad && (clean_mode == 2u || (skip_sky_dilate && depth_is_far_sky(d_clean, a.depth_rev)))) {\n"
        @"        dst_m.write(m0, gid);\n"
        @"        return;\n"
        @"    }\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"#if FG_TILED\n"
        @"    int center = (local.y + 3) * 22 + local.x + 3;\n"
        @"    int winner = bad ? nearest<3>(tile, center, best_d, a.depth_rev)\n"
        @"                     : nearest<1>(tile, center, best_d, a.depth_rev);\n"
        @"    if (winner >= 0) best_m = src_m.read(tile_pixel(origin, winner, a));\n"
        @"#else\n"
        @"    if (motion_first) best_m = repair<true>(src_d, src_m, a, gid, bad, best_d, best_m);\n"
        @"    else best_m = repair<false>(src_d, src_m, a, gid, bad, best_d, best_m);\n"
        @"#endif\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n"
        @"kernel void fg_snap_depth_mv(\n"
        @"    depth2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    threadgroup float tile[tileCount];\n"
        @"    snapshot(src_d, src_m, dst_d, dst_m, a, gid, tile);\n"
        @"}\n"
        @"kernel void fg_snap_r32f_mv(\n"
        @"    texture2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    threadgroup float tile[tileCount];\n"
        @"    snapshot(src_d, src_m, dst_d, dst_m, a, gid, tile);\n"
        @"}\n";
    NSError *err = nil;
    // The snapshot shader relies on isfinite() for both depth and motion.
    MTLCompileOptions *options = nil;
    if (hayt_env_is_1("HAYT_METALFX_FG_SAFE_MATH")) {
        options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
    }
    if (hayt_env_is_1("HAYT_METALFX_FG_TILED")) {
        if (!options) options = [MTLCompileOptions new];
        options.preprocessorMacros = @{@"FG_TILED": @1};
    }
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:options error:&err];
    NSString *names[2] = { @"fg_snap_depth_mv", @"fg_snap_r32f_mv" };
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:names[i]] : nil;
        fg_snap_pso[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    }
    if (!fg_snap_pso[0] || !fg_snap_pso[1]) {
        fg_snap_pso_failed = 1;
        fprintf(stderr, "hayt_metal: fg_snap pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_snap_pso[idx];
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        defer_unresident(*slot);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

#include "fg-pass-capture.h"

static RsHudMode rs_hud_present_mode(id<MTLTexture> src, id<MTLTexture> overlay, BOOL has_coverage)
{
    if (has_coverage) return RS_HUD_LAYER;
    if (src && overlay && !fg_pass_tex_aliases(src, overlay)) return RS_HUD_PLANE;
    return RS_HUD_LEARNT;
}

#if HAYT_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "hayt_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

// 18: the layer's own panels and what its settings menu changes while the title runs (crates/hayt-gpu/src/overlay.rs
// and live.rs; on the D3D12 path panels are copied into the back buffer instead). A panel is a picture the PE side drew on
// the processor, BGRA8, as large in the drawable's pixels as it is; each place has one, drawn last over every picture
// presented, the made frames too. Called on the presenting thread, ahead of the present.
//   op 0: the picture of place `slot` (`width` x `height`, rows `pitch` bytes apart at `pixels`), put at `place` (0 the
//         middle, 1 the top left corner, 2 the middle of the top), `inset` pixels in from the edges there.
//   op 1: place `slot` shows nothing.
//   op 2: option `slot` becomes `value`; `value` returns what it is now and `ok` whether this Mac has it.
//         0: MetalFX frame interpolation (0 off, 1 on, 2 as HAYT_METALFX_FG says);
//         1: the frame-rate counter (0 off, 1 on, 2 as HAYT_METAL_FPS_OVERLAY says);
//         2: the present filter (0 nearest, 1 linear, 2 MetalFX spatial, 3 as HAYT_METAL_PRESENT_FILTER says);
//         3: frame interpolation's mended motion vectors and real camera (0 off, 1 on, 2 as HAYT_METALFX_FG_CLEAN says).
#define PANELS 3
static os_unfair_lock panel_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLTexture> panel_tex[PANELS];
static u64 panel_place[PANELS], panel_inset[PANELS];
static int panels_shown;
// HAYT_METAL_RT_VIEW: the map the structure view traces (K_RT_VIEW), drawn in the top left corner; nil until a view ran.
static id<MTLTexture> rt_view_tex;
struct panel_args { u64 op, slot, width, height, pitch, pixels, place, inset, value, ok; };
