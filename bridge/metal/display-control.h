// Fullscreen and display enumeration for the ARM64 Metal bridge (Wine + Mast).
#pragma once
#include "display-bars.h"

// Entry 32: the display mode (hayt-hle's display_mode.rs). Borderless fullscreen is the Win32 side's (a popup over
// the monitor, which winemac.drv treats as fullscreen); here, on the main thread and never waited for: `bars` 2 hides
// the menu bar and the Dock while Hayt is the active app (AppKit applies presentation options only then, and puts the
// system's back when another app is active or Hayt ends), 1 gives them back; `native` 2 enters AppKit's full screen,
// 1 leaves it. The answer is what the main thread saw last: whether it has seen the window, whether it is in full
// screen, in a transition, and offered full screen.
//
// `op` 1 lists the displays macOS has now, for hayt-hle's display_target.rs: CoreGraphics for the IDs, rectangles
// and modes (any thread), AppKit for the names, scales and refresh ranges (the main thread). It needs no layer and
// no device, so the window can be placed on its display before either exists. `op` 2 answers only `epoch`, the count
// of display changes seen (plugged in or out, rearranged, a new mode, a wake).
struct display_screen {
    u64 display_id, builtin, main, x, y, width, height, scale_milli, refresh_milli, variable;
    char uuid[40];
    char name[64];
};
#define DISPLAY_SCREENS 8
struct window_display_args {
    u64 native, bars, seen, native_now, busy, capable, ok, op, epoch, count;
    struct display_screen screens[DISPLAY_SCREENS];
};
_Static_assert(sizeof(struct display_screen) == 184 && sizeof(struct window_display_args) == 10 * 8 + 8 * 184,
               "window_display_args");
static _Atomic int disp_seen, disp_native, disp_capable, disp_watching;
static _Atomic u64 disp_busy_until, disp_epoch;
static _Atomic int refit_now;
static int disp_bars_set, disp_bars_wanted;
static NSApplicationPresentationOptions disp_bars_prev;
static int disp_mast_raised;
static NSWindowLevel disp_mast_prev_level;
static __weak NSWindow *disp_mast_level_window;
static int disp_active_watching;
static __weak NSWindow *disp_window;
static __weak NSWindow *disp_observed_window;
static NSMutableArray *disp_window_observers; // Main thread only.

static NSWindow *disp_owned_window_main(void)
{
    if (metal_view) {
        NSView *v = (__bridge NSView *)metal_view;
        if ([v isKindOfClass:[NSView class]] && v.window) return v.window;
    }
    if (layer) {
        CALayer *cur = layer;
        while (cur) {
            id del = cur.delegate;
            if ([del isKindOfClass:[NSView class]] && ((NSView *)del).window) {
                return ((NSView *)del).window;
            }
            cur = cur.superlayer;
        }
    }
    return nil;
}

static NSWindow *disp_window_for_layer_main(void)
{
    return disp_owned_window_main() ?: disp_window ?: NSApp.mainWindow ?: NSApp.keyWindow;
}

static void disp_look_main(NSWindow *w)
{
    atomic_store(&disp_capable, w && (w.collectionBehavior & NSWindowCollectionBehaviorFullScreenPrimary) != 0);
    atomic_store(&disp_native, w && (w.styleMask & NSWindowStyleMaskFullScreen) != 0);
    atomic_store(&disp_seen, w != nil);
    disp_window = w;
}

// HAYT_DISPLAY_KEEP_OTHER_BARS=1 (default on): display-bars.h.
static int keep_other_bars(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("HAYT_DISPLAY_KEEP_OTHER_BARS");
        on = !v || strcmp(v, "0") != 0;
    }
    return on;
}
static void disp_bars_main(int hide, NSWindow *w);
static void disp_update_mast_level_main(NSWindow *w);

// A transition counts as running until AppKit says it ended, or 4 s at most (a refused one sends no notification).
static void disp_busy_main(int on)
{
    fg_present_invalidate_surface();
    const u64 timeout = 4 * NSEC_PER_SEC;
    u64 until = on ? now_ns() + timeout : 0;
    atomic_store(&disp_busy_until, until);
    if (on) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, timeout), dispatch_get_main_queue(), ^{
            // A refused transition may never send the corresponding end notification.
            if (atomic_load(&disp_busy_until) == until) atomic_store(&refit_now, 1);
        });
    }
}

static void disp_observe_main(NSWindow *w)
{
    if (!w || w == disp_observed_window) return;
    NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
    for (id observer in disp_window_observers) [nc removeObserver:observer];
    disp_window_observers = [NSMutableArray new];
    disp_observed_window = w;
    disp_busy_main(0);
    __weak NSWindow *weak = w;
    NSOperationQueue *main = NSOperationQueue.mainQueue;
    void (^start)(NSNotification *) = ^(__unused NSNotification *n) { disp_busy_main(1); };
    void (^end)(NSNotification *) = ^(__unused NSNotification *n) {
        disp_busy_main(0);
        disp_look_main(weak);
        disp_update_mast_level_main(weak);
        atomic_store(&refit_now, 1);
        fprintf(stderr, "hayt_metal: display: full screen %s\n", atomic_load(&disp_native) ? "entered" : "left");
    };
    void (^moved)(NSNotification *) = ^(__unused NSNotification *n) {
        fg_present_invalidate_surface();
        disp_look_main(weak);
        disp_update_mast_level_main(weak);
        atomic_store(&refit_now, 1);
    };
    void (^closed)(NSNotification *) = ^(__unused NSNotification *n) {
        fg_present_invalidate_surface();
        fg_present_stop(NO);
    };
    [@{
        NSWindowWillEnterFullScreenNotification: start,
        NSWindowWillExitFullScreenNotification: start,
        NSWindowDidEnterFullScreenNotification: end,
        NSWindowDidExitFullScreenNotification: end,
        NSWindowWillCloseNotification: closed,
        NSWindowDidResizeNotification: moved,
        NSWindowDidChangeScreenNotification: moved,
        NSWindowDidChangeBackingPropertiesNotification: moved,
        NSWindowDidChangeOcclusionStateNotification: moved,
        NSWindowDidResignKeyNotification: moved,
        NSWindowDidBecomeKeyNotification: moved,
        NSWindowDidMiniaturizeNotification: moved,
        NSWindowDidDeminiaturizeNotification: moved,
    } enumerateKeysAndObjectsUsingBlock:^(NSNotificationName name, void (^handler)(NSNotification *), BOOL *stop) {
        [disp_window_observers addObject:[nc addObserverForName:name object:w queue:main usingBlock:handler]];
    }];
}

static void disp_presenter_surface_main(void)
{
    NSWindow *window = disp_owned_window_main();
    if (window) disp_observe_main(window);
    fg_present_update_surface(layer, window,
                              now_ns() < atomic_load(&disp_busy_until));
}

#include "display-watch.h"

static void disp_update_mast_level_main(NSWindow *w)
{
    if (!w) w = disp_window_for_layer_main();
    if (disp_mast_raised && disp_mast_level_window && disp_mast_level_window != w) {
        disp_mast_level_window.level = disp_mast_prev_level;
        disp_mast_raised = 0;
        disp_mast_level_window = nil;
    }
    if (!w) return;
    int native = (w.styleMask & NSWindowStyleMaskFullScreen) != 0;
    int raise = bars_raise_window_for_mast(disp_bars_wanted, (int)NSScreen.screens.count, native,
                                           keep_other_bars(), g_mast_host != NULL, NSApp.active != NO);
    if (raise) {
        if (!disp_mast_raised) {
            disp_mast_prev_level = w.level;
            disp_mast_level_window = w;
            disp_mast_raised = 1;
        }
        NSWindowLevel target = NSStatusWindowLevel + 1;
        if (w.level < target) w.level = target;
    } else if (disp_mast_raised) {
        w.level = disp_mast_prev_level;
        disp_mast_raised = 0;
        disp_mast_level_window = nil;
    }
}

static void disp_watch_active_main(void)
{
    if (disp_active_watching) return;
    disp_active_watching = 1;
    NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
    NSOperationQueue *main = NSOperationQueue.mainQueue;
    [nc addObserverForName:NSApplicationDidBecomeActiveNotification object:nil queue:main
                usingBlock:^(__unused NSNotification *n) { disp_update_mast_level_main(disp_window_for_layer_main()); }];
    [nc addObserverForName:NSApplicationDidResignActiveNotification object:nil queue:main
                usingBlock:^(__unused NSNotification *n) { disp_update_mast_level_main(disp_window_for_layer_main()); }];
}

static void disp_bars_main(int hide, NSWindow *w)
{
    disp_watch_active_main();
    NSApplicationPresentationOptions ours = NSApplicationPresentationHideDock | NSApplicationPresentationHideMenuBar;
    disp_bars_wanted = hide;
    int native = w && (w.styleMask & NSWindowStyleMaskFullScreen);
    if (hide && !bars_hide_app_wide(1, (int)NSScreen.screens.count, native, keep_other_bars())) {
        // Several displays: the window's own level covers its display's menu bar and Dock; the
        // others keep theirs. Give back what an earlier single-display state took.
        hide = 0;
        static int said;
        if (!native && !said++)
            fprintf(stderr, "hayt_metal: display: %lu displays: the menu bar and Dock stay on the other displays\n",
                    (unsigned long)NSScreen.screens.count);
    }
    @try {
        if (hide) {
            // AppKit's own full screen manages them; options set there can be refused with an exception.
            if (!native) {
                if (!disp_bars_set) disp_bars_prev = NSApp.presentationOptions;
                NSApplicationPresentationOptions keep = disp_bars_prev & ~(ours | NSApplicationPresentationAutoHideDock |
                    NSApplicationPresentationAutoHideMenuBar | NSApplicationPresentationFullScreen);
                NSApp.presentationOptions = keep | ours;
                disp_bars_set = 1;
            }
        } else if (disp_bars_set) {
            NSApp.presentationOptions = disp_bars_prev;
            disp_bars_set = 0;
        }
    } @catch (NSException *e) {
        fprintf(stderr, "hayt_metal: display: presentation options refused: %s\n", e.reason.UTF8String ?: "?");
    }
    disp_update_mast_level_main(w);
}

static NTSTATUS window_display(void *p)
{
    struct window_display_args *a = p;
    a->ok = 0;
    if (a->op == 1 || a->op == 2) {
        if (!atomic_load(&disp_watching)) dispatch_async(dispatch_get_main_queue(), ^{ disp_watch_main(); });
        if (a->op == 1) disp_list(a);
        a->epoch = atomic_load(&disp_epoch);
        a->ok = 1;
        return 0;
    }
    if (a->op || !layer) return 0;
    u64 native = a->native, bars = a->bars;
    if (native || bars || !atomic_load(&disp_seen)) dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            NSWindow *w = disp_window_for_layer_main();
            disp_observe_main(w);
            disp_look_main(w);
            if (bars) disp_bars_main(bars == 2, w);
            if (native && w) {
                int want = native == 2, is = (w.styleMask & NSWindowStyleMaskFullScreen) != 0;
                int offered = (w.collectionBehavior & NSWindowCollectionBehaviorFullScreenPrimary) != 0;
                if (want != is && (!want || offered)) {
                    if (want) disp_bars_main(0, w);
                    disp_busy_main(1);
                    [w toggleFullScreen:nil];
                }
            }
            atomic_store(&refit_now, 1);
        }
    });
    a->seen = atomic_load(&disp_seen);
    a->native_now = atomic_load(&disp_native);
    a->busy = now_ns() < atomic_load(&disp_busy_until);
    a->capable = atomic_load(&disp_capable);
    a->epoch = atomic_load(&disp_epoch);
    a->ok = 1;
    return 0;
}
