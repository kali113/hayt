// The title's window on macOS, and the table the Metal bridge asks for the window's layer.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdlib.h>
#include <unistd.h>

static NSWindow *g_window;

static void hn_on_main(dispatch_block_t block) {
    if ([NSThread isMainThread]) block();
    else dispatch_sync(dispatch_get_main_queue(), block);
}

@interface HnWindowDelegate : NSObject <NSWindowDelegate>
@end
@implementation HnWindowDelegate
- (void)windowWillClose:(NSNotification *)note {
    _exit(0);
}
@end
static HnWindowDelegate *g_delegate;

// On the main thread.
static void hn_window_make(int width, int height) {
    if (g_window) return;
    g_window = [[NSWindow alloc]
        initWithContentRect:NSMakeRect(0, 0, width, height)
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                    backing:NSBackingStoreBuffered
                      defer:NO];
    g_window.releasedWhenClosed = NO;
    g_window.title = @"Hayt native";
    g_delegate = [HnWindowDelegate new];
    g_window.delegate = g_delegate;
    [g_window center];
}

void hn_window_open(int width, int height, int show) {
    hn_on_main(^{
        hn_window_make(width, height);
        if (show) {
            [g_window makeKeyAndOrderFront:nil];
            [NSApp activateIgnoringOtherApps:YES];
        }
    });
}

// The first thing on the main thread, before the title's thread starts.
void hn_app_init(void) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
}

void hn_app_run(void) {
    [NSApp run];
}

// The entries the bridge reads, in winemac's order. The window's view is at offset 24 of the window data.
struct hn_win_data {
    void *unused[3];
    void *view;
};

static void hn_init_display_devices(int force) {}
static void *hn_get_win_data(void *hwnd) {
    struct hn_win_data *data = calloc(1, sizeof(*data));
    if (!data) return NULL;
    hn_on_main(^{
        hn_window_make(1280, 720);
        data->view = (__bridge void *)g_window.contentView;
    });
    return data;
}
static void hn_release_win_data(void *data) { free(data); }
static void *hn_get_cocoa_window(void *hwnd, int require_on_screen) { return (__bridge void *)g_window; }
static void *hn_create_metal_device(void) { return (__bridge_retained void *)MTLCreateSystemDefaultDevice(); }
static void hn_release_metal_device(void *device) {
    if (device) CFRelease(device);
}
static void *hn_view_create_metal_view(void *view, void *device) {
    __block void *result = NULL;
    hn_on_main(^{
        NSView *parent = (__bridge NSView *)view;
        NSView *child = [[NSView alloc] initWithFrame:parent.bounds];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = (__bridge id<MTLDevice>)device;
        layer.framebufferOnly = NO;
        child.layer = layer;
        child.wantsLayer = YES;
        child.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        [parent addSubview:child];
        result = (__bridge_retained void *)child;
    });
    return result;
}
static void *hn_view_get_metal_layer(void *view) { return (__bridge void *)((__bridge NSView *)view).layer; }
static void hn_view_release_metal_view(void *view) {
    hn_on_main(^{
        NSView *child = (__bridge_transfer NSView *)view;
        [child removeFromSuperview];
    });
}
static void hn_bridge_on_main(dispatch_block_t block) { hn_on_main(block); }

struct hn_macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *);
    void (*release_win_data)(void *);
    void *(*get_cocoa_window)(void *, int);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *);
    void *(*view_create_metal_view)(void *, void *);
    void *(*view_get_metal_layer)(void *);
    void (*view_release_metal_view)(void *);
    void (*on_main_thread)(dispatch_block_t);
};

// Found by the bridge with dlsym, so it has to stay exported.
__attribute__((visibility("default"), used)) struct hn_macdrv_functions macdrv_functions = {
    hn_init_display_devices,  hn_get_win_data,           hn_release_win_data,
    hn_get_cocoa_window,      hn_create_metal_device,    hn_release_metal_device,
    hn_view_create_metal_view, hn_view_get_metal_layer, hn_view_release_metal_view,
    hn_bridge_on_main,
};
