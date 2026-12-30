// The title's window on macOS, and the table the Metal bridge asks for the window's layer.
#import <AppKit/AppKit.h>
#import <GameController/GameController.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdlib.h>
#include <unistd.h>

static NSWindow *g_window;

// Keys held down, by Windows virtual key. Written on the main thread, read by the input thread.
static _Atomic uint8_t g_keys[256];

// macOS key code, Windows virtual key, scan code (set 1).
static const struct { uint16_t mac; uint8_t vk; uint16_t scan; } k_keys[] = {
    {0, 'A', 0x1E},  {11, 'B', 0x30}, {8, 'C', 0x2E},  {2, 'D', 0x20},  {14, 'E', 0x12}, {3, 'F', 0x21},
    {5, 'G', 0x22},  {4, 'H', 0x23},  {34, 'I', 0x17}, {38, 'J', 0x24}, {40, 'K', 0x25}, {37, 'L', 0x26},
    {46, 'M', 0x32}, {45, 'N', 0x31}, {31, 'O', 0x18}, {35, 'P', 0x19}, {12, 'Q', 0x10}, {15, 'R', 0x13},
    {1, 'S', 0x1F},  {17, 'T', 0x14}, {32, 'U', 0x16}, {9, 'V', 0x2F},  {13, 'W', 0x11}, {7, 'X', 0x2D},
    {16, 'Y', 0x15}, {6, 'Z', 0x2C},  {18, '1', 0x02}, {19, '2', 0x03}, {20, '3', 0x04}, {21, '4', 0x05},
    {23, '5', 0x06}, {22, '6', 0x07}, {26, '7', 0x08}, {28, '8', 0x09}, {25, '9', 0x0A}, {29, '0', 0x0B},
    {53, 0x1B, 0x01}, {48, 0x09, 0x0F}, {36, 0x0D, 0x1C}, {51, 0x08, 0x0E}, {49, 0x20, 0x39},
    {126, 0x26, 0xE048}, {125, 0x28, 0xE050}, {123, 0x25, 0xE04B}, {124, 0x27, 0xE04D},
    {56, 0xA0, 0x2A}, {60, 0xA1, 0x36}, {59, 0xA2, 0x1D}, {62, 0xA3, 0xE01D}, {58, 0xA4, 0x38},
    {61, 0xA5, 0xE038},
};
#define KEY_COUNT (sizeof(k_keys) / sizeof(k_keys[0]))

static void hn_key_event(NSEvent *event) {
    for (size_t i = 0; i < KEY_COUNT; i++) {
        if (k_keys[i].mac != event.keyCode) continue;
        BOOL down = event.type == NSEventTypeKeyDown;
        if (event.type == NSEventTypeFlagsChanged) {
            NSEventModifierFlags flag = k_keys[i].vk <= 0xA1   ? NSEventModifierFlagShift
                                        : k_keys[i].vk <= 0xA3 ? NSEventModifierFlagControl
                                                               : NSEventModifierFlagOption;
            // The flag stays while the other side's key is down, so a change while it is up toggles.
            down = (event.modifierFlags & flag) && !g_keys[k_keys[i].vk];
        }
        g_keys[k_keys[i].vk] = down;
    }
}

// Writes the keys held as (virtual key, scan code) pairs; returns how many.
int hn_keys(uint8_t *vks, uint32_t *scans, int room) {
    int n = 0;
    for (size_t i = 0; i < KEY_COUNT && n < room; i++) {
        if (!g_keys[k_keys[i].vk]) continue;
        vks[n] = k_keys[i].vk;
        scans[n] = k_keys[i].scan;
        n++;
    }
    return n;
}

struct hn_pad {
    uint32_t buttons;
    float lt, rt, lx, ly, rx, ry;
};

// Controller `slot` through the GameController framework.
int hn_pad(int slot, struct hn_pad *out) {
    @autoreleasepool {
        NSArray<GCController *> *all = [GCController controllers];
        if (slot < 0 || (NSUInteger)slot >= all.count) return 0;
        GCExtendedGamepad *g = all[slot].extendedGamepad;
        if (!g) return 0;
        // In the order of `hayt_platform::input::Pad::buttons`.
        BOOL held[14] = {
            g.buttonMenu.pressed,
            g.buttonOptions.pressed,
            g.buttonA.pressed,
            g.buttonB.pressed,
            g.buttonX.pressed,
            g.buttonY.pressed,
            g.dpad.up.pressed,
            g.dpad.down.pressed,
            g.dpad.left.pressed,
            g.dpad.right.pressed,
            g.leftShoulder.pressed,
            g.rightShoulder.pressed,
            g.leftThumbstickButton.pressed,
            g.rightThumbstickButton.pressed,
        };
        out->buttons = 0;
        for (int i = 0; i < 14; i++) out->buttons |= held[i] ? 1u << i : 0;
        out->lt = g.leftTrigger.value;
        out->rt = g.rightTrigger.value;
        out->lx = g.leftThumbstick.xAxis.value;
        out->ly = g.leftThumbstick.yAxis.value;
        out->rx = g.rightThumbstick.xAxis.value;
        out->ry = g.rightThumbstick.yAxis.value;
        return 1;
    }
}

// Keys are read by the monitor, so a press nobody takes must not beep.
@interface HnWindow : NSWindow
@end
@implementation HnWindow
- (void)keyDown:(NSEvent *)event {
}
@end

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
- (void)windowDidResignKey:(NSNotification *)note {
    for (int i = 0; i < 256; i++) g_keys[i] = 0;
}
@end
static HnWindowDelegate *g_delegate;

// On the main thread.
static void hn_window_make(int width, int height) {
    if (g_window) return;
    g_window = [[HnWindow alloc]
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
    [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown | NSEventMaskKeyUp |
                                                  NSEventMaskFlagsChanged
                                          handler:^NSEvent *(NSEvent *event) {
                                              hn_key_event(event);
                                              return event;
                                          }];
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
