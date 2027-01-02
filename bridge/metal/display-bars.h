// Whether borderless fullscreen hides the menu bar and the Dock through NSApp.presentationOptions.
//
// Those options are the application's, not a window's: with a second display they hide the menu bar on every
// display, so a game borderless on an external monitor would take the built-in display's menu bar away. Wine's Mac
// driver already raises a window that covers a screen above that screen's menu bar and Dock while the game is the
// active app (minimumLevelForActive: NSStatusWindowLevel + 1), and lowers it again when another app is active, which
// covers only the game's own display. With HAYT_DISPLAY_KEEP_OTHER_BARS=1 the options are used only with one
// display, where they hide nothing the game does not cover.
#pragma once

// `wanted`: borderless asks for the bars hidden. `screens`: displays macOS has now. `native`: the window is in
// AppKit's full screen (which manages them itself). `keep_other`: HAYT_DISPLAY_KEEP_OTHER_BARS.
static int bars_hide_app_wide(int wanted, int screens, int native, int keep_other)
{
    if (!wanted || native) return 0;
    return !keep_other || screens <= 1;
}

// Under Mast, winemac.drv is not active to raise a screen-covering borderless window above its
// own display's menu bar and Dock while the app is active. Raise the window level ourselves only
// in the multi-display case where bars_hide_app_wide() intentionally leaves other displays' bars
// visible, and lower it whenever another app becomes active or borderless ends.
static int bars_raise_window_for_mast(int wanted, int screens, int native, int keep_other, int mast, int active)
{
    if (!mast || !active || !wanted || native) return 0;
    return !bars_hide_app_wide(wanted, screens, native, keep_other);
}
