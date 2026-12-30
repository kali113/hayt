#!/bin/sh
# Links Hayt.app into /Applications (or ~/Applications if /Applications is not writable),
# registers it with macOS LaunchServices for Spotlight / Launchpad, and records the Hayt
# folder in ~/Library/Application Support/Hayt/root-path.txt so moved copies also find it.
#
# Usage:
#   sh tools/macos/install-app-link.sh [--force] [ROOT]
set -eu

force=0
if [ "${1:-}" = "--force" ]; then
    force=1
    shift
fi

if [ "$force" = 0 ] && [ "${HAYT_SKIP_APP_LINK:-0}" = 1 ]; then
    exit 0
fi

script_dir="$(cd "$(dirname "$0")" && pwd -P)"
if [ -n "${1:-}" ]; then
    root="$(cd "$1" && pwd -P)"
else
    root="$(cd "$script_dir/../.." && pwd -P)"
fi

app="$root/Hayt.app"
[ -d "$app" ] || exit 0
[ -f "$root/.hayt-root" ] && [ -f "$root/setup.sh" ] || exit 0

if [ "$force" = 0 ]; then
    case "$root" in
        /tmp/*|/private/tmp/*|/var/folders/*|*/target/package.*)
            exit 0
            ;;
    esac
    # Linked git worktrees store `.git` as a regular file; skip auto-linking them so
    # developer feature worktrees never hijack /Applications/Hayt.app from the main checkout.
    if [ -f "$root/.git" ]; then
        exit 0
    fi
fi

# Record the Hayt root so a manually copied /Applications/Hayt.app can still locate setup.sh & target/.
support_dir="$HOME/Library/Application Support/Hayt"
if mkdir -p "$support_dir" 2>/dev/null; then
    tmp_root="$(mktemp "$support_dir/.root-path.XXXXXX" 2>/dev/null || true)"
    if [ -n "$tmp_root" ]; then
        printf '%s\n' "$root" > "$tmp_root"
        mv -f "$tmp_root" "$support_dir/root-path.txt" 2>/dev/null || rm -f "$tmp_root"
    fi
fi

is_hayt_bundle() {
    cand="$1"
    [ -d "$cand" ] && [ ! -L "$cand" ] || return 1
    [ -f "$cand/Contents/Info.plist" ] || return 1
    bid="$(/usr/bin/plutil -extract CFBundleIdentifier raw "$cand/Contents/Info.plist" 2>/dev/null || true)"
    [ "$bid" = "dev.hayt.launcher" ]
}

if is_hayt_bundle "/Applications/Hayt.app"; then
    echo "Hayt.app is already installed as a standalone copy in /Applications/Hayt.app (keeping existing copy)."
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "/Applications/Hayt.app" >/dev/null 2>&1 || true
    exit 0
fi

dest=""
if [ -w "/Applications" ] && { [ ! -e "/Applications/Hayt.app" ] || [ -L "/Applications/Hayt.app" ]; }; then
    dest="/Applications"
else
    user_apps="$HOME/Applications"
    mkdir -p "$user_apps"
    if is_hayt_bundle "$user_apps/Hayt.app"; then
        echo "Hayt.app is already installed as a standalone copy in $user_apps/Hayt.app (keeping existing copy)."
        /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$user_apps/Hayt.app" >/dev/null 2>&1 || true
        exit 0
    fi
    dest="$user_apps"
fi

ln -sfn "$app" "$dest/Hayt.app"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$app" >/dev/null 2>&1 || true
echo "Installed launcher link: $dest/Hayt.app -> $app"
