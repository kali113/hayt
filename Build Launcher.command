#!/bin/bash
# Finder can run this independently on an existing Hayt installation.
set -euo pipefail
cd "$(dirname "$0")"
src=apps/launcher
version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid Cargo workspace version" >&2; exit 1; }
bundle=Hayt.app/Contents
work=target/launcher
mkdir -p "$bundle/MacOS" "$bundle/Resources" "$work/Hayt.iconset"
export CLANG_MODULE_CACHE_PATH="$PWD/target/launcher-cache"
if [[ -d /Applications/Xcode.app/Contents/Developer ]]; then
    SWIFTC=(env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun swiftc)
else
    SWIFTC=(swiftc)
fi
err_log="$work/swiftc.err"
if ! "${SWIFTC[@]}" -target arm64-apple-macosx15.0 -O "$src"/{RunConfig,Launch,Bindings,Controls,Update,Session,Style,SetupGuide,DualSense,Displays,LauncherChrome,App,CommunityModel,Community,BenchmarkReport,TroubleshootModel,Troubleshoot}.swift -o "$work/Hayt" 2>"$err_log"; then
    if grep -q 'SwiftUIMacros' "$err_log" && [[ ! -d /Applications/Xcode.app/Contents/Developer ]]; then
        echo "Building Hayt.app from source on macOS 27 requires full Xcode.app (Apple's Command Line Tools omit the SwiftUIMacros plugin)." >&2
        echo "Install Xcode from the App Store, download a prebuilt Hayt.app release, or launch directly with: ./target/release/hayt run" >&2
    else
        cat "$err_log" >&2
    fi
    exit 1
fi
rm -f "$err_log"
swift "$src/Icon.swift" "$work/Hayt.iconset"
iconutil -c icns "$work/Hayt.iconset" -o "$bundle/Resources/Hayt.icns"
# Reflect only registered switches from run_config.rs (plus WINEMSYNC) on each build.
awk -F'"' '/SettingSpec \{ key:/ { print $2 }' crates/hayt-core/src/run_config.rs |
    { cat; echo WINEMSYNC; } |
    LC_ALL=C sort -u > "$bundle/Resources/switches.txt"
cp "$src"/{update.sh,mirror-update.sh,mirrors.txt,release-signers.txt} "$bundle/Resources/"
cp "$src/Info.plist" "$bundle/"
plutil -replace CFBundleShortVersionString -string "$version" "$bundle/Info.plist"
mv -f "$work/Hayt" "$bundle/MacOS/"
codesign --force --sign - Hayt.app
sh tools/macos/install-app-link.sh || true
echo "Open Hayt from Applications or next to setup.sh to play."
