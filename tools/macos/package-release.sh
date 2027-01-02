#!/bin/bash
# Build only committed sources and the launcher. Never copy a local game or Wine prefix.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag=${1:?Usage: tools/macos/package-release.sh vMAJOR.MINOR.PATCH}
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid release tag: $tag" >&2; exit 1; }

out="$PWD/target/release-assets"
mkdir -p "$out"
work=$(mktemp -d "$PWD/target/package.XXXXXX")
trap 'rm -rf "$work"' EXIT
git archive --format=tar --prefix=Hayt/ HEAD | tar -xf - -C "$work"
cd "$work/Hayt"
version=$(awk -F'"' '/^version = "/ {print $2; exit}' Cargo.toml)
[[ $tag == "v$version" ]] || { echo "Expected tag v$version, got $tag" >&2; exit 1; }

HAYT_SKIP_APP_LINK=1 bash "./Build Launcher.command"
mv target "$work/build"
[[ $(plutil -extract CFBundleShortVersionString raw Hayt.app/Contents/Info.plist) == "$version" ]]
lipo Hayt.app/Contents/MacOS/Hayt -verify_arch arm64
cd "$work"
zip="Hayt-$tag-macOS-arm64.zip"
ditto -c -k --norsrc --noextattr --noqtn --keepParent Hayt "$zip"
ditto -x -k "$zip" unpacked
(
    cd unpacked/Hayt
    codesign --verify --strict Hayt.app
    test -x setup.sh && test -x tools/macos/build-metal-bridge.sh || exit 1
    test -f 'START HERE.txt'
    test -f .cargo/config.toml
    test ! -e target
    test ! -e hayt.toml
    test ! -e bench-logs
    test ! -e .git
    sh tools/tests/picture-viewport.sh
    sh tools/tests/ambient-smooth.sh
    sh tools/tests/saves-folder.sh
    sh tools/tests/game-app.sh
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Bindings.swift \
        apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
        tools/tests/Launcher.swift -o "$work/test-launcher"
    "$work/test-launcher"
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Bindings.swift \
        tools/tests/BindingTests.swift -o "$work/test-bindings"
    "$work/test-bindings"
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Update.swift \
        tools/tests/Updates.swift -o "$work/test-updates"
    "$work/test-updates"
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Bindings.swift \
        apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
        apps/launcher/CommunityModel.swift tools/tests/CommunityTests.swift -o "$work/test-community"
    "$work/test-community"
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Bindings.swift \
        apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
        apps/launcher/BenchmarkReport.swift tools/tests/BenchmarkReportTests.swift -o "$work/test-benchmark-report"
    "$work/test-benchmark-report"
    swiftc -module-cache-path "$work/test-module-cache" apps/launcher/Bindings.swift \
        apps/launcher/Launch.swift apps/launcher/RunConfig.swift \
        apps/launcher/TroubleshootModel.swift tools/tests/TroubleshootTests.swift -o "$work/test-troubleshoot"
    "$work/test-troubleshoot"
)
shasum -a 256 "$zip" > "$zip.sha256"
mv "$zip" "$zip.sha256" "$out/"
echo "Verified $out/$zip"
