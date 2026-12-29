#!/bin/sh
# Standalone Metal presenter tests. --display adds a short real CAMetalLayer run.
set -eu
os="$(sw_vers -productVersion)"
sdk="$(xcrun --sdk macosx --show-sdk-version)"
if [ "${os%%.*}" -lt 26 ] || [ "${sdk%%.*}" -lt 26 ]; then
    echo "fg-presenter: Metal 4 requires macOS and SDK 26 or newer; skipping GPU checks"
    exit 0
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
sed -n '/^static void present_in_turn(/,/^}/p' "$root/bridge/metal/mtl4-fx.h" > "$tmp/serial-present.h"
/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function \
    -I"$tmp" -I"$root/bridge/metal" "$root/tools/tests/fg-presenter.m" \
    -framework AppKit -framework Metal -framework QuartzCore -o "$tmp/test"
"$tmp/test" "$@"
