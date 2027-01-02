#!/bin/sh
# Runs a captured scene again without the title (docs/scene-replay.md):
#   sh tools/macos/scene-replay.sh last [--loops 20] [--against <build>] ...
# `last` is the newest capture in ~/Library/Application Support/Hayt-captures; else the folder of one.
# A <build> is a bridge: a hayt_metal.dylib, or a folder with arm64-unix/hayt_metal.dylib in it (target/metal-arm64 of any
# checkout, or what tools/macos/build-metal-bridge.sh wrote). Without --bridge it is this checkout's.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
source="$root/tools/metal/scene-replay/main.m"
format="$root/bridge/metal/scene-format.h"
tool="$root/target/scene-replay"
if [ ! -x "$tool" ] || [ "$source" -nt "$tool" ] || [ "$format" -nt "$tool" ]; then
    mkdir -p "$root/target"
    /usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function "$source" \
        -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO -o "$tool.$$"
    mv -f "$tool.$$" "$tool"
fi
[ $# -gt 0 ] || { sed -n '2,7s/^# //p' "$0" >&2; exit 2; }
capture=$1
shift
if [ "$capture" = last ]; then
    captures="${HAYT_SCENE_CAPTURE_DIR:-$HOME/Library/Application Support/Hayt-captures}"
    capture=
    for one in "$captures"/2*; do [ -f "$one/log.bin" ] && capture=$one; done
    [ -n "$capture" ] || { echo "no capture in $captures" >&2; exit 1; }
fi
build() {
    if [ -d "$1" ]; then echo "$1/arm64-unix/hayt_metal.dylib"; else echo "$1"; fi
}
ours=1
count=$#
while [ "$count" -gt 0 ]; do
    word=$1
    shift
    count=$((count - 1))
    case "$word" in
        --bridge|--against)
            [ "$word" = --bridge ] && ours=0
            value=$(build "$1")
            shift
            count=$((count - 1))
            set -- "$@" "$word" "$value"
            ;;
        --info) ours=0; set -- "$@" "$word" ;;
        *) set -- "$@" "$word" ;;
    esac
done
[ "$ours" = 0 ] || set -- "$@" --bridge "$root/target/metal-arm64/arm64-unix/hayt_metal.dylib"
exec "$tool" "$capture" "$@"
