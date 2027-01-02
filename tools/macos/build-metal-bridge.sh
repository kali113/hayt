#!/bin/sh
# Builds Hayt's ARM64 native Metal bridge (bridge/metal/bridge.m):
#   sh tools/macos/build-metal-bridge.sh OUTPUT_DIR [ARM64EC_CC|none]
# Writes:
#   OUTPUT_DIR/aarch64-unix/hayt_metal.so
#   OUTPUT_DIR/arm64-unix/hayt_metal.dylib
#   OUTPUT_DIR/aarch64-windows/hayt_metal.dll (when ARM64EC_CC != none)
#   OUTPUT_DIR/gpu-family
#
# Optional build-time PGO + ThinLTO workflow (off by default):
#   1. Training build: set HAYT_BRIDGE_PGO_CFLAGS="-fprofile-instr-generate=<path>.profraw -DHAYT_PGO_GEN"
#      (and pass --cfg hayt_pgo_gen in RUSTFLAGS when training Rust runtime crates).
#      The -DHAYT_PGO_GEN / hayt_pgo_gen hooks flush profiles periodically so forced termination
#      still produces usable .profraw files; omit them in production builds.
#   2. Merge profiles: xcrun llvm-profdata merge -o <out>.profdata <inputs>.profraw
#   3. Optimized build: set HAYT_BRIDGE_PGO_CFLAGS="-fprofile-instr-use=<out>.profdata -O3 -flto=thin"
#      and rebuild without -DHAYT_PGO_GEN / --cfg hayt_pgo_gen.
set -eu
out="${1:-}"
cc="${2:-none}"
[ -n "$out" ] || { echo "usage: $0 OUTPUT_DIR [ARM64EC_CC|none]" >&2; exit 2; }
script_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$script_dir/../.." && pwd)"
bridge="$root/bridge/metal"
controller="$bridge/dualsense.m"
usb_flags="-DWM_USB_AUDIO_TRIAL -DWM_USB_SPEAKER -framework IOKit"
case "${3:-}" in
    --speaker-trial)
        [ "$out" = target/metal-speaker-trial ] || exit 2
        usb_flags="-DWM_USB_AUDIO_TRIAL -DWM_USB_SPEAKER -framework IOKit"
        ;;
    --usb-audio-trial)
        [ "$out" = target/metal-usb-mode-trial ] || exit 2
        usb_flags="-DWM_USB_AUDIO_TRIAL -framework IOKit"
        ;;
    --test-dualsense)
        [ "$out" = target/metal-dualsense-test ] || exit 2
        controller="$bridge/test-dualsense-wine.m"
        ;;
esac

mkdir -p "$out/aarch64-unix" "$out/aarch64-windows" "$out/arm64-unix"

guard="$out/aarch64-unix/dualsense-volume"
if ! /usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    "$bridge/dualsense-volume.m" -framework Foundation -framework CoreAudio -framework QuartzCore \
    -framework IOKit -o "$guard"; then
    rm -f "$guard"
    echo "Temporary DualSense volume is unavailable for $out. Continuing without it." >&2
fi

so="$out/aarch64-unix/hayt_metal.so"
dylib="$out/arm64-unix/hayt_metal.dylib"
dll="$out/aarch64-windows/hayt_metal.dll"

tmp_dir=$(mktemp -d "$out/bridge.tmp.XXXXXX")
so_tmp="$tmp_dir/hayt_metal.so"
dll_tmp="$tmp_dir/hayt_metal.dll"
trap 'rm -rf "$tmp_dir"' EXIT

set -- -mmacosx-version-min=15.0
redstone_obj="$tmp_dir/redstone-arm64.o"
/usr/bin/clang++ -arch arm64 -std=c++17 -O2 ${HAYT_BRIDGE_PGO_CFLAGS:-} -fobjc-arc -mmacosx-version-min=15.0 \
    -I"$bridge" -x objective-c++ -c "$bridge/redstone-glue.h" -o "$redstone_obj"
engine_dylib="$tmp_dir/redstone-engine.dylib"
sh "$root/bridge/redstone/engine.sh" "$engine_dylib"
worker_bin="$tmp_dir/redstone-ane-worker"
sh "$root/bridge/redstone/engine.sh" --worker "$worker_bin"
set -- "$@" -x none "$redstone_obj" -lc++
if [ "${HAYT_BUILD_FSR4:-0}" = 1 ]; then
    fsr_src="$root/bridge/fsr4"
    fsr_dir="$out/fsr4"
    mkdir -p "$fsr_dir"
    fsr_root="${HAYT_FSR4_ROOT:-}"
    if [ -z "$fsr_root" ] && [ -f "$out/fsr4-root" ]; then
        fsr_root="$(cat "$out/fsr4-root" 2>/dev/null || true)"
    fi
    if [ -z "$fsr_root" ]; then
        fsr_root="$HOME/Library/Application Support/Hayt/fsr4-native-macos-v5.3"
    fi
    HAYT_BRIDGE_ARCH=arm64 sh "$fsr_src/build.sh" "$fsr_root" "$fsr_dir/hayt_fsr4.o"
    printf '%s\n' "$fsr_root" > "$out/fsr4-root"
    set -- -mmacosx-version-min=26.0 -DHAYT_HAVE_FSR4=1 -I"$fsr_dir" -x none "$fsr_dir/hayt_fsr4.o" "$redstone_obj" -lc++
fi

# Compile standalone Apple GPU family probe.
/usr/bin/clang -arch arm64 -O2 -fobjc-arc -include "$bridge/hayt-family.h" -x objective-c - \
    -framework Metal -framework Foundation -o "$out/gpu-family" <<'PROBE'
#include <stdio.h>
int main(void) {
    @autoreleasepool { printf("%d\n", hayt_family(MTLCreateSystemDefaultDevice())); }
    return 0;
}
PROBE

/usr/bin/clang -include "$bridge/hayt-family.h" -arch arm64 "$@" -O2 ${HAYT_BRIDGE_PGO_CFLAGS:-} -g -fobjc-arc -fvisibility=hidden \
    -iquote "$root/tools/metal/frame-replay" \
    -iquote "$bridge" \
    -Wall -Wno-unused-function -dynamiclib -Wl,-no_deduplicate -install_name @rpath/hayt_metal.so -o "$so_tmp" \
    -I"$bridge" "$controller" $usb_flags -framework CoreAudio -framework GameController -framework CoreHaptics \
    -I"$root" -x objective-c "$bridge/bridge.m" -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework CoreText -framework IOSurface
has_local_sign_id() {
    [ -n "$1" ] && security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"$1\""
}
sign_id="${WINE_SIGNING_IDENTITY:-}"
if [ -z "$sign_id" ]; then
    for mast_cand in \
        "${HAYT_MAST_DIR:+$HAYT_MAST_DIR/mast.framework/mast}" \
        "$root/target/mast/mast.framework/mast" \
        "$root/target/mast/mast.framework/Versions/Current/mast"; do
        [ -n "$mast_cand" ] && [ -f "$mast_cand" ] || continue
        cand_id="$(codesign -dvv "$mast_cand" 2>&1 | awk -F= '/^Authority=/{print $2; exit}')"
        if has_local_sign_id "$cand_id"; then
            sign_id="$cand_id"
            break
        fi
    done
fi
if [ -z "$sign_id" ] && [ -f "$out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" ]; then
    cand_id="$(codesign -dvv "$out/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" 2>&1 \
        | awk -F= '/^Authority=/{print $2; exit}')"
    if has_local_sign_id "$cand_id"; then
        sign_id="$cand_id"
    fi
fi
if [ -n "$sign_id" ] && [ "$sign_id" != "-" ]; then
    codesign --force --options runtime --timestamp=none --sign "$sign_id" "$so_tmp"
    codesign --force --options runtime --timestamp=none --sign "$sign_id" "$engine_dylib"
    codesign --force --options runtime --timestamp=none --sign "$sign_id" "$worker_bin"
else
    codesign -s - -f "$so_tmp" 2>/dev/null
    codesign -s - -f "$engine_dylib" 2>/dev/null
    codesign -s - -f "$worker_bin" 2>/dev/null
fi
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
nm -gU "$so_tmp" | grep -q _mbi_bridge_entry || { echo "$so: no mbi_bridge_entry" >&2; exit 1; }
mv -f "$so_tmp" "$so"
cp -f "$so" "$dylib"
cp -f "$engine_dylib" "$out/aarch64-unix/redstone-engine.dylib"
cp -f "$engine_dylib" "$out/arm64-unix/redstone-engine.dylib"
cp -f "$worker_bin" "$out/aarch64-unix/redstone-ane-worker"
cp -f "$worker_bin" "$out/arm64-unix/redstone-ane-worker"

mast_plug="$out/mast-bridges/hayt-metal"
mkdir -p "$mast_plug"
cp -f "$so" "$mast_plug/libhayt_metal_mast.dylib"
cp -f "$engine_dylib" "$mast_plug/redstone-engine.dylib"
cp -f "$worker_bin" "$mast_plug/redstone-ane-worker"
chmod 755 "$mast_plug/libhayt_metal_mast.dylib" "$mast_plug/redstone-engine.dylib" "$mast_plug/redstone-ane-worker"
cat > "$mast_plug/bridge.conf" <<'EOF'
library libhayt_metal_mast.dylib
dll hayt_metal_mast.dll
order 10
EOF

[ "$cc" = none ] && exit 0

"$cc" -O2 -shared -o "$dll_tmp" "$bridge/bridge-stub.c"
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
mv -f "$dll_tmp" "$dll"
