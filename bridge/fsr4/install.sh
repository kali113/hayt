#!/bin/sh
# Sets up the optional FSR 4 upscaler for Hayt (bridge/fsr4/README.md):
#   sh bridge/fsr4/install.sh
# It downloads the community Metal port's v4.7 release, which carries the FSR 4 model data, into
# ~/Library/Application Support/Hayt/fsr4-native-macos-v4.7 (HAYT_FSR4_ROOT names another folder), compiles the
# graphs every HAYT_FSR4_MODE needs with the port's own tools, checks each on the GPU and builds the bridge in
# target/metal-arm64-fsr4, which notes the folder in target/metal-arm64-fsr4/fsr4-root for the launchers.
# An install of the v3.2 release from before (in ~/Library/Application Support/fsr4-native-macos, where the port's
# own app keeps its files too, or in Hayt/fsr4-native-macos-v3.2) keeps working as it is, with the modes it had.
# This script moves it to v4.7 when it is run again, and changes nothing until every step before the bridge is
# done. HAYT_FSR4_PORT=3.2 keeps (or installs) the v3.2 release instead.
# Safe to run again: a folder that is there already is kept, and only what is missing is made.
# Needs macOS 26 or newer, full Xcode with the Metal toolchain (xcodebuild -downloadComponent MetalToolchain),
# Python 3, and a finished ./setup.sh (Mast Framework or Native ARM64 Wine). Nothing here is from the game.
# The model data is AMD's, as that release distributes it: check its terms for your use.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
[ -f "$repo/tools/macos/host-banner.sh" ] && sh "$repo/tools/macos/host-banner.sh" "$repo" >&2 || true
legacy="$HOME/Library/Application Support/fsr4-native-macos"
port="${HAYT_FSR4_PORT:-4.7}"
case "$port" in
    4.7) sha=089e0ca4e0d5045406e2b8fe5a0c47d2b0fdce89beb9abbf58168b2d3b904e7c; size=31 ;;
    3.2) sha=fe224feb7a7a716ff54ff728292a48991d2c0f9edca345e0f89acd07468d44a3; size=30 ;;
    *) echo "fsr4: HAYT_FSR4_PORT is 4.7 or 3.2" >&2; exit 1 ;;
esac
own="$HOME/Library/Application Support/Hayt/fsr4-native-macos-v$port"
url=https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/download/crossover-v$port/fsr4-mac-v$port-crossover.zip
supported() { sh "$here/build.sh" --check "$1" >/dev/null 2>&1; }
if [ -n "${HAYT_FSR4_ROOT:-}" ]; then
    root=$HAYT_FSR4_ROOT
elif [ "$port" = 3.2 ] && supported "$legacy" && [ -f "$legacy/src/fsr411_runtime.h" ]; then
    root=$legacy
else
    root=$own
fi
arm64_cc="${HAYT_METAL_CC:-}"
if [ -z "$arm64_cc" ]; then
    for cand in \
        "${HAYT_LLVM_MINGW:-}/bin/arm64ec-w64-mingw32-clang" \
        "$repo/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang" \
        "$HOME/Library/Caches/hayt-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang"; do
        [ -x "$cand" ] && { arm64_cc="$cand"; break; }
    done
fi

has_mast_target=0
if [ -d "$repo/target/metal-arm64/mast-bridges/hayt-metal" ] || [ -d "$repo/target/mast/mast.framework" ] || [ -d "/Applications/Mast.app/Contents/Frameworks/mast.framework" ] || [ -d "$HOME/Applications/Mast.app/Contents/Frameworks/mast.framework" ] || [ -d "/Library/Frameworks/mast.framework" ]; then
    has_mast_target=1
fi
if ! xcrun -f metal >/dev/null 2>&1; then
    for dev_dir in /Applications/Xcode.app/Contents/Developer /Applications/Xcode*.app/Contents/Developer; do
        if [ -d "$dev_dir" ] && DEVELOPER_DIR="$dev_dir" xcrun -f metal >/dev/null 2>&1; then
            export DEVELOPER_DIR="$dev_dir"
            break
        fi
    done
fi
if ! xcrun -f metal >/dev/null 2>&1; then
    if [ -d /Applications/Xcode.app/Contents/Developer ]; then
        echo "fsr4: Xcode's Metal toolchain is missing. Run: DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -downloadComponent MetalToolchain" >&2
    else
        echo "fsr4: Xcode's Metal toolchain is missing (requires full Xcode.app, not Command Line Tools alone). Install Xcode from the App Store, then run: xcodebuild -downloadComponent MetalToolchain" >&2
    fi
    exit 1
fi
if [ ! -x "$arm64_cc" ] && [ "$has_mast_target" != 1 ]; then
    echo "fsr4: neither Mast Framework nor llvm-mingw is installed; run ./setup.sh first" >&2
    exit 1
fi
if pgrep -f '(hayt-rt[.]exe|/hayt run )' >/dev/null; then echo "fsr4: quit the game first" >&2; exit 1; fi

case "$root" in /*) ;; *) echo "fsr4: HAYT_FSR4_ROOT must be an absolute path" >&2; exit 1;; esac
if [ -d "$root/src" ]; then
    # Said here, before a minute of compiling inside a folder that is not this script's to change.
    if ! supported "$root"; then
        sh "$here/build.sh" --check "$root" || true
        if [ "$root" = "$own" ]; then
            echo "fsr4: Hayt's copy of the port is damaged: delete $root and run this again" >&2
        else
            echo "fsr4: run this again without HAYT_FSR4_ROOT to download the v$port release into Hayt's own folder" >&2
        fi
        exit 1
    fi
else
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    echo "fsr4: downloading the port's v$port release ($size MB) into $root"
    curl -fL --retry 3 -o "$tmp/fsr4.zip" "$url"
    [ "$(shasum -a 256 "$tmp/fsr4.zip" | cut -d' ' -f1)" = "$sha" ] || { echo "fsr4: the download does not match its checksum" >&2; exit 1; }
    unzip -q "$tmp/fsr4.zip" -d "$tmp/x"
    mkdir -p "$(dirname "$root")"
    mv "$tmp/x/fsr4-mac-v$port-crossover" "$root"
fi

# The game's upscale has reversed depth, render-size motion without jitter and asks for auto exposure (ae1); the
# smoke test also runs a manual exposure (ae0).
cd "$root"
echo "fsr4: compiling graphs (about a minute the first time)"
# The port moved its 4.1.1 tools into a folder of their own after v3.2.
tools411=tools
[ ! -f tools/fsr411/compile_fsr411.py ] || tools411=tools/fsr411
for ae in 0 1; do
    for fix in 0 1; do
        python3 -I -B tools/fsr412/compile_fsr412.py --root "$root" --builddir "$root/build" --res 1080 \
            --depth-inverted 1 --low-res-mv 1 --jittered-mv 0 --colorspace 0 --auto-exposure "$ae" --optimize 1 \
            --ultra-performance 0 --external-post-cnb 1 --lossy 0 --pixelization-fix "$fix" >/dev/null
    done
    for profile in exact-fast exact lossy; do
        python3 -B "$tools411/compile_fsr411.py" --root "$root" --builddir "$root/build" --res 1080 \
            --depth-inverted 1 --low-res-mv 1 --jittered-mv 0 --colorspace 0 --auto-exposure "$ae" --optimize 1 \
            --ultra-performance 0 --profile "$profile" --external-post-cnb 1 --strict-math 0 --post-cnb-alias 1 \
            --temporal-quality 0 >/dev/null
    done
done
python3 -I -B tools/fsr412/native_model.py --tier 1080 --preset normal --outdir "$root/build/fsr412_native_1080" \
    --profile int8-lite --root "$root" >/dev/null
# The Lite model's 2160 tier, for an output above 1920x1080 (the Series X profile at 2560x1440 or 3840x2160): without
# it FSR 4 fell back to MetalFX temporal there ("invalid FSR 4.1.1 manifest ... fsr412_2160_..."). A few seconds. The
# full models stay at 1080. A failure here leaves the 1080 tier as it is. Seen running on Apple family 10 (M5 Pro) only.
tier2160=1
for ae in 0 1; do
    for fix in 0 1; do
        python3 -I -B tools/fsr412/compile_fsr412.py --root "$root" --builddir "$root/build" --res 2160 \
            --depth-inverted 1 --low-res-mv 1 --jittered-mv 0 --colorspace 0 --auto-exposure "$ae" --optimize 1 \
            --ultra-performance 0 --external-post-cnb 1 --lossy 0 --pixelization-fix "$fix" >/dev/null || tier2160=0
    done
done
python3 -I -B tools/fsr412/native_model.py --tier 2160 --preset normal --outdir "$root/build/fsr412_native_2160" \
    --profile int8-lite --root "$root" >/dev/null || tier2160=0
[ "$tier2160" = 1 ] || echo "fsr4: the Lite model's 2160 tier did not build; outputs above 1920x1080 use MetalFX temporal" >&2
python3 -I -B "$tools411/gen_fsr411_native.py" --tier 1080 --preset normal --profile exact \
    --outdir "$root/build/fsr411_native_1080" >/dev/null
python3 -I -B "$tools411/gen_fsr411_native.py" --tier 1080 --preset normal --profile lossy \
    --outdir "$root/build/fsr411_native_1080_lossy" >/dev/null
# The reduced-grid modes (v4.7): the same models and weights, and one small table each for their final pass.
modes="lite lite-pixfix full full-exact full-lossy"
if [ -f tools/fsr412/rg_heads_weights.py ] && [ -f src/fsr41x/fsr41x_reduced_grid.h ]; then
    for model in lite full; do
        python3 -I -B tools/fsr412/rg_heads_weights.py --model "$model" --preset normal \
            --output "$root/build/rg_heads_${model}_normal.bin" --root "$root" >/dev/null
    done
    modes="$modes lite-rg full-rg"
fi

cd "$repo"
passed=0
smoke_arch=arm64
for mode in $modes; do
    if HAYT_BRIDGE_ARCH="$smoke_arch" HAYT_FSR4_ROOT="$root" HAYT_FSR4=1 HAYT_FSR4_MODE="$mode" sh "$here/smoke.sh" >/dev/null 2>"$repo/target/fsr4-smoke.log"; then
        echo "fsr4: $mode runs on this GPU"
        passed=$((passed + 1))
    else
        echo "fsr4: $mode failed its check (target/fsr4-smoke.log); MetalFX temporal upscales if it is chosen" >&2
    fi
done
if [ "$passed" = 0 ]; then
    # Nothing to switch to: say why instead of building a bridge and calling it ready.
    tail -n 5 "$repo/target/fsr4-smoke.log" >&2 || true
    echo "fsr4: no model passed its check on this Mac, so FSR 4 is not set up; MetalFX temporal upscales as before" >&2
    exit 1
fi
HAYT_BRIDGE_ARCH=arm64 HAYT_FSR4_ROOT="$root" HAYT_BUILD_FSR4=1 sh "$repo/tools/macos/build-metal-bridge.sh" "$repo/target/metal-arm64-fsr4" "${arm64_cc:-none}"
printf '%s\n' "$root" > "$repo/target/metal-arm64-fsr4/fsr4-root"
if [ "$has_mast_target" = 1 ] || [ -f "$repo/target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib" ]; then
    sh "$repo/tools/macos/build-mast-native.sh" "$repo/target/metal-arm64-fsr4"
fi
case " $modes " in *" lite-rg "*) ;; *) echo "fsr4: this is the port's v3.2 release, without the reduced-grid modes (lite-rg, full-rg) of v4.7" ;; esac
# A copy from before stays where it is: the other folder may be the port's own app's.
old="$HOME/Library/Application Support/Hayt/fsr4-native-macos-v3.2"
if [ "$root" != "$old" ] && [ -d "$old" ]; then echo "fsr4: the v3.2 copy in $old is not used any more and can be deleted (about 120 MB)"; fi
echo "fsr4: ready. Hayt.app uses it by default (on M1 to M4 it costs more GPU time than on M5; Graphics, Upscaler has MetalFX temporal). On the command line pass HAYT_FSR4=1 to ./target/release/hayt run."
