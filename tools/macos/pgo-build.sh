#!/bin/sh
# Local Engine Speed Tuning helper (Profile-Guided Optimization + ThinLTO).
#
# Usage:
#   sh tools/macos/pgo-build.sh status [--json]
#   sh tools/macos/pgo-build.sh train
#   sh tools/macos/pgo-build.sh finish
#   sh tools/macos/pgo-build.sh revert
#
# Emits structured progress lines during build actions:
#   HAYT_PGO_PROGRESS pct=<0..100> step=<k>/<n> label=<plain-language label>
set -eu

export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$HOME/.cargo/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

script_dir="$(cd "$(dirname "$0")" && pwd)"
root="${HAYT_PGO_ROOT:-$(cd "$script_dir/../.." && pwd)}"
state_dir="${HAYT_PGO_STATE_DIR:-$root/target/pgo}"
tmp_dir="${HAYT_PGO_TMP_DIR:-/tmp/hayt-pgo}"
state_file="$state_dir/state.json"

# Always enter the repository root before probing rustc/rustup so rust-toolchain.toml is honored.
cd "$root"

emit_progress() {
    printf 'HAYT_PGO_PROGRESS pct=%s step=%s label=%s\n' "$1" "$2" "$3"
}

json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/	/\\t/g' | tr -d '\r\n'
}

current_git_head() {
    if command -v git >/dev/null 2>&1; then
        git -C "$root" rev-parse --short=12 HEAD 2>/dev/null || printf ''
    else
        printf ''
    fi
}

current_version() {
    if [ -f "$root/Cargo.toml" ]; then
        awk '
            /^\[workspace\.package\]/ { in_ws = 1; next }
            /^\[/ { in_ws = 0 }
            in_ws && /^[[:space:]]*version[[:space:]]*=/ {
                sub(/^[^"]*"/, "")
                sub(/".*$/, "")
                print
                exit
            }
        ' "$root/Cargo.toml" 2>/dev/null || printf ''
    else
        printf ''
    fi
}

find_rust_sysroot() {
    rustc --print sysroot 2>/dev/null || printf ''
}

find_rust_host() {
    rustc -vV 2>/dev/null | awk '/^host:/{print $2; exit}' || printf ''
}

find_rust_profdata() {
    sysroot="$(find_rust_sysroot)"
    host="$(find_rust_host)"
    [ -n "$sysroot" ] && [ -n "$host" ] || return 0
    cand="$sysroot/lib/rustlib/$host/bin/llvm-profdata"
    if [ -x "$cand" ]; then
        printf '%s' "$cand"
    fi
}

ensure_rust_profdata() {
    bin="$(find_rust_profdata)"
    if [ -n "$bin" ]; then
        printf '%s' "$bin"
        return 0
    fi
    if command -v rustup >/dev/null 2>&1; then
        echo "Installing Rust profile merger component (llvm-tools)..." >&2
        if rustup component add llvm-tools >/dev/null 2>&1; then
            bin="$(find_rust_profdata)"
            if [ -n "$bin" ]; then
                printf '%s' "$bin"
                return 0
            fi
        fi
    fi
    echo "Could not find Rust's llvm-profdata tool. Run 'rustup component add llvm-tools' and try again." >&2
    return 1
}

find_xcrun_profdata() {
    xcrun -f llvm-profdata 2>/dev/null || printf ''
}

has_win_profiler_builtins() {
    sysroot="$(find_rust_sysroot)"
    [ -n "$sysroot" ] || return 1
    for f in "$sysroot/lib/rustlib/x86_64-pc-windows-gnullvm/lib/"libprofiler_builtins*.rlib; do
        [ -f "$f" ] && return 0
    done
    return 1
}

detect_fsr4_installed() {
    [ -f "$root/bridge/fsr4/build.sh" ] || return 1
    if [ -f "$root/target/metal-arm64-fsr4/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" ]; then
        return 0
    fi
    if [ -f "$root/target/metal-arm64-fsr4/fsr4-root" ]; then
        saved_root="$(head -n 1 "$root/target/metal-arm64-fsr4/fsr4-root" 2>/dev/null || true)"
        [ -n "$saved_root" ] && [ -d "$saved_root" ] && return 0
    fi
    [ -d "$HOME/Library/Application Support/Hayt/fsr4-native-macos-v5.3" ] && return 0
    return 1
}

detect_wine_arm64ec_cc() {
    if [ ! -f "$root/target/metal-arm64/aarch64-windows/hayt_metal.dll" ]; then
        printf 'none'
        return 0
    fi
    for cand in \
        "${HAYT_LLVM_MINGW:+$HAYT_LLVM_MINGW/bin/arm64ec-w64-mingw32-clang}" \
        "$HOME/Library/Caches/hayt-macos-arm64/llvm-mingw/bin/arm64ec-w64-mingw32-clang" \
        "$root/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            printf '%s' "$cand"
            return 0
        fi
    done
    if command -v arm64ec-w64-mingw32-clang >/dev/null 2>&1; then
        command -v arm64ec-w64-mingw32-clang
        return 0
    fi
    printf 'none'
}

file_mtime_and_size_ok() {
    path="$1"
    min_mtime="${2:-0}"
    [ -f "$path" ] || return 1
    meta="$(stat -f '%m %z' "$path" 2>/dev/null || true)"
    [ -n "$meta" ] || return 1
    mtime="${meta%% *}"
    size="${meta#* }"
    [ "${size:-0}" -gt 0 ] 2>/dev/null || return 1
    [ "${mtime:-0}" -ge "${min_mtime:-0}" ] 2>/dev/null || return 1
    return 0
}

find_guest_profraw() {
    min_mtime="${1:-0}"
    best_path=""
    best_mtime=0

    check_cand() {
        cand="$1"
        [ -f "$cand" ] || return 0
        meta="$(stat -f '%m %z' "$cand" 2>/dev/null || true)"
        [ -n "$meta" ] || return 0
        mtime="${meta%% *}"
        size="${meta#* }"
        if [ "${size:-0}" -gt 0 ] 2>/dev/null && [ "${mtime:-0}" -ge "${min_mtime:-0}" ] 2>/dev/null; then
            if [ "$mtime" -ge "$best_mtime" ]; then
                best_mtime="$mtime"
                best_path="$cand"
            fi
        fi
    }

    if [ -n "${HAYT_PGO_SEARCH_DIRS:-}" ]; then
        old_ifs="$IFS"
        IFS=':'
        for d in $HAYT_PGO_SEARCH_DIRS; do
            IFS="$old_ifs"
            [ -d "$d" ] || continue
            while IFS= read -r f; do
                [ -n "$f" ] && check_cand "$f"
            done <<EOF_FIND
$(find "$d" -maxdepth 4 -type f -name 'pgo-guest.profraw' 2>/dev/null || true)
EOF_FIND
        done
        IFS="$old_ifs"
    else
        mast_root="$HOME/Library/Application Support/Mast/Containers"
        if [ -d "$mast_root" ]; then
            for f in "$mast_root"/*/hayt/saves/pgo-guest.profraw; do
                check_cand "$f"
            done
        fi
        saves_root="$HOME/Library/Application Support/Hayt/Saves"
        if [ -d "$saves_root" ]; then
            while IFS= read -r f; do
                [ -n "$f" ] && check_cand "$f"
            done <<EOF_SAVES
$(find "$saves_root" -maxdepth 3 -type f -name 'pgo-guest.profraw' 2>/dev/null || true)
EOF_SAVES
        fi
        wine_root="$HOME/Library/Caches/hayt-macos-arm64/target"
        if [ -d "$wine_root" ]; then
            for f in "$wine_root"/wineprefix*/drive_c/hayt/saves/pgo-guest.profraw; do
                check_cand "$f"
            done
        fi
    fi

    printf '%s' "$best_path"
}

clean_guest_profraw() {
    if [ -n "${HAYT_PGO_SEARCH_DIRS:-}" ]; then
        old_ifs="$IFS"
        IFS=':'
        for d in $HAYT_PGO_SEARCH_DIRS; do
            IFS="$old_ifs"
            [ -d "$d" ] || continue
            find "$d" -maxdepth 4 -type f -name 'pgo-guest.profraw' -delete 2>/dev/null || true
        done
        IFS="$old_ifs"
        return 0
    fi
    mast_root="$HOME/Library/Application Support/Mast/Containers"
    if [ -d "$mast_root" ]; then
        for f in "$mast_root"/*/hayt/saves/pgo-guest.profraw; do
            [ -f "$f" ] && rm -f "$f"
        done
    fi
    saves_root="$HOME/Library/Application Support/Hayt/Saves"
    if [ -d "$saves_root" ]; then
        find "$saves_root" -maxdepth 3 -type f -name 'pgo-guest.profraw' -delete 2>/dev/null || true
    fi
    wine_root="$HOME/Library/Caches/hayt-macos-arm64/target"
    if [ -d "$wine_root" ]; then
        for f in "$wine_root"/wineprefix*/drive_c/hayt/saves/pgo-guest.profraw; do
            [ -f "$f" ] && rm -f "$f"
        done
    fi
}

read_state_field() {
    key="$1"
    [ -f "$state_file" ] || { printf ''; return 0; }
    awk -v k="$key" '
        {
            pat = "\"" k "\"[[:space:]]*:[[:space:]]*"
            if (match($0, pat)) {
                rest = substr($0, RSTART + RLENGTH)
                if (substr(rest, 1, 1) == "\"") {
                    rest = substr(rest, 2)
                    sub(/".*$/, "", rest)
                    print rest
                } else {
                    sub(/[,}[:space:]].*$/, "", rest)
                    print rest
                }
                exit
            }
        }
    ' "$state_file" 2>/dev/null || printf ''
}

write_state_json() {
    phase="$1"
    started_at="$2"
    completed_at="$3"
    git_head="$(current_git_head)"
    ver="$(current_version)"
    mkdir -p "$state_dir"
    tmp_state="$state_file.tmp.$$"
    cat > "$tmp_state" <<EOF
{
  "phase": "$(json_escape "$phase")",
  "git_head": "$(json_escape "$git_head")",
  "version": "$(json_escape "$ver")",
  "started_at": ${started_at:-0},
  "completed_at": ${completed_at:-0}
}
EOF
    mv -f "$tmp_state" "$state_file"
}

touch_outputs() {
    for f in \
        "$root/target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe" \
        "$root/target/metal-arm64/aarch64-unix/hayt_metal.so" \
        "$root/target/metal-arm64/arm64-unix/hayt_metal.dylib" \
        "$root/target/metal-arm64/aarch64-windows/hayt_metal.dll" \
        "$root/target/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" \
        "$root/target/metal-arm64/mast-bridges/hayt-metal/bridge.conf" \
        "$root/target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib" \
        "$root/target/metal-arm64/mast-bridges/hayt-native/bridge.conf" \
        "$root/target/metal-arm64-fsr4/aarch64-unix/hayt_metal.so" \
        "$root/target/metal-arm64-fsr4/arm64-unix/hayt_metal.dylib" \
        "$root/target/metal-arm64-fsr4/aarch64-windows/hayt_metal.dll" \
        "$root/target/metal-arm64-fsr4/mast-bridges/hayt-metal/libhayt_metal_mast.dylib" \
        "$root/target/metal-arm64-fsr4/mast-bridges/hayt-metal/bridge.conf" \
        "$root/target/metal-arm64-fsr4/mast-bridges/hayt-native/libhayt_native_mast.dylib" \
        "$root/target/metal-arm64-fsr4/mast-bridges/hayt-native/bridge.conf"; do
        [ -f "$f" ] && touch "$f"
    done
}

sync_native_bridge_to_fsr4() {
    src_dir="$root/target/metal-arm64/mast-bridges/hayt-native"
    dst_root="$root/target/metal-arm64-fsr4"
    if [ -d "$dst_root" ] && [ -f "$src_dir/libhayt_native_mast.dylib" ]; then
        mkdir -p "$dst_root/mast-bridges/hayt-native"
        cp -f "$src_dir/libhayt_native_mast.dylib" "$dst_root/mast-bridges/hayt-native/libhayt_native_mast.dylib"
        cp -f "$src_dir/bridge.conf" "$dst_root/mast-bridges/hayt-native/bridge.conf"
        chmod 755 "$dst_root/mast-bridges/hayt-native/libhayt_native_mast.dylib"
    fi
}

cmd_status() {
    json_mode=0
    [ "${1:-}" = "--json" ] && json_mode=1

    missing=""
    add_missing() {
        if [ -z "$missing" ]; then
            missing="$1"
        else
            missing="$missing,$1"
        fi
    }

    [ -f "$root/Cargo.toml" ] || add_missing "Cargo.toml"
    command -v cargo >/dev/null 2>&1 || add_missing "cargo"
    command -v rustc >/dev/null 2>&1 || add_missing "rustc"
    if command -v rustc >/dev/null 2>&1; then
        has_win_profiler_builtins || add_missing "x86_64-pc-windows-gnullvm"
    fi
    [ -n "$(find_xcrun_profdata)" ] || add_missing "xcrun-llvm-profdata"

    available="true"
    [ -n "$missing" ] && available="false"

    git_head="$(current_git_head)"
    ver="$(current_version)"
    saved_phase="$(read_state_field phase)"
    saved_head="$(read_state_field git_head)"
    saved_ver="$(read_state_field version)"
    started_at="$(read_state_field started_at)"
    completed_at="$(read_state_field completed_at)"
    [ -n "$started_at" ] || started_at=0
    [ -n "$completed_at" ] || completed_at=0

    state="idle"
    guest_ok="false"
    bridge_ok="false"
    native_ok="false"
    rec_count=0

    if [ -n "$saved_phase" ]; then
        is_stale=0
        if [ -n "$saved_head" ] && [ -n "$git_head" ] && [ "$saved_head" != "$git_head" ]; then
            is_stale=1
        fi
        if [ -n "$saved_ver" ] && [ -n "$ver" ] && [ "$saved_ver" != "$ver" ]; then
            is_stale=1
        fi

        if [ "$is_stale" = 1 ] && [ "$saved_phase" != "idle" ]; then
            state="stale"
        elif [ "$saved_phase" = "recording" ]; then
            guest_path="$(find_guest_profraw "$started_at")"
            if [ -n "$guest_path" ]; then
                guest_ok="true"
                rec_count=$((rec_count + 1))
            fi
            if file_mtime_and_size_ok "$tmp_dir/bridge/bridge.profraw" "$started_at"; then
                bridge_ok="true"
                rec_count=$((rec_count + 1))
            fi
            if file_mtime_and_size_ok "$tmp_dir/native/native.profraw" "$started_at"; then
                native_ok="true"
                rec_count=$((rec_count + 1))
            fi
            # Only transition to ready_to_finish once guest profile (frame >= 1200) is captured.
            if [ "$guest_ok" = "true" ]; then
                state="ready_to_finish"
            else
                state="recording"
            fi
        else
            state="$saved_phase"
        fi
    fi

    if [ "$json_mode" = 1 ]; then
        missing_json=""
        if [ -n "$missing" ]; then
            old_ifs="$IFS"
            IFS=','
            for item in $missing; do
                IFS="$old_ifs"
                esc="$(json_escape "$item")"
                if [ -z "$missing_json" ]; then
                    missing_json="\"$esc\""
                else
                    missing_json="$missing_json,\"$esc\""
                fi
            done
            IFS="$old_ifs"
        fi
        printf '{"state":"%s","available":%s,"missing_tools":[%s],"git_head":"%s","version":"%s","saved_head":"%s","saved_version":"%s","recorded_profiles":{"guest":%s,"bridge":%s,"native":%s},"recorded_count":%s,"started_at":%s,"completed_at":%s}\n' \
            "$(json_escape "$state")" \
            "$available" \
            "$missing_json" \
            "$(json_escape "$git_head")" \
            "$(json_escape "$ver")" \
            "$(json_escape "$saved_head")" \
            "$(json_escape "$saved_ver")" \
            "$guest_ok" \
            "$bridge_ok" \
            "$native_ok" \
            "$rec_count" \
            "$started_at" \
            "$completed_at"
    else
        printf 'state=%s available=%s profiles=guest:%s,bridge:%s,native:%s\n' \
            "$state" "$available" "$guest_ok" "$bridge_ok" "$native_ok"
    fi
}

cmd_train() {
    emit_progress 5 "1/4" "Checking developer tools"
    command -v cargo >/dev/null 2>&1 || { echo "Rust cargo is required for engine speed tuning." >&2; exit 1; }
    command -v rustc >/dev/null 2>&1 || { echo "Rust compiler is required for engine speed tuning." >&2; exit 1; }
    has_win_profiler_builtins || { echo "Missing Rust x86_64-pc-windows-gnullvm target. Run 'rustup target add x86_64-pc-windows-gnullvm'." >&2; exit 1; }
    [ -n "$(find_xcrun_profdata)" ] || { echo "macOS Command Line Tools (xcrun llvm-profdata) are required." >&2; exit 1; }
    ensure_rust_profdata >/dev/null

    mkdir -p "$state_dir" "$tmp_dir/bridge" "$tmp_dir/native" "$tmp_dir/guest"
    rm -f "$tmp_dir/bridge/"*.profraw "$tmp_dir/native/"*.profraw "$tmp_dir/guest/"*.profraw
    clean_guest_profraw

    now="$(date +%s)"
    write_state_json "building_train" "$now" 0

    emit_progress 15 "2/4" "Building recording runtime"
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS HAYT_BRIDGE_PGO_CFLAGS || true
    CARGO_INCREMENTAL=0 \
    CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUSTFLAGS="-Cprofile-generate=$tmp_dir/guest --cfg hayt_pgo_gen" \
        cargo build --release --target x86_64-pc-windows-gnullvm -p hayt-runtime

    emit_progress 60 "3/4" "Building recording Metal bridge"
    wine_cc="$(detect_wine_arm64ec_cc)"
    HAYT_BRIDGE_PGO_CFLAGS="-fprofile-instr-generate=$tmp_dir/bridge/bridge.profraw -DHAYT_PGO_GEN" \
        sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64" "$wine_cc"
    if detect_fsr4_installed; then
        HAYT_BUILD_FSR4=1 \
        HAYT_BRIDGE_PGO_CFLAGS="-fprofile-instr-generate=$tmp_dir/bridge/bridge.profraw -DHAYT_PGO_GEN" \
            sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64-fsr4" "$wine_cc"
    fi

    emit_progress 85 "4/4" "Building recording Mast bridge"
    CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="-Cprofile-generate=$tmp_dir/native --cfg hayt_pgo_gen" \
        sh "$root/tools/macos/build-mast-native.sh" "$root/target/metal-arm64"
    sync_native_bridge_to_fsr4

    touch_outputs
    ready_at="$(date +%s)"
    write_state_json "recording" "$ready_at" 0
    emit_progress 100 "4/4" "Recorder ready"
}

cmd_finish() {
    emit_progress 10 "1/4" "Combining recorded session data"
    command -v cargo >/dev/null 2>&1 || { echo "Rust cargo is required for engine speed tuning." >&2; exit 1; }
    rust_profdata="$(ensure_rust_profdata)"
    xcrun_profdata="$(find_xcrun_profdata)"
    [ -n "$xcrun_profdata" ] || { echo "macOS Command Line Tools (xcrun llvm-profdata) are required." >&2; exit 1; }

    started_at="$(read_state_field started_at)"
    [ -n "$started_at" ] || started_at=0

    guest_profraw="$(find_guest_profraw "$started_at")"
    if [ -z "$guest_profraw" ]; then
        echo "No play session recording found yet. Play in-world for ~2 minutes, quit the game, then click Finish tuning." >&2
        exit 1
    fi

    mkdir -p "$state_dir"
    rm -f "$state_dir/guest.profdata" "$state_dir/native.profdata" "$state_dir/bridge.profdata"
    "$rust_profdata" merge -o "$state_dir/guest.profdata" "$guest_profraw"

    if file_mtime_and_size_ok "$tmp_dir/native/native.profraw" "$started_at"; then
        "$rust_profdata" merge -o "$state_dir/native.profdata" "$tmp_dir/native/native.profraw"
    fi
    if file_mtime_and_size_ok "$tmp_dir/bridge/bridge.profraw" "$started_at"; then
        "$xcrun_profdata" merge -o "$state_dir/bridge.profdata" "$tmp_dir/bridge/bridge.profraw"
    fi

    write_state_json "building_optimized" "$started_at" 0

    emit_progress 25 "2/4" "Building tuned runtime"
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS HAYT_BRIDGE_PGO_CFLAGS || true
    CARGO_INCREMENTAL=0 \
    CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUSTFLAGS="-Cprofile-use=$state_dir/guest.profdata -Cllvm-args=-pgo-warn-missing-function" \
        cargo build --release --target x86_64-pc-windows-gnullvm -p hayt-runtime

    emit_progress 65 "3/4" "Building tuned Metal bridge"
    wine_cc="$(detect_wine_arm64ec_cc)"
    bridge_cflags="-O3 -flto=thin"
    if [ -f "$state_dir/bridge.profdata" ]; then
        bridge_cflags="-fprofile-instr-use=$state_dir/bridge.profdata -O3 -flto=thin"
    fi
    HAYT_BRIDGE_PGO_CFLAGS="$bridge_cflags" \
        sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64" "$wine_cc"
    if detect_fsr4_installed; then
        HAYT_BUILD_FSR4=1 \
        HAYT_BRIDGE_PGO_CFLAGS="$bridge_cflags" \
            sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64-fsr4" "$wine_cc"
    fi

    emit_progress 85 "4/4" "Building tuned Mast bridge"
    if [ -f "$state_dir/native.profdata" ]; then
        CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="-Cprofile-use=$state_dir/native.profdata -Cllvm-args=-pgo-warn-missing-function" \
            sh "$root/tools/macos/build-mast-native.sh" "$root/target/metal-arm64"
    else
        sh "$root/tools/macos/build-mast-native.sh" "$root/target/metal-arm64"
    fi
    sync_native_bridge_to_fsr4

    touch_outputs
    rm -rf "$tmp_dir"
    clean_guest_profraw
    done_at="$(date +%s)"
    write_state_json "optimized" "$started_at" "$done_at"
    emit_progress 100 "4/4" "Engine tuning complete"
}

cmd_revert() {
    emit_progress 10 "1/3" "Rebuilding standard runtime"
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUSTFLAGS CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS HAYT_BRIDGE_PGO_CFLAGS || true
    CARGO_INCREMENTAL=0 \
        cargo build --release --target x86_64-pc-windows-gnullvm -p hayt-runtime

    emit_progress 55 "2/3" "Rebuilding standard Metal bridge"
    wine_cc="$(detect_wine_arm64ec_cc)"
    sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64" "$wine_cc"
    if detect_fsr4_installed; then
        HAYT_BUILD_FSR4=1 \
            sh "$root/tools/macos/build-metal-bridge.sh" "$root/target/metal-arm64-fsr4" "$wine_cc"
    fi

    emit_progress 85 "3/3" "Rebuilding standard Mast bridge"
    sh "$root/tools/macos/build-mast-native.sh" "$root/target/metal-arm64"
    sync_native_bridge_to_fsr4

    touch_outputs
    rm -rf "$tmp_dir"
    clean_guest_profraw
    rm -f "$state_file" "$state_dir/"*.profdata
    emit_progress 100 "3/3" "Restored standard build"
}

case "${1:-}" in
    status) shift; cmd_status "$@" ;;
    train) cmd_train ;;
    finish) cmd_finish ;;
    revert) cmd_revert ;;
    *)
        echo "usage: $0 {status [--json]|train|finish|revert}" >&2
        exit 2
        ;;
esac
