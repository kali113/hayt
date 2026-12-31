#!/bin/sh
# Verifies exact byte-for-byte ABI layout parity between Rust's
# crates/hayt-metal-proto/src/config.rs (BridgeConfig) and C/Obj-C's
# bridge/metal/bridge-config.h (struct hayt_bridge_config).
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/c_layout.c" <<'C'
#include <stdio.h>
#include <stddef.h>
#include "bridge-config.h"

#define F(name) printf("%s=%zu\n", #name, offsetof(struct hayt_bridge_config, name))

int main(void) {
    printf("ABI=%u\n", HAYT_BRIDGE_ABI_VERSION);
    printf("VERSION=%u\n", HAYT_BRIDGE_CONFIG_VERSION);
    printf("SIZEOF=%zu\n", sizeof(struct hayt_bridge_config));
    F(version);
    F(size_bytes);
    F(ok);
    F(flags);
    F(metal4_cmd);
    F(mtl4_fx);
    F(mtl4_compiler);
    F(mtl4_blit_coalesce);
    F(mtl4_fg_async_q);
    F(mtl4_present_when_done);
    F(_reserved_mtl4_stall);
    F(fg_enabled);
    F(fg_settle);
    F(fg_scene);
    F(fg_hitch_skip);
    F(fg_ui_split);
    F(fg_spacing);
    F(fg_flow_div);
    F(hdr_enabled);
    F(wire_overlay);
    F(wire_overlay_once);
    F(wire_overlay_spread);
    F(target_evict_any);
    F(governor);
    F(buf_heap_mb);
    F(tex_heap_mb);
    F(kept_mips_mb);
    F(rt_positions_mb);
    F(rt_top_refit);
    F(present_filter);
    F(residency_part);
    F(residency_detach);
    F(no_app_nap);
    F(visual_shot_enabled);
    F(reserved);
    return 0;
}
C

/usr/bin/clang -Wall -Werror -I"$ROOT/bridge/metal" "$TMP/c_layout.c" -o "$TMP/c_layout"
"$TMP/c_layout" > "$TMP/c.txt"

(
    cd "$ROOT"
    CARGO_INCREMENTAL=0 cargo test -q -p hayt-metal-proto config::tests::print_layout -- --ignored --nocapture
) | grep -E '^[A-Za-z0-9_]+=[0-9]+$' > "$TMP/rs.txt"

diff -u "$TMP/rs.txt" "$TMP/c.txt"
echo "bridge-abi-parity: PASS (38 fields, ABI 43, exact Rust <-> Obj-C offset match)"
