// Typed resolved Metal bridge configuration matching crates/hayt-metal-proto/src/config.rs.
// Passed once before Call::Init via Call::Configure (entry 31, ABI 43).
// Verified byte-for-byte by tools/tests/bridge-abi-parity.sh.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define HAYT_BRIDGE_ABI_VERSION 43u
#define HAYT_BRIDGE_CONFIG_VERSION 1u

// Frame generation kind, Redstone math, multiplier, and pacing packed into reserved[0]
// (ABI 43 unchanged; reserved[2] and reserved[3] are taken).
#define HAYT_FG_KIND_MASK 0xffULL
#define HAYT_FG_KIND_NONE 0ULL
#define HAYT_FG_KIND_METALFX 1ULL
#define HAYT_FG_KIND_REDSTONE 2ULL
#define HAYT_REDSTONE_MATH_SHIFT 8u
#define HAYT_REDSTONE_MATH_MASK 0xffULL
#define HAYT_REDSTONE_MATH_AUTO 0ULL
#define HAYT_REDSTONE_MATH_M5 1ULL
#define HAYT_REDSTONE_MATH_SIMD 2ULL
#define HAYT_REDSTONE_MATH_SIMD32 3ULL
#define HAYT_FG_MULTIPLIER_SHIFT 16u
#define HAYT_FG_MULTIPLIER_MASK 0xffULL
#define HAYT_FG_MULTIPLIER_AUTO 5ULL
#define HAYT_FG_PACING_SHIFT 24u
#define HAYT_FG_PACING_MASK 0xffULL
#define HAYT_FG_PACING_AUTO 0ULL
#define HAYT_FG_PACING_ON 1ULL
#define HAYT_FG_PACING_OFF 2ULL
#define HAYT_REDSTONE_NEURAL_SHIFT 32u
#define HAYT_REDSTONE_NEURAL_MASK 0xffULL
#define HAYT_REDSTONE_NEURAL_OFF 0ULL
#define HAYT_REDSTONE_NEURAL_ON 1ULL
#define HAYT_REDSTONE_NEURAL_FORCE 2ULL
#define HAYT_REDSTONE_NEURAL_WORKER 3ULL
#define HAYT_FRAME_RATE_SHIFT 40u
#define HAYT_FRAME_RATE_MASK 0xffULL
#define HAYT_FPS_CAP_SHIFT 48u
#define HAYT_FPS_CAP_MASK 0xffULL

struct hayt_bridge_config {
    uint64_t version;
    uint64_t size_bytes;
    uint64_t ok;
    uint64_t flags;
    uint64_t metal4_cmd;
    uint64_t mtl4_fx;
    uint64_t mtl4_compiler;
    uint64_t mtl4_blit_coalesce;
    uint64_t mtl4_fg_async_q;
    uint64_t mtl4_present_when_done;
    uint64_t _reserved_mtl4_stall;
    uint64_t fg_enabled;
    uint64_t fg_settle;
    uint64_t fg_scene;
    uint64_t fg_hitch_skip;
    uint64_t fg_ui_split;
    uint64_t fg_spacing; // 0=off, 1=on, 2=auto (VRR or >=115 Hz)
    uint64_t fg_flow_div;
    uint64_t hdr_enabled;
    uint64_t wire_overlay;
    uint64_t wire_overlay_once;
    uint64_t wire_overlay_spread;
    uint64_t target_evict_any;
    uint64_t governor;
    uint64_t buf_heap_mb;
    uint64_t tex_heap_mb;
    uint64_t kept_mips_mb;
    uint64_t rt_positions_mb;
    uint64_t rt_top_refit;
    uint64_t present_filter;
    uint64_t residency_part;
    uint64_t residency_detach;
    uint64_t no_app_nap;
    uint64_t visual_shot_enabled;
    // ABI 43 keeps the 38 fields. Occupied slots (no struct change):
    //   reserved[2] = HAYT_MTL4_RT_M3 (0 off, 1/2 Metal 3 queue for ray structures)
    //   reserved[3] = HAYT_MTL4_RT_M3_LEAN (0/1 barrier elision between passes)
    uint64_t reserved[4];
};

_Static_assert(sizeof(struct hayt_bridge_config) == 38 * sizeof(uint64_t),
               "hayt_bridge_config ABI size mismatch");

static struct hayt_bridge_config g_bridge_cfg;
static int g_bridge_cfg_set = 0;

static inline int hayt_bridge_cfg_apply(struct hayt_bridge_config *cfg)
{
    if (!cfg || cfg->version != HAYT_BRIDGE_CONFIG_VERSION
        || cfg->size_bytes != sizeof(struct hayt_bridge_config)) {
        if (cfg) cfg->ok = 0;
        return 0;
    }
    memcpy(&g_bridge_cfg, cfg, sizeof(g_bridge_cfg));
    g_bridge_cfg_set = 1;
    cfg->ok = 1;
    return 1;
}

static inline unsigned hayt_cfg_parse_fps_env(const char *name)
{
    const char *raw = getenv(name);
    if (!raw || !raw[0]) return 0u;
    unsigned long val = strtoul(raw, NULL, 10);
    return (val >= 10ul && val <= 240ul) ? (unsigned)val : 0u;
}

static inline unsigned hayt_cfg_frame_rate(void)
{
    if (g_bridge_cfg_set) {
        unsigned val = (unsigned)((g_bridge_cfg.reserved[0] >> HAYT_FRAME_RATE_SHIFT) & HAYT_FRAME_RATE_MASK);
        return (val >= 10u && val <= 240u) ? val : 0u;
    }
    return hayt_cfg_parse_fps_env("HAYT_FRAME_RATE");
}

static inline unsigned hayt_cfg_fps_cap(void)
{
    if (g_bridge_cfg_set) {
        unsigned val = (unsigned)((g_bridge_cfg.reserved[0] >> HAYT_FPS_CAP_SHIFT) & HAYT_FPS_CAP_MASK);
        return (val >= 10u && val <= 240u) ? val : 0u;
    }
    return hayt_cfg_parse_fps_env("HAYT_FPS_CAP");
}
