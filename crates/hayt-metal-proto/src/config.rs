//! Versioned, `#[repr(C)]` resolved Metal bridge configuration passed once at
//! bridge init via `Call::Configure` (ABI 45).
//!
//! Every field is a 64-bit unsigned integer so Win64/ARM64EC and macOS ARM64
//! SysV ABIs produce identical struct size and field offsets. Verified by
//! `tools/tests/bridge-abi-parity.sh` against `bridge/metal/bridge-config.h`.

use std::collections::BTreeMap;
use std::mem::{offset_of, size_of};

/// Current Metal bridge ABI version (matches `ABI` in `bridge-preamble.h`).
pub const BRIDGE_ABI_VERSION: u64 = 45;

/// Current `BridgeConfig` struct schema version.
pub const BRIDGE_CONFIG_VERSION: u64 = 1;

/// Encoded `present_filter` values shared with Objective-C.
pub const PRESENT_FILTER_NEAREST: u64 = 0;
pub const PRESENT_FILTER_LINEAR: u64 = 1;
pub const PRESENT_FILTER_METALFX: u64 = 2;

/// Frame generation spacing mode encoded in `BridgeConfig::fg_spacing`.
pub const FG_SPACING_OFF: u64 = 0;
pub const FG_SPACING_ON: u64 = 1;
pub const FG_SPACING_AUTO: u64 = 2;

/// Frame generation backend encoded in `reserved[0]` low byte (ABI 45 unchanged;
/// `reserved[2]` and `reserved[3]` are taken).
pub const FG_KIND_MASK: u64 = 0xff;
pub const FG_KIND_NONE: u64 = 0;
pub const FG_KIND_METALFX: u64 = 1;
pub const FG_KIND_REDSTONE: u64 = 2;

/// Redstone math policy encoded in `reserved[0]` byte 1 (`HardwarePolicy` selects it).
pub const REDSTONE_MATH_SHIFT: u32 = 8;
pub const REDSTONE_MATH_MASK: u64 = 0xff;
pub const REDSTONE_MATH_AUTO: u64 = 0;
pub const REDSTONE_MATH_M5: u64 = 1;
pub const REDSTONE_MATH_SIMD: u64 = 2;
pub const REDSTONE_MATH_SIMD32: u64 = 3;

/// Frame generation multiplier (`2`, `3`, or `4`) encoded in `reserved[0]` byte 2.
pub const FG_MULTIPLIER_SHIFT: u32 = 16;
pub const FG_MULTIPLIER_MASK: u64 = 0xff;

/// Frame generation even-pacing mode encoded in `reserved[0]` byte 3.
pub const FG_PACING_SHIFT: u32 = 24;
pub const FG_PACING_MASK: u64 = 0xff;
pub const FG_PACING_AUTO: u64 = 0;
pub const FG_PACING_ON: u64 = 1;
pub const FG_PACING_OFF: u64 = 2;

/// Redstone ANE execution mode encoded in `reserved[0]` byte 4 (opt-in, default 0).
pub const REDSTONE_NEURAL_SHIFT: u32 = 32;
pub const REDSTONE_NEURAL_MASK: u64 = 0xff;
pub const REDSTONE_NEURAL_OFF: u64 = 0;
pub const REDSTONE_NEURAL_ON: u64 = 1;
pub const REDSTONE_NEURAL_FORCE: u64 = 2;
pub const REDSTONE_NEURAL_WORKER: u64 = 3;

/// Effective native frame-rate limit (`10..=240`, else `0`) encoded in `reserved[0]` byte 5.
pub const FRAME_RATE_SHIFT: u32 = 40;
pub const FRAME_RATE_MASK: u64 = 0xff;

/// Player-facing displayed frame-rate cap (`10..=240`, else `0`) encoded in `reserved[0]` byte 6.
pub const FPS_CAP_SHIFT: u32 = 48;
pub const FPS_CAP_MASK: u64 = 0xff;

/// Typed resolved Metal bridge configuration transferred across the Wine Unix
/// call boundary once right before `Call::Init`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeConfig {
    pub version: u64,
    pub size_bytes: u64,
    pub ok: u64,
    pub flags: u64,
    pub metal4_cmd: u64,
    pub mtl4_fx: u64,
    pub mtl4_compiler: u64,
    pub mtl4_blit_coalesce: u64,
    pub mtl4_fg_async_q: u64,
    pub mtl4_present_when_done: u64,
    pub _reserved_mtl4_stall: u64,
    pub fg_enabled: u64,
    pub fg_settle: u64,
    pub fg_scene: u64,
    pub fg_hitch_skip: u64,
    pub fg_ui_split: u64,
    pub fg_spacing: u64,
    pub fg_flow_div: u64,
    pub hdr_enabled: u64,
    pub wire_overlay: u64,
    pub wire_overlay_once: u64,
    pub wire_overlay_spread: u64,
    pub target_evict_any: u64,
    pub governor: u64,
    pub buf_heap_mb: u64,
    pub tex_heap_mb: u64,
    pub kept_mips_mb: u64,
    pub rt_positions_mb: u64,
    pub rt_top_refit: u64,
    pub present_filter: u64,
    pub residency_part: u64,
    pub residency_detach: u64,
    pub no_app_nap: u64,
    pub visual_shot_enabled: u64,
    pub reserved: [u64; 4],
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            version: BRIDGE_CONFIG_VERSION,
            size_bytes: size_of::<Self>() as u64,
            ok: 0,
            flags: 0,
            metal4_cmd: 1,
            mtl4_fx: 1,
            mtl4_compiler: 1,
            mtl4_blit_coalesce: 2,
            mtl4_fg_async_q: 0,
            mtl4_present_when_done: 0,
            _reserved_mtl4_stall: 0,
            fg_enabled: 1,
            fg_settle: 1,
            fg_scene: 1,
            fg_hitch_skip: 1,
            fg_ui_split: 1,
            fg_spacing: FG_SPACING_AUTO,
            fg_flow_div: 2,
            hdr_enabled: 0,
            wire_overlay: 0,
            wire_overlay_once: 0,
            wire_overlay_spread: 0,
            target_evict_any: 0,
            governor: 0,
            buf_heap_mb: 256,
            tex_heap_mb: 32,
            kept_mips_mb: 0,
            rt_positions_mb: 512,
            rt_top_refit: 12,
            present_filter: PRESENT_FILTER_LINEAR,
            residency_part: 1,
            residency_detach: 1,
            no_app_nap: 1,
            visual_shot_enabled: 0,
            reserved: [0; 4],
        }
    }
}

impl BridgeConfig {
    /// Populate a [`BridgeConfig`] from a resolved `HAYT_*` map (produced by
    /// `hayt_core::run_config::ResolvedConfig::env_map()`).
    pub fn from_env_map(env: &BTreeMap<String, String>) -> Self {
        let get = |k: &str| env.get(k).map(String::as_str);
        let flag = |k: &str, def: u64| match get(k).map(str::trim) {
            Some(v)
                if v.is_empty()
                    || v == "0"
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off") =>
            {
                0
            }
            Some(_) => 1,
            None => def,
        };
        let num = |k: &str, def: u64| {
            get(k)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(def)
        };
        let present_filter = match get("HAYT_METAL_PRESENT_FILTER").map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("nearest") => PRESENT_FILTER_NEAREST,
            Some(s) if s.eq_ignore_ascii_case("metalfx") => PRESENT_FILTER_METALFX,
            Some(s) if s.eq_ignore_ascii_case("linear") => PRESENT_FILTER_LINEAR,
            _ => PRESENT_FILTER_LINEAR,
        };
        let visual_shot_enabled = u64::from(
            get("HAYT_VISUAL_SHOT_DIR").is_some_and(|s| s.starts_with('/'))
                && get("HAYT_VISUAL_SHOT_TRIGGER").is_some_and(|s| s.starts_with('/')),
        );
        let fg_raw = get("HAYT_METALFX_FG").map(str::trim);
        let (fg_enabled, fg_kind) = match fg_raw {
            Some(s) if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") => {
                (0, FG_KIND_NONE)
            }
            Some(s) if s.eq_ignore_ascii_case("redstone") || s.eq_ignore_ascii_case("amd-redstone") || s == "2" => {
                (1, FG_KIND_REDSTONE)
            }
            Some(_) => (1, FG_KIND_METALFX),
            None => (1, FG_KIND_METALFX),
        };
        let fg_spacing = match get("HAYT_METALFX_FG_SPACING").map(str::trim) {
            Some(v)
                if v.is_empty()
                    || v == "0"
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off") =>
            {
                FG_SPACING_OFF
            }
            Some(v) if v.eq_ignore_ascii_case("auto") || v == "2" => FG_SPACING_AUTO,
            Some(_) => FG_SPACING_ON,
            None => FG_SPACING_AUTO,
        };
        let fg_multiplier = match get("HAYT_FG_MULTIPLIER").map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("auto") => 5,
            Some(s) => match s.strip_suffix(['x', 'X']).unwrap_or(s).parse::<u64>().ok() {
                Some(3) => 3,
                Some(4) => 4,
                _ => 2,
            },
            None => 2,
        };
        let fg_pacing = match get("HAYT_FG_PACING").map(str::trim) {
            Some(v)
                if v == "0"
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
                    || v.eq_ignore_ascii_case("old") =>
            {
                FG_PACING_OFF
            }
            Some(v)
                if v == "1"
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("on") =>
            {
                FG_PACING_ON
            }
            _ => FG_PACING_AUTO,
        };
        let redstone_neural = match get("HAYT_REDSTONE_NEURAL").map(str::trim) {
            Some(s) if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") => {
                REDSTONE_NEURAL_ON
            }
            Some(s) if s == "2" || s.eq_ignore_ascii_case("force") => REDSTONE_NEURAL_FORCE,
            Some(s) if s == "3" || s.eq_ignore_ascii_case("worker") => REDSTONE_NEURAL_WORKER,
            _ => REDSTONE_NEURAL_OFF,
        };
        let fps_in_range = |k: &str| {
            get(k)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|v| (10..=240).contains(v))
                .unwrap_or(0)
        };
        let frame_rate = fps_in_range("HAYT_FRAME_RATE");
        let fps_cap = fps_in_range("HAYT_FPS_CAP");
        let fg_packed = (fg_kind & FG_KIND_MASK)
            | ((fg_multiplier & FG_MULTIPLIER_MASK) << FG_MULTIPLIER_SHIFT)
            | ((fg_pacing & FG_PACING_MASK) << FG_PACING_SHIFT)
            | ((redstone_neural & REDSTONE_NEURAL_MASK) << REDSTONE_NEURAL_SHIFT)
            | ((frame_rate & FRAME_RATE_MASK) << FRAME_RATE_SHIFT)
            | ((fps_cap & FPS_CAP_MASK) << FPS_CAP_SHIFT);
        Self {
            version: BRIDGE_CONFIG_VERSION,
            size_bytes: size_of::<Self>() as u64,
            ok: 0,
            flags: 0,
            metal4_cmd: flag("HAYT_METAL4_CMD", 1),
            mtl4_fx: flag("HAYT_MTL4_FX", 1),
            mtl4_compiler: flag("HAYT_METAL_MTL4_COMPILER", 1),
            mtl4_blit_coalesce: num("HAYT_MTL4_BLIT_COALESCE", 2),
            mtl4_fg_async_q: flag("HAYT_MTL4_FG_ASYNC_Q", 0),
            mtl4_present_when_done: flag("HAYT_MTL4_PRESENT_WHEN_DONE", 0),
            _reserved_mtl4_stall: 0,
            fg_enabled,
            fg_settle: flag("HAYT_METALFX_FG_SETTLE", 1),
            fg_scene: flag("HAYT_METALFX_FG_SCENE", 1),
            fg_hitch_skip: flag("HAYT_METALFX_FG_HITCH_SKIP", 1),
            fg_ui_split: flag("HAYT_METALFX_FG_UI_SPLIT", 1),
            fg_spacing,
            fg_flow_div: num("HAYT_METALFX_FG_FLOW_DIV", 2),
            hdr_enabled: flag("HAYT_HDR", 0),
            wire_overlay: flag("HAYT_WIRE_OVERLAY", 0),
            wire_overlay_once: flag("HAYT_WIRE_OVERLAY_ONCE", 0),
            wire_overlay_spread: flag("HAYT_WIRE_OVERLAY_SPREAD", 0),
            target_evict_any: flag("HAYT_METAL_TARGET_EVICT_ANY", 0),
            governor: flag("HAYT_METAL_GOVERNOR", 0),
            buf_heap_mb: num("HAYT_METAL_BUF_HEAP_MB", 256),
            tex_heap_mb: num("HAYT_METAL_TEX_HEAP_MB", 32),
            kept_mips_mb: num("HAYT_METAL_KEPT_MIPS_MB", 0),
            rt_positions_mb: num("HAYT_METAL_RT_POSITIONS_MB", 512),
            rt_top_refit: num("HAYT_METAL_RT_TOP_REFIT", 12),
            present_filter,
            residency_part: flag("HAYT_METAL_RESIDENCY_PART", 1),
            residency_detach: flag("HAYT_METAL_RESIDENCY_DETACH", 1),
            no_app_nap: flag("HAYT_METAL_NO_APP_NAP", 1),
            visual_shot_enabled,
            // ABI 45 stays at 38 fields: `reserved[2]` carries HAYT_MTL4_RT_M3 (0..2),
            // `reserved[3]` carries HAYT_MTL4_RT_M3_LEAN (0/1). See bridge-config.h.
            reserved: [
                fg_packed,
                0,
                num("HAYT_MTL4_RT_M3", 0).min(2),
                flag("HAYT_MTL4_RT_M3_LEAN", 0),
            ],
        }
    }

    /// Packs the `HardwarePolicy`-selected Redstone math mode into byte 1 of `reserved[0]`.
    pub fn set_redstone_math(&mut self, math: u64) {
        let mask = REDSTONE_MATH_MASK << REDSTONE_MATH_SHIFT;
        self.reserved[0] = (self.reserved[0] & !mask)
            | ((math & REDSTONE_MATH_MASK) << REDSTONE_MATH_SHIFT);
    }

    /// Returns the packed frame generation multiplier (`2`, `3`, `4`, or `5` for `auto`).
    pub fn fg_multiplier(&self) -> u64 {
        match (self.reserved[0] >> FG_MULTIPLIER_SHIFT) & FG_MULTIPLIER_MASK {
            3 => 3,
            4 => 4,
            5 => 5,
            _ => 2,
        }
    }

    /// Returns the packed frame generation even-pacing mode (`FG_PACING_*`).
    pub fn fg_pacing(&self) -> u64 {
        (self.reserved[0] >> FG_PACING_SHIFT) & FG_PACING_MASK
    }

    /// Returns the packed Redstone ANE execution mode (`REDSTONE_NEURAL_*`).
    pub fn redstone_neural(&self) -> u64 {
        (self.reserved[0] >> REDSTONE_NEURAL_SHIFT) & REDSTONE_NEURAL_MASK
    }

    /// Returns the packed effective native frame-rate limit (`10..=240`, or `0` for uncapped).
    pub fn frame_rate(&self) -> u64 {
        let v = (self.reserved[0] >> FRAME_RATE_SHIFT) & FRAME_RATE_MASK;
        if (10..=240).contains(&v) { v } else { 0 }
    }

    /// Returns the packed displayed frame-rate cap (`10..=240`, or `0` for uncapped).
    pub fn fps_cap(&self) -> u64 {
        let v = (self.reserved[0] >> FPS_CAP_SHIFT) & FPS_CAP_MASK;
        if (10..=240).contains(&v) { v } else { 0 }
    }

    /// Canonical layout table (`field=offset`) compared by `tools/tests/bridge-abi-parity.sh`.
    pub fn layout_report() -> String {
        let fields: &[(&str, usize)] = &[
            ("ABI", BRIDGE_ABI_VERSION as usize),
            ("VERSION", BRIDGE_CONFIG_VERSION as usize),
            ("SIZEOF", size_of::<Self>()),
            ("version", offset_of!(Self, version)),
            ("size_bytes", offset_of!(Self, size_bytes)),
            ("ok", offset_of!(Self, ok)),
            ("flags", offset_of!(Self, flags)),
            ("metal4_cmd", offset_of!(Self, metal4_cmd)),
            ("mtl4_fx", offset_of!(Self, mtl4_fx)),
            ("mtl4_compiler", offset_of!(Self, mtl4_compiler)),
            ("mtl4_blit_coalesce", offset_of!(Self, mtl4_blit_coalesce)),
            ("mtl4_fg_async_q", offset_of!(Self, mtl4_fg_async_q)),
            ("mtl4_present_when_done", offset_of!(Self, mtl4_present_when_done)),
            ("_reserved_mtl4_stall", offset_of!(Self, _reserved_mtl4_stall)),
            ("fg_enabled", offset_of!(Self, fg_enabled)),
            ("fg_settle", offset_of!(Self, fg_settle)),
            ("fg_scene", offset_of!(Self, fg_scene)),
            ("fg_hitch_skip", offset_of!(Self, fg_hitch_skip)),
            ("fg_ui_split", offset_of!(Self, fg_ui_split)),
            ("fg_spacing", offset_of!(Self, fg_spacing)),
            ("fg_flow_div", offset_of!(Self, fg_flow_div)),
            ("hdr_enabled", offset_of!(Self, hdr_enabled)),
            ("wire_overlay", offset_of!(Self, wire_overlay)),
            ("wire_overlay_once", offset_of!(Self, wire_overlay_once)),
            ("wire_overlay_spread", offset_of!(Self, wire_overlay_spread)),
            ("target_evict_any", offset_of!(Self, target_evict_any)),
            ("governor", offset_of!(Self, governor)),
            ("buf_heap_mb", offset_of!(Self, buf_heap_mb)),
            ("tex_heap_mb", offset_of!(Self, tex_heap_mb)),
            ("kept_mips_mb", offset_of!(Self, kept_mips_mb)),
            ("rt_positions_mb", offset_of!(Self, rt_positions_mb)),
            ("rt_top_refit", offset_of!(Self, rt_top_refit)),
            ("present_filter", offset_of!(Self, present_filter)),
            ("residency_part", offset_of!(Self, residency_part)),
            ("residency_detach", offset_of!(Self, residency_detach)),
            ("no_app_nap", offset_of!(Self, no_app_nap)),
            ("visual_shot_enabled", offset_of!(Self, visual_shot_enabled)),
            ("reserved", offset_of!(Self, reserved)),
        ];
        let mut out = String::new();
        for (name, val) in fields {
            out.push_str(&format!("{name}={val}\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_config_size_and_defaults() {
        assert_eq!(size_of::<BridgeConfig>(), 38 * 8);
        let cfg = BridgeConfig::default();
        assert_eq!(cfg.version, BRIDGE_CONFIG_VERSION);
        assert_eq!(cfg.size_bytes as usize, size_of::<BridgeConfig>());
    }

    #[test]
    fn bridge_config_maps_env_values() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_METAL_MTL4_COMPILER".to_owned(), "0".to_owned());
        env.insert("HAYT_METAL_TEX_HEAP_MB".to_owned(), "64".to_owned());
        env.insert("HAYT_METAL_PRESENT_FILTER".to_owned(), "metalfx".to_owned());
        env.insert("HAYT_VISUAL_SHOT_DIR".to_owned(), "/tmp/shots".to_owned());
        env.insert("HAYT_VISUAL_SHOT_TRIGGER".to_owned(), "/tmp/trig".to_owned());
        let cfg = BridgeConfig::from_env_map(&env);
        assert_eq!(cfg.mtl4_compiler, 0);
        assert_eq!(cfg.tex_heap_mb, 64);
        assert_eq!(cfg.present_filter, PRESENT_FILTER_METALFX);
        assert_eq!(cfg.visual_shot_enabled, 1);
        assert_eq!(cfg.reserved[0] & FG_KIND_MASK, FG_KIND_METALFX);

        env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env.insert("HAYT_REDSTONE_NEURAL".to_owned(), "1".to_owned());
        let mut rs = BridgeConfig::from_env_map(&env);
        rs.set_redstone_math(REDSTONE_MATH_SIMD);
        assert_eq!(rs.fg_enabled, 1);
        assert_eq!(rs.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
        assert_eq!((rs.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_SIMD);
        assert_eq!((rs.reserved[0] >> REDSTONE_NEURAL_SHIFT) & REDSTONE_NEURAL_MASK, REDSTONE_NEURAL_ON);
        assert_eq!(rs.reserved[2], 0);
        assert_eq!(rs.reserved[3], 0);
    }

    #[test]
    fn bridge_config_flags_match_case_insensitive_false_values() {
        // `ResolvedConfig::get_bool` treats "false"/"off" in any ASCII case
        // as off; the bridge's flags must agree.
        let mut env = BTreeMap::new();
        env.insert("HAYT_HDR".to_owned(), "False".to_owned());
        env.insert("HAYT_METALFX_FG".to_owned(), "Off".to_owned());
        env.insert("HAYT_METAL4_CMD".to_owned(), "FALSE".to_owned());
        env.insert("HAYT_MTL4_FX".to_owned(), "oFf".to_owned());
        let cfg = BridgeConfig::from_env_map(&env);
        assert_eq!(cfg.hdr_enabled, 0);
        assert_eq!(cfg.fg_enabled, 0);
        assert_eq!(cfg.metal4_cmd, 0);
        assert_eq!(cfg.mtl4_fx, 0);
    }

    #[test]
    fn bridge_config_rt_m3_reserved_slots() {
        // Defaults keep the ray slots empty (reserved[0] is the frame generation kind).
        let cfg = BridgeConfig::default();
        assert_eq!(cfg.reserved, [0; 4]);
        let empty = BridgeConfig::from_env_map(&BTreeMap::new());
        assert_eq!(empty.reserved[1..], [0, 0, 0]);

        // HAYT_MTL4_RT_M3 maps into reserved[2], clamped to 0..=2.
        for (raw, want) in [("0", 0), ("1", 1), ("2", 2), ("7", 2)] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_MTL4_RT_M3".to_owned(), raw.to_owned());
            env.insert("HAYT_MTL4_RT_M3_LEAN".to_owned(), "1".to_owned());
            let cfg = BridgeConfig::from_env_map(&env);
            assert_eq!(cfg.reserved[0], empty.reserved[0]);
            assert_eq!(cfg.reserved[1], 0);
            assert_eq!(cfg.reserved[2], want, "mode for {raw}");
            assert_eq!(cfg.reserved[3], 1);
        }
        // LEAN follows flag semantics (0/false/off/empty are 0).
        for raw in ["0", "false", "off", "OFF", ""] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_MTL4_RT_M3_LEAN".to_owned(), raw.to_owned());
            assert_eq!(BridgeConfig::from_env_map(&env).reserved[3], 0, "lean for {raw:?}");
        }
    }

    #[test]
    fn bridge_config_fg_spacing_modes() {
        assert_eq!(BridgeConfig::default().fg_spacing, FG_SPACING_AUTO);
        assert_eq!(BridgeConfig::from_env_map(&BTreeMap::new()).fg_spacing, FG_SPACING_AUTO);

        for (raw, expected) in [
            ("0", FG_SPACING_OFF),
            ("off", FG_SPACING_OFF),
            ("FALSE", FG_SPACING_OFF),
            ("", FG_SPACING_OFF),
            ("1", FG_SPACING_ON),
            ("on", FG_SPACING_ON),
            ("True", FG_SPACING_ON),
            ("auto", FG_SPACING_AUTO),
            ("AUTO", FG_SPACING_AUTO),
            ("2", FG_SPACING_AUTO),
        ] {
            let mut env = BTreeMap::new();
            env.insert("HAYT_METALFX_FG_SPACING".to_owned(), raw.to_owned());
            assert_eq!(
                BridgeConfig::from_env_map(&env).fg_spacing,
                expected,
                "raw={raw:?}"
            );
        }
    }

    #[test]
    fn bridge_config_fg_multiplier_and_pacing_survive_set_redstone_math() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        for (raw, expected) in [("2", 2), ("2x", 2), ("3", 3), ("3X", 3), ("4", 4), ("4x", 4), ("auto", 5), ("AUTO", 5), ("9", 2), ("bad", 2)] {
            env.insert("HAYT_FG_MULTIPLIER".to_owned(), raw.to_owned());
            let mut cfg = BridgeConfig::from_env_map(&env);
            cfg.set_redstone_math(REDSTONE_MATH_SIMD);
            assert_eq!(cfg.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
            assert_eq!((cfg.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_SIMD);
            assert_eq!(cfg.fg_multiplier(), expected, "raw={raw:?}");
            assert_eq!(cfg.fg_pacing(), FG_PACING_AUTO, "raw={raw:?}");
        }
        for (raw, expected) in [
            ("0", FG_PACING_OFF),
            ("off", FG_PACING_OFF),
            ("old", FG_PACING_OFF),
            ("false", FG_PACING_OFF),
            ("1", FG_PACING_ON),
            ("on", FG_PACING_ON),
            ("true", FG_PACING_ON),
            ("auto", FG_PACING_AUTO),
        ] {
            env.insert("HAYT_FG_PACING".to_owned(), raw.to_owned());
            env.insert("HAYT_FG_MULTIPLIER".to_owned(), "4".to_owned());
            let mut cfg = BridgeConfig::from_env_map(&env);
            cfg.set_redstone_math(REDSTONE_MATH_M5);
            assert_eq!(cfg.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
            assert_eq!((cfg.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_M5);
            assert_eq!(cfg.fg_multiplier(), 4);
            assert_eq!(cfg.fg_pacing(), expected, "raw={raw:?}");
        }
        for (raw, expected) in [
            ("0", REDSTONE_NEURAL_OFF),
            ("off", REDSTONE_NEURAL_OFF),
            ("1", REDSTONE_NEURAL_ON),
            ("on", REDSTONE_NEURAL_ON),
            ("2", REDSTONE_NEURAL_FORCE),
            ("force", REDSTONE_NEURAL_FORCE),
            ("3", REDSTONE_NEURAL_WORKER),
            ("worker", REDSTONE_NEURAL_WORKER),
        ] {
            env.insert("HAYT_FG_PACING".to_owned(), "on".to_owned());
            env.insert("HAYT_FG_MULTIPLIER".to_owned(), "3".to_owned());
            env.insert("HAYT_REDSTONE_NEURAL".to_owned(), raw.to_owned());
            let mut cfg = BridgeConfig::from_env_map(&env);
            cfg.set_redstone_math(REDSTONE_MATH_SIMD);
            assert_eq!(cfg.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
            assert_eq!((cfg.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_SIMD);
            assert_eq!(cfg.fg_multiplier(), 3, "raw={raw:?}");
            assert_eq!(cfg.fg_pacing(), FG_PACING_ON, "raw={raw:?}");
            assert_eq!(cfg.redstone_neural(), expected, "raw={raw:?}");
        }
    }

    #[test]
    fn bridge_config_packs_frame_rate_and_fps_cap_without_clobbering_flags() {
        let mut env = BTreeMap::new();
        env.insert("HAYT_METALFX_FG".to_owned(), "redstone".to_owned());
        env.insert("HAYT_FG_MULTIPLIER".to_owned(), "3".to_owned());
        env.insert("HAYT_FG_PACING".to_owned(), "on".to_owned());
        env.insert("HAYT_REDSTONE_NEURAL".to_owned(), "worker".to_owned());
        env.insert("HAYT_FRAME_RATE".to_owned(), "30".to_owned());
        env.insert("HAYT_FPS_CAP".to_owned(), "90".to_owned());
        let mut cfg = BridgeConfig::from_env_map(&env);
        cfg.set_redstone_math(REDSTONE_MATH_M5);
        assert_eq!(cfg.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
        assert_eq!((cfg.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_M5);
        assert_eq!(cfg.fg_multiplier(), 3);
        assert_eq!(cfg.fg_pacing(), FG_PACING_ON);
        assert_eq!(cfg.redstone_neural(), REDSTONE_NEURAL_WORKER);
        assert_eq!(cfg.frame_rate(), 30);
        assert_eq!(cfg.fps_cap(), 90);

        env.insert("HAYT_FRAME_RATE".to_owned(), "5".to_owned());
        env.insert("HAYT_FPS_CAP".to_owned(), "300".to_owned());
        let clamped = BridgeConfig::from_env_map(&env);
        assert_eq!(clamped.frame_rate(), 0);
        assert_eq!(clamped.fps_cap(), 0);
    }

    #[test]
    #[ignore = "invoked by tools/tests/bridge-abi-parity.sh"]
    fn print_layout() {
        print!("{}", BridgeConfig::layout_report());
    }
}
