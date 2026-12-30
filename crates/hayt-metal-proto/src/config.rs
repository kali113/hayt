//! Versioned, `#[repr(C)]` resolved Metal bridge configuration passed once at
//! bridge init via `Call::Configure` (ABI 42).
//!
//! Every field is a 64-bit unsigned integer so Win64/ARM64EC and macOS ARM64
//! SysV ABIs produce identical struct size and field offsets. Verified by
//! `tools/tests/bridge-abi-parity.sh` against `bridge/metal/bridge-config.h`.

use std::collections::BTreeMap;
use std::mem::{offset_of, size_of};

/// Current Metal bridge ABI version (matches `ABI` in `bridge-preamble.h`).
pub const BRIDGE_ABI_VERSION: u64 = 42;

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

/// Frame generation backend encoded in `reserved[0]` low byte (ABI 42 unchanged;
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

/// Whether Redstone's networks may go to the Neural Engine: `reserved[0]` byte 2 (`HardwarePolicy` selects it).
pub const REDSTONE_NEURAL_SHIFT: u32 = 16;
pub const REDSTONE_NEURAL_MASK: u64 = 0xff;

/// Pictures shown for each rendered one with Redstone (`HAYT_REDSTONE_FG_FACTOR`): `reserved[0]` byte 3 holds 3 or 4,
/// or 0 for the ordinary 2.
pub const REDSTONE_PICTURES_SHIFT: u32 = 24;
pub const REDSTONE_PICTURES_MASK: u64 = 0xff;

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
        let redstone_pictures = match get("HAYT_REDSTONE_FG_FACTOR").map(str::trim) {
            Some("3") => 3,
            Some("4") => 4,
            _ => 0,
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
            // ABI 42 stays at 38 fields: `reserved[2]` carries HAYT_MTL4_RT_M3 (0..2),
            // `reserved[3]` carries HAYT_MTL4_RT_M3_LEAN (0/1). See bridge-config.h.
            reserved: [
                fg_kind | (redstone_pictures << REDSTONE_PICTURES_SHIFT),
                0,
                num("HAYT_MTL4_RT_M3", 0).min(2),
                flag("HAYT_MTL4_RT_M3_LEAN", 0),
            ],
        }
    }

    /// Packs the `HardwarePolicy`-selected Redstone math mode into byte 1 of `reserved[0]`.
    pub fn set_redstone_math(&mut self, math: u64) {
        self.reserved[0] = (self.reserved[0] & !(REDSTONE_MATH_MASK << REDSTONE_MATH_SHIFT))
            | ((math & REDSTONE_MATH_MASK) << REDSTONE_MATH_SHIFT);
    }

    /// Packs the `HardwarePolicy` choice for the Neural Engine into byte 2 of `reserved[0]`.
    pub fn set_redstone_neural(&mut self, allowed: bool) {
        self.reserved[0] = (self.reserved[0] & !(REDSTONE_NEURAL_MASK << REDSTONE_NEURAL_SHIFT))
            | (u64::from(allowed) << REDSTONE_NEURAL_SHIFT);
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
        let mut rs = BridgeConfig::from_env_map(&env);
        rs.set_redstone_math(REDSTONE_MATH_SIMD);
        assert_eq!(rs.fg_enabled, 1);
        assert_eq!(rs.reserved[0] & FG_KIND_MASK, FG_KIND_REDSTONE);
        assert_eq!((rs.reserved[0] >> REDSTONE_MATH_SHIFT) & REDSTONE_MATH_MASK, REDSTONE_MATH_SIMD);
        rs.set_redstone_neural(true);
        rs.set_redstone_math(REDSTONE_MATH_M5);
        assert_eq!(rs.reserved[0], FG_KIND_REDSTONE | REDSTONE_MATH_M5 << 8 | 1 << 16);
        rs.set_redstone_neural(false);
        assert_eq!(rs.reserved[0], FG_KIND_REDSTONE | REDSTONE_MATH_M5 << 8);
        for (factor, byte) in [("2", 0), ("3", 3), (" 4 ", 4), ("5", 0), ("", 0)] {
            env.insert("HAYT_REDSTONE_FG_FACTOR".to_owned(), factor.to_owned());
            let mut row = BridgeConfig::from_env_map(&env);
            row.set_redstone_math(REDSTONE_MATH_M5);
            row.set_redstone_neural(true);
            assert_eq!(row.reserved[0], FG_KIND_REDSTONE | REDSTONE_MATH_M5 << 8 | 1 << 16 | byte << 24, "{factor:?}");
        }
        assert_eq!(rs.reserved[2], 0);
        assert_eq!(rs.reserved[3], 0);
    }

    #[test]
    fn bridge_config_rt_m3_reserved_slots() {
        // Defaults keep the slots after the frame generation kind empty.
        let cfg = BridgeConfig::default();
        assert_eq!(cfg.reserved[1..], [0; 3]);
        let empty = BridgeConfig::from_env_map(&BTreeMap::new());
        assert_eq!(empty.reserved[1..], [0; 3]);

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
    #[ignore = "invoked by tools/tests/bridge-abi-parity.sh"]
    fn print_layout() {
        print!("{}", BridgeConfig::layout_report());
    }
}
