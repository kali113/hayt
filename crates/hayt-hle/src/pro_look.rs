//! Opt-in (`HAYT_PRO_LOOK=1`): raises supported title graphics settings above
//! Series X defaults where safe. Never lowers an existing setting, respects
//! explicit `HAYT_TITLE_SET` overrides, and applies ray-traced entries only
//! when ray tracing is active.

/// Target adjustment for a single title settings field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum To {
    /// Raise signed integer field to at least this value.
    AtLeast(i32),
    /// Raise float field to at least this value.
    AtLeastF(f32),
    /// Lower signed resolution-shift field to at most this value.
    AtMost(i32),
    On,
    /// Disable variable-rate shading (full-rate shading is already used).
    Off,
}

use To::{AtLeast, AtLeastF, AtMost, Off, On};

const MEDIUM: To = AtLeast(1);
const HIGH: To = AtLeast(2);
const ULTRA: To = AtLeast(3);

/// Settings applied across all lighting modes.
const PICTURE: &[(&str, To)] = &[
    ("directional_shadow_quality", HIGH),
    ("local_shadow_quality", HIGH),
    ("shadow_soft_shadows", HIGH),
    ("directional_screen_space_shadow_quality", AtLeastF(2.0)),
    ("shadow_alpha_shadow_quality", HIGH),
    ("shadow_alpha_tinted_shadows", On),
    ("shadow_grass_shadows", HIGH),
    ("shadow_long_shadows", On),
    ("shadow_particle_shadows", On),
    ("mirror_quality", HIGH),
    ("lighting_quality", HIGH),
    ("particle_quality", HIGH),
    ("subsurface_scatter_quality", HIGH),
    ("tessellation", HIGH),
    ("pom_quality", HIGH),
    ("decal_quality", HIGH),
    ("decoration_resolution_shift", AtMost(0)),
    ("deepsurface_quality", HIGH),
    ("damage_models_enabled", On),
    ("fur_display_quality", HIGH),
    ("hair_gpu_memory_budget", HIGH),
    ("hair_simulation_quality", HIGH),
    ("volumetrics_quality", HIGH),
    ("volumetrics_lighting_quality", MEDIUM),
    ("volumetrics_raymarch_quality", MEDIUM),
    ("volumetrics_raymarch_resolution_unclamped", On),
    ("water_quality", HIGH),
    ("water_lighting_quality", HIGH),
    ("water_simulation_quality", HIGH),
    ("water_surface_wave_sim_quality", HIGH),
    ("texture_streaming_quality", HIGH),
    ("ped_max_texture_quality", ULTRA),
    ("ped_prop_max_texture_quality", ULTRA),
    ("vehicle_max_texture_quality", ULTRA),
    ("weapon_max_texture_quality", HIGH),
    ("vehicle_hd_count", AtLeast(2)),
    ("map_msaa", On),
    ("timecycle_quality", MEDIUM),
    ("vrs_enabled", Off),
];

/// Settings enabled only when ray tracing is active.
const RAYS: &[(&str, To)] = &[
    ("bvh_quality", ULTRA),
    ("global_illumination_quality", HIGH),
    ("reflection_quality", ULTRA),
    ("rt_directional_shadows", HIGH),
    ("rt_dynamic_shadows", On),
    ("rt_local_shadows", HIGH),
    ("rt_lod_light_shadows", On),
];

/// The fog above the Pro look's own level: only on strong Macs, resolved by `HardwarePolicy`
/// (`HAYT_PRO_LOOK_FOG`).
const FOG_RAISE: &[(&str, To)] = &[("volumetrics_quality", ULTRA)];

/// Whether `HAYT_PRO_LOOK_FOG` is on for this process (resolved once).
pub(crate) fn fog_raise() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hayt_core::run_config::resolve_from_process(None).get_bool("HAYT_PRO_LOOK_FOG"))
}

/// The extra adjustments for a strong Mac (`strong`); empty otherwise.
pub(crate) fn raised(strong: bool) -> &'static [(&'static str, To)] {
    if strong { FOG_RAISE } else { &[] }
}

/// Iterates the active preset adjustments; empty when disabled.
pub(crate) fn settings(on: bool, rays: bool) -> impl Iterator<Item = (&'static str, To)> {
    let picture = if on { PICTURE } else { &[] };
    let traced = if on && rays { RAYS } else { &[] };
    picture.iter().chain(traced).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fog_raise_is_only_a_step_above_the_pro_look() {
        assert!(raised(false).is_empty());
        let up = raised(true);
        assert_eq!(up, [("volumetrics_quality", To::AtLeast(3))]);
        // It targets a field of PICTURE and is strictly above what PICTURE asks for.
        let base = PICTURE.iter().find(|p| p.0 == up[0].0).unwrap().1;
        assert!(matches!((base, up[0].1), (To::AtLeast(a), To::AtLeast(b)) if b == a + 1));
    }

    #[test]
    fn the_pro_look_has_the_denoiser_and_raymarch_settings() {
        let rays: Vec<_> = settings(true, true).filter(|s| s.0.starts_with("rt_") || s.0 == "volumetrics_raymarch_quality").collect();
        assert!(rays.contains(&("rt_local_shadows", HIGH)));
        assert!(rays.contains(&("volumetrics_raymarch_quality", MEDIUM)));
        assert!(!rays.iter().any(|s| s.0 == "rt_directional_shadows"));
    }

    #[test]
    fn preset_entries_are_unique_and_gated() {
        assert_eq!(settings(false, true).count(), 0);
        let all: Vec<_> = settings(true, true).map(|s| s.0).collect();
        assert_eq!(all.len(), 46);
        assert_eq!(
            all.iter().collect::<std::collections::HashSet<_>>().len(),
            all.len()
        );
        assert_eq!(settings(true, false).count(), 39);
        for excluded in [
            "async_compute_enabled",
            "texture_quality",
            "tree_tessellation_enabled",
        ] {
            assert!(!all.contains(&excluded), "{excluded}");
        }
        assert!(
            settings(true, false)
                .all(|(name, _)| !name.starts_with("rt_") && !name.starts_with("bvh"))
        );
    }
}
