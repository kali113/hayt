//! `HAYT_PRO_LOOK=1`: opt-in higher title picture settings on top of Series X,
//! paired with [`crate::full_reflections`] when ray tracing is active.

use std::sync::OnceLock;

/// Returns whether `HAYT_PRO_LOOK=1` is set (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_PRO_LOOK").is_ok_and(|v| v.trim() == "1"))
}

/// Returns whether ray tracing is active for this run (hardware or BVH builder).
pub fn rays() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let of = |name| std::env::var(name).ok();
        traced(
            of("HAYT_METAL_RT").as_deref(),
            of("HAYT_BVH_BUILDER").as_deref(),
        )
    })
}

/// Returns whether no ray can find anything in this whole run: nothing builds a ray-tracing
/// structure, neither Metal's nor the title's own builder, which is held back in every frame
/// (`crate::pipeline::held_back`) only where the halves switches are on. Stricter than `!rays()`:
/// where in doubt, false.
#[cfg(any(windows, target_os = "macos"))]
pub fn no_ray_finds() -> bool {
    static NONE: OnceLock<bool> = OnceLock::new();
    *NONE.get_or_init(|| {
        let of = |name| std::env::var(name).ok();
        untraced(
            of("HAYT_METAL_RT").as_deref(),
            of("HAYT_BVH_BUILDER").as_deref(),
            crate::shader_cache::halves_local() || crate::shader_cache::halves_shared_lds(),
        )
    })
}

#[cfg(any(windows, target_os = "macos", test))]
fn untraced(metal: Option<&str>, builder: Option<&str>, halves: bool) -> bool {
    let off = |v: Option<&str>| v.is_none_or(|v| matches!(v.trim(), "" | "0" | "off"));
    off(metal) && off(builder) && halves
}

fn traced(metal: Option<&str>, builder: Option<&str>) -> bool {
    metal.is_some_and(|v| v.trim() == "only")
        || builder.is_some_and(|v| matches!(v.trim(), "1" | "keep"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_follow_metal_rt_and_bvh_builder() {
        assert!(!traced(None, None));
        assert!(traced(Some("only"), None));
        assert!(traced(None, Some("1")));
        assert!(traced(Some("1"), Some("1")));
        assert!(!traced(Some("1"), None));
    }

    #[test]
    fn no_ray_finds_only_where_nothing_builds_a_structure() {
        for metal in [None, Some("0"), Some(" off "), Some("")] {
            assert!(untraced(metal, None, true));
            assert!(untraced(metal, Some("0"), true));
            assert!(!untraced(metal, None, false), "the title's builder may run");
            assert!(!untraced(metal, Some("1"), true) && !untraced(metal, Some("keep"), true));
        }
        for metal in ["1", "only", "2"] {
            assert!(!untraced(Some(metal), None, true));
        }
    }
}
