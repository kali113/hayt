//! The defaults of the switches that name the title's shader programs:
//! `HAYT_UAV_SIZE_LEVEL0`, `HAYT_HALVES_WHOLE_WAVE_LDS`,
//! `HAYT_HALVES_LDS_ORDER`, `HAYT_TEXTURE_BACK`, and the program
//! `HAYT_EXPOSURE_REALTIME` changes. They come from the user's title profile (its `[shaders]`, which
//! `apps/hayt` gives here at start), else from the values built in, until
//! every profile carries them; a switch set in the environment wins over
//! both. `HAYT_NO_DEPTH_WRITE` is opt-in via the environment variable only
//! (never auto-enabled from defaults or profiles).
//!
//! Given once, before the first shader is translated; until then (and in a
//! process that gives none, such as a test) no switch has a default and no
//! program is the exposure's.

use std::sync::OnceLock;

/// What a profile or the built-in values give.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Defaults {
    /// Each switch's value, as the switch takes it.
    pub uav_size_level0: Option<String>,
    pub halves_whole_wave_lds: Option<String>,
    /// The compute programs, by hash, that get waits for the other half of
    /// a 64-lane wave where they share group memory: the four in which
    /// the brightness grid read wrong values at random without them.
    pub halves_lds_order: Option<String>,
    pub no_depth_write: Option<String>,
    pub texture_back: Option<String>,
    /// The exposure program's hash (16 digits, as `shader translated` lines
    /// print it) and the byte of its constant buffer b6 that holds the
    /// title's step.
    pub exposure: Option<(String, u32)>,
}

/// The values the launcher gave before profiles carried them.
pub fn built_in() -> Defaults {
    Defaults {
        uav_size_level0: Some("07f451a14b13fecb".into()),
        halves_whole_wave_lds: Some(
            "03e3e26783a5799b,fd8393c7f4e0e3da,7168dd781ca7efb9,d2b169b82f67ec5b,edb8e66237fc38e6,049459e0c78e0d50,\
             11276d0c8bbe180a"
                .into(),
        ),
        halves_lds_order: Some(
            "9809b8d965b04935,a2f1004f8d6d7aad,bdf438d5731d36cc,fd46520032208bed"
                .into(),
        ),
        no_depth_write: None,
        // Nine water copy-back kinds (`hayt-gpu::texback`), plus the phone camera's linear 960x536 R8G8B8A8_UNORM
        // gallery target that the title encodes into JPEG on the CPU.
        texture_back: Some(
            "256x256f41,256x256f16,64x64f16,128x128f36,256x256f61,64x64f50,2048x128f62,4096x64f62,4096x64f57,960x536f28"
                .into(),
        ),
        // The exposure program; its step is dword 233 of b6.
        exposure: Some(("00fae01469d3945d".into(), 0x3a4)),
    }
}

static GIVEN: OnceLock<Defaults> = OnceLock::new();

/// Makes `defaults` this process's. Once: a later call is ignored (said).
pub fn give(defaults: Defaults) {
    if GIVEN.set(defaults).is_err() {
        tracing::warn!("title defaults given twice: the first stay");
    }
}

/// The defaults given, if any.
fn given() -> Option<&'static Defaults> {
    GIVEN.get()
}

/// The value of `name`, one of the switches above: the environment's, else
/// the given default.
pub fn switch(name: &str) -> Option<String> {
    std::env::var(name).ok().or_else(|| default_of(given()?, name))
}

fn default_of(d: &Defaults, name: &str) -> Option<String> {
    match name {
        "HAYT_UAV_SIZE_LEVEL0" => d.uav_size_level0.clone(),
        "HAYT_HALVES_WHOLE_WAVE_LDS" => d.halves_whole_wave_lds.clone(),
        "HAYT_HALVES_LDS_ORDER" => d.halves_lds_order.clone(),
        "HAYT_NO_DEPTH_WRITE" => d.no_depth_write.clone(),
        "HAYT_TEXTURE_BACK" => d.texture_back.clone(),
        _ => None,
    }
}

/// The exposure program and its step byte, if given.
pub fn exposure() -> Option<(&'static str, u32)> {
    given()?.exposure.as_ref().map(|(program, byte)| (program.as_str(), *byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_switch_has_its_own_default() {
        let d = Defaults { uav_size_level0: Some("a".into()), no_depth_write: Some("b".into()), ..Default::default() };
        assert_eq!(default_of(&d, "HAYT_UAV_SIZE_LEVEL0").as_deref(), Some("a"));
        assert_eq!(default_of(&d, "HAYT_NO_DEPTH_WRITE").as_deref(), Some("b"));
        assert_eq!(default_of(&d, "HAYT_TEXTURE_BACK"), None);
        assert_eq!(default_of(&d, "HAYT_HALVES_LDS_ORDER"), None);
        assert_eq!(default_of(&d, "HAYT_SOMETHING_ELSE"), None);
        let lds = Defaults { halves_lds_order: Some("c".into()), ..Default::default() };
        assert_eq!(default_of(&lds, "HAYT_HALVES_LDS_ORDER").as_deref(), Some("c"));
        assert_eq!(default_of(&lds, "HAYT_UAV_SIZE_LEVEL0"), None);
    }

    #[test]
    fn the_built_in_values_are_what_the_switches_take() {
        let d = built_in();
        let hashes = |v: &Option<String>| v.as_deref().unwrap().split(',').all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(hashes(&d.uav_size_level0) && hashes(&d.halves_whole_wave_lds) && hashes(&d.halves_lds_order));
        assert_eq!(d.no_depth_write, None);
        assert_eq!(d.halves_whole_wave_lds.unwrap().split(',').count(), 7);
        assert_eq!(
            d.halves_lds_order.as_deref().unwrap(),
            "9809b8d965b04935,a2f1004f8d6d7aad,bdf438d5731d36cc,fd46520032208bed"
        );
        let back: Vec<&str> = d.texture_back.as_deref().unwrap().split(',').collect();
        assert!(back.contains(&"256x256f41"));
        assert!(back.contains(&"960x536f28"));
    }
}
