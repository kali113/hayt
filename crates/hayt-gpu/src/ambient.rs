//! A least amount of indirect light: a stand-in for the title's ray-traced
//! one. Off unless `HAYT_AMBIENT=1`.
//!
//! The title's indirect diffuse light comes from probes it fills
//! by tracing rays. Where those do not run, or run on nothing, its program
//! that resolves them (the screen probes' temporal resolve) leaves next to
//! nothing, and whatever the sun does not reach directly is black. Right
//! after that program, its output is replaced by a constant (it used to be
//! a floor under what the program wrote, but that is garbage: see the
//! shader). The constant is the same everywhere: the light in these images
//! does not go with the title's exposure (well-lit surfaces hold about the
//! same in a shot at -5.5 EV and in one at -9.75). The title's own lighting
//! then applies it with the surfaces' colors. Replaced, not added: the
//! result is the next frame's history.
//!
//! shortcut: the same light everywhere, from everywhere; gone once rays run.
//!
//! Notes for this line (Wine's HLSL compiler and D3DMetal; one host
//! texture per texture memory):
//! - Off by default, behind `HAYT_AMBIENT=1`; the level is
//!   `HAYT_AMBIENT_LEVEL` (0.6 by default). Off, nothing here runs: the
//!   title's containers are not searched for names and no pass is made.
//! - The pass's root signature is built in code and its shader keeps to
//!   what Wine's compiler takes (`crate::ambient_set::SOURCE`).
//! - Programs are known per title pipeline (`crate::pipeline::ambient_role`,
//!   from the names found when their containers are first seen), not by
//!   flags on every shader container.
//! - An image is taken if a 32-bit integer view can be made of its host
//!   texture: on this line a texture memory's host texture has the format
//!   of the first title texture there and is castable to the others, rather
//!   than such textures being made `R32_UINT`.
//! - Its view heap is made with other threads' submissions held off
//!   (`Host::quiet`).

use std::sync::{Mutex, OnceLock};

use crate::ambient_set as set;

pub(crate) use set::{CLOTH, DEPTH, DRAWS_SKY, ENDS_REFLECTIONS, LIGHT, REFLECTIONS, RESOLVES};

/// Whether the stand-in is on: `HAYT_AMBIENT=1` (off when unset, empty,
/// `0` or `off`). Read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| set::is_on(var("HAYT_AMBIENT").as_deref()))
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Says what is on, once, when the host device is ready.
pub(crate) fn announce() {
    // The estimate in its place (`HAYT_AMBIENT=estimate`).
    if crate::ambient_estimate::on() {
        crate::ambient_estimate::announce();
    } else if on() {
        tracing::info!("{}", set::start_line(level(), shade(), keep(), follow()));
    }
}

/// What the containers seen so far are to the stand-in, by their hash as
/// logged: only those of programs it follows (a handful).
static FOLLOWED: Mutex<Vec<(String, u8)>> = Mutex::new(Vec::new());

/// The title passed shader container `container` for the first time, `hash`
/// as logged: remembered if its program is one the stand-in follows.
/// Nothing while the stand-in is off.
pub(crate) fn note_program(hash: &str, container: &[u8]) {
    if !on() {
        return;
    }
    let role = set::role_of(container);
    // The estimate's own programs (none while it is off).
    let more = crate::ambient_estimate::role_of(container);
    if role | more != 0 {
        let name = if more != 0 { crate::ambient_estimate::role_name(more) } else { set::role_name(role) };
        tracing::info!(hash, "a program the ambient light follows: it {name}");
        FOLLOWED.lock().unwrap_or_else(|e| e.into_inner()).push((hash.to_owned(), role | more));
    }
}

/// What a title pipeline of the shaders with these hashes is to the
/// stand-in (bits of `RESOLVES` and its siblings; 0: nothing, and always
/// while the stand-in is off).
pub(crate) fn role<'a>(hashes: impl Iterator<Item = &'a str>) -> u8 {
    if !on() {
        return 0;
    }
    let followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    if followed.is_empty() {
        return 0;
    }
    hashes
        .filter_map(|hash| followed.iter().find(|(h, _)| h == hash))
        .fold(0, |role, (_, r)| role | r)
}

/// The level; 0 is no indirect diffuse light at all.
fn level() -> f32 {
    static LEVEL: OnceLock<f32> = OnceLock::new();
    *LEVEL.get_or_init(|| set::level(var("HAYT_AMBIENT_LEVEL").as_deref()))
}

/// The light's colour: warm white, or what `HAYT_AMBIENT_TINT=r,g,b`
/// gives. With `HAYT_AMBIENT_FILE=<file>` (diagnostics builds) the file's
/// `level r g b` is read again twice a second, to tune both by eye in a
/// running game.
fn tint() -> [f32; 3] {
    if let Some((_, tint)) = *LIVE.lock().unwrap_or_else(|e| e.into_inner()) {
        return tint;
    }
    static SET: OnceLock<[f32; 3]> = OnceLock::new();
    *SET.get_or_init(|| set::tint(var("HAYT_AMBIENT_TINT").as_deref()))
}

/// The level and colour last read from `HAYT_AMBIENT_FILE`, if any.
static LIVE: Mutex<Option<(f32, [f32; 3])>> = Mutex::new(None);

/// The most a reflection may hold, as a part of the ambient light's level:
/// `HAYT_AMBIENT_REFLECT=<part>` (0.5 by default; 0 leaves the title's
/// reflections alone); a ninth number in the file sets it in a running game.
///
/// Without rays the reflections are the sky's, unoccluded, wherever a
/// surface is glossy: indoors a wooden floor, a counter and glass tops wore
/// a white glaze five to ten times brighter than anything in the room (a
/// run of 2026-11-25; it did not move with the ambient level).
/// They are held to a part of the light around, after the program that
/// writes them for the last time in a frame (`set::REFLECTED`); the
/// lighting programs read that image next.
/// shortcut: stands in for what the title's traced reflections would see.
fn keep() -> f32 {
    if let Some(live) = *KEEP.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| set::keep(var("HAYT_AMBIENT_REFLECT").as_deref()))
}

static KEEP: Mutex<Option<f32>> = Mutex::new(None);

/// The least a reflection holds, as a part of the light around: a tenth
/// number in the file (0, the default, leaves dark reflections dark).
/// shortcut: without rays, what should mirror the sky (still water) sees
/// nothing and is black; this gives it a part of the ambient light instead.
static LEAST: Mutex<f32> = Mutex::new(0.0);




/// Same level, tint and sky-following parameters as [`light_now`], without the
/// D3D12 sky texture (for the Metal backend's `HAYT_AMBIENT=estimate`).
pub(crate) fn light_settings() -> (f32, [f32; 3], Option<[f32; 3]>) {
    (live_level().unwrap_or_else(level), tint(), follow())
}

/// The light follows the sky: its level and colour are the sky image's mean
/// times a gain, over a least bluish level. Hand-set levels that looked
/// right were 0.07 at night, 0.3 at dusk and 1.4 at noon (runs
/// lum1, pr1, av1, 2026-11-25), with sky means of 0.001 at night and 0.65
/// at dawn; one level for all hours either drowned the title's own shadows
/// or left what the sun does not reach black. On unless
/// `HAYT_AMBIENT_SKY=off`, which keeps the constant; `gain,least,power`
/// sets it; a file of two or three numbers, or six or seven with the
/// shading's, does so in a running game.
/// shortcut: the sky's mean stands in for the light the title's traced
/// probes would gather; indoors it is the sky's too.
///
/// Gain, least level and power: the level is `gain * mean^power + least`.
/// The power is under one because the title's exposure follows the light:
/// the sky's mean goes from 0.001 at night to several units by day, the
/// levels that look right only from 0.07 to 1.4.
fn follow() -> Option<[f32; 3]> {
    if let Some(live) = *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *SET.get_or_init(|| set::follow(var("HAYT_AMBIENT_SKY").as_deref()))
}

static FOLLOW: Mutex<Option<Option<[f32; 3]>>> = Mutex::new(None);

/// How much less of the light reaches creases and corners, worked out from
/// the depth image alone (`set::shade`, `HAYT_AMBIENT_SHADE=s,r,n,t`).
/// The file's values after its first four replace them.
/// shortcut: stands in for the occlusion the title's traced probes carry.
fn shade() -> [f32; 4] {
    if let Some(live) = *SHADE.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<[f32; 4]> = OnceLock::new();
    *SET.get_or_init(|| set::shade(var("HAYT_AMBIENT_SHADE").as_deref()))
}

static SHADE: Mutex<Option<[f32; 4]>> = Mutex::new(None);

/// The level from `HAYT_AMBIENT_FILE`, if it gave one; starts the thread
/// that reads the file (diagnostics builds).
fn live_level() -> Option<f32> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !cfg!(feature = "diagnostics") {
            return;
        }
        let Some(file) = std::env::var_os("HAYT_AMBIENT_FILE") else { return };
        let _ = std::thread::Builder::new().name("hayt-ambient".into()).spawn(move || {
            loop {
                // Not `read_to_string`: it asks for the file's metadata,
                // which can hang a thread under Wine (`crate::read_file`).
                let text = crate::read_file(std::path::Path::new(&file)).unwrap_or_default();
                read_live(&String::from_utf8_lossy(&text));
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    });
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).map(|(level, _)| level)
}

/// Takes what the file's text sets (`set::from_file`).
fn read_live(text: &str) {
    match set::from_file(text) {
        Some(set::FromFile::Follow { follow, shade }) => {
            if shade.is_some() {
                *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = shade;
            }
            let new = Some(Some(follow));
            let mut live = FOLLOW.lock().unwrap_or_else(|e| e.into_inner());
            if *live != new {
                let [gain, least, power] = follow;
                tracing::info!(gain, least, power, "ambient light follows the sky, set from the file");
                *live = new;
            }
        }
        Some(set::FromFile::Constant { level, tint, shade, reflections }) => {
            *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
            if shade.is_some() {
                *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = shade;
            }
            if let Some([keep, least]) = reflections {
                *KEEP.lock().unwrap_or_else(|e| e.into_inner()) = Some(keep);
                *LEAST.lock().unwrap_or_else(|e| e.into_inner()) = least;
            }
            let new = Some((level, tint));
            let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            if *live != new {
                let [r, g, b] = tint;
                tracing::info!(level, r, g, b, "ambient light set from the file");
                *live = new;
            }
        }
        None => {}
    }
}










#[cfg(test)]
mod tests {
    /// The pass compiles with the system's compiler and the host takes it.
    #[test]
    fn ambient_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        super::make(host).expect("the ambient pass");
    }
}
