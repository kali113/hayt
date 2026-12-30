//! Guards where the title's own code ends the game over a race, a missing
//! check or a pool that is full, for the supported build only. Adapted from
//! earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! - Loading: the workers' pool phase one at a time, and no upload of
//!   constants before the ring they go into is made ([`loading`]).
//! - Records: more room for draw records, and a full pool answered instead
//!   of written through null ([`records`]).
//! - Objects: more room for the world's objects and for things by name
//!   ([`objects`]).
//! - Entities: an interior without bounds, and a part that an entity does
//!   not have ([`entities`]).
//! - Vehicles: a list that outgrows the title's buffer in a long pause
//!   ([`vehicles`]).
//! - Menus: a page that moved to another screen ([`menus`]).
//! - Saves: as long a wait for a save's memory as on the console, at every
//!   frame rate ([`saves`]).
//! - Sound: the sound lock given back where there is no sound device
//!   ([`sound`]).
//! - Renderer: a pass without its target or its effect, when the renderer is
//!   made anew ([`renderer`]).
//!
//! Each compares every byte it relies on, or its hash, before it writes any, is placed or
//! left out on its own, and leaves another build as it is. On by default;
//! `HAYT_TITLE_GUARDS=0` leaves all of them out.

mod entities;
mod loading;
mod menus;
mod objects;
mod records;
mod renderer;
mod saves;
mod sound;
#[cfg(all(test, windows))]
mod testing;
mod vehicles;

/// Code of the title: its offset in the image, and its bytes there.
#[derive(Clone, Copy)]
struct Site {
    at: usize,
    bytes: &'static [u8],
}

/// Code of the title known by its FNV-1a alone: where it is, and how long.
#[derive(Clone, Copy)]
struct Known {
    at: usize,
    len: usize,
    fnv: u64,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &b| (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3))
}

/// Where the title is mapped.
#[derive(Clone, Copy)]
struct Title {
    base: usize,
    size: usize,
}

impl Title {
    /// The address of `len` bytes at offset `at`, if the image has them.
    fn address(self, at: usize, len: usize) -> Result<usize, String> {
        match at.checked_add(len) {
            Some(end) if end <= self.size => Ok(self.base + at),
            _ => Err(format!("title+{at:#x} is past the image")),
        }
    }

    /// Compares all of `sites` with the image, before any is written.
    ///
    /// # Safety
    /// The image is mapped as `self` says.
    unsafe fn compare(self, sites: &[&Site]) -> Result<(), String> {
        for site in sites {
            let at = self.address(site.at, site.bytes.len())?;
            // SAFETY: inside the mapped image, by the check above.
            if unsafe { std::slice::from_raw_parts(at as *const u8, site.bytes.len()) } != site.bytes {
                return Err(format!("title+{:#x} is not the code this was written for", site.at));
            }
        }
        Ok(())
    }

    /// [`Title::compare`] for code known by its hash.
    ///
    /// # Safety
    /// As [`Title::compare`].
    unsafe fn compare_known(self, known: &[Known]) -> Result<(), String> {
        for k in known {
            let at = self.address(k.at, k.len)?;
            // SAFETY: inside the mapped image, by the check above.
            if fnv1a(unsafe { std::slice::from_raw_parts(at as *const u8, k.len) }) != k.fnv {
                return Err(format!("title+{:#x} is not the code this was written for", k.at));
            }
        }
        Ok(())
    }
}

/// Whether a count is one to say in the log: 1, 2, 4, 8, ...
fn to_say(count: u64) -> bool {
    count.is_power_of_two()
}

fn wanted(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Places the guards in the image of `size` bytes at `base`.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped; no title thread
/// runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !wanted(std::env::var("HAYT_TITLE_GUARDS").ok().as_deref()) {
        println!("title guards   left out (HAYT_TITLE_GUARDS)");
        return;
    }
    type Place = unsafe fn(Title) -> Result<(), String>;
    let guards: [(&str, Place); 12] = [
        ("load workers", loading::place_pool_phase),
        ("early constants", loading::place_early_upload),
        ("room for records", records::place_room),
        ("full record pool", records::place_full),
        ("room for objects", objects::place),
        ("interior bounds", entities::place_bounds),
        ("entity parts", entities::place_parts),
        ("vehicle positions", vehicles::place),
        ("menu pages", menus::place),
        ("save's wait", saves::place),
        ("sound lock", sound::place),
        ("renderer's pass", renderer::place),
    ];
    let count = guards.len();
    let mut placed = 0;
    for (what, place) in guards {
        // SAFETY: the caller's promise.
        match unsafe { place(Title { base, size }) } {
            Ok(()) => placed += 1,
            Err(why) => println!("title guards   {what}: left out: {why}"),
        }
    }
    println!("title guards   {placed} of {count} in place");
}

/// Nothing to guard on another host.
///
/// # Safety
/// None needed.
#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _size: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_no_leaves_them_out() {
        for on in [None, Some(""), Some("1"), Some("on")] {
            assert!(wanted(on), "{on:?}");
        }
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(!wanted(Some(off)), "{off}");
        }
    }

    #[test]
    fn other_bytes_and_a_smaller_image_are_refused() {
        let image = [1u8, 2, 3, 4];
        let title = Title { base: image.as_ptr() as usize, size: image.len() };
        let compare = |at, bytes| {
            // SAFETY: the array above.
            unsafe { title.compare(&[&Site { at, bytes }]) }
        };
        assert!(compare(1, &[2, 3, 4]).is_ok());
        assert!(compare(1, &[2, 3, 5]).unwrap_err().contains("not the code"));
        assert!(compare(2, &[3, 4, 5]).unwrap_err().contains("past the image"));
        assert!(compare(usize::MAX, &[1, 2]).unwrap_err().contains("past the image"));
        // By its hash (FNV-1a's own test value for "a", and for nothing).
        assert_eq!((fnv1a(b""), fnv1a(b"a")), (0xCBF2_9CE4_8422_2325, 0xAF63_DC4C_8601_EC8C));
        let known = |at, len, fnv| {
            // SAFETY: the array above.
            unsafe { title.compare_known(&[Known { at, len, fnv }]) }
        };
        assert!(known(1, 2, fnv1a(&[2, 3])).is_ok());
        assert!(known(1, 2, fnv1a(&[2, 4])).unwrap_err().contains("not the code"));
        assert!(known(3, 2, fnv1a(&[4, 5])).unwrap_err().contains("past the image"));
    }
}
