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
//! - Tasks: none ended at once while any part of the title still walks them
//!   ([`tasks`]).
//! - Spawns: a place of the ambient pool seen only once it is filled in, and
//!   the world cleared only after the spawner ran ([`spawns`]).
//! - Jobs: a place for a job when the title's pool has none ([`jobs`]).
//! - Collisions: a pair whose object was removed meanwhile ([`collisions`]).
//! - Legs: a ped whose physics bound is gone ([`legs`]).
//! - Scripts: what they left behind at a session's end ([`scripts`]).
//! - Races: a request emptied while it is worked on, a shader freed while a
//!   frame draws with it, and a job's list that went on after its end
//!   ([`races`]).
//! - Record sets: one that would outgrow its 16-bit size ([`record_sets`]).
//! - Frame pools: none asked for memory before it is made; this one is part of
//!   the frame allocator's detour (`spin_fixes`), and needs `HAYT_SPIN_FIXES`.
//! - Wheels: ground let go while the wheels are seen to ([`wheel_ground`]).
//! - Junctions: one let go while a vehicle drives to it ([`junctions`]).
//! - Wheel contacts: let go of once, by whichever thread is first
//!   ([`wheel_contacts`]).
//! - Children: one of an entity's that is gone ([`child_entities`]).
//! - Models: the check of the handle that means none ([`model_check`]).
//! - Element pool: a full one answers null ([`element_pool`]).
//! - Kinds: an id none of the tables knows ([`kind_lookup`]).
//! - Frame contexts: none free for a moment ([`frame_batch`]).
//! - Breaking apart: an attachment whose bone is gone stays ([`skeleton_lookup`]).
//! - Colliders: tables made anew before they name freed memory
//!   ([`collider_tables`]).
//! - Lamps: no two draw their shadows into one map ([`lamp_maps`]).
//! - View corners: worked out in double precision ([`view_corners`]).
//! - Paths: a link's region number is tested on both ways ([`path_regions`]).
//! - Graphics reset: done only where it was made ready ([`reset_order`]).
//! - Sound effects: clears on their way counted, and nothing filled or tuned
//!   meanwhile ([`mixer_clears`]).
//! - Frame rate: what the title counts by frames, or rounds per frame, goes by
//!   the time that passed when frames are shorter than its own 1/30 s: the
//!   millisecond timers ([`timer_rest`]), ropes ([`rope_step`]), shallow water
//!   ([`water_step`]) and the wait of a photo for its flash ([`photo_flash`]).
//!
//! Each compares every byte it relies on, or its hash, before it writes any, is placed or
//! left out on its own, and leaves another build as it is. On by default;
//! `HAYT_TITLE_GUARDS=0` leaves all of them out.

mod asm;
mod child_entities;
mod collider_tables;
mod collisions;
mod element_pool;
mod entities;
mod frame_batch;
mod jobs;
mod junctions;
mod kind_lookup;
mod lamp_maps;
mod legs;
mod loading;
mod menus;
mod mixer_clears;
mod model_check;
mod objects;
mod path_regions;
mod photo_flash;
mod races;
mod record_sets;
mod records;
mod renderer;
mod reset_order;
mod rope_step;
mod saves;
mod scripts;
mod skeleton_lookup;
mod sound;
mod spawns;
mod tasks;
#[cfg(all(test, windows))]
pub(crate) mod testing;
mod timer_rest;
mod vehicles;
mod view_corners;
mod water_step;
mod wheel_contacts;
mod wheel_ground;

/// A frame shorter than this is one of a rate above the title's 30 a second,
/// and only such a frame is changed. The room above 1/30 s is for a limited
/// frame rate, whose frames are never quite even.
const SHORT_FRAME: f32 = 1.0 / 31.0;

/// Code of the title: its offset in the image, and its bytes there.
#[derive(Clone, Copy)]
pub(crate) struct Site {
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

/// As [`Known`], by the first eight bytes of its BLAKE3.
#[derive(Clone, Copy)]
struct Print {
    at: usize,
    len: usize,
    blake3: u64,
}

const fn print(at: usize, len: usize, blake3: u64) -> Print {
    Print { at, len, blake3 }
}

fn blake3_start(bytes: &[u8]) -> u64 {
    let hash = blake3::hash(bytes);
    u64::from_be_bytes(hash.as_bytes()[..8].try_into().expect("eight bytes"))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &b| (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3))
}

/// Where the title is mapped.
#[derive(Clone, Copy)]
pub(crate) struct Title {
    pub(crate) base: usize,
    pub(crate) size: usize,
}

impl Title {
    /// The address of `len` bytes at offset `at`, if the image has them.
    pub(crate) fn address(self, at: usize, len: usize) -> Result<usize, String> {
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

    /// [`Title::compare`] for code known by the start of its BLAKE3.
    ///
    /// # Safety
    /// As [`Title::compare`].
    unsafe fn compare_prints(self, prints: &[Print]) -> Result<(), String> {
        for p in prints {
            let at = self.address(p.at, p.len)?;
            // SAFETY: inside the mapped image, by the check above.
            if blake3_start(unsafe { std::slice::from_raw_parts(at as *const u8, p.len) }) != p.blake3 {
                return Err(format!("title+{:#x} is not the code this was written for", p.at));
            }
        }
        Ok(())
    }

    /// Several changes that are only right together: after an error the code
    /// is as it was.
    ///
    /// # Safety
    /// As [`install`], and `edit` only makes changes the title can run with
    /// once all of them are made.
    #[cfg(windows)]
    unsafe fn together(self, edit: impl FnOnce(&mut Edits) -> Result<(), String>) -> Result<(), String> {
        let mut edits = Edits { title: self, before: Vec::new() };
        edit(&mut edits).inspect_err(|_| {
            for (at, was) in edits.before.iter().rev() {
                // SAFETY: the bytes that were there, over what was put there.
                unsafe {
                    let now = std::slice::from_raw_parts(*at as *const u8, was.len()).to_vec();
                    let _ = hayt_loader::patch(*at, &now, was);
                }
            }
        })
    }
}

/// The changes made so far of a [`Title::together`]. Each names code by its
/// offset and length; the caller compared it before.
#[cfg(windows)]
struct Edits {
    title: Title,
    before: Vec<(usize, Vec<u8>)>,
}

#[cfg(windows)]
impl Edits {
    fn make(
        &mut self,
        at: usize,
        len: usize,
        write: impl FnOnce(usize, &[u8]) -> Result<(), hayt_loader::DetourError>,
    ) -> Result<(), String> {
        let address = self.title.address(at, len)?;
        // SAFETY: inside the mapped image.
        let was = unsafe { std::slice::from_raw_parts(address as *const u8, len) }.to_vec();
        write(address, &was).map_err(|e| format!("title+{at:#x}: {e}"))?;
        self.before.push((address, was));
        Ok(())
    }

    /// `new` over the code at `at`.
    ///
    /// # Safety
    /// As [`hayt_loader::patch`].
    unsafe fn patch(&mut self, at: usize, new: &[u8]) -> Result<(), String> {
        // SAFETY: by contract.
        self.make(at, new.len(), |address, was| unsafe { hayt_loader::patch(address, was, new) })
    }

    /// A jump to `stub` over the `len` bytes at `at`.
    ///
    /// # Safety
    /// As [`hayt_loader::jump_stub`].
    unsafe fn jump(&mut self, at: usize, len: usize, stub: &[u8]) -> Result<(), String> {
        // SAFETY: by contract.
        self.make(at, len, |address, was| unsafe { hayt_loader::jump_stub(address, was, stub) })
    }

    /// The call at `at` made one of `hook`.
    ///
    /// # Safety
    /// As [`hayt_loader::call_site`].
    unsafe fn call(&mut self, at: usize, hook: usize) -> Result<(), String> {
        self.make(at, 5, |address, was| {
            let was = was.try_into().expect("five bytes");
            // SAFETY: by contract.
            unsafe { hayt_loader::call_site(address, was, hook) }
        })
    }

    /// `hook` in place of the function that starts with the `len` bytes at
    /// `at`, or of the jump there to a function that ends this one.
    ///
    /// # Safety
    /// As [`hayt_loader::replace`].
    unsafe fn replace(&mut self, at: usize, len: usize, hook: usize) -> Result<(), String> {
        // SAFETY: by contract.
        self.make(at, len, |address, was| unsafe { hayt_loader::replace(address, was, hook) })
    }
}

/// Whether a count is one to say in the log: 1, 2, 4, 8, ...
fn to_say(count: u64) -> bool {
    count.is_power_of_two()
}

pub(crate) fn wanted(value: Option<&str>) -> bool {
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
    let guards: [(&str, Place); 41] = [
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
        ("ending tasks", tasks::place),
        ("ambient spawns", spawns::place),
        ("full job pool", jobs::place),
        ("collision pairs", collisions::place),
        ("leg bounds", legs::place),
        ("script shutdown", scripts::place),
        ("record sets", record_sets::place),
        ("emptied requests", races::place_requests),
        ("shader in use", races::place_shader),
        ("queue lists", races::place_queues),
        ("wheel's ground", wheel_ground::place),
        ("junction entrances", junctions::place),
        ("wheel contacts", wheel_contacts::place),
        ("child entities", child_entities::place),
        ("model check", model_check::place),
        ("element pool", element_pool::place),
        ("unknown ids", kind_lookup::place),
        ("frame contexts", frame_batch::place),
        ("bone lookup", skeleton_lookup::place),
        ("collider tables", collider_tables::place),
        ("lamp maps", lamp_maps::place),
        ("view corners", view_corners::place),
        ("path regions", path_regions::place),
        ("reset order", reset_order::place),
        ("mixer clears", mixer_clears::place),
        ("millisecond timers", timer_rest::place),
        ("rope step", rope_step::place),
        ("water step", water_step::place),
        ("photo flash", photo_flash::place),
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
        // BLAKE3's own test value for nothing.
        assert_eq!(blake3_start(b""), 0xAF13_49B9_F5F9_A1A6);
        let printed = |at, len, blake3| {
            // SAFETY: the array above.
            unsafe { title.compare_prints(&[print(at, len, blake3)]) }
        };
        assert!(printed(1, 2, blake3_start(&[2, 3])).is_ok());
        assert!(printed(1, 2, blake3_start(&[2, 4])).unwrap_err().contains("not the code"));
        assert!(printed(3, 2, blake3_start(&[4, 5])).unwrap_err().contains("past the image"));
    }

    #[cfg(windows)]
    #[test]
    fn changes_made_together_are_undone_together() {
        let image = testing::Image::new(&[]);
        let code = [0x90u8, 0x90, 0x90, 0x90, 0xE8, 1, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90];
        image.write(0x1000, &code);
        let read = || {
            // SAFETY: written above.
            unsafe { std::slice::from_raw_parts((image.base + 0x1000) as *const u8, code.len()) }.to_vec()
        };
        let all = |fail: bool| {
            // SAFETY: the code of the test's own image, which nothing runs.
            unsafe {
                image.title().together(|edits| {
                    edits.patch(0x1000, &[1, 2])?;
                    edits.call(0x1004, image.base)?;
                    edits.jump(0x1009, 5, &[0xC3])?;
                    edits.patch(0x1000, &[3])?;
                    if fail { Err("no".into()) } else { Ok(()) }
                })
            }
        };
        assert_eq!(all(true).unwrap_err(), "no");
        assert_eq!(read(), code);
        all(false).unwrap();
        assert_eq!((read()[..2].to_vec(), read()[4], read()[9]), (vec![3, 2], 0xE8, 0xE9));
    }
}
