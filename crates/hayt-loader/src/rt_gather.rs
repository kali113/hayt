//! The title's walk of a scene for its ray-tracing instances, in our own code (`HAYT_RT_GATHER=0` leaves the title's).
//!
//! In every frame with ray tracing the title goes through each scene's entities and makes instances and geometries of
//! them (+0x3261fd0, called once, at +0x16efab6). Here that one call leads to [`walk`]: the rules and the arithmetic are
//! `hayt-rt-gather`'s, a block of records is looked at (reads only) and then committed in the title's order, and what
//! the walk does not know itself it asks of the title's own functions, on the title's thread, with the arguments the
//! title's walk gives them. No thread of ours takes part.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The two builds. In an x86-64 Hayt (Mast) everything is Windows' x64 calling convention, all of it translated alike. In
//! an ARM64EC one (Wine) the walk is ARM64 code: the compiler makes the entry the title's call goes through and one exit
//! for every signature below, so these must be the title's to the last argument. The C and the system convention are the
//! same there. Each call of a title's function then leaves our code and comes back, which costs more than the call did
//! inside the title's code; whether the walk as a whole gains is for a measurement to say.
//!
//! All or nothing: every call of the title's walk that ours makes in its place, and what else shows that this is the
//! known build, is compared byte for byte before the one call is written.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{Ordering, fence};

use hayt_rt_gather::commit::Walk;
use hayt_rt_gather::head::head;
use hayt_rt_gather::mem::Process;
use hayt_rt_gather::walk::{Looks, look, look_block, records};

mod hand;
mod places;

use hand::{Asked, Hand};
use places::{Places, WALK_CALL};

/// Records of a block: looked at together, then committed.
const BLOCK: u32 = 64;

/// The title's functions and numbers, set before the call is written.
static PLACES: OnceLock<Places> = OnceLock::new();

thread_local! {
    /// This thread's looks, kept between walks.
    static LOOKS: RefCell<Looks> = RefCell::new(Looks::default());
}

/// In place of the title's walk of the scene at `scene`, which answers nothing.
extern "system" fn walk(scene: usize) {
    let Some(places) = PLACES.get() else { return };
    LOOKS.with(|kept| match kept.try_borrow_mut() {
        Ok(mut looks) => run(places, scene as u64, &mut looks),
        // A walk inside a walk: a title's function took up other work of its thread while it waited.
        Err(_) => run(places, scene as u64, &mut Looks::default()),
    });
}

fn run(places: &'static Places, s: u64, looks: &mut Looks) {
    // What other threads wrote before the title handed the scene to this one is seen by plain ARM64 reads too.
    fence(Ordering::SeqCst);
    // SAFETY: the walk reads and writes what the title's does, on the thread that was about to run it.
    let (m, asked, mut hand) = unsafe { (Process::new(), Asked::new(places), Hand::new(places)) };
    let world = places.world(&m);
    let seen = head(&m, &asked, &world, s);
    let last = records(&m, s);
    let mut walk = Walk::begin(&mut hand, &world, s);
    // It asks the title about every part only to fetch lines early: too dear where each question leaves our code.
    walk.composites = cfg!(target_arch = "x86_64");
    let mut from = 0u32;
    loop {
        let to = last.min(from.saturating_add(BLOCK));
        looks.clear();
        let on = look_block(&m, &asked, &world, &seen, s, from, to, looks);
        walk.block(&mut hand, &asked, &world, s, looks, |hand, record, fresh| {
            look(hand, &asked, &world, &seen, s, record, fresh)
        });
        if !on || to >= last {
            break;
        }
        from = to;
    }
    Walk::end(&mut hand, &world, s);
    // And what was written here is seen by whoever the title wakes next.
    fence(Ordering::SeqCst);
}

/// Leads the title's one call of its walk here; `size` is the image's. `rests`: no ray finds anything in this run, and
/// the title does not walk. In another build the title's code stays as it is.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize, rests: bool) {
    if rests {
        return;
    }
    if std::env::var("HAYT_RT_GATHER").is_ok_and(|v| v.trim() == "0") {
        tracing::info!("ray instances: the title gathers them itself (HAYT_RT_GATHER=0)");
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { put_in(base, size) } {
        Ok(()) => tracing::info!("ray instances: gathered by our own walk (HAYT_RT_GATHER=0 gives the title's back)"),
        Err(why) => tracing::warn!("ray instances: the title gathers them itself: {why}"),
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn put_in(base: usize, size: usize) -> Result<(), String> {
    if !hayt_rt_gather::lanes::fits() {
        return Err("this processor shows no AVX2 and FMA".into());
    }
    if size < places::END {
        return Err(format!("an image of {size:#x} bytes is not the known build"));
    }
    let is = |at: usize, code: &[u8]| {
        // SAFETY: only read inside the mapped image (`size`).
        at + code.len() <= size && unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) == code }
    };
    if let Some(at) = places::other(is) {
        return Err(format!("title+{at:#x} is not the code expected"));
    }
    // Before the call is written: a walk of ours never finds them missing.
    PLACES.set(Places::at(base)).map_err(|_| "placed already".to_owned())?;
    // SAFETY: the caller's promise; `walk` takes what the function called there takes, the scene, and answers nothing.
    unsafe { crate::detour::call_site(base + WALK_CALL.0, &WALK_CALL.1, walk as *const () as usize) }
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
