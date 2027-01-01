// Adapted from earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt.
//! Streamed textures moved out of nearly empty Metal heaps, so that the heaps go back (`HAYT_METAL_HEAP_COMPACT`: on by
//! hardware policy where memory is short, 24 GB and less; `0` turns it off).
//!
//! A heap is resident whole, whatever of it is used, and is given back only when nothing is in it. The title's small
//! textures live for minutes and its large ones for half of one, so every heap soon holds a few that keep it. Here the
//! handles' textures are placed in heaps of their own (the others cannot be moved), and a thread of this module empties
//! those heaps one by one: where they leave more than [`LEAST_UNUSED`] unused, the one with the least in it takes no
//! more textures, and the textures in it are moved to others that have room.
//!
//! **A move** is a change of the level set that brings no level and drops none ("Changes", [`super`]): a texture of the
//! same levels is made in another heap, the levels are copied on the card, and the handles show the new texture from the
//! drain that records the copies on. It goes the way every change goes, so what holds for those holds here:
//!
//! - The copy stands in the ops' queue behind the uploads and copies that fill the old texture, and ahead of the
//!   exchanges that make slots show the new one.
//! - The registry's entry and every slot at the handle are written again by the drain (`mipcard::drain`), on the GPU's
//!   timeline and behind the copy: what runs before sees the old texture, what runs after sees the new.
//! - The old texture is held by the queued copy, the registry, the slots and the submission that writes them again. When
//!   none does it is buried (`crate::metal::memory::bury`), and released once the GPU has run what could read it. Only
//!   then does its heap have less in it, and only an empty heap is given back.
//! - The new texture lies in a heap of the pool, and those are resident as long as they stand.
//!
//! **What is not moved**, looked at under the handles' lock at the moment of the exchange: a texture with a handle whose
//! change is open (its reads are on their way), one that an open change found in the store, one not filled whole, one
//! whose handle was released or shows another by now, and a volume. They stay where they are, and the next round looks
//! again. All users of a name move at once, and the store with them. A heap with a volume in it cannot be emptied: nothing
//! is moved out of it, and it is left alone as one without room elsewhere is.
//!
//! No new heap is made for a move, so none can add to what is resident; where no other heap has room, the heap takes
//! textures again and is left alone for [`LEFT_ALONE`].

use super::*;

/// Unused bytes in all the streamed textures' heaps before one is emptied.
const LEAST_UNUSED: u64 = 96 << 20;
/// Hundredths of a heap in use above which it is not worth emptying.
const BELOW: u64 = 80;
/// What is moved before the thread waits for the time of a frame: bytes, and textures.
const STEP: (u64, usize) = (1 << 20, 8);
#[cfg(windows)]
const FRAME: std::time::Duration = std::time::Duration::from_millis(33);
/// How long a heap that could not be emptied is not tried again.
#[cfg(windows)]
const LEFT_ALONE: std::time::Duration = std::time::Duration::from_secs(60);

/// `HAYT_METAL_HEAP_COMPACT`, with the mip handles; read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::on() && crate::switch::on("HAYT_METAL_HEAP_COMPACT"))
}

/// A texture that stands, with who holds it.
struct Standing {
    hosted: Arc<Hosted>,
    /// The store's name for it, if it is the store's.
    name: Option<Name>,
    /// The handles that showed it when it was looked at; none for a kept one.
    handles: Vec<u64>,
}

/// Every texture that handles show or that is kept. The handles' lock is held for a few hundred records at a time.
fn standing() -> Vec<Standing> {
    const AT_ONCE: usize = 512;
    let mut by: HashMap<usize, Standing> = HashMap::new();
    let mut from = 0;
    while with_mips_read(|m| {
        let Some(m) = m else { return false };
        let to = (from + AT_ONCE).min(m.slots.len());
        for (i, slot) in m.slots.iter().enumerate().take(to).skip(from) {
            let Some(r) = &slot.record else { continue };
            let Some((_, _, hosted)) = &r.shown else { continue };
            let s = by.entry(Arc::as_ptr(hosted) as usize).or_insert_with(|| Standing {
                hosted: hosted.clone(),
                name: r.shown_name,
                handles: Vec::new(),
            });
            s.handles.push(handle_of(i as u32, slot.generation));
        }
        from = to;
        to < m.slots.len()
    }) {}
    let mut all: Vec<Standing> = by.into_values().collect();
    with_mips_read(|m| {
        let Some(m) = m else { return };
        all.extend(m.store.kept.values().filter_map(|name| {
            let s = m.store.by_name.get(name)?;
            Some(Standing { hosted: s.hosted.clone(), name: Some(*name), handles: Vec::new() })
        }));
    });
    all
}

/// `new`, a texture like `s`'s, takes its place wherever it is held: its copy and the exchanges are queued. False, with
/// nothing done, where someone else holds it by now or a handle that showed it has a change open or shows another.
fn swap(m: &mut Mips, s: &Standing, new: &Arc<Hosted>) -> bool {
    let holds = |r: &Record| {
        r.loaded.is_none()
            && r.changes.is_empty()
            && r.shown_whole
            && r.shown_name == s.name
            && r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &s.hosted))
    };
    if !s.hosted.can_move() || !s.handles.iter().all(|&h| record_ref(m, h).is_ok_and(holds)) {
        return false;
    }
    match s.name {
        // Every user is one of the handles: no other handle, and no open change that found it.
        Some(name) => match m.store.by_name.get_mut(&name) {
            Some(stored) if Arc::ptr_eq(&stored.hosted, &s.hosted) && stored.users as usize == s.handles.len() => {
                stored.hosted = new.clone();
            }
            _ => return false,
        },
        None if s.handles.len() == 1 => {}
        None => return false,
    }
    let mut ops = vec![Op::Copy { from: s.hosted.clone(), into: new.clone(), pieces: new.pieces() }];
    for &h in &s.handles {
        let Ok(r) = record_in(&mut m.slots, h) else { continue };
        let Some((first, shape)) = r.shown.as_ref().map(|(first, shape, _)| (*first, shape.clone())) else { continue };
        exchange(h, r, first, shape.clone(), new.clone(), std::mem::take(&mut ops));
        r.shown = Some((first, shape, new.clone()));
    }
    // A kept one: the copy alone.
    queue(ops);
    true
}

/// Of the textures `inside` the heap being emptied, those to move; none where the heap cannot be emptied.
#[cfg(any(windows, test))]
fn to_move(inside: Vec<Standing>) -> Option<Vec<Standing>> {
    inside.iter().all(|s| s.hosted.can_move()).then_some(inside)
}

/// Heaps emptied, heaps left alone, textures moved, their bytes, textures someone changed meanwhile: since the start.
static DONE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The thread, once.
#[cfg(windows)]
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("hayt heap compact".into()).spawn(run);
        tracing::info!(on = made.is_ok(), "HAYT_METAL_HEAP_COMPACT: streamed textures in heaps of their own, nearly empty ones emptied");
    });
}

#[cfg(windows)]
fn run() {
    use std::time::{Duration, Instant};
    let mut alone = Vec::new();
    let mut said = (Instant::now(), 0);
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let Some(m) = crate::metal::metal() else { continue };
        let found = round(m, LEAST_UNUSED, &mut alone);
        let moved = DONE[2].load(Relaxed);
        if said.0.elapsed().as_secs() >= 30 && moved != said.1 {
            said = (Instant::now(), moved);
            let n = |i: usize| DONE[i].load(Relaxed);
            tracing::info!(
                "streamed textures' heaps (HAYT_METAL_HEAP_COMPACT): {} MiB, {} used; since the start {} emptied, {} left alone, {} textures moved ({} MiB), {} changed meanwhile",
                found.total >> 20, found.total_used >> 20, n(0), n(1), n(2), n(3) >> 20, n(4),
            );
        }
    }
}

/// Empties a heap, if one is worth it: what was found. `alone`: the heaps that could not be emptied, and since when.
#[cfg(windows)]
fn round(m: &crate::metal::Metal, unused: u64, alone: &mut Vec<(u64, std::time::Instant)>) -> crate::metal::bridge::HeapEmptyArgs {
    alone.retain(|(_, since)| since.elapsed() < LEFT_ALONE);
    let but: Vec<u64> = alone.iter().map(|a| a.0).collect();
    let found = m.heap_to_empty(unused, BELOW, &but);
    if found.heap != 0 {
        let emptied = empty(m);
        m.heap_reopened();
        DONE[usize::from(!emptied)].fetch_add(1, Relaxed);
        if !emptied {
            alone.push((found.heap, std::time::Instant::now()));
        }
    }
    found
}

/// Moves what lies in the heap being emptied, a little a frame. Whether nothing is left in it.
#[cfg(windows)]
fn empty(m: &crate::metal::Metal) -> bool {
    // What came between a look and its moves, and what a change held, goes in the next round.
    for _ in 0..3 {
        let mut all = standing();
        let mut inside: Vec<_> = all.iter().filter_map(|s| s.hosted.made()).collect();
        m.in_heap_to_empty(&mut inside);
        let inside: std::collections::HashSet<_> = inside.into_iter().collect();
        // The others are let go of at once: held here, one replaced meanwhile would stay on the card.
        all.retain(|s| s.hosted.made().is_some_and(|t| inside.contains(&t)));
        let Some(all) = to_move(all) else { return false };
        let mut step = (0, 0);
        for s in all {
            let Some(new) = s.hosted.moved() else { return false };
            if with_mips(|m| swap(m, &s, &new)) {
                let bytes = new.bytes().unwrap_or(0);
                step = (step.0 + bytes, step.1 + 1);
                DONE[2].fetch_add(1, Relaxed);
                DONE[3].fetch_add(bytes, Relaxed);
            } else {
                DONE[4].fetch_add(1, Relaxed);
            }
            if step.0 >= STEP.0 || step.1 >= STEP.1 {
                step = (0, 0);
                std::thread::sleep(FRAME);
            }
        }
        // The old ones go when the GPU has run what could read them.
        for _ in 0..10 {
            std::thread::sleep(3 * FRAME);
            if m.heap_left() == 0 {
                return true;
            }
        }
    }
    false
}

/// Who may move and what a move queues, with no card.
#[cfg(test)]
mod tests {
    use super::*;

    fn desc() -> [u32; 14] {
        [3, 0, 0, 0, 256, 0, 256, 1 | 9 << 16, 71, 1, 0, 0, 0, 0]
    }

    fn size() -> u64 {
        mipcard::placed_layout(&desc()).unwrap().size
    }

    /// A handle for the content `index`, its first change still open.
    fn opened(index: u32, first: u32) -> u64 {
        let content = Some(Content { path: 0x7e57_1000, index });
        hand_out(&Range { kind: Kind::InPlace, texinfo: 0x1000, class: 7, desc: desc(), first, size: size(), cpu_read: false, shifted: false, content })
    }

    fn fill(handle: u64) {
        if wants_reads(handle) {
            let at = read_into(handle, 0, size()) as usize;
            issued(handle);
            landed(destination(at, size() as usize), true);
        } else {
            issued(handle);
        }
    }

    fn of(handle: u64) -> Standing {
        standing().into_iter().find(|s| s.handles.contains(&handle)).expect("the handle shows a texture")
    }

    fn shown(handle: u64) -> Arc<Hosted> {
        with_mips(|m| record(m, handle).unwrap().shown.as_ref().unwrap().2.clone())
    }

    fn another() -> Arc<Hosted> {
        Hosted::for_handle(&mipcard::handle_shape(&mipcard::desc_key(&desc()), 0).unwrap()).unwrap()
    }

    fn try_swap(s: &Standing) -> Option<Arc<Hosted>> {
        let new = another();
        with_mips(|m| swap(m, s, &new)).then_some(new)
    }

    #[test]
    fn every_user_and_the_store_move_at_once_behind_the_copy() {
        let _queue = super::super::tests::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let a = opened(1, 0);
        fill(a);
        let b = opened(1, 0);
        fill(b);
        let old = shown(a);
        assert!(Arc::ptr_eq(&old, &shown(b)), "one texture, two users");
        // What fills the old texture still waits for its drain when the move is queued.
        let s = of(a);
        assert_eq!(s.handles.len(), 2);
        let new = try_swap(&s).expect("nothing holds it back");
        assert!(Arc::ptr_eq(&new, &shown(a)) && Arc::ptr_eq(&new, &shown(b)));
        let ops = take();
        let copy = ops.iter().position(|op| matches!(op, Op::Copy { into, .. } if Arc::ptr_eq(into, &new))).expect("a copy");
        let Op::Copy { from, pieces, .. } = &ops[copy] else { unreachable!() };
        assert!(Arc::ptr_eq(from, &old) && pieces.len() == 9 && pieces.iter().all(|&(l, s)| old.holds(l, s)));
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::Shows { hosted, .. } if Arc::ptr_eq(hosted, &new) => assert!(i > copy, "shown behind its copy"),
                Op::Shows { hosted, .. } => assert!(Arc::ptr_eq(hosted, &old) && i < copy, "the old exchanges come first"),
                #[cfg(windows)]
                Op::Upload { into, .. } => assert!(Arc::ptr_eq(into, &old) && i < copy),
                Op::Copy { .. } => assert_eq!(i, copy, "one copy for all users"),
            }
        }
        let shows = |h: u64| ops.iter().any(|op| matches!(op, Op::Shows { handle, hosted, .. } if *handle == h && Arc::ptr_eq(hosted, &new)));
        assert!(shows(a) && shows(b));
        // The queue holds the old one until its copy is recorded.
        drop(s);
        assert!(Arc::strong_count(&old) > 1);
        drop(ops);
        assert_eq!(Arc::strong_count(&old), 1, "then nothing here does");
        // The users let the new one go as they would have the old: kept, and found again.
        release(a);
        release(b);
        let c = opened(1, 0);
        assert!(!wants_reads(c), "the moved texture is the store's");
        fill(c);
        assert!(Arc::ptr_eq(&new, &shown(c)));
        release(c);
        take();
    }

    #[test]
    fn a_kept_texture_moves_and_is_found_after() {
        let _queue = super::super::tests::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let a = opened(2, 0);
        fill(a);
        let old = shown(a);
        release(a);
        take();
        let kept = || standing().into_iter().find(|s| Arc::ptr_eq(&s.hosted, &old));
        let s = kept().expect("kept");
        assert!(s.handles.is_empty());
        // Found by an open change since the look: not moved under it.
        let b = opened(2, 0);
        assert!(try_swap(&s).is_none());
        issued(b);
        release(b);
        take();
        let s = kept().expect("kept again");
        let new = try_swap(&s).expect("nobody uses it");
        assert!(matches!(&take()[..], [Op::Copy { from, into, .. }] if Arc::ptr_eq(from, &old) && Arc::ptr_eq(into, &new)));
        let c = opened(2, 0);
        fill(c);
        assert!(Arc::ptr_eq(&new, &shown(c)));
        release(c);
        take();
    }

    #[test]
    fn a_texture_in_doubt_stays_where_it_is() {
        let _queue = super::super::tests::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let refused = |s: &Standing, why: &str| {
            let queued = take().len();
            assert!(try_swap(s).is_none(), "{why}");
            assert!(take().is_empty(), "{why}: nothing is queued ({queued} before)");
        };
        let a = opened(3, 0);
        fill(a);
        let s = of(a);
        // A change is open: its reads are on their way, and it copies from what the handle shows.
        set_levels(a, 2);
        refused(&s, "an open change");
        issued(a);
        refused(&s, "it shows another now");
        // Its next look finds the new one, of the levels it kept.
        let now = of(a);
        assert_eq!(now.hosted.pieces(), (2..9).map(|l| (l, 0)).collect::<Vec<_>>());
        release(a);
        refused(&now, "a released handle");
        // An index handed out again is another handle.
        let b = opened(4, 0);
        fill(b);
        refused(&now, "another handle");
        // A user that came since the look.
        let s = of(b);
        let c = opened(4, 0);
        refused(&s, "an open change found it");
        issued(c);
        refused(&s, "a second user shows it");
        assert!(try_swap(&of(b)).is_some(), "with both known it moves");
        take();
        release(b);
        release(c);
        // Never read: not filled whole.
        let d = opened(5, 0);
        issued(d);
        refused(&of(d), "a texture with levels missing");
        release(d);
        // Moved by one look, the other look's is stale.
        let e = opened(6, 0);
        fill(e);
        let (first, second) = (of(e), of(e));
        assert!(try_swap(&first).is_some());
        take();
        refused(&second, "moved already");
        release(e);
        take();
    }

    /// A change behind a move copies from the moved texture.
    #[test]
    fn a_change_after_a_move_keeps_its_levels_from_the_new_texture() {
        let _queue = super::super::tests::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let a = opened(7, 0);
        fill(a);
        let new = try_swap(&of(a)).expect("it moves");
        take();
        set_levels(a, 2);
        issued(a);
        let reuse = std::env::var("HAYT_MIPS_REUSE").as_deref() == Ok("1");
        assert!(take().iter().any(|op| match op {
            Op::Copy { from, .. } => Arc::ptr_eq(from, &new),
            Op::Shows { hosted, .. } => reuse && Arc::ptr_eq(hosted, &new),
            #[cfg(windows)]
            _ => false,
        }));
        release(a);
        take();
    }

    /// A 64 by 64 by 64 volume, one level, BGRA8.
    fn volume() -> Arc<Hosted> {
        let mut d = desc();
        (d[0], d[4], d[6], d[7], d[8]) = (4, 64, 64, 64 | 1 << 16, 28);
        let shape = mipcard::handle_shape(&mipcard::desc_key(&d), 0).expect("the layout library knows it");
        Hosted::for_handle(&shape).unwrap()
    }

    #[test]
    fn volumes_stay() {
        assert!(!volume().can_move());
        assert!(another().can_move());
    }

    /// A heap with a volume in it cannot be given back: nothing else is moved out of it for that.
    #[test]
    fn nothing_moves_out_of_a_heap_that_cannot_be_emptied() {
        let stands = |hosted| Standing { hosted, name: None, handles: Vec::new() };
        assert!(to_move(vec![stands(another()), stands(volume()), stands(another())]).is_none());
        assert_eq!(to_move(vec![stands(another()), stands(another())]).map(|m| m.len()), Some(2));
    }
}
