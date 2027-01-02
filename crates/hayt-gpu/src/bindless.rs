//! Views shaders reach through the resource heap itself (decision 0007,
//! "Heap-indexed views"). The title is largely bindless: its
//! shaders load descriptors at indices they take from root constants or
//! memory (`HostShader::heap`), so no draw names the views it reads. Every
//! view the title writes into a shader-visible heap gets its host view when
//! it is written (`descriptor::host`), and each heap keeps here what its
//! slots view that title memory feeds: ranges of host buffer copies, and
//! textures whose contents the title writes. A submission whose lists run
//! such shaders first brings all of them up to date (what changed since,
//! `crate::watch`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{ AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::census_fast::{Fast, Hold, Tickets, Unordered};
use crate::census_maps::{Counts, Hashing};
use crate::descriptor::View;
use crate::object::This;
use crate::shadow::Shadow;

/// What a title heap slot views that title memory feeds.
#[derive(Clone)]
pub(crate) enum Seen {
    /// `len` bytes at `address` of a buffer's host copy; unordered access.
    Buffer(Arc<Shadow>, u64, u64, bool),
    /// A title texture (resource object) whose contents the title writes.
    Texture(usize),
    /// A view left without a host view (textures the title placed itself),
    /// by kind (diagnostics: `KINDS`), with a placed texture's address and
    /// console bytes.
    Left(#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))] (usize, u64, u64)),
}

/// Kinds of views left without a host view, for the census.
#[cfg(feature = "diagnostics")]
const KINDS: [&str; 4] = ["buffer", "unordered buffer", "placed texture", "other"];

/// A heap's slots that view title memory, and the distinct buffer ranges
/// and textures among them (with how many slots view each).
pub(crate) struct Viewed {
    inner: Mutex<Inner>,
    /// mac: with `HAYT_CENSUS_FAST=1` (`crate::census_fast`): the kept
    /// answer of [`unordered_writes`] and its generation.
    fast: Option<Fast<Shadow>>,
    /// mac: with `HAYT_CENSUS_BATCH=1` (and the fast parts): a heap sync
    /// pass holds the updates of its slots ([`Pass`]).
    batch: bool,
    /// mac: with `HAYT_FLIGHTS_FOOTPRINT=fast|verify`
    /// (`crate::host::unwaited::flights`): the copies viewed for unordered
    /// access as last asked for ([`unordered_copies`]), and the generation
    /// of that set, moved under the census lock whenever a copy comes into
    /// it or leaves it ([`Inner::count`]).
    copies: Option<KeptCopies>,
}

/// mac: [`Viewed::copies`].
struct KeptCopies {
    generation: Arc<AtomicU64>,
    last: Mutex<Option<Arc<UavCopies>>>,
}

/// mac (`HAYT_FLIGHTS_FOOTPRINT=fast|verify`): the copies a census views
/// for unordered access, what [`written`] names, at one generation of that
/// set: their addresses (`Arc::as_ptr`, sorted) and their whole ranges
/// (title addresses, joined).
pub(crate) struct UavCopies {
    pub(crate) generation: u64,
    pub(crate) copies: Vec<usize>,
    pub(crate) spans: crate::flights::Spans,
}


/// mac: generations of the censuses' sets of unordered copies, none given
/// twice (a census made where another was gets another).
static COPIES_GEN: AtomicU64 = AtomicU64::new(1);

fn next_gen() -> u64 {
    COPIES_GEN.fetch_add(1, Relaxed)
}

impl Default for Viewed {
    fn default() -> Self {
        Viewed::new(crate::mac_switches::census_fast())
    }
}

impl Viewed {
    /// A census, with the fast parts (`fast`) or as before.
    pub(crate) fn new(fast: bool) -> Self {
        Viewed::with_batch(fast, fast && crate::mac_switches::census_batch())
    }

    /// A census, with the fast parts (`fast`) and passes holding updates
    /// (`batch`, only with them).
    pub(crate) fn with_batch(fast: bool, batch: bool) -> Self {
        Viewed::with_copies(fast, batch, crate::host::unwaited::flights::footprint::census_keeps())
    }

    /// mac: [`Viewed::with_batch`], keeping its unordered copies
    /// ([`unordered_copies`]) or not (`copies`).
    pub(crate) fn with_copies(fast: bool, batch: bool, copies: bool) -> Self {
        let generation = copies.then(|| Arc::new(AtomicU64::new(next_gen())));
        let mut inner = Inner::new(fast);
        inner.uav = generation.clone().map(|generation| (HashMap::new(), generation));
        Viewed {
            inner: Mutex::new(inner),
            fast: fast.then(Fast::default),
            batch: fast && batch,
            copies: generation.map(|generation| KeptCopies { generation, last: Mutex::new(None) }),
        }
    }
}

pub(crate) type Range = (usize, u64, u64, bool);

/// mac (tests, [`Viewed::census`]): each slot's entry (kind 0 a buffer
/// range as copy, start, end and unordered access, 1 a texture, 2 a view
/// left without a host view), the ranges with their slot counts, the
/// textures with theirs, the ends, the hulls and the unordered ranges.
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) slots: Vec<(u32, u8, Range)>,
    pub(crate) ranges: Vec<(Range, u32)>,
    pub(crate) textures: Vec<(usize, u32)>,
    #[allow(clippy::type_complexity)]
    pub(crate) ends: Vec<((usize, bool), Vec<(u64, u32)>, Vec<(u64, u32)>)>,
    #[allow(clippy::type_complexity)]
    pub(crate) hulls: Vec<((usize, bool), usize, u64, u64, bool, Option<u32>)>,
    pub(crate) unordered: Option<Vec<(usize, usize, usize)>>,
}

/// A merged range: copy, start, bytes, unordered access, the copy's bit in
/// the change tracker (`crate::watch::clean_bit`).
type Hull = (Arc<Shadow>, u64, u64, bool, Option<u32>);

struct Inner {
    /// These two in the form `HAYT_QUICK_SYNC` chooses (`crate::census_maps`).
    slots: HashMap<u32, Seen, Hashing>,
    ranges: Counts<Range, (u32, Arc<Shadow>)>,
    textures: BTreeMap<usize, u32>,
    /// `ranges` merged per copy and kind ([`Viewed::ranges`]), kept current
    /// as ranges come and go (each list running heap shaders asks for all
    /// of them; rebuilt whole after every change, they cost 13-27 ms a frame,
    /// run perf4).
    hulls: HashMap<(usize, bool), Hull>,
    /// Per copy and kind (unordered access): the copy, and how many ranges
    /// start and end at each offset, so that the hulls are made from the
    /// copies, not from every range (the title rewrites slots between most
    /// lists, and remerging the world's 130,000 ranges each time cost 0.15
    /// s per frame).
    ends: HashMap<(usize, bool), Ends>,
    /// mac: with `HAYT_CENSUS_FAST=1`: the unordered ranges of `ranges`
    /// alone, changed where `ranges` gains or loses one ([`Inner::count`]).
    unordered: Option<Unordered<Shadow>>,
    /// mac: with `HAYT_CENSUS_FAST=1`: per slot, the ticket of the making
    /// its entry is from ([`Inner::enter`]).
    tickets: Tickets,
    /// mac: with `HAYT_FLIGHTS_FOOTPRINT=fast|verify` ([`Viewed::copies`]):
    /// per copy with an unordered hull, its whole range (start, end); the
    /// set's generation, given anew whenever a copy comes or goes.
    uav: Option<KeptList>,
}

/// mac: [`Inner::uav`]: each copy's address and whole range, and the set's
/// generation.
type KeptList = (HashMap<usize, (u64, u64)>, Arc<AtomicU64>);

impl Inner {
    fn new(fast: bool) -> Self {
        let [quick, _] = crate::mac_switches::quick_sync(crate::shader_cache::under_wine);
        Inner {
            slots: HashMap::with_hasher(Hashing::new(quick)),
            ranges: Counts::new(quick),
            textures: BTreeMap::new(),
            hulls: HashMap::new(),
            ends: HashMap::new(),
            unordered: fast.then(Unordered::new),
            tickets: Tickets::default(),
            uav: None,
        }
    }

    /// mac ([`Inner::uav`]): the copy at `at` has an unordered hull now
    /// (`came`) or no longer has one.
    fn uav_copy(&mut self, at: usize, shadow: &Shadow, came: bool) {
        if let Some((copies, generation)) = &mut self.uav {
            if came {
                let (start, len) = shadow.range();
                copies.insert(at, (start, start + len));
            } else {
                copies.remove(&at);
            }
            generation.store(next_gen(), std::sync::atomic::Ordering::Release);
        }
    }
}

/// A copy, and the counts of its ranges' starts and ends.
type Ends = (Arc<Shadow>, BTreeMap<u64, u32>, BTreeMap<u64, u32>);

/// One more (`add`) or one fewer of `at` in `counts`.
fn tally(counts: &mut BTreeMap<u64, u32>, at: u64, add: bool) {
    let n = counts.entry(at).or_insert(0);
    *n = if add { *n + 1 } else { n.saturating_sub(1) };
    if *n == 0 {
        counts.remove(&at);
    }
}

fn same_seen(a: &Seen, b: &Seen) -> bool {
    match (a, b) {
        (Seen::Buffer(sa, aa, la, ua), Seen::Buffer(sb, ab, lb, ub)) => {
            Arc::ptr_eq(sa, sb) && aa == ab && la == lb && ua == ub
        }
        (Seen::Texture(ta), Seen::Texture(tb)) => ta == tb,
        (Seen::Left(ka), Seen::Left(kb)) => ka == kb,
        _ => false,
    }
}

impl Inner {
    /// One more (`add`) or one fewer slot views what `seen` reads. Whether
    /// the census's unordered ranges changed (mac: told only with
    /// `HAYT_CENSUS_FAST=1`; false without it).
    fn count(&mut self, seen: &Seen, add: bool) -> bool {
        let step = |n: &mut u32| if add { *n += 1 } else { *n = n.saturating_sub(1) };
        let mut unordered_changed = false;
        match seen {
            Seen::Buffer(shadow, address, len, uav) => {
                let key = (Arc::as_ptr(shadow) as usize, *address, address + len, *uav);
                let e = self.ranges.entry_or(key, || (0, shadow.clone()));
                let was = e.0;
                step(&mut e.0);
                let now = e.0;
                if now == 0 {
                    self.ranges.remove(&key);
                }
                // mac: an unordered range came or went (`crate::census_fast`).
                if (was == 0) != (now == 0)
                    && key.3
                    && let Some(unordered) = &mut self.unordered
                {
                    if now > 0 {
                        unordered.came(key, shadow);
                    } else {
                        unordered.went(&key);
                    }
                    unordered_changed = true;
                }
                // A range came or went: its copy's hull may change.
                if (was == 0) != (now == 0) {
                    let ends = self
                        .ends
                        .entry((key.0, key.3))
                        .or_insert_with(|| (shadow.clone(), BTreeMap::new(), BTreeMap::new()));
                    tally(&mut ends.1, key.1, now > 0);
                    tally(&mut ends.2, key.2, now > 0);
                    let hull = match (ends.1.keys().next(), ends.2.keys().next_back()) {
                        (Some(&from), Some(&to)) => Some((shadow.clone(), from, to - from, key.3, shadow.dirty_bit())),
                        _ => None,
                    };
                    // mac: and an unordered one came or went, its copy with
                    // it (`HAYT_FLIGHTS_FOOTPRINT`, [`Inner::uav`]).
                    match hull {
                        Some(hull) => {
                            if self.hulls.insert((key.0, key.3), hull).is_none() && key.3 {
                                self.uav_copy(key.0, shadow, true);
                            }
                        }
                        None => {
                            self.ends.remove(&(key.0, key.3));
                            if self.hulls.remove(&(key.0, key.3)).is_some() && key.3 {
                                self.uav_copy(key.0, shadow, false);
                            }
                        }
                    }
                }
            }
            Seen::Texture(r) => {
                let n = self.textures.entry(*r).or_insert(0);
                let was = *n;
                step(n);
                let now = *n;
                if now == 0 {
                    self.textures.remove(r);
                }
                // mac (`HAYT_PREP_GATHER`, `crate::prep_cut`): the heap
                // gained or lost a texture.
                if (was == 0) != (now == 0) {
                    crate::prep_cut::textures_changed();
                }
            }
            Seen::Left(_) => {}
        }
        unordered_changed
    }
}

/// One more (`add`) or one fewer slot views what `seen` reads, deferring hull
/// recomputation to `dirty_hulls` so a batch updates each shadow's hull once.
/// Takes disjoint field borrows so callers can hold `Entry` into `Inner::slots`
/// at the same time (1 hash probe per slot, 0 clones).
fn count_fields(
    ranges: &mut Counts<Range, (u32, Arc<Shadow>)>,
    textures: &mut BTreeMap<usize, u32>,
    ends_map: &mut HashMap<(usize, bool), Ends>,
    unordered: &mut Option<Unordered<Shadow>>,
    seen: &Seen,
    add: bool,
    dirty_hulls: &mut Vec<(usize, bool)>,
) -> bool {
    let step = |n: &mut u32| if add { *n += 1 } else { *n = n.saturating_sub(1) };
    let mut unordered_changed = false;
    match seen {
        Seen::Buffer(shadow, address, len, uav) => {
            let key = (Arc::as_ptr(shadow) as usize, *address, address + len, *uav);
            let e = ranges.entry_or(key, || (0, shadow.clone()));
            let was = e.0;
            step(&mut e.0);
            let now = e.0;
            if now == 0 {
                ranges.remove(&key);
            }
            if (was == 0) != (now == 0) {
                if key.3
                    && let Some(u) = unordered
                {
                    if now > 0 {
                        u.came(key, shadow);
                    } else {
                        u.went(&key);
                    }
                    unordered_changed = true;
                }
                let ends = ends_map
                    .entry((key.0, key.3))
                    .or_insert_with(|| (shadow.clone(), BTreeMap::new(), BTreeMap::new()));
                tally(&mut ends.1, key.1, now > 0);
                tally(&mut ends.2, key.2, now > 0);
                // No search under the census lock: a repeat of the last pair
                // is passed by here, the others at the end of the batch
                // (`Inner::rebuild_hulls`).
                let hk = (key.0, key.3);
                if dirty_hulls.last() != Some(&hk) {
                    dirty_hulls.push(hk);
                }
            }
        }
        Seen::Texture(r) => {
            let n = textures.entry(*r).or_insert(0);
            let was = *n;
            step(n);
            let now = *n;
            if now == 0 {
                textures.remove(r);
            }
            // mac (`HAYT_PREP_GATHER`, `crate::prep_cut`): the heap gained
            // or lost a texture.
            if (was == 0) != (now == 0) {
                crate::prep_cut::textures_changed();
            }
        }
        Seen::Left(_) => {}
    }
    unordered_changed
}

impl Inner {
    /// The hulls of the `(copy, kind)` pairs a batch touched, each once
    /// (sorted and deduplicated here: `count_fields` only drops a repeat of
    /// the pair before).
    fn rebuild_hulls(&mut self, mut dirty_hulls: Vec<(usize, bool)>) {
        dirty_hulls.sort_unstable();
        dirty_hulls.dedup();
        for hk in dirty_hulls {
            let hull = self.ends.get(&hk).and_then(|(shadow, starts, ends)| {
                let (&from, &to) = (starts.keys().next()?, ends.keys().next_back()?);
                Some((shadow.clone(), from, to - from, hk.1, shadow.dirty_bit()))
            });
            match hull {
                Some(hull) => {
                    self.hulls.insert(hk, hull);
                }
                None => {
                    self.ends.remove(&hk);
                    self.hulls.remove(&hk);
                }
            }
        }
    }

    fn enter_batch(&mut self, fast: &Fast<Shadow>, updates: &mut Vec<(u32, u64, Option<Seen>)>) {
        use std::collections::hash_map::Entry;
        let mut olds: Vec<Seen> = Vec::with_capacity(updates.len());
        let mut dirty_hulls: Vec<(usize, bool)> = Vec::new();
        let mut changed = false;

        // Pass 1: update `slots` in one hash probe each and add all new ranges
        // before subtracting old ones so moving ranges never hit zero mid-batch.
        for (index, ticket, seen) in updates.drain(..) {
            if !self.tickets.newer(index, ticket) {
                continue;
            }
            match (self.slots.entry(index), seen) {
                (Entry::Occupied(mut occ), Some(new_seen)) => {
                    if same_seen(occ.get(), &new_seen) {
                        continue;
                    }
                    changed |= count_fields(
                        &mut self.ranges,
                        &mut self.textures,
                        &mut self.ends,
                        &mut self.unordered,
                        &new_seen,
                        true,
                        &mut dirty_hulls,
                    );
                    olds.push(occ.insert(new_seen));
                }
                (Entry::Vacant(vac), Some(new_seen)) => {
                    changed |= count_fields(
                        &mut self.ranges,
                        &mut self.textures,
                        &mut self.ends,
                        &mut self.unordered,
                        &new_seen,
                        true,
                        &mut dirty_hulls,
                    );
                    vac.insert(new_seen);
                }
                (Entry::Occupied(occ), None) => {
                    olds.push(occ.remove());
                }
                (Entry::Vacant(_), None) => {}
            }
        }

        // Pass 2: subtract replaced/cleared ranges.
        for old in &olds {
            changed |= count_fields(
                &mut self.ranges,
                &mut self.textures,
                &mut self.ends,
                &mut self.unordered,
                old,
                false,
                &mut dirty_hulls,
            );
        }

        // Pass 3: rebuild `hulls` once per touched `(shadow, uav)` pair.
        self.rebuild_hulls(dirty_hulls);

        if changed {
            fast.changed();
        }
    }

    /// mac (`HAYT_CENSUS_FAST=1`): slot `index` holds `seen`, as of the
    /// making that drew `ticket`, unless a later making of the slot is in
    /// already (`crate::census_fast::Tickets`).
    fn enter(&mut self, fast: &Fast<Shadow>, index: u32, ticket: u64, seen: Option<Seen>) {
        if !self.tickets.newer(index, ticket) {
            return;
        }
        let mut changed = false;
        if let Some(old) = self.slots.remove(&index) {
            changed |= self.count(&old, false);
        }
        if let Some(seen) = seen {
            changed |= self.count(&seen, true);
            self.slots.insert(index, seen);
        }
        // Told before the census lock goes.
        if changed {
            fast.changed();
        }
    }
}

/// mac: the census updates of a heap sync pass made the quick way
/// (`crate::descriptor::host`, `sync_quick`), entered under one hold of
/// the census lock [`crate::census_fast::BATCH`] at a time instead of one
/// lock a slot (`HAYT_CENSUS_FAST=1`); without the switch each goes in
/// at once, as before. Each update carries the ticket of its slot's making,
/// so a slot made again meanwhile by another thread (entered at once, with
/// a later ticket) keeps that making's entry. Entered at the latest when
/// the batch goes: the pass's own thread reads the census after it (the
/// submission's refreshes) only once the sync has returned.
pub(crate) struct Batch<'a> {
    viewed: &'a Viewed,
    updates: Vec<(u32, u64, Option<Seen>)>,
    /// mac (`HAYT_HEAP_SYNC_FAST=1`): entered by [`Inner::enter_batch`],
    /// one probe a slot, new ranges before old ones go. Chosen by the pass
    /// that makes the batch (`descriptor::host::sync_fast`), so the workers
    /// of one pass all enter it the same way, whatever the switch reads
    /// meanwhile (`crate::ab`).
    in_place: bool,
}

impl Batch<'_> {
    /// Where the pass makes slot `index` (under its lock): what
    /// [`Viewed::set_seen`] enters, now (no switch) or with the batch.
    pub(crate) fn set_seen(&mut self, index: u32, seen: Option<Seen>) {
        match &self.viewed.fast {
            Some(fast) => self.updates.push((index, fast.ticket(), seen)),
            None => self.viewed.set_seen(index, seen),
        }
    }

    /// With no slot lock held: the updates so far, if there are a batch's.
    pub(crate) fn enter_if_full(&mut self) {
        if self.updates.len() >= crate::census_fast::BATCH {
            self.enter();
        }
    }

    /// With no slot lock held: the updates so far, under one hold of the
    /// census lock (waits counted with `HAYT_HEAP_LOCKS`, as
    /// [`Viewed::set_seen`]'s).
    pub(crate) fn enter(&mut self) {
        let Some(fast) = &self.viewed.fast else {
            return;
        };
        if self.updates.is_empty() {
            return;
        }
        let mut inner = crate::descriptor::slots::locked(&self.viewed.inner, crate::descriptor::slots::CENSUS);
        if self.in_place {
            inner.enter_batch(fast, &mut self.updates);
            return;
        }
        for (index, ticket, seen) in self.updates.drain(..) {
            inner.enter(fast, index, ticket, seen);
        }
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        self.enter();
    }
}

/// A census update as a pass holds it: the slot, its making's ticket, what
/// it views.
type Update = (u32, u64, Option<Seen>);

thread_local! {
    /// mac (`HAYT_CENSUS_BATCH=1`): the updates this thread holds for
    /// the heap sync pass it is in, if it is in one ([`Pass`]).
    static HELD: std::cell::RefCell<Option<Hold<Update>>> = const { std::cell::RefCell::new(None) };
}

/// mac: while this lives, the census updates of the slots this thread makes
/// in `viewed` through [`Viewed::set_seen`] (`HostHeap::mirror`,
/// `HostHeap::make_null`) are held ([`crate::census_fast::Hold`]) and entered
/// under one hold of the census lock [`crate::census_fast::BATCH`] at a time
/// ([`Pass::enter_if_full`]), the rest when the outermost pass goes, before
/// the pass's function returns: readers ordered after it see every slot it
/// made. Texture views still go in at once ([`forget`] must find them), and
/// so do other heaps' and other threads' updates. Without the switch (or
/// inside another pass of the thread) it holds nothing.
pub(crate) struct Pass<'a> {
    viewed: &'a Viewed,
    /// This pass installed the thread's hold (it is the outermost one).
    own: bool,
    /// mac: what it holds goes in by [`Inner::enter_batch`] ([`Batch`]'s
    /// `in_place`).
    in_place: bool,
}

impl Pass<'_> {
    /// With no slot lock held: a batch's held updates, if there are a
    /// batch's (for this census).
    pub(crate) fn enter_if_full(&self) {
        self.enter(false);
    }

    fn enter(&self, all: bool) {
        let Some(fast) = &self.viewed.fast else {
            return;
        };
        let owner = std::ptr::from_ref(self.viewed) as usize;
        let updates = HELD.with(|h| match h.borrow_mut().as_mut() {
            Some(hold) if hold.is_for(owner) => hold.take(all),
            _ => Vec::new(),
        });
        if updates.is_empty() {
            return;
        }
        let n = updates.len();
        let mut inner = crate::descriptor::slots::locked(&self.viewed.inner, crate::descriptor::slots::CENSUS);
        if self.in_place {
            let mut updates = updates;
            inner.enter_batch(fast, &mut updates);
        } else {
            for (index, ticket, seen) in updates {
                inner.enter(fast, index, ticket, seen);
            }
        }
        drop(inner);
        crate::census_fast::entered(n);
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if self.own {
            self.enter(true);
            HELD.with(|h| *h.borrow_mut() = None);
        }
    }
}

impl Viewed {
    /// mac: a heap sync pass over this census's heap ([`Pass`]).
    pub(crate) fn pass(&self) -> Pass<'_> {
        self.pass_as(false)
    }


    fn pass_as(&self, in_place: bool) -> Pass<'_> {
        let owner = std::ptr::from_ref(self) as usize;
        let own = self.batch
            && HELD.with(|h| {
                let mut h = h.borrow_mut();
                let free = h.is_none();
                if free {
                    *h = Some(Hold::new(owner));
                }
                free
            });
        Pass { viewed: self, own, in_place }
    }

    /// mac: `seen` for slot `index`, made with `ticket`, held for the pass
    /// this thread is in over this census; given back if it is not in one,
    /// or if it is a texture view.
    fn hold(&self, index: u32, ticket: u64, seen: Option<Seen>) -> Result<(), Option<Seen>> {
        if !self.batch {
            return Err(seen);
        }
        let owner = std::ptr::from_ref(self) as usize;
        HELD.with(|h| match h.borrow_mut().as_mut() {
            Some(hold) if !matches!(seen, Some(Seen::Texture(_))) => {
                hold.hold(owner, (index, ticket, seen)).map_err(|(_, _, seen)| seen)
            }
            Some(_) => {
                crate::census_fast::at_once();
                Err(seen)
            }
            None => Err(seen),
        })
    }

    /// Title slot `index` now holds `view` (none: no view), made on the
    /// host (`made`) or left without a host view.
    pub(crate) fn set(&self, index: u32, view: Option<&View>, made: bool) {
        let seen = view.and_then(|v| if made { seen(v) } else { Some(Seen::Left(left_kind(v))) });
        self.set_seen(index, seen);
    }

    /// [`Viewed::set`] with what the slot's view reads already worked out
    /// (`crate::descriptor::host`, "quick").
    pub(crate) fn set_seen(&self, index: u32, seen: Option<Seen>) {
        // mac: with `HAYT_CENSUS_FAST=1` in the order of the slot's
        // makings, by a ticket drawn here (callers hold the slot's lock), as
        // a heap sync's batch enters them ([`Batch`]).
        if let Some(fast) = &self.fast {
            let ticket = fast.ticket();
            // mac: held for the heap sync pass this thread is in
            // (`HAYT_CENSUS_BATCH=1`, [`Pass`]).
            let Err(seen) = self.hold(index, ticket, seen) else {
                return;
            };
            let mut inner = crate::descriptor::slots::locked(&self.inner, crate::descriptor::slots::CENSUS);
            inner.enter(fast, index, ticket, seen);
            return;
        }
        // mac: a wait for it is counted with `HAYT_HEAP_LOCKS`.
        let mut inner = crate::descriptor::slots::locked(&self.inner, crate::descriptor::slots::CENSUS);
        if let Some(old) = inner.slots.remove(&index) {
            inner.count(&old, false);
        }
        if let Some(seen) = seen {
            inner.count(&seen, true);
            inner.slots.insert(index, seen);
        }
    }

    /// mac: census updates entered together (`HAYT_CENSUS_FAST=1`).
    pub(crate) fn batch(&self) -> Batch<'_> {
        Batch { viewed: self, updates: Vec::new(), in_place: false }
    }


    /// The range slot `index` views of a buffer copy (the copy, the title
    /// address, the bytes, unordered access), if it views one (tests).
    #[cfg(test)]
    pub(crate) fn range_at(&self, index: u32) -> Option<Range> {
        match self.inner.lock().unwrap_or_else(|e| e.into_inner()).slots.get(&index) {
            Some(Seen::Buffer(shadow, address, len, uav)) => Some((Arc::as_ptr(shadow) as usize, *address, *len, *uav)),
            _ => None,
        }
    }


    /// The buffer ranges views reach, merged per host copy and kind
    /// (shader resource, unordered access): copy, start, bytes.
    #[cfg(any(test, feature = "diagnostics"))]
    fn ranges(&self) -> Vec<Hull> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).hulls.values().cloned().collect()
    }


}

impl Seen {
    /// What [`seen`] finds for a made shader view of `len` bytes (not none)
    /// at title address `address`, whose host copy is `shadow`.
    pub(crate) fn shader_buffer(shadow: Arc<Shadow>, address: u64, len: u64) -> Self {
        let len = len.min(shadow.left(address));
        Seen::Buffer(shadow, address, len, false)
    }
}

/// What a made view reads that title memory feeds.
fn seen(view: &View) -> Option<Seen> {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    if let View::Shader(resource, _) = view
        && let Some(texture) = crate::resource::made_copy(*resource as This)
    {
        return texture.title_written().then_some(Seen::Texture(*resource));
    }
    // The copy the host view reads.
    let (shadow, address, len) = match *view {
        View::Constant(address, size) => {
            let len = u64::from(size);
            ((len > 0).then(|| crate::shadow::find(address, len)).flatten()?, address, len)
        }
        _ => crate::descriptor::host::view_copy(view)?,
    };
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    if len == 0 {
        return None;
    }
    let len = len.min(shadow.left(address));
    // mac: `HAYT_ALIAS_PHYSICAL=verify`: the view `=gpu` would put in
    // the slot when it is made.
    if crate::alias_physical::verifying() {
        let layout = match *view {
            View::Constant(address, size) => Some((address, u64::from(size), 4)),
            _ => crate::descriptor::host::view_layout(view),
        };
        if let Some((address, len, element)) = layout {
            let bind = if uav { crate::alias_verify::Bind::SlotUav } else { crate::alias_verify::Bind::Slot };
            crate::alias_verify::table(bind, address, len, element);
        }
    }
    Some(Seen::Buffer(shadow, address, len, uav))
}

fn left_kind(view: &View) -> (usize, u64, u64) {
    match view {
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (2, address, crate::resource::placed_size(resource).unwrap_or(0))
        }
        View::Unordered(..) | View::Placed(true, ..) => (1, 0, 0),
        View::Shader(..) | View::Placed(false, ..) | View::Constant(..) => (0, 0, 0),
        _ => (3, 0, 0),
    }
}

























/// The buffer range (title address, bytes) of the view currently in
/// `index`, changed or not (diagnostics: what a table draw reads there).
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_range(viewed: &Viewed, index: u32) -> Option<(usize, usize)> {
    let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    match inner.slots.get(&index) {
        Some(Seen::Buffer(_, address, len, _)) => Some((*address as usize, *len as usize)),
        _ => None,
    }
}









#[cfg(feature = "diagnostics")]
static UPLOADED: AtomicU64 = AtomicU64::new(0);





/// Every view heap's registry.
static HEAPS: Mutex<Vec<std::sync::Weak<Viewed>>> = Mutex::new(Vec::new());


/// The title released `resource`: slots viewing it as a texture view
/// nothing to upload any more (its memory may be gone).
pub(crate) fn forget(resource: usize) {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.textures.remove(&resource).is_some() {
            inner.slots.retain(|_, seen| !matches!(seen, Seen::Texture(r) if *r == resource));
            // mac (`HAYT_PREP_GATHER`, `crate::prep_cut`).
            crate::prep_cut::textures_changed();
        }
    }
}

/// Logs, per frame over `frames`, the heap-indexed draws, and what the
/// view heaps' slots view (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [draws, writes] = [0, 1].map(|i| HEAP_DRAWS[i].swap(0, Relaxed) as f64 / frames);
    let uploaded = UPLOADED.swap(0, Relaxed) as f64 / frames;
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut left = [0u32; KINDS.len()];
        let (mut buffers, mut textures) = (0u32, 0u32);
        // Placed textures left null: the largest at each address.
        let mut placed = HashMap::new();
        for seen in inner.slots.values() {
            match seen {
                Seen::Buffer(..) => buffers += 1,
                Seen::Texture(_) => textures += 1,
                Seen::Left((k, address, bytes)) => {
                    left[*k] += 1;
                    if *k == 2 {
                        let b = placed.entry(*address).or_insert(0u64);
                        *b = (*b).max(*bytes);
                    }
                }
            }
        }
        let placed_mb = placed.values().sum::<u64>() as f64 / 1e6;
        let bytes: u64 = inner.ranges.keys().map(|&(_, a, b, _)| b - a).sum();
        drop(inner);
        let hulls = viewed.ranges();
        let uav_hulls: u64 = hulls.iter().filter(|r| r.3).map(|r| r.2).sum();
        let all_hulls: u64 = hulls.iter().map(|r| r.2).sum();
        let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        let copies = {
            let mut c: Vec<usize> = inner.ranges.keys().map(|k| k.0).collect();
            // The ranges come in order only from the B-tree form.
            c.sort_unstable();
            c.dedup();
            c.len()
        };
        let left: Vec<String> = KINDS.iter().zip(left).map(|(k, n)| format!("{k} {n}")).collect();
        let all = crate::shadow::all();
        let all_bytes: u64 = all.iter().map(|s| s.range().1).sum();
        tracing::info!(
            "heap views: {draws:.0} draws/frame index the heap ({writes:.0} writing through it), \
             {uploaded:.0} textures uploaded/frame; slots: {buffers} buffer views ({} ranges, \
             {:.1} MB, {copies} copies), {textures} title-written textures ({} distinct); \
             left null: {} (placed textures at {} addresses, {placed_mb:.0} MB); \
             host copies of title memory: {} ({:.1} MB); hulls {:.1} MB, unordered {:.1} MB",
            inner.ranges.len(),
            bytes as f64 / 1e6,
            inner.textures.len(),
            left.join(", "),
            placed.len(),
            all.len(),
            all_bytes as f64 / 1e6,
            all_hulls as f64 / 1e6,
            uav_hulls as f64 / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    /// Reads slots 0 (raw buffer) and 2 (texture) of the heap and writes
    /// slot 1 (raw unordered buffer): through a table over the heap's
    /// start, the same slots a shader indexing the heap reads.
    const SOURCE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
Texture2D<float4> tex : register(t1);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint texel = (uint)round(tex.Load(int3(id.x % 4, 0, 0)).x * 255.0);
    dst.Store(id.x * 4, src.Load(id.x * 4) + texel);
}
"#;


    /// A title resource from a description in the console's layout (56
    /// bytes: dimension, alignment, width, height, depth and mips, format,
    /// samples, layout, flags).
    fn resource(dimension: u32, width: u64, height: u32, format: u32, layout: u32) -> This {
        let desc: [u32; 14] = [
            dimension, 0, 0, 0, width as u32, (width >> 32) as u32, height, 1 | 1 << 16, format, 1, 0,
            layout, 0, 0,
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made: HRESULT = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    /// A title resource at `address` (title memory of its own), as the
    /// title places buffers and textures in its heaps.
    fn resource_at(address: usize, dimension: u32, width: u64, height: u32, format: u32, layout: u32) -> This {
        let desc: [u32; 14] = [
            dimension, 0, 0, 0, width as u32, (width >> 32) as u32, height, 1 | 1 << 16, format, 1, 0,
            layout, 0, 0,
        ];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    const LINEAR: u32 = 0x100;

    /// A copy's hull is its live ranges' first start to last end, kept as
    /// slots come and go; a copy no slot views any more has none.
    #[test]
    fn hulls_follow_the_ranges() {
        let memory = vec![0u8; 0x1000];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let Some(copy) = crate::shadow::find(at, 0x1000) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        let viewed = Viewed::default();
        let set = |slot: u32, range: Option<(u64, u64)>| {
            let mut inner = viewed.inner.lock().unwrap();
            if let Some(old) = inner.slots.remove(&slot) {
                inner.count(&old, false);
            }
            if let Some((from, len)) = range {
                let seen = Seen::Buffer(copy.clone(), at + from, len, false);
                inner.count(&seen, true);
                inner.slots.insert(slot, seen);
            }
        };
        let hull = || viewed.ranges().iter().map(|h| (h.1 - at, h.2)).collect::<Vec<_>>();
        set(0, Some((0x100, 0x100)));
        set(1, Some((0x800, 0x200)));
        set(2, Some((0x100, 0x100)));
        assert_eq!(hull(), [(0x100, 0x900)]);
        set(1, None);
        assert_eq!(hull(), [(0x100, 0x100)], "the far range gone");
        set(0, None);
        assert_eq!(hull(), [(0x100, 0x100)], "one slot still views it");
        set(2, None);
        assert!(hull().is_empty());
        crate::shadow::unregister(at as usize, at);
    }

    /// Three host copies of test memory, registered (none: no host GPU
    /// here), and what unregisters them.
    fn three_copies(memory: &[u8]) -> (Option<Vec<Arc<Shadow>>>, impl Fn() + use<>) {
        let at = memory.as_ptr() as u64;
        for k in 0..3u64 {
            crate::shadow::register((at + 0x1000 * k) as usize, at + 0x1000 * k, 0x1000);
        }
        let release = move || {
            for k in 0..3u64 {
                crate::shadow::unregister((at + 0x1000 * k) as usize, at + 0x1000 * k);
            }
        };
        let copies: Option<Vec<_>> = (0..3u64).map(|k| crate::shadow::find(at + 0x1000 * k, 0x1000)).collect();
        (copies, release)
    }

    /// A census's answers as plain numbers, sorted: the ranges unordered
    /// views write, the hulls, each of `slots` slots' range.
    type Plain = (Vec<(usize, usize, usize)>, Vec<(usize, u64, u64, bool)>, Vec<Option<Range>>);

    fn plain(writes: &[(Arc<Shadow>, usize, usize)], viewed: &Viewed, slots: u32) -> Plain {
        let mut w: Vec<_> = writes.iter().map(|(s, a, l)| (Arc::as_ptr(s) as usize, *a, *l)).collect();
        w.sort_unstable();
        let mut h: Vec<_> = viewed.ranges().iter().map(|h| (Arc::as_ptr(&h.0) as usize, h.1, h.2, h.3)).collect();
        h.sort_unstable();
        (w, h, (0..slots).map(|s| viewed.range_at(s)).collect())
    }





    /// mac (`HAYT_CENSUS_BATCH`): what a slot's census entry is: a buffer
    /// range, a texture, a view left without a host view, or none.
    fn entry(viewed: &Viewed, index: u32) -> Option<(u8, Option<Range>)> {
        let kind = match viewed.inner.lock().unwrap().slots.get(&index)? {
            Seen::Buffer(..) => 0,
            Seen::Texture(_) => 1,
            Seen::Left(_) => 2,
        };
        Some((kind, viewed.range_at(index)))
    }




    const PAGE_BYTES: usize = crate::watch::PAGE;


}
