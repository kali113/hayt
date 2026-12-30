//! `HAYT_METAL_MERGE_DRAWS`: neighbouring mesh draws of a render pass that differ only in their
//! user data run as one. Apple GPU families 7 and 8 (M1, M2) have no mesh stage in their GPU, and
//! each mesh draw costs them a fixed time whatever is in it. Adapted from earlier
//! GPL-3.0-or-later projects (see NOTICE).
//!
//! The merged draw runs the mesh program's second form (`hayt_shader::emit::Options::mesh_run`),
//! whose thread groups find their draw in the run's table. The run's draws are recorded one by one
//! as ever; when the pass ends, the commands of each run are taken out of the stream and the
//! merged draw stands in their place ([`Edits`]).
//!
//! **Order.** Metal does not promise in which order the thread groups of one mesh draw reach the
//! pixels, so only draws whose order cannot show are merged ([`order_free`]): no colour target, no
//! stencil, and a depth test that keeps the nearest (or the farthest) of all, whichever comes
//! first; programs that write memory or views, and passes that count samples, are left alone. A
//! run is of draws that follow each other with nothing between them, so nothing moves across a
//! state change, a barrier or another draw.
//!
//! This module decides and lays out; it is plain, so its tests run everywhere.

use std::ops::Range;

use hayt_shader::emit::{RUN_DIRECT, RUN_FIRST, RUN_GROUPS, RUN_GROUPS_MOST, RUN_MOST, RUN_SOURCE, RUN_USER};

/// The fewest draws that are merged: a run costs a compute dispatch, two changes of pipeline and
/// a table.
pub(crate) const LEAST: usize = 4;
/// The bytes the indirect records of one run may lie apart at most: they are read through one
/// view.
const RECORDS_SPAN: u64 = 1 << 16;
/// The bytes of an indirect mesh record that are read.
pub(crate) const RECORD: u64 = 12;

/// Whether the switch is on (`HardwarePolicy` sets it on Apple GPU families 7 and 8).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_MERGE_DRAWS"))
}

/// `HAYT_METAL_MESH_N00`, as the library reads it for the list's clamp (off when it is not set): a
/// mesh draw that is merged or run as compute counts its record's groups as the mesh route does.
pub(crate) fn n00() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_METAL_MESH_N00").is_ok_and(|v| v.trim().parse::<i32>().unwrap_or(0) != 0))
}

/// Whether draws of a pipeline give the same picture in any order. `colors`: its target formats
/// (0: none); `compare`: its `MTLCompareFunction`; `stencil`: whether it tests or writes stencil.
pub(crate) fn order_free(colors: &[u64; 8], alpha_to_coverage: bool, compare: u64, stencil: bool) -> bool {
    // Less, less or equal, greater, greater or equal: what is kept is the least (the most) depth.
    // Equal, not equal and always keep what came last or first.
    colors.iter().all(|&f| f == 0) && !alpha_to_coverage && !stencil && matches!(compare, 1 | 3 | 4 | 6)
}

/// Where a mesh draw's group count is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Groups {
    /// A direct draw of this many in x (y and z are 1).
    Direct(u32),
    /// The title's indirect record at this address.
    Record(u64),
}

/// A stage's root arguments as a draw binds them, with their fix-ups.
#[derive(Clone, Copy)]
pub(crate) struct Args<'a, F> {
    pub(crate) bytes: &'a [u8],
    pub(crate) fixes: &'a [F],
}

/// One mesh draw as it was recorded.
pub(crate) struct Draw<'a, K, F> {
    /// Everything else that has to be the same: its pipeline, its heaps.
    pub(crate) key: K,
    /// Its words in the stream: its arguments' commands and the draw.
    pub(crate) words: Range<usize>,
    /// The mesh stage's arguments; the first `user` bytes are its user data.
    pub(crate) mesh: Args<'a, F>,
    pub(crate) user: usize,
    pub(crate) pixel: Option<Args<'a, F>>,
    pub(crate) groups: Groups,
}

/// Neighbouring draws that may run as one.
pub(crate) struct Run<K, F> {
    pub(crate) key: K,
    pub(crate) words: Range<usize>,
    /// The first draw's mesh arguments behind its user data, and the pixel stage's.
    rest: Vec<u8>,
    fixes: Vec<F>,
    pub(crate) pixel: Option<(Vec<u8>, Vec<F>)>,
    /// Each draw's user data, `user` bytes a draw.
    user: usize,
    users: Vec<u8>,
    groups: Vec<Groups>,
    /// The groups of its direct draws, and the first and last address of its records.
    direct: u32,
    records: Option<(u64, u64)>,
    /// The merged draw's own mesh arguments, once they are made.
    pub(crate) args: Option<(Vec<u8>, Vec<F>)>,
}

impl<K: Copy + PartialEq, F: Copy + PartialEq> Run<K, F> {
    fn new(d: &Draw<'_, K, F>) -> Option<Self> {
        if d.user > d.mesh.bytes.len() || !d.user.is_multiple_of(4) {
            return None;
        }
        let mut run = Run {
            key: d.key,
            words: d.words.clone(),
            rest: d.mesh.bytes[d.user..].to_vec(),
            fixes: d.mesh.fixes.to_vec(),
            pixel: d.pixel.map(|p| (p.bytes.to_vec(), p.fixes.to_vec())),
            user: d.user,
            users: Vec::new(),
            groups: Vec::new(),
            direct: 0,
            records: None,
            args: None,
        };
        run.count(d).then_some(run)
    }

    /// Takes `d`'s groups and user data in, if the merged draw can hold them.
    fn count(&mut self, d: &Draw<'_, K, F>) -> bool {
        if self.groups.len() >= RUN_MOST as usize {
            return false;
        }
        match d.groups {
            Groups::Direct(n) => {
                if n > RUN_GROUPS_MOST - self.direct {
                    return false;
                }
                self.direct += n;
            }
            Groups::Record(at) => {
                let (low, high) = self.records.map_or((at, at), |(low, high)| (low.min(at), high.max(at)));
                if at % 4 != 0 || high - low > RECORDS_SPAN - RECORD {
                    return false;
                }
                self.records = Some((low, high));
            }
        }
        self.groups.push(d.groups);
        self.users.extend_from_slice(&d.mesh.bytes[..d.user]);
        true
    }

    /// Whether `d` follows the run's last draw with nothing between, and differs from it in its
    /// user data at most.
    fn takes(&self, d: &Draw<'_, K, F>) -> bool {
        self.key == d.key
            && self.words.end == d.words.start
            && self.user == d.user
            && d.mesh.bytes.get(d.user..) == Some(&self.rest[..])
            && d.mesh.fixes == self.fixes
            && match (&self.pixel, d.pixel) {
                (Some((bytes, fixes)), Some(p)) => p.bytes == bytes && p.fixes == fixes,
                (None, None) => true,
                _ => false,
            }
    }

    pub(crate) fn len(&self) -> usize {
        self.groups.len()
    }

    /// The first record's address and the bytes from there that hold all of them; none for a run
    /// of direct draws, whose table needs no sum.
    pub(crate) fn records(&self) -> Option<(u64, u64)> {
        self.records.map(|(low, high)| (low, high - low + RECORD))
    }

    /// The run's table (`hayt_shader::emit`, `lower::mesh_run`). With records, the draws' first
    /// groups and the merged draw's groups are left for the GPU to add up.
    pub(crate) fn table(&self) -> Vec<u32> {
        let mut t = vec![0; RUN_USER as usize];
        t[0] = self.groups.len() as u32;
        t[1] = (self.user / 4) as u32;
        let base = self.records.map_or(0, |r| r.0);
        let mut first = 0;
        for (k, groups) in self.groups.iter().enumerate() {
            t[RUN_FIRST as usize + k] = first;
            t[RUN_SOURCE as usize + k] = match *groups {
                Groups::Direct(n) => {
                    first += n;
                    n | RUN_DIRECT
                }
                Groups::Record(at) => (at - base) as u32,
            };
        }
        if self.records.is_none() {
            t[RUN_GROUPS as usize..][..3].copy_from_slice(&[first, 1, 1]);
        }
        t.extend(self.users.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)));
        t
    }

    /// The groups of a run of direct draws.
    pub(crate) fn direct(&self) -> Option<u32> {
        self.records.is_none().then_some(self.direct)
    }
}

/// The runs of the open pass.
pub(crate) struct Runs<K, F> {
    /// The stream's word where the pass starts.
    pub(crate) start: usize,
    open: Option<Run<K, F>>,
    done: Vec<Run<K, F>>,
}

impl<K, F> Default for Runs<K, F> {
    fn default() -> Self {
        Runs { start: 0, open: None, done: Vec::new() }
    }
}

impl<K: Copy + PartialEq, F: Copy + PartialEq> Runs<K, F> {
    /// A pass starts at word `start` of the stream.
    pub(crate) fn begin(&mut self, start: usize) {
        self.start = start;
        self.open = None;
        self.done.clear();
    }

    /// The pass's next mesh draw that may be merged. The run it is now in, which is long enough to
    /// be merged and has no arguments yet, if so.
    pub(crate) fn draw(&mut self, d: &Draw<'_, K, F>) -> Option<&mut Run<K, F>> {
        if let Some(run) = &mut self.open
            && run.takes(d)
            && run.count(d)
        {
            run.words.end = d.words.end;
        } else {
            self.close();
            self.open = Run::new(d);
        }
        self.open.as_mut().filter(|r| r.len() >= LEAST && r.args.is_none())
    }

    /// The run the last draw is in.
    pub(crate) fn last(&mut self) -> Option<&mut Run<K, F>> {
        self.open.as_mut()
    }

    fn close(&mut self) {
        self.done.extend(self.open.take().filter(|r| r.len() >= LEAST && r.args.is_some()));
    }

    /// The pass has ended: its runs to merge, in their order.
    pub(crate) fn end(&mut self) -> Vec<Run<K, F>> {
        self.close();
        std::mem::take(&mut self.done)
    }
}

/// Changes to a stream's words: ranges in rising order, none over another, and the words that
/// take the place of each. An empty range puts words in ahead of where it stands.
#[derive(Default)]
pub(crate) struct Edits(Vec<(Range<usize>, usize)>);

impl Edits {
    pub(crate) fn new(edits: Vec<(Range<usize>, usize)>) -> Edits {
        debug_assert!(edits.iter().all(|(r, _)| r.start <= r.end));
        debug_assert!(edits.windows(2).all(|w| w[0].0.end <= w[1].0.start));
        Edits(edits)
    }

    /// Where word `word` is afterwards; none if it was taken out.
    pub(crate) fn word(&self, word: usize) -> Option<usize> {
        let before = self.0.partition_point(|(r, _)| r.end <= word);
        if self.0.get(before).is_some_and(|(r, _)| r.contains(&word)) {
            return None;
        }
        let (out, new) = self.0[..before].iter().fold((0, 0), |(o, n), (r, len)| (o + r.len(), n + len));
        Some(word - out + new)
    }

    /// Where the words of edit `k` start afterwards.
    pub(crate) fn placed(&self, k: usize) -> usize {
        let (out, new) = self.0[..k].iter().fold((0, 0), |(o, n), (r, len)| (o + r.len(), n + len));
        self.0[k].0.start - out + new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A draw of pipeline `key` at words `at..at + 10` whose arguments are the user data `user`
    /// and the rest `rest`.
    fn draw<'a>(key: u32, at: usize, bytes: &'a [u8], groups: Groups) -> Draw<'a, u32, u32> {
        Draw { key, words: at..at + 10, mesh: Args { bytes, fixes: &[7] }, user: 8, pixel: None, groups }
    }

    fn args(user: u8, rest: u8) -> Vec<u8> {
        [[user; 8], [rest; 8]].concat()
    }

    /// Runs `draws` through a pass, giving every run its arguments as it becomes long enough; the
    /// words and lengths of the runs merged.
    fn merged(draws: &[Draw<'_, u32, u32>]) -> Vec<(Range<usize>, usize)> {
        let mut runs = Runs::default();
        runs.begin(0);
        for d in draws {
            if let Some(run) = runs.draw(d) {
                run.args = Some(Default::default());
            }
        }
        runs.end().iter().map(|r| (r.words.clone(), r.len())).collect()
    }

    #[test]
    fn only_depth_that_keeps_the_nearest_is_free_of_order() {
        let none = [0; 8];
        let mut color = none;
        color[3] = 70;
        let free: Vec<u64> = (0..8).filter(|&c| order_free(&none, false, c, false)).collect();
        assert_eq!(free, [1, 3, 4, 6]);
        assert!(!order_free(&color, false, 1, false), "a colour target");
        assert!(!order_free(&none, true, 1, false), "alpha to coverage");
        assert!(!order_free(&none, false, 1, true), "stencil");
    }

    #[test]
    fn neighbours_that_differ_in_user_data_alone_are_one_run() {
        let bytes: Vec<Vec<u8>> = (0..5).map(|k| args(k, 9)).collect();
        let draws: Vec<_> = (0..5).map(|k| draw(1, 100 + 10 * k, &bytes[k], Groups::Direct(1))).collect();
        assert_eq!(merged(&draws), [(100..150, 5)]);
        assert_eq!(merged(&draws[..LEAST]), [(100..140, LEAST)]);
        assert_eq!(merged(&draws[..LEAST - 1]), [], "too few to be worth it");
    }

    /// Whatever stands between two draws, or differs between them, ends the run there: nothing is
    /// drawn before or after what it was recorded behind or ahead of.
    #[test]
    fn a_run_ends_at_anything_else() {
        let (a, other) = (args(1, 9), args(1, 8));
        let eight = |change: &dyn Fn(usize, &mut Draw<'_, u32, u32>)| {
            let mut draws: Vec<_> = (0..8).map(|k| draw(1, 10 * k, &a, Groups::Direct(1))).collect();
            for (k, d) in draws.iter_mut().enumerate() {
                change(k, d);
            }
            merged(&draws)
        };
        assert_eq!(eight(&|_, _| ()), [(0..80, 8)]);
        // A command between the fourth and the fifth.
        assert_eq!(eight(&|k, d| if k >= 4 { d.words = 10 * k + 2..10 * k + 12 }), [(0..40, 4), (42..82, 4)]);
        assert_eq!(eight(&|k, d| if k >= 4 { d.key = 2 }), [(0..40, 4), (40..80, 4)]);
        assert_eq!(eight(&|k, d| if k == 4 { d.key = 2 }), [(0..40, 4)]);
        assert_eq!(eight(&|k, d| if k >= 4 { d.mesh.fixes = &[8] }), [(0..40, 4), (40..80, 4)]);
        assert_eq!(eight(&|k, d| if k >= 4 { d.pixel = Some(Args { bytes: &[1], fixes: &[] }) }), [(0..40, 4), (40..80, 4)]);
        assert_eq!(eight(&|k, d| if k >= 4 { d.user = 4 }), [(0..40, 4), (40..80, 4)]);
        let mut draws: Vec<_> = (0..8).map(|k| draw(1, 10 * k, &a, Groups::Direct(1))).collect();
        draws[4].mesh.bytes = &other;
        assert_eq!(merged(&draws), [(0..40, 4)], "arguments behind the user data");
        // Pixel arguments that are the same do not.
        assert_eq!(eight(&|_, d| d.pixel = Some(Args { bytes: &[1], fixes: &[3] })), [(0..80, 8)]);
    }

    #[test]
    fn a_run_holds_what_its_table_and_a_mesh_draw_can() {
        let a = args(1, 9);
        let of = |n: usize, groups: &dyn Fn(usize) -> Groups| -> Vec<usize> {
            let draws: Vec<_> = (0..n).map(|k| draw(1, 10 * k, &a, groups(k))).collect();
            merged(&draws).iter().map(|r| r.1).collect()
        };
        let most = RUN_MOST as usize;
        assert_eq!(of(2 * most + 5, &|_| Groups::Direct(1)), [most, most, 5]);
        // Direct groups past what one mesh draw may have go to the next run.
        assert_eq!(of(10, &|_| Groups::Direct(RUN_GROUPS_MOST / 5)), [5, 5]);
        assert_eq!(of(8, &|_| Groups::Direct(u32::MAX)), [] as [usize; 0], "no run takes one");
        // Records too far apart for one view, and one at an odd address.
        assert_eq!(of(8, &|k| Groups::Record(0x1000 + 16 * k as u64 + if k < 4 { 0 } else { 1 << 20 })), [4, 4]);
        assert_eq!(of(4, &|_| Groups::Record(0x1002)), [] as [usize; 0]);
    }

    #[test]
    fn a_run_without_its_arguments_stays_apart() {
        let a = args(1, 9);
        let mut runs = Runs::default();
        runs.begin(5);
        for k in 0..8 {
            assert_eq!(runs.draw(&draw(1, 10 * k, &a, Groups::Direct(1))).is_some(), k + 1 >= LEAST);
        }
        assert!(runs.end().is_empty());
        // And a pass that starts knows nothing of the one before.
        runs.begin(6);
        assert!(runs.end().is_empty());
        assert_eq!(runs.start, 6);
    }

    #[test]
    fn the_table_holds_each_draws_source_and_user_data() {
        let bytes: Vec<Vec<u8>> = (0..4).map(|k| args(k + 1, 9)).collect();
        let table = |groups: [Groups; 4]| {
            let mut runs = Runs::default();
            for k in 0..4 {
                if let Some(r) = runs.draw(&draw(1, 10 * k, &bytes[k], groups[k])) {
                    r.args = Some(Default::default());
                }
            }
            let run = runs.end().remove(0);
            (run.table(), run.records(), run.direct())
        };
        let (t, records, direct) = table([Groups::Direct(2), Groups::Direct(0), Groups::Direct(5), Groups::Direct(1)]);
        assert_eq!((records, direct), (None, Some(8)));
        assert_eq!(t[..5], [4, 2, 8, 1, 1]);
        assert_eq!(t[RUN_FIRST as usize..][..4], [0, 2, 2, 7]);
        assert_eq!(t[RUN_USER as usize..], [0x0101_0101, 0x0101_0101, 0x0202_0202, 0x0202_0202, 0x0303_0303, 0x0303_0303, 0x0404_0404, 0x0404_0404]);
        let (t, records, direct) = table([Groups::Record(0x140), Groups::Direct(3), Groups::Record(0x100), Groups::Record(0x120)]);
        assert_eq!((records, direct), (Some((0x100, 0x4C)), None));
        assert_eq!(t[RUN_SOURCE as usize..][..4], [0x40, 3 | RUN_DIRECT, 0, 0x20]);
        assert_eq!(t[RUN_GROUPS as usize], 0, "for the GPU to add up");
    }

    #[test]
    fn words_move_with_what_was_put_in_and_taken_out() {
        // Three words put in ahead of word 10; 20..30 becomes five words, 30..34 none.
        let edits = Edits::new(vec![(10..10, 3), (20..30, 5), (30..34, 0)]);
        assert_eq!([0, 9, 10, 19].map(|w| edits.word(w)), [Some(0), Some(9), Some(13), Some(22)]);
        assert_eq!([20, 29, 30, 33].map(|w| edits.word(w)), [None; 4]);
        assert_eq!([34, 40].map(|w| edits.word(w)), [Some(28), Some(34)]);
        assert_eq!([0, 1, 2].map(|k| edits.placed(k)), [10, 23, 28]);
    }
}
