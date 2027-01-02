//! The clamps of many indirect executions in one dispatch
//! (`crate::indirect`, "batches"): the table the
//! batch's program reads, and which clamps one table can hold. Plain std,
//! so its tests run everywhere; with them, a model of the clamp's program
//! and of the batch's, which the host GPU's results are compared with
//! where there is one.

// Used by `crate::indirect`, which is only built for Windows.
#![cfg_attr(not(windows), allow(dead_code))]

/// Words of a clamp in a batch's table (the program's `ENTRY`).
pub(crate) const ENTRY: usize = 10;
/// Buffers a batch's clamps read their records and counts from.
pub(crate) const SOURCES: usize = 4;

/// One clamp of a batch: what one dispatch of the clamp would be given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) records: u32,
    /// Bit 0: the records run under a count.
    pub(crate) flags: u32,
    /// The source buffer (of [`SOURCES`]) and byte offset of the records,
    /// and of the count.
    pub(crate) from: (u32, u32),
    pub(crate) count: (u32, u32),
    /// The byte offset of the clamped records in the destination.
    pub(crate) to: u32,
}



/// The clamps of one batch, in the order they are walked (the order their
/// executions were recorded in), and the start of each buffer they read.
#[derive(Default, Debug)]
pub(crate) struct Table {
    pub(crate) entries: Vec<Entry>,
    pub(crate) sources: Vec<u64>,
}


/// A model of the clamp's programs, word for word what
/// `indirect::WORDS_SOURCE` and `indirect::BATCH_SOURCE` do to memory, for
/// tests: buffers are words, offsets are in bytes as the programs take them.
#[cfg(test)]
pub(crate) mod model {
    use super::{ENTRY, SOURCES};

    pub(crate) const BUDGET: u32 = 1 << 27;
    const GROUPS: u32 = 1 << 20;

    /// The programs' `clamped`: the record at byte `at` of `src` clamped
    /// into `dest` at byte `put`; its cost.
    fn clamped(kind: u32, widest: u32, src: &[u32], at: u32, dest: &mut [u32], put: u32) -> u32 {
        let w = |i: u32| src[(at / 4 + i) as usize];
        let put = (put / 4) as usize;
        if kind <= 1 {
            let count = w(0).min(1 << 24);
            let instances = w(1).min((1 << 26) / count.max(1));
            dest[put] = count;
            dest[put + 1] = instances;
            for i in 2..if kind == 1 { 5 } else { 4 } {
                dest[put + i] = w(i as u32);
            }
            count.wrapping_mul(instances)
        } else if kind == 2 {
            let mut g = [if w(0) <= widest { w(0) } else { 65_535 }, w(1).min(65_535), w(2).min(65_535)];
            if (g[1] != 0 && g[0] > GROUPS / g[1]) || (g[2] != 0 && g[0].wrapping_mul(g[1]) > GROUPS / g[2]) {
                g = [0; 3];
            }
            dest[put..put + 3].copy_from_slice(&g);
            g[0].wrapping_mul(g[1]).wrapping_mul(g[2]).wrapping_mul(64)
        } else {
            let g = [w(0).min(65_535), w(1).min(1), w(2).min(1)];
            dest[put..put + 3].copy_from_slice(&g);
            g[0] * g[1] * g[2] * 128
        }
    }

    /// The walk both programs make over one clamp's records, charging
    /// `left`.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        left: &mut u32,
        (kind, stride, walked): (u32, u32, u32),
        widest: u32,
        src: &[u32],
        from: u32,
        dest: &mut [u32],
        to: u32,
    ) {
        for record in 0..walked {
            let (at, put) = (from + record * stride, to + record * stride);
            let cost = clamped(kind, widest, src, at, dest, put);
            if cost > *left {
                // The first record that does not fit takes what is left.
                dest[(put / 4) as usize] = 0;
                *left = 0;
            } else {
                *left -= cost;
            }
        }
    }

    /// One dispatch of the clamp alone: `records` records of `kind`,
    /// `stride` bytes apart at byte `from` of `src`, under `count` if any,
    /// into `dest` at byte `to`, charging the budget word `spent`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alone(
        spent: &mut u32,
        (kind, stride, records): (u32, u32, u32),
        widest: u32,
        src: &[u32],
        from: u32,
        count: Option<u32>,
        dest: &mut [u32],
        to: u32,
    ) {
        let mut left = BUDGET - (*spent).min(BUDGET);
        let walked = count.map_or(records, |c| records.min(c));
        walk(&mut left, (kind, stride, walked), widest, src, from, dest, to);
        *spent = BUDGET - left;
    }

    /// One dispatch of the batch's program over the first `entries` clamps
    /// of `table`, reading `sources`.
    pub(crate) fn batch(
        spent: &mut u32,
        table: &[u32],
        entries: u32,
        widest: u32,
        sources: [&[u32]; SOURCES],
        dest: &mut [u32],
    ) {
        let mut left = BUDGET - (*spent).min(BUDGET);
        for e in table.chunks(ENTRY).take(entries as usize) {
            let (kind, stride, records, flags) = (e[0], e[1], e[2], e[3]);
            let mut walked = records;
            if flags & 1 != 0 {
                walked = records.min(sources[e[6] as usize][(e[7] / 4) as usize]);
            }
            walk(&mut left, (kind, stride, walked), widest, sources[e[4] as usize], e[5], dest, e[8]);
        }
        *spent = BUDGET - left;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[allow(unused_imports)]
    use super::model::{self, BUDGET};
    use super::{SOURCES, Table};

    /// One indirect execution's clamp, for the tests here and those on the
    /// host GPU: `words` are its records (`stride` bytes each), which lie in
    /// buffer `source`; its count, if any, lies in buffer `counter`.
    #[derive(Clone, Debug)]
    pub(crate) struct Spec {
        pub(crate) kind: u32,
        pub(crate) stride: u32,
        pub(crate) records: u32,
        pub(crate) words: Vec<u32>,
        pub(crate) count: Option<u32>,
        pub(crate) source: usize,
        pub(crate) counter: usize,
    }

    /// Buffers of records the specs choose from, and of counts.
    pub(crate) const RECORD_BUFFERS: usize = 3;
    pub(crate) const COUNT_BUFFERS: usize = 2;

    /// Where a spec lies: the byte offset of its records, of its count, and
    /// of its clamped records in the destination.
    pub(crate) type Place = (u32, u32, u32);

    /// The specs laid out in buffers: the buffers' words (records' buffers
    /// first, then counts'), and for each spec the byte offset of its
    /// records, of its count, and of its clamped records in the one
    /// destination, with the destination's words.
    pub(crate) fn laid_out(specs: &[Spec]) -> (Vec<Vec<u32>>, Vec<Place>, usize) {
        let mut buffers = vec![Vec::new(); RECORD_BUFFERS + COUNT_BUFFERS];
        let mut places = Vec::new();
        let mut to = 0;
        for s in specs {
            let from = buffers[s.source].len() as u32 * 4;
            buffers[s.source].extend(&s.words);
            let counter = &mut buffers[RECORD_BUFFERS + s.counter];
            let count_at = counter.len() as u32 * 4;
            counter.push(s.count.unwrap_or(0));
            places.push((from, count_at, to));
            to += (s.stride * s.records.max(1)).next_multiple_of(16);
        }
        for b in &mut buffers {
            if b.is_empty() {
                b.push(0);
            }
        }
        (buffers, places, to as usize / 4)
    }

    /// What the title list's executions give when each is clamped alone,
    /// one after the other in the order given, charging one budget from
    /// `spent` on: the destination's words (unwritten ones `FRESH`) and the
    /// budget word after. This is what the clamps recorded each before its
    /// draw do.
    pub(crate) fn alone(specs: &[Spec], spent: u32, widest: u32) -> (Vec<u32>, u32) {
        let (buffers, places, words) = laid_out(specs);
        let (mut dest, mut spent) = (vec![FRESH; words], spent);
        for (s, &(from, count_at, to)) in specs.iter().zip(&places) {
            let count = s.count.map(|_| buffers[RECORD_BUFFERS + s.counter][count_at as usize / 4]);
            let spec = (s.kind, s.stride, s.records);
            model::alone(&mut spent, spec, widest, &buffers[s.source], from, count, &mut dest, to);
        }
        (dest, spent)
    }


    /// What a destination word nothing wrote holds in the model.
    pub(crate) const FRESH: u32 = 0xfeed_f00d;

    /// A draw of `records` records of `count` vertices or indices and
    /// `instances` instances each.
    pub(crate) fn draws(kind: u32, records: u32, count: u32, instances: u32, source: usize) -> Spec {
        let per = if kind == 1 { 5 } else { 4 };
        let mut words = Vec::new();
        for _ in 0..records {
            words.extend([count, instances, 7, 8, 9].iter().take(per));
        }
        Spec { kind, stride: per as u32 * 4, records, words, count: None, source, counter: 0 }
    }

    /// Every order of `items`.
    pub(crate) fn orders<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        if items.len() <= 1 {
            return vec![items.to_vec()];
        }
        let mut all = Vec::new();
        for i in 0..items.len() {
            let mut rest = items.to_vec();
            let first = rest.remove(i);
            for mut order in orders(&rest) {
                order.insert(0, first.clone());
                all.push(order);
            }
        }
        all
    }

    /// Random specs of every kind, from records clamps cut or empty to
    /// records that run as they are, with and without counts, strides at
    /// and past the record's size, from all the buffers.
    pub(crate) fn random(next: &mut dyn FnMut() -> u64, most: u64) -> Vec<Spec> {
        let value = |next: &mut dyn FnMut() -> u64| -> u32 {
            match next() % 8 {
                0 => 0,
                1 => u32::MAX,
                2 => 1 << 24,
                3 => (1 << 23) + (next() % 1000) as u32,
                4 => 65_535 + (next() % 3) as u32,
                5 => (next() % 70_000) as u32,
                _ => (next() % 300) as u32,
            }
        };
        let n = 1 + (next() % most) as usize;
        (0..n)
            .map(|_| {
                let kind = [0, 1, 2, 10][(next() % 4) as usize];
                let size = match kind {
                    0 => 4,
                    1 => 5,
                    _ => 3,
                };
                let stride = 4 * (size + (next() % 3) as u32);
                let records = 1 + (next() % 40) as u32;
                let words = (0..stride / 4 * records).map(|_| value(&mut *next)).collect();
                let count = next().is_multiple_of(3).then(|| (next() % (u64::from(records) + 4)) as u32);
                Spec {
                    kind,
                    stride,
                    records,
                    words,
                    count,
                    source: (next() % RECORD_BUFFERS as u64) as usize,
                    counter: (next() % COUNT_BUFFERS as u64) as usize,
                }
            })
            .collect()
    }

    /// A small generator of numbers (xorshift) from `seed`.
    pub(crate) fn generator(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }






    /// The clamp's bounds, in the model as in the program (the host GPU
    /// tests of `crate::indirect` have the same numbers).
    #[test]
    fn the_model_clamps_as_the_program_does() {
        let one = |kind: u32, words: &[u32], widest: u32| {
            let spec = Spec { kind, stride: words.len() as u32 * 4, records: 1, words: words.to_vec(), count: None, source: 0, counter: 0 };
            alone(&[spec], 0, widest)
        };
        assert_eq!(one(0, &[u32::MAX; 4], 65_535), (vec![1 << 24, 4, u32::MAX, u32::MAX], 1 << 26));
        assert_eq!(one(1, &[6, 2, 1, 2, 3], 65_535), (vec![6, 2, 1, 2, 3, FRESH, FRESH, FRESH], 12));
        assert_eq!(one(2, &[70_000, 1, 1], 65_535).0[..3], [65_535, 1, 1]);
        assert_eq!(one(2, &[70_000, 1, 1], 1 << 20).0[..3], [70_000, 1, 1]);
        assert_eq!(one(2, &[65_535, 17, 1], 65_535).0[..3], [0, 0, 0]);
        assert_eq!(one(2, &[1 << 20, 4_096, 1], 1 << 20).0[..3], [0, 0, 0]);
        assert_eq!(one(2, &[8, 8, 0], 65_535), (vec![8, 8, 0, FRESH], 0));
        assert_eq!(one(10, &[70_000, 5, 9], 65_535), (vec![65_535, 1, 1, FRESH], 65_535 * 128));
        // A garbage draw takes what is left of the budget; under a count
        // the records past it are not read.
        let garbage = draws(0, 128, u32::MAX, u32::MAX, 0);
        let all = alone(std::slice::from_ref(&garbage), 0, 65_535);
        assert_eq!(all.0.iter().step_by(4).filter(|&&c| c != 0).count(), 2);
        let under = alone(&[Spec { count: Some(3), ..garbage }], 0, 65_535);
        assert_eq!(under.0[..12].iter().step_by(4).copied().collect::<Vec<_>>(), [1 << 24, 1 << 24, 0]);
        assert!(under.0[12..].iter().all(|&w| w == FRESH));
    }

}
