//! mac: with `HAYT_METAL_MAKE_KINDS=1` (diagnostics), how many of the slots
//! the heap syncs write a compute pass could write in the CPU's place
//! (`bridge/metal/heap-translate.h`, `docs/metal/GPU_DESCRIPTORS.md`), and
//! why the others could not. Nothing is written by the GPU: this only counts.

use std::sync::atomic::{AtomicU64, Ordering};

/// Slots a sync must have for the GPU before a pass for it could pay.
const BULK: u64 = 1024;

/// Whose a changed slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Share {
    /// A plain buffer named whole in its record, in a slot that shows
    /// nothing the CPU has to let go.
    Gpu,
    /// The title cleared the slot.
    Cleared,
    /// A texture, sampler, typed buffer or view of the CPU's table.
    Kind,
    /// A plain buffer, over a texture, typed view or acceleration structure.
    Shows,
    /// A plain buffer, while work in flight may still read the slot.
    InFlight,
}

const NAMES: [&str; 5] = [
    "plain buffers for the GPU",
    "cleared",
    "other kinds of view",
    "over something shown",
    "still read by work in flight",
];

pub(super) fn share(cleared: bool, plain: bool, shows: bool, in_flight: bool) -> Share {
    match (cleared, plain, shows, in_flight) {
        (true, ..) => Share::Cleared,
        (_, false, ..) => Share::Kind,
        (_, _, true, _) => Share::Shows,
        (_, _, _, true) => Share::InFlight,
        _ => Share::Gpu,
    }
}

/// One sync's slots.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Tally {
    slots: [u64; 5],
    /// Runs of neighbouring slots the GPU could take, and the last one's end.
    runs: u64,
    next: Option<u32>,
}

impl Tally {
    pub(super) fn note(&mut self, index: u32, share: Share) {
        self.slots[share as usize] += 1;
        if share == Share::Gpu {
            self.runs += u64::from(self.next != Some(index));
            self.next = Some(index + 1);
        }
    }

    /// Adds the sync to the frame's totals.
    pub(super) fn end(self) {
        for (total, n) in TOTALS.iter().zip(self.totals()) {
            if n != 0 {
                total.fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    /// The five shares, the GPU's runs, the syncs with [`BULK`] slots for the GPU and the slots those had.
    fn totals(&self) -> [u64; 8] {
        let gpu = self.slots[Share::Gpu as usize];
        let bulk = gpu >= BULK;
        let [a, b, c, d, e] = self.slots;
        [a, b, c, d, e, self.runs, bulk.into(), if bulk { gpu } else { 0 }]
    }
}

static TOTALS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The line with the frame summary, per frame over `frames`.
pub(super) fn log(frames: f64) {
    tracing::info!("{}", line(&TOTALS.each_ref().map(|n| n.swap(0, Ordering::Relaxed)), frames));
}

fn line(totals: &[u64; 8], frames: f64) -> String {
    let of = |n: u64| n as f64 / frames.max(1.0);
    let shares: Vec<String> = NAMES.iter().zip(totals).map(|(name, &n)| format!("{name} {:.0}", of(n))).collect();
    format!(
        "metal heap sync slots a frame, by who could write them: {}; the GPU's in {:.0} runs, {:.0} of them in {:.1} syncs of {BULK} or more",
        shares.join(", "),
        of(totals[5]),
        of(totals[7]),
        of(totals[6])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_buffers_in_quiet_slots_are_the_gpus() {
        assert_eq!(share(false, true, false, false), Share::Gpu);
        assert_eq!(share(true, true, false, false), Share::Cleared);
        assert_eq!(share(false, false, false, false), Share::Kind);
        assert_eq!(share(false, true, true, false), Share::Shows);
        assert_eq!(share(false, true, true, true), Share::Shows);
        assert_eq!(share(false, true, false, true), Share::InFlight);
    }

    #[test]
    fn a_sync_counts_its_runs_and_whether_it_is_bulk() {
        let mut t = Tally::default();
        for i in [3, 4, 5, 9] {
            t.note(i, Share::Gpu);
        }
        t.note(10, Share::Kind);
        t.note(11, Share::Gpu);
        assert_eq!(t.totals(), [5, 0, 1, 0, 0, 3, 0, 0]);
        let mut t = Tally::default();
        (0..BULK as u32).for_each(|i| t.note(i, Share::Gpu));
        assert_eq!(t.totals(), [BULK, 0, 0, 0, 0, 1, 1, BULK]);
        assert_eq!(
            line(&[4096, 2, 4, 6, 8, 10, 2, 2048], 2.0),
            "metal heap sync slots a frame, by who could write them: plain buffers for the GPU 2048, cleared 1, \
             other kinds of view 2, over something shown 3, still read by work in flight 4; the GPU's in 5 runs, \
             1024 of them in 1.0 syncs of 1024 or more"
        );
    }
}
