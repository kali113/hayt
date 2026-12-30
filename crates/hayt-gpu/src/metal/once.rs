//! Contains parts of HybridMac by bobaknabe,
//! https://github.com/TheHandsomeShr3k/HybridMac
//!
//! What a submission brings to the card once, and brings again if the GPU lost it.
//!
//! Most of what a submission writes the title writes anew with its next picture. Nobody does that for
//! - the levels of streamed textures, which lie on the card alone ([`super::mipcard`]): the read they came from is over;
//! - the levels such a texture takes over from the one it follows;
//! - the entries of descriptor heaps that wait for these (`crate::descriptor::metal::take_late`), without which a slot goes on
//!   naming the texture it showed before, which is let go of; and page-table entries written the same way.
//!
//! So each submission keeps these commands with the staging memory they read, as long as it kept that anyway. Metal's errors are
//! counted, not named by submission here: once the count moves, whatever ends from then on may be lost, and what it brings is
//! kept ([`Kept`]). When the GPU has run dry it is recorded again, in order, and submitted ahead of whatever comes next. What had
//! arrived is written once more then, the same bytes. Until then a slot that waits for its entry takes no other one at once, and
//! no texture named here is let go of.
//!
//! The title's textures in its own memory need none of that: they are uploaded anew from there (`MetalTexture::upload_anew`).
//! Without an error a few lists live a little longer and nothing else changes.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#![cfg_attr(not(windows), allow(dead_code))]

/// At most so many submissions' are kept until they can be brought again: then the oldest is given up. A second's worth and
/// more, as `queue::bring_again` may wait and then rest for half a second in all while they keep coming.
const MOST: usize = 256;

/// How long what an ended submission brought is held although no error is known of. A submission counts as ended with the
/// event behind it (`wait_mtl4` in `mtl4-cmd-state.h`), while Metal tells of its error in a handler of its own, which may run
/// a little later: the submission that was lost is as a rule told of as well ended.
const TOLD_WITHIN: std::time::Duration = std::time::Duration::from_millis(50);

/// What was brought again so often and lost each time is given up. Where macOS runs nothing more of the queue, it is lost each time
/// until the bridge begins a new one (`mtl4-queue-recovery.h`).
const TRIES: u32 = 8;

/// What ended submissions brought once: `T` is one submission's. What its commands read on the card nobody may write later: a streamed
/// texture is written once, by the change it was made for, so a copy from it brings the same again.
pub(super) struct Kept<T> {
    /// From the first that was lost on, in their order.
    jobs: Vec<T>,
    /// One was lost, if only one that brought nothing, and nothing has been brought again since.
    open: bool,
    /// How often the one of `jobs` that was brought again most often was.
    tries: u32,
    given_up: u64,
}

impl<T> Kept<T> {
    pub(super) const fn new() -> Self {
        Self { jobs: Vec::new(), open: false, tries: 0, given_up: 0 }
    }

    /// A submission that brought `job` has ended, `lost` or not; `tries`: how often that was brought again already. Told of every
    /// submission in their order. What comes back is not needed any more.
    pub(super) fn ended(&mut self, lost: bool, tries: u32, job: T) -> Option<T> {
        if lost && tries >= TRIES {
            self.given_up += 1;
            return Some(job);
        }
        if lost {
            self.open = true;
            self.tries = self.tries.max(tries);
        }
        if !self.open {
            return Some(job);
        }
        self.jobs.push(job);
        (self.jobs.len() > MOST).then(|| {
            self.given_up += 1;
            self.jobs.remove(0)
        })
    }

    /// A submission that brought nothing was lost. What the ones behind it brought is kept from here on: macOS can refuse one before
    /// an older one has ended, and the bridge counts up to the newest. The older one is told of as well ended then, and its error comes
    /// too late.
    pub(super) fn lost_empty(&mut self) {
        self.open = true;
    }

    /// Whether anything is to be brought again.
    #[cfg(test)]
    pub(super) fn waits(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// What is to be brought again, in order, and how often it will have been then. Asked for once every submission has been told of
    /// ([`Kept::ended`]) and before the next is made: one that ended later would be written over with what is older.
    pub(super) fn take(&mut self) -> Option<(Vec<T>, u32)> {
        self.open = false;
        if self.jobs.is_empty() {
            return None;
        }
        Some((std::mem::take(&mut self.jobs), std::mem::take(&mut self.tries) + 1))
    }

    /// How many submissions' were given up so far.
    pub(super) fn given_up(&self) -> u64 {
        self.given_up
    }
}

/// What submissions that ended well as far as is known brought, the oldest first, while an error may still be told of.
pub(super) struct Recent<T>(std::collections::VecDeque<(std::time::Instant, T)>);

impl<T> Recent<T> {
    pub(super) const fn new() -> Self {
        Self(std::collections::VecDeque::new())
    }

    /// One more ended at `now`.
    pub(super) fn push(&mut self, now: std::time::Instant, job: T) {
        self.0.push_back((now, job));
    }

    /// The next one, in order, of which no error can come any more at `now`.
    pub(super) fn settled(&mut self, now: std::time::Instant) -> Option<T> {
        let &(ended, _) = self.0.front()?;
        (now.saturating_duration_since(ended) >= TOLD_WITHIN).then(|| self.0.pop_front())?.map(|(_, job)| job)
    }

    /// An error was counted: it may be any of these', so all of them, in order.
    pub(super) fn doubtful(&mut self) -> Vec<T> {
        self.0.drain(..).map(|(_, job)| job).collect()
    }
}

/// Copies from the staging memory `buffer`: into which buffer (held by what that memory keeps, `Staging::keep`), where in it,
/// where in `buffer`, and the bytes.
#[cfg(windows)]
pub(crate) type Runs = Vec<(super::Handle, u64, u64, u64)>;

/// Commands that only one submission brings to the card, with what they name.
#[cfg(windows)]
pub(crate) enum Once {
    /// Levels into a handle's texture, from the staging memory `buffer`.
    Levels { into: std::sync::Arc<super::mipcard::Hosted>, buffer: super::Handle, pieces: Vec<crate::mips::Piece> },
    /// Levels a change keeps: (title level, slice).
    Kept { from: std::sync::Arc<super::mipcard::Hosted>, into: std::sync::Arc<super::mipcard::Hosted>, pieces: Vec<(u32, u32)> },
    /// Entries of descriptor heaps or page tables.
    Entries { buffer: super::Handle, runs: Runs },
}

#[cfg(windows)]
impl Once {
    /// Records the commands into `stream`. `again`: they may have been lost before; a texture the title's own lists wrote since
    /// then stays as they left it.
    pub(crate) fn record(&self, stream: &mut super::Stream, again: bool) {
        let open = |t: &&std::sync::Arc<super::texture::MetalTexture>| !(again && t.is_gpu_written());
        match self {
            Once::Levels { into, buffer, pieces } => {
                if let Some(t) = into.texture().filter(open) {
                    for p in pieces {
                        stream.upload(*buffer, p.offset, p.row, p.image, t.handle, p.level - into.first(), p.slice, [0; 3], p.size);
                    }
                }
            }
            Once::Kept { from, into, pieces } => {
                if let (Some(a), Some(b)) = (from.texture(), into.texture().filter(open)) {
                    for &(level, slice) in pieces {
                        let size = into.kept_size(level);
                        stream.copy_texture((a.handle, level - from.first(), slice), [0; 3], size, (b.handle, level - into.first(), slice), [0; 3]);
                    }
                }
            }
            Once::Entries { buffer, runs } => {
                for &(to, at, from, bytes) in runs {
                    stream.copy((*buffer, from), (to, at), bytes);
                }
            }
        }
    }

    /// For the log: levels uploaded, levels taken over, and bytes of entries.
    pub(crate) fn count(&self) -> [u64; 3] {
        match self {
            Once::Levels { pieces, .. } => [pieces.len() as u64, 0, 0],
            Once::Kept { pieces, .. } => [0, pieces.len() as u64, 0],
            Once::Entries { runs, .. } => [0, 0, runs.iter().map(|r| r.3).sum()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A command of the model below: a texture of its own takes a value, or what another holds; a slot of a heap takes a value.
    #[derive(Clone, Copy, Debug)]
    enum Write {
        Level(usize, u32),
        Taken(usize, usize),
        Slot(usize, u32),
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    struct Card {
        textures: Vec<u32>,
        slots: [u32; 4],
    }

    impl Card {
        fn run(&mut self, job: &[Write]) {
            for &w in job {
                let (at, v) = match w {
                    Write::Slot(at, v) => {
                        self.slots[at] = v;
                        continue;
                    }
                    Write::Level(at, v) => (at, v),
                    Write::Taken(at, from) => (at, self.textures.get(from).copied().unwrap_or(0)),
                };
                self.textures.resize(self.textures.len().max(at + 1), 0);
                self.textures[at] = v;
            }
        }
    }

    /// Many runs of submissions of which some are lost, from any command on, and some of those that bring them again too: in the end
    /// the card holds what it would without a loss.
    #[test]
    fn a_lost_submission_leaves_nothing_behind() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut dice = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (mut brought, mut lost_again) = (0, 0);
        for _ in 0..4000 {
            let (mut card, mut wanted, mut made) = (Card::default(), Card::default(), 0);
            let mut kept: Kept<Vec<Write>> = Kept::new();
            // Handed over, and not told of yet: lost, how often brought again, and what it brought.
            let mut flight: Vec<(bool, u32, Vec<Write>)> = Vec::new();
            for n in 0..20u32 {
                let mut job = Vec::new();
                for k in 0..=dice(3) as u32 {
                    let v = n * 8 + k + 1;
                    job.push(match dice(3) {
                        0 => Write::Slot(dice(4), v),
                        1 if made > 0 => Write::Taken(made, dice(made)),
                        _ => Write::Level(made, v),
                    });
                    made += usize::from(!matches!(job[k as usize], Write::Slot(..)));
                }
                wanted.run(&job);
                let lost = dice(4) == 0;
                card.run(&job[..if lost { dice(job.len() + 1) } else { job.len() }]);
                flight.push((lost, 0, job));
                // The submit thread sees an error some time later; behind the last one it always does.
                while n == 19 || dice(3) == 0 {
                    for (lost, tries, job) in flight.drain(..) {
                        kept.ended(lost, tries, job);
                    }
                    let Some((jobs, tries)) = kept.take() else { break };
                    let job = jobs.concat();
                    let lost = tries < TRIES && dice(3) == 0;
                    card.run(&job[..if lost { dice(job.len() + 1) } else { job.len() }]);
                    flight.push((lost, tries, job));
                    brought += 1;
                    lost_again += u32::from(lost);
                }
            }
            card.textures.resize(made, 0);
            assert_eq!(card, wanted);
            assert_eq!(kept.given_up(), 0);
        }
        assert!(brought > 4000 && lost_again > 1000, "{brought} {lost_again}");
    }

    #[test]
    fn nothing_is_kept_without_a_loss() {
        let mut kept = Kept::new();
        assert_eq!(kept.ended(false, 0, 1), Some(1));
        assert!(!kept.waits() && kept.take().is_none());
        // From the lost one on, all of them.
        assert_eq!(kept.ended(true, 0, 2), None);
        assert_eq!(kept.ended(false, 0, 3), None);
        assert!(kept.waits());
        assert_eq!(kept.take(), Some((vec![2, 3], 1)));
        assert_eq!(kept.ended(false, 1, 4), Some(4));
        assert!(kept.take().is_none());
    }

    /// The older of two was still running when the newer one was refused, so it was told of as well ended.
    #[test]
    fn what_ends_behind_a_lost_one_that_brought_nothing_is_kept() {
        let mut kept = Kept::new();
        kept.lost_empty();
        assert!(!kept.waits());
        assert_eq!(kept.ended(false, 0, 5), None);
        assert!(kept.waits());
        assert_eq!(kept.take(), Some((vec![5], 1)));
        // Until the next submission is made, no longer.
        kept.lost_empty();
        assert!(kept.take().is_none());
        assert_eq!(kept.ended(false, 0, 6), Some(6));
    }

    /// The error of a submission is counted after it was told of as ended: it and those behind it are still there.
    #[test]
    fn an_error_told_of_late_finds_what_was_lost() {
        let start = std::time::Instant::now();
        let mut recent = Recent::new();
        assert_eq!(recent.settled(start), None);
        for (n, job) in ["a", "b", "c"].into_iter().enumerate() {
            recent.push(start + TOLD_WITHIN * n as u32, job);
        }
        assert_eq!(recent.settled(start), None);
        assert_eq!(recent.settled(start + TOLD_WITHIN), Some("a"));
        assert_eq!(recent.settled(start + TOLD_WITHIN), None);
        assert_eq!(recent.doubtful(), ["b", "c"]);
        assert_eq!(recent.settled(start + TOLD_WITHIN * 9), None);
    }

    #[test]
    fn it_ends_after_some_tries_and_keeps_only_so_many() {
        let mut kept = Kept::new();
        let (mut tries, mut n) = (0, 0);
        while kept.ended(true, tries, 7).is_none() {
            tries = kept.take().expect("lost again").1;
            n += 1;
        }
        assert_eq!((n, kept.given_up(), kept.waits()), (TRIES, 1, false));
        for job in 0..MOST {
            assert_eq!(kept.ended(job == 0, 0, job), None);
        }
        assert_eq!(kept.ended(false, 0, MOST), Some(0), "the oldest goes");
        assert_eq!(kept.take().map(|(jobs, _)| (jobs.len(), jobs[0])), Some((MOST, 1)));
        assert_eq!(kept.given_up(), 2);
    }
}
