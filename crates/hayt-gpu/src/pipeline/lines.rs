//! The order in which the workers of [`super::make`] take the pipelines.
//!
//! In the order asked for, a small pipeline stands behind large ones that
//! take seconds each while a first start makes hundreds, and what it draws is
//! missing until then. The size of its programs tells the price ahead, so of
//! those draws wait for the small ones go first; but no more than [`IN_ROW`]
//! in a row while a larger one waits, then that one has its turn. Among the
//! small and among the large the order stays, so the oldest large one is
//! always the next of them. A worker busy with a large one is not
//! interrupted, and nothing that is made depends on the order.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE), whose authors
//! saw the world after 50 and 47 s in place of 79 and 63 on starts with an
//! empty cache. Not measured here.

use std::collections::VecDeque;

/// The bytes a small pipeline's programs have together, at most.
const SMALL: usize = 16 << 10;
/// How many small ones may be taken in a row while a larger one waits.
const IN_ROW: u32 = 3;

/// Where a pipeline goes.
#[derive(Clone, Copy)]
pub(super) enum Place {
    /// Ahead of all: a thread of the title stands still for it.
    Next,
    /// A draw waits for it; its programs have `bytes` together.
    Asked { bytes: usize },
    /// Started early: behind all that is waited for.
    Early,
}

/// The queues of one kind of workers.
pub(super) struct Lines<T> {
    next: VecDeque<T>,
    small: VecDeque<T>,
    large: VecDeque<T>,
    early: VecDeque<T>,
    /// Small ones taken in a row while a larger one waited.
    in_row: u32,
}

impl<T> Lines<T> {
    pub(super) const fn new() -> Self {
        Self {
            next: VecDeque::new(),
            small: VecDeque::new(),
            large: VecDeque::new(),
            early: VecDeque::new(),
            in_row: 0,
        }
    }

    pub(super) fn push(&mut self, p: T, place: Place) {
        match place {
            Place::Next => self.next.push_front(p),
            Place::Asked { bytes } if bytes <= SMALL => self.small.push_back(p),
            Place::Asked { .. } => self.large.push_back(p),
            Place::Early => self.early.push_back(p),
        }
    }

    /// The next one to make. One that is `gone` (a worker has it already,
    /// from its other entry) is handed out too, but is nobody's turn.
    pub(super) fn take(&mut self, gone: impl Fn(&T) -> bool) -> Option<T> {
        if let Some(p) = self.next.pop_front() {
            return Some(p);
        }
        let small = !self.small.is_empty() && (self.large.is_empty() || self.in_row < IN_ROW);
        let p = if small { self.small.pop_front() } else { self.large.pop_front() };
        let Some(p) = p else {
            return self.early.pop_front();
        };
        if !gone(&p) {
            self.in_row = if small && !self.large.is_empty() { self.in_row + 1 } else { 0 };
        }
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LARGE: usize = SMALL + 1;

    fn asked(lines: &mut Lines<usize>, sizes: &[usize]) {
        for &bytes in sizes {
            lines.push(bytes, Place::Asked { bytes });
        }
    }

    fn order(lines: &mut Lines<usize>) -> Vec<usize> {
        std::iter::from_fn(|| lines.take(|_| false)).collect()
    }

    #[test]
    fn small_ones_go_ahead_and_early_starts_do_not() {
        let mut lines = Lines::new();
        lines.push(1, Place::Early);
        asked(&mut lines, &[LARGE, 2, LARGE + 1, SMALL]);
        lines.push(7, Place::Next);
        lines.push(8, Place::Next);
        assert_eq!(order(&mut lines), [8, 7, 2, SMALL, LARGE, LARGE + 1, 1]);
    }

    /// However many small ones come, a large one has its turn, the oldest first.
    #[test]
    fn a_large_one_waits_for_so_many_small_ones_and_no_more() {
        let mut lines = Lines::new();
        asked(&mut lines, &[LARGE, LARGE + 1]);
        let mut taken = Vec::new();
        for _ in 0..12 {
            asked(&mut lines, &[5, 5]);
            taken.extend(lines.take(|_| false));
        }
        let mut want = vec![5; 12];
        (want[3], want[7]) = (LARGE, LARGE + 1);
        assert_eq!(taken, want);
    }

    /// Small ones taken while no large one waits do not count against later ones.
    #[test]
    fn the_count_begins_when_a_large_one_waits() {
        let mut lines = Lines::new();
        asked(&mut lines, &[6; 5]);
        assert_eq!(order(&mut lines), [6; 5]);
        asked(&mut lines, &[LARGE, 7, 7, 7, 7]);
        assert_eq!(order(&mut lines), [7, 7, 7, LARGE, 7]);
    }

    #[test]
    fn an_entry_a_worker_has_already_is_no_turn() {
        let mut lines = Lines::new();
        asked(&mut lines, &[LARGE, 8, 9, 9, 9, 9]);
        let taken: Vec<_> = std::iter::from_fn(|| lines.take(|&p| p == 8)).collect();
        assert_eq!(taken, [8, 9, 9, 9, LARGE, 9]);
    }
}
