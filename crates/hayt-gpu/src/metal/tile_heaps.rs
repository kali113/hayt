//! Sparse tile-heap run allocator for streamed texture levels.
//!
//! Tracks fixed-size heaps of uniform tiles. Tiles are allocated in contiguous
//! runs (first-fit in the earliest heap with enough free room). Freeing a run
//! coalesces adjacent free runs; when an entire heap becomes free it is marked
//! `Empty` so its backing Metal heap can be released and its slot reused.

/// A tile heap slot index. Reused after the heap is emptied and released.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct TileHeapNumber(pub u32);

/// A contiguous run of tiles within a single heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TileRun {
    pub heap: TileHeapNumber,
    pub first_tile: u32,
    pub tile_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TilesTaken {
    pub run: TileRun,
    /// `true` when this run starts a new heap that must be created on the device.
    pub begins_a_heap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoTiles {
    NoneAsked,
    MoreThanAHeapHolds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeapAfterRelease {
    StillHoldsTiles,
    /// Every tile is free; the backing Metal heap can now be released.
    Empty,
}

/// Sorted, non-adjacent free runs `(first_tile, tile_count)` inside one heap.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FreeTiles(Vec<(u32, u32)>);

impl FreeTiles {
    fn take(&mut self, tile_count: u32) -> Option<u32> {
        let at = self.0.iter().position(|(_, count)| *count >= tile_count)?;
        let (first, count) = self.0[at];
        if count == tile_count {
            self.0.remove(at);
        } else {
            self.0[at] = (first + tile_count, count - tile_count);
        }
        Some(first)
    }

    fn give_back(&mut self, first_tile: u32, tile_count: u32) {
        let at = self.0.partition_point(|(first, _)| *first < first_tile);
        self.0.insert(at, (first_tile, tile_count));
        if at + 1 < self.0.len() && self.0[at].0 + self.0[at].1 == self.0[at + 1].0 {
            self.0[at].1 += self.0[at + 1].1;
            self.0.remove(at + 1);
        }
        if at > 0 && self.0[at - 1].0 + self.0[at - 1].1 == self.0[at].0 {
            self.0[at - 1].1 += self.0[at].1;
            self.0.remove(at);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TileHeaps {
    tiles_in_a_heap: u32,
    heaps: Vec<Option<FreeTiles>>,
}

impl TileHeaps {
    pub(crate) fn new(tiles_in_a_heap: u32) -> Self {
        Self {
            tiles_in_a_heap,
            heaps: Vec::new(),
        }
    }

    pub(crate) fn heap_count(&self) -> usize {
        self.heaps.iter().flatten().count()
    }

    pub(crate) fn take(&mut self, tile_count: u32) -> Result<TilesTaken, NoTiles> {
        if tile_count == 0 {
            return Err(NoTiles::NoneAsked);
        }
        if tile_count > self.tiles_in_a_heap {
            return Err(NoTiles::MoreThanAHeapHolds);
        }
        let run_in = |heap: usize, first_tile| TileRun {
            heap: TileHeapNumber(heap as u32),
            first_tile,
            tile_count,
        };
        for (number, heap) in self.heaps.iter_mut().enumerate() {
            if let Some(first_tile) = heap.as_mut().and_then(|free| free.take(tile_count)) {
                return Ok(TilesTaken {
                    run: run_in(number, first_tile),
                    begins_a_heap: false,
                });
            }
        }
        let mut free = FreeTiles(vec![(0, self.tiles_in_a_heap)]);
        let first_tile = free.take(tile_count).expect("a heap holds the run");
        let number = match self.heaps.iter().position(Option::is_none) {
            Some(place) => place,
            None => {
                self.heaps.push(None);
                self.heaps.len() - 1
            }
        };
        self.heaps[number] = Some(free);
        Ok(TilesTaken {
            run: run_in(number, first_tile),
            begins_a_heap: true,
        })
    }

    pub(crate) fn rollback_heap(&mut self, begun_with: TileRun) {
        assert_eq!(
            self.give_back(begun_with),
            HeapAfterRelease::Empty,
            "a heap that was not created has no other run"
        );
    }

    pub(crate) fn give_back(&mut self, run: TileRun) -> HeapAfterRelease {
        let heap = self
            .heaps
            .get_mut(run.heap.0 as usize)
            .expect("run belongs to a known heap slot");
        let free = heap.as_mut().expect("run belongs to a live heap");
        free.give_back(run.first_tile, run.tile_count);
        if free.0 == [(0, self.tiles_in_a_heap)] {
            *heap = None;
            HeapAfterRelease::Empty
        } else {
            HeapAfterRelease::StillHoldsTiles
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(heap: u32, first_tile: u32, tile_count: u32) -> TileRun {
        TileRun {
            heap: TileHeapNumber(heap),
            first_tile,
            tile_count,
        }
    }

    #[test]
    fn first_run_begins_heap_and_subsequent_runs_pack_in_order() {
        let mut heaps = TileHeaps::new(8);
        assert_eq!(
            heaps.take(3),
            Ok(TilesTaken {
                run: run(0, 0, 3),
                begins_a_heap: true
            })
        );
        assert_eq!(
            heaps.take(5),
            Ok(TilesTaken {
                run: run(0, 3, 5),
                begins_a_heap: false
            })
        );
        assert_eq!(heaps.heap_count(), 1);
    }

    #[test]
    fn overflow_opens_next_heap_while_keeping_tail_available() {
        let mut heaps = TileHeaps::new(8);
        heaps.take(6).unwrap();
        assert_eq!(
            heaps.take(4),
            Ok(TilesTaken {
                run: run(1, 0, 4),
                begins_a_heap: true
            })
        );
        assert_eq!(heaps.take(2).map(|taken| taken.run), Ok(run(0, 6, 2)));
    }

    #[test]
    fn released_adjacent_runs_coalesce_for_larger_allocations() {
        let mut heaps = TileHeaps::new(8);
        let first = heaps.take(2).unwrap().run;
        let second = heaps.take(2).unwrap().run;
        let third = heaps.take(2).unwrap().run;
        heaps.take(2).unwrap();
        assert_eq!(heaps.give_back(first), HeapAfterRelease::StillHoldsTiles);
        assert_eq!(heaps.give_back(third), HeapAfterRelease::StillHoldsTiles);
        assert_eq!(heaps.take(3).map(|taken| taken.run.heap), Ok(TileHeapNumber(1)));
        assert_eq!(heaps.give_back(second), HeapAfterRelease::StillHoldsTiles);
        assert_eq!(heaps.take(6).map(|taken| taken.run), Ok(run(0, 0, 6)));
    }

    #[test]
    fn empty_heap_releases_and_reuses_its_slot() {
        let mut heaps = TileHeaps::new(4);
        let first = heaps.take(4).unwrap().run;
        let second = heaps.take(1).unwrap().run;
        assert_eq!(heaps.give_back(first), HeapAfterRelease::Empty);
        assert_eq!(heaps.heap_count(), 1);
        assert_eq!(
            heaps.take(4),
            Ok(TilesTaken {
                run: run(0, 0, 4),
                begins_a_heap: true
            })
        );
        assert_eq!(heaps.give_back(second), HeapAfterRelease::Empty);
    }

    #[test]
    fn failed_heap_creation_rolls_back_cleanly() {
        let mut heaps = TileHeaps::new(4);
        let taken = heaps.take(3).unwrap();
        assert!(taken.begins_a_heap);
        heaps.rollback_heap(taken.run);
        assert_eq!(heaps.heap_count(), 0);
        assert_eq!(heaps.take(3), Ok(taken));
    }

    #[test]
    fn rejects_zero_or_oversized_runs() {
        let mut heaps = TileHeaps::new(4);
        assert_eq!(heaps.take(0), Err(NoTiles::NoneAsked));
        assert_eq!(heaps.take(5), Err(NoTiles::MoreThanAHeapHolds));
        assert_eq!(heaps.heap_count(), 0);
    }
}
