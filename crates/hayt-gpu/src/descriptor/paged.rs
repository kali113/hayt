//! A table of optional entries that gets its memory a page at a time, for
//! what a host heap keeps per slot (`HostHeap::kept`): a view heap has over
//! two million slots, and a title views host resources through a fraction of
//! them. A dense table writes every slot when the heap is made; this one
//! touches the memory of the slots that hold something.

/// Slots to a page: 4 KiB of the 16-byte entries a host heap keeps. A title
/// writes its slots in runs (tables) that can sit anywhere in the heap, and
/// a run takes the pages it touches whole, so a smaller page leaves more of
/// the heap unmade (runs of 64 slots at random places, 130,000 slots in a
/// 2.36 million slot heap: 7.7 MB at 256 slots, 13.9 at 512, 22.7 at
/// 1,024; slots in one stretch take the same at any size). A smaller page
/// also makes the table of pages, 16 bytes a page and made with the heap,
/// larger: 147 KB at 256 slots, 590 KB at 64.
pub(super) const PAGE: usize = 256;

/// `len` slots, each empty or holding a `T`. A slot's page is made when
/// the slot first holds something, and stays made: what a slot holds is
/// released as in a dense table, by replacing it or with the table, and in
/// the same order (by slot).
pub(crate) struct Paged<T> {
    pages: Vec<Option<Box<[Option<T>]>>>,
    len: usize,
}

impl<T> Paged<T> {

    /// The slots there are (mac: for `super::slots`' tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// What slot `index` holds; none for an empty slot, a page not made, or
    /// a slot past the end.
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        self.pages
            .get(index / PAGE)?
            .as_ref()?
            .get(index % PAGE)?
            .as_ref()
    }


    /// Slot `index`, to write; none past the end. Its page is made only if
    /// `make` (the write is of something): with no page the slot is empty,
    /// and writing nothing there is no change, so none is returned.
    pub(crate) fn slot(&mut self, index: usize, make: bool) -> Option<&mut Option<T>> {
        if index >= self.len {
            return None;
        }
        let page = &mut self.pages[index / PAGE];
        if page.is_none() && !make {
            return None;
        }
        let first = index - index % PAGE;
        let page = page.get_or_insert_with(|| {
            std::iter::repeat_with(|| None)
                .take(PAGE.min(self.len - first))
                .collect()
        });
        Some(&mut page[index % PAGE])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn made<T>(table: &Paged<T>) -> usize {
        table.pages.iter().flatten().count()
    }



}
