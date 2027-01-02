//! mac: `HAYT_TABLE_MEMO`, its two
//! host tests adapted: copies made are held on the test's thread, as other
//! tests make copies meanwhile.

use super::*;
use crate::draw::table_memo::{self,      ModeHere};

/// Holds `copies_made` on this thread at `g` while it lives.
struct Generation;

impl Generation {
    fn hold(g: u64) -> Self {
        table_memo::GENERATION_HERE.with(|c| c.set(Some(g)));
        Generation
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        table_memo::GENERATION_HERE.with(|c| c.set(None));
    }
}



