//! mac (`HAYT_LANDER=verify2`, marks past a view's end at the boat, 30
//! November): for the first page a submission wrote outside its plan, the
//! unordered buffer views that could have marked it. The boat's 89 pages lie
//! directly above a declared view's last page; either the shaders stored
//! past that view's end (its mark entry names pages from its first byte
//! on, `hayt_shader` `mark_view_write`, capped only at the bitmap's
//! end), or another view no list declared holds them (a slot the lists'
//! tables reach past their used entries, as in a descriptor array). This
//! line tells them apart: a view meeting the page, its slot beside the
//! slots the lists read, or none (then stores past the view below).
//!
//! Its own file and warning line, so the verify2 lines' long format
//! strings stay as other changes left them.

use std::sync::Arc;

use crate::bindless::Viewed;

/// The censuses a submission's lists name, each with the table slots they
/// read (`Step::Slot`; none for a heap only `Step::Heap` names).
pub(crate) type Censuses = Vec<(Arc<Viewed>, Vec<u32>)>;








#[cfg(test)]
mod tests {
    use super::*;

}
