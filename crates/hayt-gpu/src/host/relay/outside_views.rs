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

    /// The views a census holds near a page: those meeting it and those
    /// ending in the page below, with the nearest slot a list reads.
    #[test]
    fn relay_outside_views_name_the_views_at_and_below_a_page() {
        use crate::bindless::Seen;
        use crate::watch::PAGE;
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(_), Some(copy)) = (crate::host::host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        let viewed = Arc::new(Viewed::new(false));
        let view = |slot: u32, at: usize, n: u64, uav: bool| {
            viewed.set_seen(slot, Some(Seen::Buffer(copy.clone(), at as u64, n, uav)));
        };
        // Slot 2: on page 1, read by a list; slot 3: pages 2 and 3, which no
        // list reads; slot 9: ending in page 1; slot 4: a shader view there.
        view(2, p + PAGE + 0x100, 0x200, true);
        view(3, p + 2 * PAGE, PAGE as u64 + 0x40, true);
        view(9, p + PAGE + 0x4000, 0x80, true);
        view(4, p + 2 * PAGE, 0x100, false);
        let censuses: Censuses = vec![(viewed.clone(), vec![2])];
        let (meeting, below) = near((p + 2 * PAGE) as u64, &censuses);
        assert_eq!(meeting.len(), 1, "the unordered view on pages 2 and 3 meets page 2");
        assert_eq!((meeting[0].slot, meeting[0].listed, meeting[0].nearest), (3, false, Some((2, 1))));
        assert_eq!((meeting[0].from, meeting[0].to), ((p + 2 * PAGE) as u64, (p + 3 * PAGE + 0x40) as u64));
        let ending: Vec<(u32, bool)> = below.iter().map(|v| (v.slot, v.listed)).collect();
        assert_eq!(ending, vec![(2, true), (9, false)], "both views of page 1 end in the page below");
        let line = named(&meeting);
        assert!(line.contains("slot 3") && line.contains("nearest read slot 2 (+1)"), "{line}");
        // A page no view meets, above them all: nothing meets or ends below.
        let (meeting, below) = near((p + 3 * PAGE + 0x10000) as u64, &censuses);
        assert!(meeting.is_empty() && below.len() == 1 && below[0].slot == 3, "slot 3 ends in the page below");
        crate::shadow::unregister(p, p as u64);
    }
}
