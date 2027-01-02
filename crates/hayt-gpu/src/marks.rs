//! mac (prep115): the switches of the marks translated shaders set
//! (`hayt_shader::emit`, "Read marks" and "Write marks"), each its own
//! part of the shader cache's key (`crate::shader_cache::translation_build`).
//!
//! * `HAYT_READ_MARKS`: `1` or unset, as before: every image read of a
//!   texture view a program takes from the heap itself marks the view's
//!   heap index in the bitmap (`crate::shadow::take_reads`), so that views
//!   left null until read are made, and the eviction pass sees what is
//!   used. `0`: none, for measurements only (views left null stay null).
//!   `host`: a read whose heap index is made of the program's user data,
//!   constants and title memory the draw names (root constant buffers,
//!   heap buffer views; `hayt_shader::emit::Options::host_read_marks`)
//!   has no mark in the shader. The host keeps the draw's user data, root
//!   view addresses and heap (`crate::host::HostList::note_host_draw`;
//!   indices of user data alone are worked out at once,
//!   `note_host_reads`), works the indices out when the list is submitted
//!   from title memory then ([`work_out`], [`TitleMemory`]), and hands
//!   them over after that submission's eviction pass ([`submitted`]),
//!   where both [`take_for_reads`] (made for what follows, before or right
//!   after the submission runs) and [`take_since`] (the eviction pass's use
//!   stamps) find them. That is every slot the shader's mark would set, or
//!   more (a read on a path the draw does not take, a phi's other values),
//!   never later, wherever title memory holds at the submission what the
//!   shader reads there (a table the GPU writes first is the exception:
//!   `verify` counts those). A mark repeated in the same block with no
//!   branch since is left out as well (exact). A program left with no
//!   mark binds no bitmap, so a pixel program has no side effects. The
//!   other reads keep their marks.
//!   `verify`: as `host`, and the shader also marks those reads, in their
//!   own bits (`hayt_shader::emit::VIEW_READS_VERIFY`): after each
//!   submission the host counts the slots shaders marked there that it did
//!   not work out within the last two frames ([`check`]; must be 0), and
//!   takes them as read marks, so the picture is `host`'s.
//! * `HAYT_WRITE_MARKS`: `1` or unset, as before: stores and atomics
//!   through heap buffer views mark the pages they write, which go back
//!   into title memory (`crate::shadow::take_marks`; the lander's and the
//!   relay's write sets read them). `0`: none, for measurements only
//!   (shaders' writes through views then go back only where a list
//!   declared them).
//!
//! Plain std, so its tests run on any host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

/// How image reads of heap texture views are marked (`HAYT_READ_MARKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadMarks {
    /// In the shader, as before.
    Gpu,
    /// Not at all (a measurement: views left null stay null).
    Off,
    /// By the host where the index is made of user data and constants.
    Host,
    /// As [`ReadMarks::Host`], checked against the shaders' own marks.
    Verify,
}

/// `HAYT_READ_MARKS`'s rule: `0` is [`ReadMarks::Off`], `host` and
/// `verify` theirs, anything else (unset, `1`) [`ReadMarks::Gpu`].
pub(crate) fn read_rule(value: Option<&str>) -> ReadMarks {
    match value.map(str::trim) {
        Some("0") => ReadMarks::Off,
        Some("host") => ReadMarks::Host,
        Some("verify") => ReadMarks::Verify,
        _ => ReadMarks::Gpu,
    }
}

/// Whether translations leave the read marks of user-data indices to the
/// host (`HAYT_READ_MARKS=host` or `verify`).
pub(crate) fn host_on() -> bool {
    matches!(read_marks(), ReadMarks::Host | ReadMarks::Verify)
}

/// `HAYT_READ_MARKS`, read once; says so in the log when it changes
/// anything.
pub(crate) fn read_marks() -> ReadMarks {
    static MODE: OnceLock<ReadMarks> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = read_rule(std::env::var("HAYT_READ_MARKS").ok().as_deref());
        match mode {
            ReadMarks::Off => tracing::warn!(
                "HAYT_READ_MARKS=0: shaders set no read marks (a measurement): texture views left null until a \
                 shader reads them stay null, and the eviction pass sees no heap reads"
            ),
            ReadMarks::Host => tracing::info!(
                "HAYT_READ_MARKS=host: reads of heap texture views at indices made of user data and constants \
                 are marked by the host at each draw, not in the shader (the line \"read marks by the host\")"
            ),
            ReadMarks::Verify => tracing::info!(
                "HAYT_READ_MARKS=verify: as host, and those reads are marked in the shader too, in bits of \
                 their own, against which the host's are checked (the line \"read marks by the host\": \
                 not worked out must be 0)"
            ),
            ReadMarks::Gpu => {}
        }
        mode
    })
}

/// `HAYT_WRITE_MARKS`'s rule: on unless `0`.
pub(crate) fn write_rule(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `HAYT_WRITE_MARKS`, read once; says so in the log when it is off.
pub(crate) fn write_marks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = write_rule(std::env::var("HAYT_WRITE_MARKS").ok().as_deref());
        if !on {
            tracing::warn!(
                "HAYT_WRITE_MARKS=0: shaders set no write marks (a measurement): their writes through heap buffer \
                 views go back into title memory only where a list declared them"
            );
        }
        on
    })
}


/// mac (prep115): a draw or dispatch whose host read marks read title
/// memory (`hayt_shader::emit::host_slot::LOAD_ROOT`, `LOAD_HEAP`):
/// what the host works them out from at the submission ([`work_out`]).
pub(crate) struct HostDraw {
    /// The shader's programs (`HostShader::host_reads`).
    pub(crate) programs: std::sync::Arc<Vec<Vec<u32>>>,
    /// The user-data dwords the draw binds.
    pub(crate) user: Vec<u32>,
    /// Root parameter and the title address of its root view, for each
    /// root view the draw binds.
    pub(crate) roots: Vec<(u32, u64)>,
    /// The title view heap the draw binds (its object; 0: none).
    pub(crate) heap: usize,
    /// Heap slots the host made for the draw's root views, and the title
    /// address of each view's first byte.
    pub(crate) dynamic: Vec<(u32, u64)>,
}




















#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_marks_stay_in_the_shader_unless_turned_off() {
        assert_eq!(read_rule(None), ReadMarks::Gpu);
        assert_eq!(read_rule(Some("1")), ReadMarks::Gpu);
        assert_eq!(read_rule(Some(" 0 ")), ReadMarks::Off);
        assert_eq!(read_rule(Some("host")), ReadMarks::Host);
        assert_eq!(read_rule(Some("verify")), ReadMarks::Verify);
        assert_eq!(read_rule(Some("garbage")), ReadMarks::Gpu, "an unknown value changes nothing");
    }

    /// The host's slots are the programs' values over the draw's user
    /// data, each once, and only those inside the heap.
    #[test]
    fn host_slots_run_the_programs_over_the_user_data() {
        use hayt_shader::emit::host_slot::{ADD, CONST, LSHR, USER};
        // (user[1] + 64) >> 5, the constant 7, again 7, and one past the heap.
        let programs = vec![
            vec![USER, 1, CONST, 64, ADD, CONST, 5, LSHR],
            vec![CONST, 7],
            vec![CONST, 3, CONST, 4, ADD],
            vec![CONST, hayt_shader::emit::HEAP_VIEWS],
        ];
        assert_eq!(host_slots(&programs, &[0, 32 * 100 - 64]), vec![7, 100]);
        // A dword past the user data reads 0, as the host binds it.
        assert_eq!(host_slots(&[vec![USER, 9]], &[5]), vec![0]);
    }

    /// Verify counts a shader's mark as worked out within two frames of
    /// the host's, and never otherwise.
    #[test]
    fn verify_takes_recent_work_as_worked_out() {
        assert!(!recent(0, 0), "never worked out");
        assert!(recent(stored(10), 10) && recent(stored(10), 12));
        assert!(!recent(stored(10), 13), "too long ago");
        assert!(recent(stored(12), 10), "a later frame's (another thread)");
    }

    /// A title of one heap view (slot 3: 64 bytes at 0x1000) and memory
    /// whose dword at an address is the address / 4, for [`work_out`].
    struct Fake;
    impl Title for Fake {
        fn heap_range(&mut self, _: usize, index: u32) -> Option<(u64, u64)> {
            (index == 3).then_some((0x1000, 64))
        }
        fn dword(&mut self, address: u64) -> Option<u32> {
            (address < 0x10_0000).then_some((address / 4) as u32)
        }
        fn stride_word(&mut self, _: usize, index: u32) -> Option<u32> {
            Some(if index == 3 { 4 } else { 0 })
        }
    }

    /// Loads read the draw's root views, its root views' heap slots and the
    /// heap's buffer views (0 past a view's end); a program whose memory is
    /// not there is counted and gives no slot.
    #[test]
    fn work_out_reads_the_draws_views() {
        use hayt_shader::emit::host_slot::{ADD, CONST, LOAD_HEAP, LOAD_ROOT, STRIDE, USER};
        let draw = HostDraw {
            programs: std::sync::Arc::new(vec![
                // root view 2 at user[0]: 0x2000 + 8 -> 0x802
                vec![USER, 0, LOAD_ROOT, 2],
                // heap slot 3 at 12: 0x100c / 4
                vec![CONST, 3, CONST, 12, LOAD_HEAP],
                // heap slot 3 past its end: 0
                vec![CONST, 3, CONST, 64, LOAD_HEAP],
                // the root view made at slot 900: 0x3000 + 4
                vec![CONST, 900, CONST, 4, LOAD_HEAP, CONST, 1, ADD],
                // slot 4 holds no buffer view: not worked out
                vec![CONST, 4, CONST, 0, LOAD_HEAP],
                // root view 7 is not bound: not worked out
                vec![CONST, 0, LOAD_ROOT, 7],
                // slot 3's stride word, + 1: 5
                vec![CONST, 12, STRIDE, CONST, 1, ADD],
            ]),
            user: vec![8],
            roots: vec![(2, 0x2000)],
            heap: 1,
            dynamic: vec![(900, 0x3000)],
        };
        let mut out = Vec::new();
        assert_eq!(work_out(&draw, &mut Fake, &mut out), 2);
        assert_eq!(out, vec![0x802, 0x403, 0, 0xC02, 5]);
    }

    #[test]
    fn the_line_names_its_mode_and_the_misses() {
        let host = line(2.0, [4, 10, 0, 0, 0, 6, 1, 3000], 0, false);
        assert!(host.contains("HAYT_READ_MARKS=host") && host.contains("5.0 slots/frame in 2.0 lists"), "{host}");
        assert!(host.contains("3.0 draws/frame") && host.contains("1.50 ms/frame, 1 programs"), "{host}");
        assert!(!host.contains("verify:"), "{host}");
        let verify = line(1.0, [1, 3, 2, 3, 1, 0, 0, 0], 4, true);
        assert!(verify.contains("1 not worked out (since the start 4, must be 0)"), "{verify}");
    }

    #[test]
    fn write_marks_stay_on_unless_turned_off() {
        assert!(write_rule(None));
        assert!(write_rule(Some("1")));
        assert!(!write_rule(Some("0")));
        assert!(write_rule(Some("off")), "only 0 turns them off");
    }
}
