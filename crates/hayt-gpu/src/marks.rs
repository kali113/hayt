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



    /// A title of one heap view (slot 3: 64 bytes at 0x1000) and memory
    /// whose dword at an address is the address / 4, for [`work_out`].
    struct Fake;



    #[test]
    fn write_marks_stay_on_unless_turned_off() {
        assert!(write_rule(None));
        assert!(write_rule(Some("1")));
        assert!(!write_rule(Some("0")));
        assert!(write_rule(Some("off")), "only 0 turns them off");
    }
}
