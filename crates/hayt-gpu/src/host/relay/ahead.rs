//! mac: read-ahead for the relay (`HAYT_LANDER=2` with
//! `HAYT_RELAY_READ_AHEAD=1`; off by default): a title copy or
//! fill that only READS title memory a flight in the air may write does not
//! wait for that flight. The bytes it read are kept and compared with title
//! memory once that flight has landed, before the Signals behind it are
//! told; the first read whose bytes differ then turns the waits back on for
//! good. `=count` keeps reading ahead and only
//! counts (to measure how often it would be wrong).
//!
//! What it risks: a read ahead of a flight that does change those bytes
//! takes the old ones, and that one submission runs with them. The check sees it at the landing: title memory there
//! then differs from what was read. A title write to those bytes between
//! the read and the landing looks the same (counted as changed too: the
//! check errs towards waiting).
//!
//! The check does not compare the bytes a landing copies back against title
//! memory: it compares title memory after the landing with what was read, as
//! flights here also write aliased memory in place on the GPU, where no
//! landing copies anything.




/// Tests: 1 on, 2 count, 3 off; 0 the variable.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);









/// Tests: reads differed since the start; reads ahead since the last line
/// (not taken).
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64) {
    (CHANGED_ALL.load(Relaxed), COUNTS[AHEAD].load(Relaxed))
}

/// Tests: reads go ahead again.
#[cfg(test)]
pub(crate) fn reset() {
    WAIT.store(false, Relaxed);
}

