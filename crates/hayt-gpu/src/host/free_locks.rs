//! mac: `HAYT_FREE_LOCKS=1` (off by default): the lock words of emulated
//! 64-bit image atomics (`hayt_shader::emit`, "Atomic locks") are freed
//! after every submission in which lanes gave up waiting for a lock, not
//! only after one the host GPU ended before its mark ([`Host::lost`]).
//!
//! Why (from a trace on an M1 Pro): D3DMetal can end one command buffer of a submission
//! (macOS ends a compute command buffer of about 500 ms when WindowServer
//! needs the GPU, `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`)
//! while the submission still reaches its mark. Then [`Host::lost`] does not
//! run, and the locks the ended shader held stay taken: every later lane
//! that needs one of them waits out its bound
//! (`hayt_shader::emit::ATOMIC_LOCK_SPINS`), gives up and goes on
//! without it, in every later submission. We are not told about such a
//! command buffer (D3DMetal writes nothing to the log, and the mark is
//! reached), but a lane that meets such a lock always gives up, so the
//! give-up count the host reads after each submission is the sign. A
//! submission that has run holds no lock (each lane frees its own before
//! its shader ends), and only one submission is on the host GPU at a time
//! (`host::unwaited`), so a lock word still taken after it was left by an
//! ended shader, and freeing all of them is exact.
//!
//! With the switch, a line every 5 s gives the counts since the last one:
//! submissions ended before their mark (their locks [`Host::lost`] frees in
//! any case), submissions with lanes that gave up and those lanes, and the
//! lock words found taken and freed after them. Taken words there mean a
//! command buffer was ended inside a submission that reached its mark.


use super::*;

/// Whether locks are freed after submissions with give-ups
/// (`HAYT_FREE_LOCKS=1`), read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_FREE_LOCKS");
        if on {
            tracing::info!(
                "HAYT_FREE_LOCKS=1: the locks of emulated 64-bit atomics are freed after every submission \
                 in which lanes gave up waiting for one"
            );
        }
        on
    })
}






#[cfg(test)]
mod tests {
    use super::*;


}
