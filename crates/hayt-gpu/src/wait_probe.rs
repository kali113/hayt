//! mac: `HAYT_WAIT_PROBE=1` (off by default): how our waits for the
//! host GPU end. A wait looks at the fence, then sleeps on its event for 2
//! ms at a time (under D3DMetal the event may never be set), or does
//! a round of the heap sync. Once the GPU is done, the wait notices only
//! at the end of that sleep or round, so the time from the GPU's finish to
//! ours is up to the last sleep's or round's length. Logged with the frame
//! line: per frame, the waits, those over at once, the sleeps that ended
//! with the event set and those that timed out, the time slept, and the
//! last sleep's and the last round's time summed over the waits (half the
//! last sleep is what a timed-out one costs on average). Nothing acts on
//! it: it says whether waking sooner is worth trying.
#![cfg_attr(not(windows), allow(dead_code))]









