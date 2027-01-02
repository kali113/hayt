//! mac: E1 of `notes/overlap-stages-design.md`: lines only, so that the arms
//! of an overlap A/B can be read side by side. Nothing counted here changes
//! what runs or when. The line is made only with `HAYT_ASYNC_SUBMIT=1`
//! (flights or not), but the counting and timing run in every run, whatever
//! the switches:
//!
//! - bottom-of-pipe writes made, and those into aliased memory (a later
//!   submission in the air could read them on the GPU before we write them):
//!   per write an atomic add and, while aliased copies exist, a look-up in
//!   them (`crate::shadow::find_aliased`: a read lock and a map search);
//! - shader-write ranges finished, and those on aliased copies (stage 3's
//!   declarations that need no finish): per range one or two atomic adds;
//! - per thread calling us: the time inside our queue calls, and the waits
//!   for the held-work lock and the submission lock in it
//!   (`crate::flights::threads`). Per ExecuteCommandLists, Signal, Wait
//!   that waits and PresentX: four clock reads (the call's start and end,
//!   the held-work lock's wait), two atomic adds and four thread-local
//!   reads. Per other take of the held-work lock (a CPU Signal, a page
//!   mapping, the frame line) and per take of the submission lock (each
//!   host submission, each finish of one left to the host GPU): two clock
//!   reads and an atomic add.
//!
//! Under Wine a clock read (`Instant::now`, QueryPerformanceCounter) is a
//! call into Wine's Unix side (NtQueryPerformanceCounter, then
//! mach_continuous_time), not a read inside the process. At some 20 title
//! submissions a frame (the held-work line of the 28 November runs) that is
//! some 200 to 300 clock reads a frame (the Signals a frame are a guess),
//! at a cost not measured: they would reach 1% of a 100 ms frame only at
//! some 4 µs each, so they are not switched off with the line.







