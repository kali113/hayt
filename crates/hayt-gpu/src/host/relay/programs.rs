//! mac (title-memory programs, 30 November): a flight that runs title-memory
//! programs (`Step::Memory`) is planned by what their page table maps
//! ([`super::Plan::programs`], `crate::memory::reach`), not by every copy.
//! The texture and title-copy gates test that reach until the landing,
//! which copies the programs' marked pages back (the look does not read
//! their bitmaps). Value waits, declarations, refreshes and `range()` keep
//! the "every copy until the look" test (`Flight::everywhere`).
//!
//! Its own file and log part ([`line_part`]) so the relay's long format
//! strings and counter arrays stay as other changes left them.









