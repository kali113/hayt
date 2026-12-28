//! Our own threads' short sleeps without a timer, and no yield where there is nothing to wait
//! (always on in this A/B branch, no switch).
//!
//! `std::thread::sleep` makes a waitable timer for every sleep, sets it, waits on it and closes it.
//! Under Wine a timer lives in Wine's server, so each sleep is a round of requests to another process.
//! Here a sleep is a wait on a word of its own that nobody writes or wakes, with a time limit
//! (`RtlWaitOnAddress`, kept in-process), and a sleep for no time returns at once.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::time::{Duration, Instant};

/// Below this [`sleep_exact`] asks for all that is left at once.
const LAST_PART: Duration = Duration::from_micros(200);

/// One wait without a timer: never shorter than `time`, perhaps longer by a part of it.
pub fn sleep(time: Duration) {
    wait_out(time, |left| left);
}

/// [`sleep`] for a wait whose end matters: asks for four fifths of what is left until little is.
pub fn sleep_exact(time: Duration) {
    wait_out(time, part);
}

fn part(left: Duration) -> Duration {
    if left > LAST_PART { left / 5 * 4 } else { left }
}

fn wait_out(time: Duration, ask: impl Fn(Duration) -> Duration) {
    if time.is_zero() {
        return;
    }
    let started = Instant::now();
    let mut left = time;
    while !left.is_zero() {
        wait(ask(left));
        left = time.saturating_sub(started.elapsed());
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn limit(time: Duration) -> i64 {
    -(time.as_nanos().div_ceil(100).clamp(1, i64::MAX as u128) as i64)
}

#[cfg(windows)]
fn wait(time: Duration) {
    use std::ffi::c_void;
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlWaitOnAddress(address: *const c_void, compare: *const c_void, size: usize, timeout: *const i64) -> i32;
    }
    let (word, same, limit) = (std::sync::atomic::AtomicU32::new(0), 0u32, limit(time));
    // SAFETY: reads four bytes of each of two words of this frame and the time limit, for as long as it runs.
    unsafe { RtlWaitOnAddress(word.as_ptr().cast(), (&raw const same).cast(), size_of::<u32>(), &limit) };
}

#[cfg(not(windows))]
fn wait(time: Duration) {
    std::thread::sleep(time);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_limit_is_in_100_ns_units_rounded_up() {
        assert_eq!(limit(Duration::from_millis(8)), -80_000);
        assert_eq!(limit(Duration::from_nanos(101)), -2);
        assert_eq!(limit(Duration::from_nanos(1)), -1);
        assert_eq!(limit(Duration::MAX), -i64::MAX);
    }

    #[test]
    fn an_exact_sleep_asks_in_shrinking_parts_and_ends() {
        let mut left = Duration::from_millis(16);
        let mut asked = 0;
        while !left.is_zero() {
            let ask = part(left);
            assert!(!ask.is_zero() && ask <= left);
            left -= ask;
            asked += 1;
            assert!(asked < 10, "{left:?}");
        }
        assert_eq!(part(LAST_PART), LAST_PART);
    }

    #[test]
    fn a_sleep_is_never_shorter_than_asked() {
        for time in [Duration::from_micros(150), Duration::from_millis(2), Duration::from_millis(8)] {
            for exact in [false, true] {
                for _ in 0..10 {
                    let started = Instant::now();
                    if exact { wait_out(time, part) } else { wait_out(time, |left| left) }
                    assert!(started.elapsed() >= time, "{time:?}, exact: {exact}");
                }
            }
        }
        wait_out(Duration::ZERO, |_| unreachable!("nothing to wait for"));
    }
}
