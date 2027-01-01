use super::*;

#[test]
fn the_fixes_are_on_unless_turned_off() {
    for on in [None, Some(""), Some("1"), Some("on")] {
        assert!(asked(on));
    }
    for off in [Some("0"), Some("off"), Some("false"), Some(" no ")] {
        assert!(!asked(off));
    }
}

#[test]
fn the_new_code_jumps_where_the_old_did() {
    let to = |code: &[u8], at: usize| (at + 1).wrapping_add_signed(code[at] as i8 as isize);
    assert_eq!((to(&LOCK_SPIN_OLD, 3), to(&LOCK_SPIN_NEW, 3)), (0x21, 0x21));
    assert_eq!((to(&LOCK_SPIN_OLD, 0x17), to(&LOCK_SPIN_NEW, 0x1A)), (0x55, 0x55));
    assert_eq!((to(&LOCK_SPIN_OLD, 0x20), to(&LOCK_SPIN_NEW, 0x20)), (0x0E, 0x0C));
    assert_eq!(to(&LOCK_SPIN_NEW, 0x13), 0x1B);

    assert_eq!(JOB_POP_OLD[..0x27], JOB_POP_NEW[..0x27]);
    assert_eq!(JOB_POP_OLD[0x28..0x3C], JOB_POP_NEW[0x28..0x3C]);
    assert_eq!((to(&JOB_POP_OLD, 0x1B), to(&JOB_POP_NEW, 0x1B)), (0x3C, 0x3C));
    assert_eq!((to(&JOB_POP_OLD, 0x27), to(&JOB_POP_NEW, 0x27)), (0x03, 0x42));
    assert_eq!((to(&JOB_POP_NEW, 0x3D), to(&JOB_POP_NEW, 0x41), to(&JOB_POP_NEW, 0x45)), (0x46, 0x00, 0x03));
    assert!(JOB_POP_NEW[0x49..].iter().all(|&b| b == 0xCC));
}

#[test]
fn the_allocators_tables_lie_together() {
    let at = FRAME_ALLOC_TABLES.map(|(at, lea)| lea_target(at, &lea));
    assert_eq!(at, [0x620_85C0, 0x77A_E2A0, 0x77A_E310, 0x77A_E1D0, 0x77A_E340]);
}

#[test]
fn the_common_alignment_is_the_least_common_multiple() {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    for class in [0x10u64, 0x20, 0x30, 0x40, 0x80] {
        for caller in (0..=24).map(|n| 1u64 << n) {
            assert_eq!(common_alignment(class, caller), Some(class * caller / gcd(class, caller)), "{class:#x} {caller:#x}");
        }
        for caller in [0, 3, 0x30, 1 << 25, u64::MAX] {
            assert_eq!(common_alignment(class, caller), None);
        }
    }
    assert_eq!((common_alignment(0, 16), common_alignment(0x18, 16)), (None, None));
}

fn titles(seen: u64, size: u32, from_top: bool, delta: u64, align: u64) -> Option<(u32, u64)> {
    let (bottom, top) = (seen as u32, (seen >> 32) as u32);
    if from_top {
        let off = u64::from(top.wrapping_sub(size) & 0xFFFF_FF80);
        let at = off.wrapping_sub(delta.wrapping_add(off) % align);
        (bottom as i32 <= at as i32).then_some((at as u32, at << 32 | bottom as i32 as u64))
    } else {
        let off = u64::from(bottom);
        let sum = delta.wrapping_add(off);
        let at = if sum % align == 0 {
            off
        } else {
            align.wrapping_add(off).wrapping_sub(1).wrapping_sub(align.wrapping_add(sum).wrapping_sub(1) % align)
        };
        let end = (at as u32).wrapping_add(size);
        (end as i32 <= top as i32).then_some((at as u32, end as i32 as u64 | seen & 0xFFFF_FFFF_0000_0000))
    }
}

#[test]
fn an_allocation_lands_where_the_titles_does() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let (mut placed, mut refused) = (0, 0);
    for _ in 0..200_000 {
        let top = next() as u32 & 0x03FF_FFFF;
        let bottom = (next() as u32) % (top + 1);
        let seen = u64::from(top) << 32 | u64::from(bottom);
        let size = next() as u32 & [0xFF, 0xFFFF, 0x00FF_FFFF][(next() % 3) as usize];
        let class = [0x10, 0x20, 0x30, 0x40][(next() % 4) as usize];
        let align = common_alignment(class, 1 << (next() % 13)).unwrap();
        let delta = 0x7FF0_0000_0000 + (next() & 0xFFFF_FFF0);
        let from_top = next() & 1 == 1;
        let state = AtomicU64::new(seen);
        match take(&state, size, from_top, delta, align) {
            Some(at) => {
                placed += 1;
                assert_eq!(Some((at, state.into_inner())), titles(seen, size, from_top, delta, align));
                assert_eq!((delta + u64::from(at)) % align, 0);
            }
            None => {
                refused += 1;
                assert_eq!(state.into_inner(), seen, "a refusal writes nothing");
            }
        }
    }
    assert!(placed > 50_000 && refused > 1_000, "{placed} placed, {refused} refused");
}

#[test]
fn what_does_not_fit_is_left_to_the_title() {
    let state = AtomicU64::new(0x1000 << 32);
    assert_eq!(take(&state, 0x1000, false, 0, 0x10), Some(0), "the last byte is used");
    assert_eq!(take(&state, 1, false, 0, 0x10), None);
    assert_eq!(state.load(Ordering::Relaxed), 0x1000 << 32 | 0x1000);
    for seen in [0x8000_0000u64 << 32, 0x10 << 32 | 0x20, u64::MAX] {
        let state = AtomicU64::new(seen);
        for size in [0, 0x10, 0x8000_0000, u32::MAX] {
            assert_eq!((take(&state, size, false, 0, 0x10), take(&state, size, true, 0, 0x10)), (None, None));
        }
        assert_eq!(state.into_inner(), seen);
    }
}

#[test]
fn threads_never_share_a_block() {
    let state = AtomicU64::new(0x10_0000 << 32);
    let mut all: Vec<u32> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4)
            .map(|n| {
                let state = &state;
                s.spawn(move || (0..1000).filter_map(|_| take(state, 0x30, n % 2 == 1, 0, 0x10)).collect::<Vec<_>>())
            })
            .collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    all.sort_unstable();
    assert_eq!(all.len(), 4000);
    assert!(all.windows(2).all(|two| two[0] + 0x30 <= two[1]));
}

#[test]
fn a_pool_asked_before_it_is_made_is_waited_for() {
    // As the set-up leaves them before it ran, and as the title finds them:
    // nothing fits, and the title ends there.
    let state = AtomicU64::new(0);
    assert_eq!(take(&state, 0x100, true, 0, 0x10), None);
    assert_eq!(take(&state, 0x100, false, 0, 0x10), None);
    // Another thread sets up: the states first, then the base, then the buffer.
    let (base, buffer) = (AtomicU64::new(0), AtomicU64::new(0));
    let (long, short) = (Duration::from_secs(10), Duration::from_secs(5));
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            state.store(0x1000 << 32, Ordering::Release);
            base.store(0x7000_0000, Ordering::Release);
            std::thread::sleep(Duration::from_millis(20));
            buffer.store(0x6000_0000, Ordering::Release);
        });
        assert!(await_pool(&base, &buffer, long, short));
    });
    assert_eq!(buffer.load(Ordering::Relaxed), 0x6000_0000);
    assert_eq!(take(&state, 0x100, true, 0, 0x10), Some(0xF00));
    // A pool that is made is not waited for, whatever else is so.
    assert!(!await_pool(&base, &AtomicU64::new(0), long, long));
    // One never made is given up after the time told.
    let never = AtomicU64::new(0);
    let from = Instant::now();
    assert!(await_pool(&never, &never, Duration::from_millis(30), long));
    assert!(from.elapsed() >= Duration::from_millis(30) && from.elapsed() < long);
}
