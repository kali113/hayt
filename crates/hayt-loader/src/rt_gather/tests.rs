//! The walk's seam against a made-up title: an image of ours with functions of ours at the title's places.

use hayt_rt_gather::commit::Hands;
use hayt_rt_gather::pieces::Geometry;
use hayt_rt_gather::title::Title;

use super::places::{CALLS, WALK, slot};
use super::*;

/// Where a call leads.
fn to(&(at, code): &(usize, [u8; 5])) -> usize {
    assert_eq!(code[0], 0xe8);
    (at + 5).wrapping_add_signed(i32::from_le_bytes(code[1..].try_into().unwrap()) as isize)
}

#[test]
fn every_call_leads_to_the_function_named_beside_it() {
    assert_eq!(to(&WALK_CALL), WALK);
    for (call, function) in &CALLS {
        assert_eq!(to(call), *function, "{:#x}", call.0);
    }
    let places = Places::at(0);
    let own = [places.geometry, places.instance, places.near, places.tail, places.tagged];
    for function in own.into_iter().chain(places.given) {
        assert!(CALLS.iter().any(|&(_, f)| f == function), "{function:#x} is called, but no call of it is compared");
    }
}

#[test]
fn one_other_byte_anywhere_is_another_program() {
    assert_eq!(places::other(|_, _| true), None);
    let mut all = Vec::new();
    while let Some(at) = places::other(|at, _| all.contains(&at)) {
        all.push(at);
    }
    assert_eq!(all.len(), CALLS.len() + 1 + 3);
    for at in all {
        assert_eq!(places::other(|a, _| a != at), Some(at));
    }
}

#[test]
fn the_functions_of_the_arms_are_in_the_arms_own_order() {
    use hayt_rt_gather::compare::ARMS;
    assert!(ARMS.iter().enumerate().all(|(at, (arm, _))| *arm as usize == at));
}

/// One test: where the title lies is the process's. On Windows the title's own call runs the walk; elsewhere, where
/// nothing is patched, the walk is called by itself, with the same functions around it.
#[cfg(any(windows, target_os = "linux"))]
mod made_up {
    use std::sync::Mutex;

    use super::*;

    static SEEN: Mutex<Vec<(&str, Vec<u64>)>> = Mutex::new(Vec::new());

    fn note(what: &'static str, with: &[u64]) {
        SEEN.lock().unwrap().push((what, with.to_vec()));
    }

    fn seen() -> Vec<(&'static str, Vec<u64>)> {
        std::mem::take(&mut SEEN.lock().unwrap())
    }

    extern "system" fn tan(x: f32) -> f32 {
        x.tan()
    }
    extern "system" fn handle_flag(handle: u32) -> u32 {
        note("handle", &[handle.into()]);
        1
    }
    extern "system" fn centre(entity: u64, out: *mut [f32; 4]) {
        note("centre", &[entity]);
        // SAFETY: the walk's room, aligned as the title's getters need it.
        unsafe { out.write([1.0, 2.0, 3.0, 0.0]) };
        assert!(out.cast::<u8>().addr().is_multiple_of(16));
    }
    #[allow(clippy::too_many_arguments)]
    extern "system" fn given(s: u64, r: u64, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u32 {
        note("given", &[s, r, a, b, c, d, e, f]);
        7
    }
    extern "system" fn tail(s: u64) {
        note("tail", &[s]);
    }
    #[allow(clippy::too_many_arguments)]
    extern "system" fn geometry(
        a1: u64, a2: u64, a3: u64, a4: u32, a5: *mut u16, a6: u64, a7: u64, a8: u32, a9: u32, a10: u32, a11: u32, a12: u32, a13: u64,
        a14: u64, a15: u64, a16: u64, a17: u32, a18: u8, a19: u8, a20: u8, a21: u32,
    ) -> u64 {
        // SAFETY: the walk's own word.
        unsafe { *a5 += 1 };
        let words = [a4, a8, a9, a10, a11, a12, a17, a18.into(), a19.into(), a20.into(), a21].map(u64::from);
        note("geometry", &[&[a1, a2, a3, a6, a7, a13, a14, a15, a16], &words[..]].concat());
        0x55
    }
    #[allow(clippy::too_many_arguments)]
    extern "system" fn instance(
        a1: u64, a2: u64, a3: u64, rows: *const [u32; 16], a5: u32, a6: u8, a7: u8, a8: u32, a9: u64, a10: u8, a11: u8, a12: u8, a13: u8,
    ) -> u32 {
        // SAFETY: four rows of the walk's.
        let rows = unsafe { *rows };
        let words = [rows[0], rows[15], a5, a6.into(), a7.into(), a8, a10.into(), a11.into(), a12.into(), a13.into()].map(u64::from);
        note("instance", &[&[a1, a2, a3, a9], &words[..]].concat());
        9
    }
    extern "system" fn curve(kind: u8, size: f32, distance: f32) -> f32 {
        f32::from(kind) * 100.0 + size * 10.0 + distance
    }
    #[allow(clippy::too_many_arguments)]
    extern "system" fn body_frame(
        out: *mut [f32; 16], rows: *const [f32; 16], axis: *const f32, place: *const f32, a: f32, b: f32, c: f32, turn: u32, number: u32,
        d: f32, e: f32,
    ) {
        // SAFETY: the walk's rooms.
        unsafe {
            let mut all = *rows;
            all[..9].copy_from_slice(&[*axis, *place, a, b, c, turn as f32, number as f32, d, e]);
            *out = all;
        }
    }

    /// Room for an image, all 0, whose pages exist from their first use on.
    #[cfg(windows)]
    fn room() -> usize {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // SAFETY: new memory.
        unsafe { VirtualAlloc(std::ptr::null(), places::END, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize }
    }
    #[cfg(not(windows))]
    fn room() -> usize {
        unsafe extern "C" {
            fn mmap(at: *const u8, len: usize, protection: i32, flags: i32, file: i32, from: i64) -> *mut u8;
        }
        // SAFETY: new memory: to read, write and run (7), private and of no file (22h).
        unsafe { mmap(std::ptr::null(), places::END, 7, 0x22, -1, 0) as usize }
    }

    /// Code that goes on at `function`.
    fn jump(function: usize) -> Vec<u8> {
        let mut code = if cfg!(target_arch = "aarch64") {
            vec![0x50, 0, 0, 0x58, 0, 0x02, 0x1f, 0xd6] // ldr x16, [pc+8]; br x16
        } else {
            vec![0xff, 0x25, 0, 0, 0, 0] // jmp [rip+0]
        };
        code.extend(function.to_le_bytes());
        code
    }

    fn image() -> usize {
        let base = room();
        assert!(base != 0 && base != usize::MAX);
        let places = Places::at(0);
        for (call, _) in &CALLS {
            put(base + call.0, &call.1);
        }
        put(base + WALK_CALL.0, &WALK_CALL.1);
        put(base + WALK_CALL.0 + 5, &[0x48, 0x83, 0xc4, 0x28, 0xc3]); // add rsp, 28h; ret
        put(base + WALK_CALL.0 - 4, &[0x48, 0x83, 0xec, 0x28]); // sub rsp, 28h
        put(base + 0x93_cd9c, &[0xe8, 0xef, 0x24, 0xdb, 0x00]);
        put(base + 0x325_ede1, &[0x88, 0x05, 0xcb, 0xea, 0x1a, 0x05]);
        put(base + places.one, &1.0f32.to_le_bytes());
        for (at, function) in [
            (places.tan, tan as *const () as usize),
            (places.handle_flag, handle_flag as *const () as usize),
            (places.given[0], given as *const () as usize),
            (places.tail, tail as *const () as usize),
            (places.geometry, geometry as *const () as usize),
            (places.instance, instance as *const () as usize),
            (places.curve, curve as *const () as usize),
            (places.body_frame, body_frame as *const () as usize),
        ] {
            put(base + at, &jump(function));
        }
        base
    }

    fn put(at: usize, bytes: &[u8]) {
        // SAFETY: inside memory of the test's.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    }

    #[test]
    fn the_titles_call_runs_our_walk_through_the_titles_functions() {
        const FRAME: u32 = 77;
        #[cfg(windows)]
        let title = {
            let other = image();
            put(other + CALLS[18].0.0 + 1, &[0]);
            // SAFETY: an image of the test's, which nothing runs.
            assert!(unsafe { put_in(other, places::END) }.unwrap_err().contains("0x32637b9"));
            // SAFETY: as above.
            assert_eq!(unsafe { std::slice::from_raw_parts((other + WALK_CALL.0) as *const u8, 5) }, WALK_CALL.1);
            assert!(PLACES.get().is_none(), "nothing is set for another program");
            // SAFETY: as above.
            assert!(unsafe { put_in(other, places::END - 1) }.is_err());
            let base = image();
            // SAFETY: as above.
            unsafe { put_in(base, places::END) }.unwrap();
            // SAFETY: the call with a frame around it, as `image` wrote it.
            unsafe { std::mem::transmute::<usize, extern "system" fn(usize)>(base + WALK_CALL.0 - 4) }
        };
        #[cfg(not(windows))]
        let title = {
            PLACES.set(Places::at(image())).ok().unwrap();
            walk as extern "system" fn(usize)
        };
        let places = PLACES.get().unwrap();
        put(places.frame, &FRAME.to_le_bytes());

        // A scene of 65 records in two lists; the last of them is of another frame.
        let class: [usize; 0x40] = std::array::from_fn(|i| if i * 8 == slot::CENTRE { centre as *const () as usize } else { 0 });
        let mut entity = [0u64; 0x200];
        entity[0] = class.as_ptr() as u64;
        entity[0x10 / 8] = FRAME.into();
        entity[0xe0 / 8] = 0x1234 << 32; // the handle, at E4h
        let mut gone = entity;
        gone[0x10 / 8] = 1;
        let (alive, gone) = (entity.as_ptr() as u64, gone.as_ptr() as u64);
        let first: Vec<[u64; 3]> = (0..64).map(|i| [alive, i, 0]).collect();
        let second = [[gone, 0, 0]];
        let mut scene = [0u8; 0x800];
        let mut set = |at: usize, bytes: &[u8]| scene[at..at + bytes.len()].copy_from_slice(bytes);
        set(0xac, &64u32.to_le_bytes());
        set(0xb0, &(first.as_ptr() as u64).to_le_bytes());
        set(0x9c, &1u32.to_le_bytes());
        set(0xa0, &(second.as_ptr() as u64).to_le_bytes());
        set(0x11c, &[1]);
        set(0x3c8, &1.0f32.to_le_bytes());
        let s = scene.as_ptr() as u64;

        title(s as usize);
        let all = seen();
        let of = |what: &str| all.iter().filter(|(name, _)| *name == what).map(|(_, with)| with.clone()).collect::<Vec<_>>();
        assert_eq!(of("centre"), vec![vec![alive]; 64]);
        assert_eq!(of("handle"), vec![vec![0x1234]; 128], "at the look and at the record's turn");
        let records: Vec<_> = first.iter().map(|r| vec![s, r.as_ptr() as u64, 0, 0, 0, 0, 0, 0]).collect();
        assert_eq!(of("given"), records, "each record once, in the list's order");
        assert_eq!(all.last(), Some(&("tail", vec![s])));

        // A walk inside a walk of the same thread takes looks of its own.
        LOOKS.with_borrow_mut(|_| title(s as usize));
        assert_eq!(seen(), all);

        // The long signatures, each argument in its place.
        // SAFETY: the test's image and functions.
        let (mut hand, asked) = unsafe { (Hand::new(places), Asked::new(places)) };
        let args = Geometry {
            level: 4, v528: 6, v530: 7, flags: 8, a9: 9, which: 10, v318: 11, v5a8: 12, attached: 16, counted: 17, a18: 18, bit56: 19, a20: 20, a21: 21,
        };
        let mut local = 5;
        assert_eq!((hand.geometry(1, 2, 3, &args, &mut local), local), (0x55, 6));
        assert_eq!(seen(), [("geometry", vec![1, 2, 3, 6, 7, 0, 0, 0, 16, 4, 8, 9, 10, 11, 12, 17, 18, 19, 20, 21])]);
        let mut rows = [[0u8; 16]; 4];
        (rows[0][0], rows[3][12]) = (40, 41);
        assert_eq!(hand.instance(1, 2, 3, &rows, 5, 6, 7, 8, 9, [10, 11, 12, 13]), 9);
        assert_eq!(seen(), [("instance", vec![1, 2, 3, 9, 40, 41, 5, 6, 7, 8, 10, 11, 12, 13])]);
        assert_eq!(hand.curve(3, 2.0, 1.0), 321.0);
        let made = asked.body_frame(&[[0.5; 4]; 4], [1.0; 4], [2.0; 4], [3.0, 4.0, 5.0, 8.0, 9.0], 6, 7);
        assert_eq!(made, [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 0.5, 0.5, 0.5], [0.5; 4]]);
    }
}
