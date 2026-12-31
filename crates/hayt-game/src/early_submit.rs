//! `HAYT_EARLY_SUBMIT` (on; `0` turns it off): the title's finished lists go
//! to the GPU in smaller groups, for the supported build only. An experiment,
//! not run in the game. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).
//!
//! Recording jobs may finish out of order. The title's render thread gives
//! each its turn, waits for its event and appends its lists to a group, in the
//! frame's order. The append sends the group when it is told to, or at 32
//! lists. Until then the finished lists wait, also while the thread waits for
//! a slow job and the GPU has nothing to do.
//!
//! Only the comparison with 32 inside the append is changed: 8 lists are
//! enough when the next job of the same wave is not done. The append has
//! counted the group by then and sends it itself, callback and signal
//! included. So nothing of ours touches the group, no list changes places, and
//! the next job, which may send during its turn, has not been given it yet.
//!
//! What is left as it was:
//! - an append from anywhere but the render thread's loop;
//! - the last job of a wave, so nothing past its records is read;
//! - everything before the frame's first submission. That one brings all
//!   viewed textures up to date, once a frame, and would miss what the title
//!   writes between an earlier moment and its usual one.
//!
//! Still open: a later submission too takes title memory as it is when it is
//! made. A list whose data the title only writes after the append would be
//! early now, where the group's wait hid it before.
//!
//! The next job's "done" is read once, without its event, as a hint: a job
//! that finishes just then changes the size of a group and nothing else.

use std::sync::atomic::AtomicU32;

/// Title code: where it is and its bytes.
struct Site {
    at: usize,
    bytes: &'static [u8],
}

/// ```text
///        lea r14, [the first job's turn]
/// next:  mov rcx, r14 / lea rbp, [r14 - 28h] / call <give it its turn>
///        mov rcx, [r14 - 10h] / call <wait for its event>
///        mov rcx, [r14 - 18h] / mov [rcx + 18h], r15 / mov [rcx + 20h], rbp
///        call <append> / add r14, 30h / dec r12 / jne next
/// ```
const LOOP: Site = Site {
    at: 0x43C_3D41,
    bytes: &[
        0x4C, 0x8D, 0x35, 0x40, 0x81, 0x87, 0x05, 0x4C, 0x89, 0xF1, 0x49, 0x8D, 0x6E, 0xD8, 0xE8, 0xBC, 0x91, 0x1E,
        0x01, 0x49, 0x8B, 0x4E, 0xF0, 0xE8, 0x73, 0x47, 0xDB, 0xFB, 0x49, 0x8B, 0x4E, 0xE8, 0x4C, 0x89, 0x79, 0x18,
        0x48, 0x89, 0x69, 0x20, 0xE8, 0x32, 0xC9, 0xDA, 0x00, 0x49, 0x83, 0xC6, 0x30, 0x49, 0xFF, 0xCC, 0x75, 0xD1,
    ],
};
/// Where the loop's append returns to.
const AFTER_APPEND: usize = 0x43C_3D6E;
/// A job's "done" byte (+20h of its record) cleared, and set.
const CLEARED: Site = Site { at: 0x55C_C04D, bytes: &[0xC6, 0x41, 0x20, 0x00] };
const DONE: Site = Site { at: 0x4DE_B5B6, bytes: &[0xC6, 0x46, 0x20, 0x01] };
/// The append as the loop calls it, a jump to its body, and that one's start:
/// r15, r14, r13, r12, rsi, rdi, rbp, rbx pushed and 48h bytes taken.
const APPEND: Site = Site { at: 0x517_06A0, bytes: &[0xE9, 0x2B, 0x3C, 0x13, 0xFB] };
const ENTRY: Site = Site {
    at: 0x2A_42D0,
    bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48],
};
/// al = 1 and past [`LIMIT`] where it is told to send; else eax = the lists
/// in the group, (put - sent) mod 256.
const COUNT: Site = Site {
    at: 0x2A_4500,
    bytes: &[
        0xB0, 0x01, 0xF6, 0xC1, 0x01, 0x75, 0x1C, 0x8B, 0x05, 0xC7, 0x19, 0x34, 0x07, 0x31, 0xC9, 0x2B, 0x05, 0xBB,
        0x19, 0x34, 0x07, 0x0F, 0x92, 0xC1, 0xC1, 0xE1, 0x08, 0x01, 0xC8,
    ],
};
/// `cmp eax, 20h / setae al`: what is replaced.
const LIMIT: Site = Site { at: 0x2A_451D, bytes: &[0x83, 0xF8, 0x20, 0x0F, 0x93, 0xC0] };
/// The callback, then the send where al says so. Only al is read of what
/// [`LIMIT`] leaves.
const CALLBACK: Site = Site { at: 0x2A_4523, bytes: &[0x48, 0x8B, 0x73, 0x18, 0x48, 0x85, 0xF6, 0x74, 0x4A] };
const SEND: Site = Site {
    at: 0x2A_4576,
    bytes: &[
        0x84, 0xC0, 0x74, 0x11, 0x48, 0x8D, 0x0D, 0x17, 0xC9, 0x33, 0x07, 0x48, 0x8D, 0x54, 0x24, 0x30, 0xE8, 0xF5,
        0x6C, 0xE1, 0x04,
    ],
};
const SITES: [&Site; 9] = [&LOOP, &CLEARED, &DONE, &APPEND, &ENTRY, &COUNT, &LIMIT, &CALLBACK, &SEND];

const USUAL: u8 = 32;
/// Fewer cost the processor more submissions than they were worth where this
/// comes from.
const EARLY: u8 = 8;

/// In place of [`LIMIT`], called: al = whether to send; rcx and the flags are
/// the only other things it changes. The append's frame of 88h bytes and this
/// call's return address lie between rsp and the append's own return address;
/// the loop's r12 (jobs left, this one included) and r14 (this job's turn, 28h
/// into its record) are where the append saved them. `gate` is
/// `hayt_gpu::frame::EARLY`: not 0 once the frame's first submission has
/// come, and the count of early sends, which only the render thread writes.
///
/// Title code by hand and not a function of ours: the runtime may be ARM64EC,
/// whose functions the title's registers do not reach as they are.
fn stub(base: usize, gate: usize) -> Vec<u8> {
    let caller = ((base + AFTER_APPEND) as u32).to_le_bytes(); // the image is far smaller than 4 GiB
    let mut code = Vec::with_capacity(80);
    let mut usual = Vec::new(); // the short jumps to the title's own comparison
    let mut jump = |code: &mut Vec<u8>, op: u8| {
        code.extend([op, 0]);
        usual.push(code.len());
    };
    code.extend([0x83, 0xF8, USUAL]); // cmp eax, 32
    jump(&mut code, 0x73); // jae usual
    code.extend([0x83, 0xF8, EARLY]); // cmp eax, 8
    jump(&mut code, 0x72); // jb usual
    code.extend([0x81, 0xBC, 0x24, 0x90, 0, 0, 0]); // cmp dword [rsp + 90h], caller
    code.extend(caller);
    jump(&mut code, 0x75); // jne usual
    code.extend([0x83, 0x7C, 0x24, 0x70, 1]); // cmp dword [rsp + 70h], 1
    jump(&mut code, 0x76); // jbe usual
    code.extend([0x48, 0x8B, 0x8C, 0x24, 0x80, 0, 0, 0]); // mov rcx, [rsp + 80h]
    code.extend([0x80, 0x79, 0x28, 0]); // cmp byte [rcx + 28h], 0: the next record's +20h
    jump(&mut code, 0x75); // jne usual
    code.extend([0x48, 0xB9]); // mov rcx, gate
    code.extend((gate as u64).to_le_bytes());
    code.extend([0x83, 0x39, 0]); // cmp dword [rcx], 0
    jump(&mut code, 0x74); // je usual
    code.extend([0xFF, 0x41, 0x04]); // inc dword [rcx + 4]
    code.extend([0xB0, 1, 0xC3]); // mov al, 1 / ret
    let to = code.len();
    code.extend(LIMIT.bytes);
    code.push(0xC3); // ret
    for from in usual {
        code[from - 1] = (to - from) as u8; // forward, under 80h
    }
    code
}

fn wanted(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Compares every site, then places the stub.
///
/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn place(base: usize, gate: usize) -> Result<(), String> {
    for site in SITES {
        // SAFETY: inside the mapped image, by contract.
        if unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) } != site.bytes {
            return Err(format!("other bytes at +{:#x}", site.at));
        }
    }
    // SAFETY: two whole instructions just compared; the one branch near them
    // (in COUNT) goes past both. The stub does what they did.
    unsafe { hayt_loader::call_stub(base + LIMIT.at, LIMIT.bytes, &stub(base, gate)) }.map_err(|e| e.to_string())
}

/// Places it in the image at `base` unless `HAYT_EARLY_SUBMIT=0`, where all
/// the code it goes by is as expected.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped; no title thread runs
/// yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, gate: &'static [AtomicU32; 2]) {
    if !wanted(std::env::var("HAYT_EARLY_SUBMIT").ok().as_deref()) {
        println!("early submit   off");
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { place(base, gate.as_ptr() as usize) } {
        Ok(()) => println!("early submit   on ({EARLY} lists, not {USUAL}, while the next job is not done)"),
        Err(why) => println!("early submit   left out ({why})"),
    }
}

/// Nothing to place elsewhere.
///
/// # Safety
/// None needed: it does nothing.
#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _gate: &'static [AtomicU32; 2]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_on_unless_turned_off() {
        for on in [None, Some(""), Some("1"), Some("on")] {
            assert!(wanted(on));
        }
        for off in ["0", "off", " FALSE ", "no"] {
            assert!(!wanted(Some(off)));
        }
    }

    /// Where the 32-bit displacement at `at` leads, from the end of its instruction.
    fn leads(site: &Site, at: usize) -> usize {
        let to = i32::from_le_bytes(site.bytes[at..at + 4].try_into().unwrap());
        (site.at + at + 4).wrapping_add_signed(to as isize)
    }

    #[test]
    fn the_sites_belong_together() {
        // The loop: its jump back, and the append it calls, by way of a jump.
        assert_eq!(AFTER_APPEND.wrapping_add_signed(9 - 0x2F), LOOP.at + 7);
        assert_eq!((leads(&LOOP, 0x29), LOOP.at + 0x2D), (APPEND.at, AFTER_APPEND));
        assert_eq!(leads(&APPEND, 1), ENTRY.at);
        // The count's two words lie together, and a forced send jumps past the limit.
        assert_eq!((leads(&COUNT, 0x11), leads(&COUNT, 9)), (0x75E_5ED0, 0x75E_5ED4));
        assert_eq!(COUNT.at + 7 + usize::from(COUNT.bytes[6]), CALLBACK.at);
        assert_eq!((COUNT.at + COUNT.bytes.len(), LIMIT.at + LIMIT.bytes.len()), (LIMIT.at, CALLBACK.at));
        // Without a callback it goes to the send, of the group those words are in.
        assert_eq!(CALLBACK.at + 9 + usize::from(CALLBACK.bytes[8]), SEND.at);
        assert_eq!(leads(&SEND, 7) + 0x5038, 0x75E_5ED0);
    }

    #[test]
    fn every_jump_leads_to_the_titles_own_comparison() {
        let code = stub(0x1_4000_0000, 0x1122_3344_5566_7788);
        let own = code.len() - LIMIT.bytes.len() - 1;
        assert_eq!(code[own..code.len() - 1], *LIMIT.bytes);
        for (at, op) in [(3, 0x73), (8, 0x72), (21, 0x75), (28, 0x76), (42, 0x75), (57, 0x74)] {
            assert_eq!((code[at], at + 2 + usize::from(code[at + 1])), (op, own), "at {at}");
        }
        assert_eq!(code[17..21], 0x443C_3D6Eu32.to_le_bytes());
        assert_eq!(code[46..54], 0x1122_3344_5566_7788u64.to_le_bytes());
    }

    /// One byte that differs anywhere leaves all of it alone; else only the comparison is replaced.
    #[cfg(windows)]
    #[test]
    fn it_goes_in_whole_or_not_at_all() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh range that holds every site, never freed; nothing runs in it.
        unsafe {
            let size = CLEARED.at + 0x1000;
            let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            for site in SITES {
                ((base + site.at) as *mut u8).copy_from_nonoverlapping(site.bytes.as_ptr(), site.bytes.len());
            }
            let read = |site: &Site| std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()).to_vec();
            for site in SITES {
                let last = (base + site.at + site.bytes.len() - 1) as *mut u8;
                *last ^= 1;
                assert!(place(base, 8).is_err(), "+{:#x}", site.at);
                *last ^= 1;
                assert_eq!(read(&LIMIT), LIMIT.bytes);
            }
            place(base, 8).unwrap();
            for site in SITES.into_iter().filter(|site| site.at != LIMIT.at) {
                assert_eq!(read(site), site.bytes, "+{:#x}", site.at);
            }
            let call = read(&LIMIT);
            assert_eq!((call[0], call[5]), (0xE8, 0x90));
            let to = i32::from_le_bytes(call[1..5].try_into().unwrap()) as isize;
            let code = stub(base, 8);
            let placed = (base + LIMIT.at + 5).wrapping_add_signed(to) as *const u8;
            assert_eq!(std::slice::from_raw_parts(placed, code.len()), code);
        }
    }

    /// The stub itself, run with the stack the append leaves it.
    #[cfg(all(target_arch = "x86_64", unix))]
    mod run {
        use super::super::*;
        use std::sync::atomic::Ordering::Relaxed;

        unsafe extern "C" {
            fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, file: i32, offset: i64) -> *mut u8;
            fn mprotect(at: *mut u8, len: usize, prot: i32) -> i32;
        }

        const BASE: usize = 0x1_4000_0000;
        const JOB: usize = 0x30;

        struct Append {
            code: usize,
            gate: Box<[AtomicU32; 2]>,
        }

        impl Append {
            fn new() -> Self {
                let gate = Box::new([AtomicU32::new(1), AtomicU32::new(0)]);
                let code = stub(BASE, gate.as_ptr() as usize);
                let anonymous = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
                // SAFETY: a fresh private page, filled and then made executable; never freed.
                let page = unsafe {
                    let page = mmap(std::ptr::null_mut(), 4096, 3, 2 | anonymous, -1, 0);
                    assert_ne!(page as isize, -1);
                    page.copy_from_nonoverlapping(code.as_ptr(), code.len());
                    assert_eq!(mprotect(page, 4096, 5), 0);
                    page
                };
                Self { code: page as usize, gate }
            }

            /// `job`: the record of the job being appended, `left` jobs with it.
            fn sends(&self, count: u32, caller: usize, left: u32, job: *const u8) -> bool {
                let mut al = u64::from(count);
                // SAFETY: the stack below is the block's own; the stub changes rax, rcx and the flags.
                unsafe {
                    std::arch::asm!(
                        "sub rsp, 0x90",
                        "mov [rsp + 0x88], {caller}",
                        "mov [rsp + 0x78], {turn}",
                        "mov [rsp + 0x68], {left}",
                        "call {code}",
                        "add rsp, 0x90",
                        caller = in(reg) caller,
                        turn = in(reg) job as usize + 0x28,
                        left = in(reg) u64::from(left),
                        code = in(reg) self.code,
                        inout("rax") al,
                        out("rcx") _,
                    );
                }
                al as u8 != 0
            }
        }

        #[test]
        fn only_an_unfinished_next_job_of_this_loop_lowers_the_limit() {
            let append = Append::new();
            let mut jobs = [0u8; 2 * JOB];
            let ours = BASE + AFTER_APPEND;
            let mut early = 0;
            for count in 0..256 {
                let usual = count >= 32;
                jobs[JOB + 0x20] = 0;
                assert_eq!(append.sends(count, ours, 2, jobs.as_ptr()), count >= 8, "{count}");
                early += u32::from((8..32).contains(&count));
                assert_eq!(append.gate[1].load(Relaxed), early);
                assert_eq!(append.sends(count, ours + 0x100, 2, jobs.as_ptr()), usual, "another caller");
                // Neither looks at a next record: there is none.
                assert_eq!(append.sends(count, ours, 1, std::ptr::null()), usual, "the wave's last");
                assert_eq!(append.sends(count, ours, 0, std::ptr::null()), usual);
                jobs[JOB + 0x20] = 1;
                assert_eq!(append.sends(count, ours, 2, jobs.as_ptr()), usual, "the next is done");
                jobs[JOB + 0x20] = 0;
                append.gate[0].store(0, Relaxed);
                assert_eq!(append.sends(count, ours, 2, jobs.as_ptr()), usual, "before the first submission");
                append.gate[0].store(1, Relaxed);
            }
            assert_eq!(append.gate[1].load(Relaxed), early, "only early sends are counted");
        }

        #[test]
        fn a_wave_goes_in_order_and_whole() {
            // 86 jobs of one list; the ninth and the last are slow. The title sends what is left at the end.
            let append = Append::new();
            let wave = |open: u32| {
                append.gate[0].store(open, Relaxed);
                let mut jobs = [[0u8; JOB]; 86];
                for (i, job) in jobs.iter_mut().enumerate() {
                    job[0x20] = u8::from(i != 8 && i != 85);
                }
                let (mut groups, mut first) = (Vec::new(), 0);
                for i in 0..jobs.len() {
                    jobs[i][0x20] = 1; // its event has come
                    let end = i + 1;
                    let record = jobs.as_flattened()[i * JOB..].as_ptr();
                    let sends = append.sends((end - first) as u32, BASE + AFTER_APPEND, (jobs.len() - i) as u32, record);
                    if sends || end == jobs.len() {
                        groups.push(first..end);
                        first = end;
                    }
                }
                groups
            };
            assert_eq!(wave(0), [0..32, 32..64, 64..86]);
            assert_eq!(wave(1), [0..8, 8..40, 40..72, 72..85, 85..86]);
        }
    }
}
