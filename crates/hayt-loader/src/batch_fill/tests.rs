use super::*;
use crate::masked;
use hayt_pe::ImageInfo;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
};

const STORE: usize = AT + BEFORE + 69;

struct Pages(usize, usize);

impl Pages {
    fn new(len: usize) -> Self {
        // SAFETY: a fresh allocation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        assert_ne!(at, 0);
        Self(at, len)
    }

    fn put(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.1);
        // SAFETY: inside the allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.0 + at) as *mut u8, bytes.len()) };
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the allocation.
        unsafe { std::slice::from_raw_parts(self.0 as *const u8, self.1) }
    }

    fn title() -> Self {
        let image = Self::new(AT + 0x1000);
        image.put(AT, &CODE);
        image
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: made in `new`.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

fn decoded(code: &[u8]) -> Vec<Instruction> {
    let all: Vec<_> = Decoder::with_ip(64, code, 0, DecoderOptions::NONE).into_iter().collect();
    assert!(all.iter().all(|i| !i.is_invalid()));
    assert_eq!(all.iter().map(Instruction::len).sum::<usize>(), code.len());
    all
}

#[test]
fn every_branch_of_the_new_loop_lands_on_an_instruction_or_past_the_old_one() {
    let code = decoded(&PLAIN);
    let mut out = 0;
    for i in code.iter().filter(|i| i.flow_control() != FlowControl::Next) {
        let to = i.near_branch64() as usize;
        out += usize::from(to == LOOP + AFTER);
        assert!(to == LOOP + AFTER || code.iter().any(|i| i.ip() as usize == to), "{to}");
    }
    assert_eq!(out, 2);
    assert_eq!(code.last().unwrap().flow_control(), FlowControl::UnconditionalBranch, "nothing runs into the traps");
    // The title's own loop ends in its branch to its start, and nothing else in it branches.
    let old = decoded(&CODE[BEFORE..BEFORE + LOOP]);
    let branches: Vec<_> = old.iter().filter(|i| i.flow_control() != FlowControl::Next).collect();
    assert!(matches!(branches[..], [i] if i.near_branch64() == 0));
}

/// An image whose code is one section that covers the title's loop, and its file.
fn image_file() -> (ImageInfo, Vec<u8>) {
    let start = AT & !0xfff;
    let mut file = vec![0u8; 0x1000];
    file[AT - start..AT - start + CODE.len()].copy_from_slice(&CODE);
    // A masked store elsewhere: vpmaskmovd [rax], ymm7, ymm6.
    file[0x40..0x45].copy_from_slice(&[0xc4, 0xe2, 0x45, 0x8e, 0x30]);
    let info = ImageInfo {
        machine: hayt_pe::MACHINE_AMD64,
        characteristics: 0,
        timestamp: 0,
        subsystem: 0,
        dll_characteristics: 0,
        image_base: 0,
        size_of_image: 0,
        entry_rva: 0,
        stack_reserve: 0,
        stack_commit: 0,
        sections: vec![hayt_pe::SectionInfo {
            name: ".text".into(),
            rva: start as u32,
            virtual_size: 0x1000,
            file_offset: 0,
            file_size: 0x1000,
            characteristics: hayt_pe::layout::section_flags::MEM_EXECUTE,
        }],
        imports: Vec::new(),
        delay_imports: Vec::new(),
        exports: Vec::new(),
        tls: None,
        has_relocations: false,
        has_exception_table: false,
        has_load_config: false,
        codeview: None,
    };
    (info, file)
}

#[test]
fn the_patch_of_masked_stores_leaves_the_new_loop_alone() {
    let (info, file) = image_file();
    let start = AT & !0xfff;
    assert!(masked::masked_stores(&info, &file).iter().any(|m| m.rva as usize == STORE));
    for which in ["all", "all,25d8912"] {
        let wanted = masked::wanted_from(Some(which));
        // Without ours both stores are patched, as before.
        let image = Pages::new(AT + 0x1000);
        image.put(start, &file);
        assert_eq!(masked::patch(image.0 as u64, &info, &file, &wanted), 2);
        assert_eq!(image.bytes()[STORE], 0xe9);
        // With ours only the other one.
        let image = Pages::new(AT + 0x1000);
        image.put(start, &file);
        // SAFETY: an image of ours.
        unsafe { put_in(image.0, image.1) }.unwrap();
        assert_eq!(masked::patch(image.0 as u64, &info, &file, &wanted), 1);
        assert_eq!(image.bytes()[start + 0x40], 0xe9);
        assert_eq!(image.bytes()[AT + BEFORE..AT + BEFORE + LOOP], plain_loop());
    }
}

#[test]
fn only_the_loop_is_written_and_only_over_the_known_code() {
    let image = Pages::title();
    let mut wanted = image.bytes().to_vec();
    // SAFETY: an image of ours.
    unsafe { put_in(image.0, image.1) }.unwrap();
    wanted[AT + BEFORE..AT + BEFORE + LOOP].copy_from_slice(&plain_loop());
    assert!(image.bytes() == wanted);
    // SAFETY: as above; a second time, and an image that ends inside the code.
    assert!(unsafe { put_in(image.0, image.1) }.is_err() && unsafe { put_in(image.0, AT + CODE.len() - 1) }.is_err());
    assert!(image.bytes() == wanted);
    let image = Pages::title();
    for at in 0..CODE.len() {
        image.put(AT + at, &[CODE[at] ^ 1]);
        // SAFETY: as above.
        assert!(unsafe { put_in(image.0, image.1) }.is_err(), "byte {at}");
        assert_eq!(image.bytes()[AT + BEFORE + usize::from(at == BEFORE)], CODE[BEFORE + usize::from(at == BEFORE)]);
        image.put(AT + at, &[CODE[at]]);
    }
    assert_eq!(image.bytes()[AT..AT + CODE.len()], CODE);
}

/// `code` from the loop's start to what follows it, run with the registers that the title's code before it leaves:
/// RCX and R14 as they are at the end.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn run(code: &Pages, to: usize, n: u32, value: u32) -> (u64, usize) {
    let last = [u64::from(n).wrapping_sub(1) ^ 1 << 63; 4];
    let (low, high, sign, ones, value) = ([0u64, 1, 2, 3], [4u64, 5, 6, 7], [1u64 << 63; 4], [u64::MAX; 4], [value; 8]);
    let (rcx, r14);
    // SAFETY: code that ends in `ret`, uses no stack and changes nothing but what is named.
    unsafe {
        std::arch::asm!(
            "vmovdqu ymm0, [{value}]",
            "vmovdqu ymm1, [{last}]",
            "vmovdqu ymm4, [{low}]",
            "vmovdqu ymm5, [{high}]",
            "vmovdqu ymm7, [{sign}]",
            "vmovdqu ymm8, [{ones}]",
            "call {code}",
            "vzeroupper",
            value = in(reg) value.as_ptr(), last = in(reg) last.as_ptr(), low = in(reg) low.as_ptr(),
            high = in(reg) high.as_ptr(), sign = in(reg) sign.as_ptr(), ones = in(reg) ones.as_ptr(), code = in(reg) code.0,
            inout("rcx") u64::from(n) => rcx, inout("r14") to => r14, inout("rax") 0u64 => _,
            inout("rdx") (u64::from(n) + 7) & !7 => _,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _, out("xmm5") _, out("xmm7") _,
            out("xmm8") _,
        );
    }
    (rcx, r14)
}

#[cfg(target_arch = "x86_64")]
#[test]
fn for_every_count_the_new_loop_writes_what_the_title_s_does() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    const GUARD: u8 = 0xa5;
    let (old, new) = (Pages::new(0x1000), Pages::new(0x1000));
    old.put(0, &CODE[BEFORE..]);
    new.put(0, &CODE[BEFORE..]);
    new.put(0, &plain_loop());
    for code in [&old, &new] {
        code.put(LOOP + AFTER, &[0xc3]);
    }
    for n in (1..=2100u32).chain([4095, 4096, 4097, 65_535, 65_536, 65_543]) {
        // The title's lists lie on 4 bytes; the last two shifts do not.
        for shift in [0usize, 4, 8, 12, 20, 28, 60, 1, 7] {
            if n > 300 && shift != 4 {
                continue;
            }
            let value = 0x8000_0001 ^ n.wrapping_mul(0x9e37_79b9);
            let mut wanted = vec![GUARD; 192 + n as usize * 4];
            for word in wanted[64 + shift..][..n as usize * 4].as_chunks_mut::<4>().0 {
                *word = value.to_le_bytes();
            }
            for (code, whose) in [(&old, "the title's"), (&new, "ours")] {
                let mut list = vec![GUARD; wanted.len()];
                let to = list.as_mut_ptr() as usize + 64 + shift;
                assert_eq!(run(code, to, n, value), (u64::from(n), to), "{whose}, {n} at {shift}");
                assert!(list == wanted, "{whose}, {n} at {shift}");
            }
        }
    }
}
