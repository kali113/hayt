//! The run-time translator against real x86-64: the instruction classes of `diff.rs` and a few more, 300 inputs each.
//!
//! `fixtures/jit_x86.txt` holds a hash of every snippet's results. On an x86-64 host this file runs the snippets
//! themselves and checks the fixture; on an arm64 host it runs their translation and checks that against the fixture,
//! so neither needs the other (or Rosetta). Every run leaves its full results in the test's temporary folder:
//! comparing the two files (per input: a, b and the output, as 64-bit words; the snippets are in `names.txt`) finds the
//! input that differs, and `x86.txt` beside them is a new fixture.
#![cfg(unix)]

mod common;

use std::ffi::c_void;
use std::io::Write as _;

use common::bits_cases::*;
use common::cases::{fp_cases, int_cases};
use common::difftest::*;
use common::forms::*;
use common::legacy_cases::*;
use common::vex_cases::*;
use iced_x86::{Code, Decoder, DecoderOptions, IcedError, Mnemonic};
use iced_x86::code_asm::*;

type Asm<'a> = &'a mut CodeAssembler;

fn store(a: Asm, x: AsmRegisterXmm) -> Result<(), IcedError> {
    a.movups(xmmword_ptr(r8 + 16), x)?;
    a.ret()
}

/// Two vectors with every lane one of the inputs: xmm2, xmm3.
fn lanes(a: Asm) -> Result<(), IcedError> {
    for (at, r) in [(32, rcx), (40, rdx), (48, rdx), (56, rcx)] {
        a.mov(qword_ptr(r8 + at), r)?;
    }
    a.movups(xmm2, xmmword_ptr(r8 + 32))?;
    a.movups(xmm3, xmmword_ptr(r8 + 48))
}

fn more_cases(v: &mut Vec<Case>) {
    let mut int = |name: &str, f: fn(Asm) -> Result<(), IcedError>| v.push(case("more", name, Kind::Int, move |a, _| f(a)));
    int("adc_high8", |a| {
        a.cmp(rcx, rdx)?;
        a.mov(rax, rcx)?;
        a.adc(ah, dl)?;
        fl(a, "czsop")?;
        done(a)
    });
    int("mul_high8", |a| {
        a.mov(rax, rcx)?;
        a.mul(dh)?;
        fl(a, "co")?;
        done(a)
    });
    int("tzcnt", |a| {
        a.tzcnt(eax, ecx)?;
        a.tzcnt(r9, rdx)?;
        a.mov(qword_ptr(r8 + 16), r9)?;
        fl(a, "cz")?;
        done(a)
    });
    int("lzcnt", |a| {
        a.lzcnt(rax, rcx)?;
        a.lzcnt(r9d, edx)?;
        a.mov(qword_ptr(r8 + 16), r9)?;
        fl(a, "cz")?;
        done(a)
    });
    int("bt_reg", |a| {
        a.mov(rax, rcx)?;
        a.bt(rax, rdx)?;
        a.setb(byte_ptr(r8 + 16))?;
        a.bts(eax, edx)?;
        a.setb(byte_ptr(r8 + 17))?;
        a.btr(rax, rcx)?;
        a.setb(byte_ptr(r8 + 18))?;
        a.btc(rax, 41)?;
        fl(a, "c")?;
        done(a)
    });
    int("bt_mem", |a| {
        a.mov(qword_ptr(r8 + 16), rcx)?;
        a.bts(dword_ptr(r8 + 16), 9)?;
        fl(a, "c")?;
        a.btr(qword_ptr(r8 + 16), 40)?;
        a.setb(byte_ptr(r8 + 5))?;
        a.mov(rax, rdx)?;
        done(a)
    });
    int("bswap", |a| {
        a.mov(rax, rcx)?;
        a.bswap(rax)?;
        a.bswap(edx)?;
        a.mov(qword_ptr(r8 + 16), rdx)?;
        done(a)
    });
    int("shift_mem_cl", |a| {
        a.mov(qword_ptr(r8 + 16), rcx)?;
        a.mov(rcx, rdx)?;
        a.cmp(rcx, 77)?;
        a.shl(word_ptr(r8 + 16), cl)?;
        a.sar(dword_ptr(r8 + 18), cl)?;
        fl(a, "zsp")?;
        a.ror(byte_ptr(r8 + 22), cl)?;
        a.rol(word_ptr(r8 + 20), cl)?;
        a.mov(rax, qword_ptr(r8 + 16))?;
        done(a)
    });
    // Flags across a block boundary, and a loop that stays in one region.
    int("loop", |a| {
        let mut top = a.create_label();
        a.xor(eax, eax)?;
        a.and(ecx, 63)?;
        a.inc(ecx)?;
        a.set_label(&mut top)?;
        a.lea(rax, ptr(rax + rax * 4 + 1))?;
        a.xor(rax, rdx)?;
        a.dec(ecx)?;
        a.jne(top)?;
        fl(a, "zso")?;
        done(a)
    });
    // A switch in a loop: every turn leaves the region by an indirect jump, with flags that are still read after it.
    int("flags_over_jump", |a| {
        let (mut top, mut on) = (a.create_label(), a.create_label());
        a.mov(r10d, 200)?;
        a.xor(eax, eax)?;
        a.lea(r11, ptr(on))?;
        a.set_label(&mut top)?;
        a.add(rcx, rdx)?;
        a.jmp(r11)?;
        a.set_label(&mut on)?;
        a.adc(rax, r10)?;
        a.sub(r10d, 1)?;
        a.jne(top)?;
        done(a)
    });
    int("frame", |a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.sub(rsp, 0x40)?;
        a.mov(qword_ptr(rbp - 8), rcx)?;
        a.mov(qword_ptr(rsp), rdx)?;
        a.push(qword_ptr(rsp))?;
        a.push(rsp)?;
        a.pop(rax)?;
        a.sub(rax, rsp)?;
        a.pop(rcx)?;
        a.xor(rcx, qword_ptr(rbp - 8))?;
        a.mov(qword_ptr(r8 + 16), rcx)?;
        a.leave()?;
        done(a)
    });
    int("addressing", |a| {
        a.mov(qword_ptr(r8 + 16), rcx)?;
        a.and(edx, 7)?;
        a.movzx(eax, byte_ptr(r8 + rdx * 1 + 16))?;
        a.lea(r9, ptr(r8 - 0x12345))?;
        a.movsx(r10d, byte_ptr(r9 + rdx * 1 + 0x12355))?;
        a.lea(r11d, ptr(ecx + edx * 2 + 5))?;
        a.add(rax, r10)?;
        a.add(rax, r11)?;
        done(a)
    });
    int("vex_int", |a| {
        a.vmovq(xmm1, rcx)?;
        a.vmovd(xmm2, edx)?;
        a.vpxor(xmm3, xmm1, xmm2)?;
        a.vpandn(xmm4, xmm3, xmm1)?;
        a.vorps(xmm5, xmm4, xmm2)?;
        a.vcvtsi2sd(xmm5, xmm3, rdx)?;
        a.vmovups(xmmword_ptr(r8 + 32), xmm5)?;
        a.vmovq(rax, xmm3)?;
        a.vmovdqa(xmm0, xmm4)?;
        a.mov(qword_ptr(r8 + 8), rax)?;
        store(a, xmm0)
    });

    // The two ways to have a signalling NaN beside a quiet one, in every lane, packed and scalar.
    macro_rules! nans {
        ($($n:literal $kind:ident $bit:literal: $ps:ident $ss:ident $vss:ident),*) => { $(
            v.push(case("more", concat!("nan_", $n), Kind::$kind, |a, _| {
                for (r, first) in [(rcx, true), (rdx, false)] {
                    if first { a.btr(r, $bit)?; }
                    a.xor(r, 1)?;
                }
                lanes(a)?;
                a.movaps(xmm4, xmm2)?;
                a.$ps(xmm4, xmm3)?;
                a.movups(xmmword_ptr(r8 + 64), xmm4)?;
                a.movaps(xmm4, xmm3)?;
                a.$ps(xmm4, xmmword_ptr(r8 + 32))?;
                a.movups(xmmword_ptr(r8 + 80), xmm4)?;
                a.$vss(xmm5, xmm3, xmm2)?;
                a.movups(xmmword_ptr(r8 + 96), xmm5)?;
                a.$ss(xmm2, xmm3)?;
                store(a, xmm2)
            }));
        )* };
    }
    nans!("addps" Fl 22: addps addss vaddss, "subps" Fl 22: subps subss vsubss, "mulps" Fl 22: mulps mulss vmulss, "divps" Fl 22: divps divss vdivss,
        "addpd" Db 51: addpd addsd vaddsd, "subpd" Db 51: subpd subsd vsubsd, "mulpd" Db 51: mulpd mulsd vmulsd, "divpd" Db 51: divpd divsd vdivsd);
    v.push(case("more", "nan_min_max_sqrt", Kind::Db, |a, _| {
        a.btr(rcx, 51)?;
        lanes(a)?;
        a.vminsd(xmm4, xmm2, xmm3)?;
        a.vmaxsd(xmm5, xmm3, xmm2)?;
        a.vsqrtsd(xmm1, xmm3, xmm2)?;
        a.vmovsd_3(xmm3, xmm1, xmm4)?;
        a.movups(xmmword_ptr(r8 + 64), xmm3)?;
        a.vcvtsd2ss(xmm4, xmm1, xmm2)?;
        a.vcvtss2sd(xmm3, xmm5, xmm4)?;
        a.movups(xmmword_ptr(r8 + 80), xmm3)?;
        a.vucomisd(xmm2, xmm1)?;
        fl(a, "czsop")?;
        store(a, xmm5)
    }));
}

// ---- running the snippets ----

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
}
const PRIVATE_ANON: i32 = if cfg!(target_os = "macos") { 0x1002 } else { 0x22 };

fn map(bytes: &[u8], prot: i32) -> *mut u8 {
    // SAFETY: a fresh anonymous mapping, filled within its length.
    unsafe {
        let p = mmap(std::ptr::null_mut(), bytes.len().next_multiple_of(0x4000), prot, PRIVATE_ANON, -1, 0);
        assert!(p as isize != -1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast(), bytes.len());
        p.cast()
    }
}

#[cfg(target_arch = "x86_64")]
mod host {
    /// The fixtures are an Intel processor's: AMD's `rcpps` and `rsqrtps` tables differ.
    pub fn can_judge() -> bool {
        // SAFETY: every x86-64 processor has leaf 0.
        #[allow(unused_unsafe)]
        let v = unsafe { std::arch::x86_64::__cpuid(0) };
        (v.ebx, v.edx, v.ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("movbe")
            && is_x86_feature_detected!("vaes")
            && is_x86_feature_detected!("vpclmulqdq")
    }
    pub fn load(blob: &[u8]) -> u64 {
        super::map(blob, 7) as u64
    }
    pub fn int(at: u64, a: u64, b: u64, out: *mut u8) {
        // SAFETY: a snippet of this file, with its calling convention.
        unsafe { std::mem::transmute::<usize, extern "win64" fn(u64, u64, *mut u8)>(at as usize)(a, b, out) }
    }
    pub fn fp(at: u64, a: u64, b: u64, out: *mut u8) {
        let (a, b) = (f64::from_bits(a), f64::from_bits(b));
        // SAFETY: as above.
        unsafe { std::mem::transmute::<usize, extern "win64" fn(f64, f64, *mut u8)>(at as usize)(a, b, out) }
    }
}

#[cfg(target_arch = "aarch64")]
mod host {
    use std::cell::{Cell, RefCell};
    use std::ffi::c_void;
    use std::sync::{LazyLock, RwLock};

    use hayt_recomp::jit::run::{Jit, Runtime};

    /// Rt.h's `Cpu`.
    #[repr(C)]
    pub struct Cpu {
        pub r: [u64; 16],
        pub x: [[u64; 2]; 16],
        pub xh: [[u64; 2]; 16],
        pub gs_base: u64,
        pub rip: u64,
    }
    const _: () = assert!(size_of::<Cpu>() == hayt_recomp::jit::CPU_SIZE);

    static CODE: RwLock<Vec<(u64, usize)>> = RwLock::new(vec![]);
    pub fn can_judge() -> bool {
        true
    }
    thread_local! {
        /// The address the dispatcher "has lifted code for", and how often it was called.
        pub static LIFTED: Cell<(u64, u32)> = const { Cell::new((0, 0)) };
        static STACK: RefCell<Vec<u64>> = RefCell::new(vec![0; 1 << 17]);
    }

    fn resolves(t: u64) -> bool {
        LIFTED.get().0 == t
    }
    fn code_at(t: u64) -> Option<(u64, usize)> {
        CODE.read().unwrap().iter().copied().find(|&(b, n)| (b..b + n as u64).contains(&t))
    }
    unsafe fn dispatch(cpu: *mut c_void, t: u64) {
        if resolves(t) {
            LIFTED.set((t, LIFTED.get().1 + 1));
            // SAFETY: the translator passes the live Cpu. A callee that returns rcx + 1000.
            let c = unsafe { &mut *cpu.cast::<Cpu>() };
            c.r[0] = c.r[1] + 1000;
            c.r[4] += 8;
            return;
        }
        // SAFETY: what the runtime's fallback does.
        unsafe { JIT.run(cpu, t) }.unwrap();
    }
    pub static JIT: LazyLock<Jit> = LazyLock::new(|| Jit::new(Runtime { resolves, dispatch, code_at, ldmxcsr, stmxcsr }));

    /// No snippet here sets the mode (`diff_mxcsr.rs` does, with the runtime's own).
    unsafe extern "C" fn ldmxcsr(_: u32) {}
    unsafe extern "C" fn stmxcsr() -> u32 {
        0x1f80
    }

    pub fn load(blob: &[u8]) -> u64 {
        let p = super::map(blob, 3) as u64;
        CODE.write().unwrap().push((p, blob.len()));
        p
    }
    pub fn call(at: u64, set: impl FnOnce(&mut Cpu)) -> Result<Cpu, String> {
        // SAFETY: plain data.
        let mut c: Cpu = unsafe { std::mem::zeroed() };
        let top = STACK.with_borrow_mut(|s| s.as_mut_ptr() as u64 + 8 * s.len() as u64 - 0x100) & !15;
        c.r[4] = top + 8;
        set(&mut c);
        // SAFETY: a live Cpu, a stack and a snippet of this file.
        unsafe { JIT.run((&raw mut c).cast(), at) }?;
        assert_eq!(c.r[4], top + 16, "the return address is popped");
        Ok(c)
    }
    pub fn int(at: u64, a: u64, b: u64, out: *mut u8) {
        call(at, |c| (c.r[1], c.r[2], c.r[8]) = (a, b, out as u64)).unwrap();
    }
    pub fn fp(at: u64, a: u64, b: u64, out: *mut u8) {
        call(at, |c| (c.x[0][0], c.x[1][0], c.r[8]) = (a, b, out as u64)).unwrap();
    }
}

/// The inputs of the C driver in `common/difftest.rs`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn int(&mut self) -> u64 {
        match self.next() % 10 {
            0 => 0,
            1 => self.next() % 4,
            2 => u64::MAX - self.next() % 3,
            3 => (1 << 63) + self.next() % 3 - 1,
            4 => 0x7fff_ffff + self.next() % 3 - 1,
            5 => 0x8000_0000 + self.next() % 3 - 1,
            6 => self.next() & 0xff,
            7 => self.next() & 0xffff,
            _ => self.next(),
        }
    }
    fn double(&mut self) -> u64 {
        const SPECIAL: [u64; 16] = [
            0, 1 << 63, 0x3ff << 52, 0xbff << 52, 0x7ff << 52, 0xfff << 52, 0x7ff8 << 48, 0xfff8 << 48, 1, 0x000f_ffff_ffff_ffff,
            0x7fef_ffff_ffff_ffff, 0x3fe << 52, 0x434 << 52, 0xc3e << 52, 0x41df_ffff_ffc0_0000, 0xc1e << 52,
        ];
        let b = match self.next() % 4 {
            0 => SPECIAL[self.next() as usize % 16],
            1 => ((self.next() % 2001) as f64 - 1000.0).to_bits(),
            2 => (self.next() as i64 as f64 / (1 + self.next() % 100_000) as f64).to_bits(),
            _ => self.next(),
        };
        if f64::from_bits(b).is_nan() { b & 1 << 63 | 0x7ff8 << 48 } else { b }
    }
    fn single(&mut self) -> u64 {
        const SPECIAL: [u32; 16] = [
            0, 1 << 31, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0000, 1, 0x007f_ffff, 0x7f7f_ffff,
            0x4b80_0000, 0xcf00_0000, 0x4eff_ffff, 0x0080_0000, 0x4049_0fdb,
        ];
        let b = match self.next() % 4 {
            0 => SPECIAL[self.next() as usize % 16],
            1 => ((self.next() % 2001) as f32 - 1000.0).to_bits(),
            2 => (self.next() as i64 as f32 / (1 + self.next() % 100_000) as f32).to_bits(),
            _ => self.next() as u32,
        };
        u64::from(if f32::from_bits(b).is_nan() { b & 1 << 31 | 0x7fc0_0000 } else { b })
    }
}

/// Aligned as an SSE or AVX memory operand has to be.
#[repr(align(32))]
struct Out([u64; 256]);

/// Runs each group of snippets on so many inputs and compares a hash of its results with `fixture` (see the top of the file).
/// A snippet's group is its `class` if `by_class`, else itself. `WORDS` is how much of the output counts.
fn check<const WORDS: usize>(label: &str, cases: &[Case], inputs: usize, by_class: bool, fixture: &str) {
    if !host::can_judge() {
        eprintln!("skipped: the fixtures need an Intel processor with AVX2, FMA and VAES");
        return;
    }
    let (blob, spans) = assemble(cases);
    let base = host::load(&blob);
    let mut hashes: std::collections::BTreeMap<String, u64> = Default::default();
    let dir = common::workdir(label);
    let mut full = std::io::BufWriter::new(std::fs::File::create(dir.join(format!("{}.bin", std::env::consts::ARCH))).unwrap());
    for (c, &(at, _)) in cases.iter().zip(&spans) {
        if c.kind == Kind::Helper {
            continue;
        }
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        let hash = hashes.entry(if by_class { c.class.into() } else { c.name.clone() }).or_insert(0xcbf2_9ce4_8422_2325);
        for _ in 0..inputs {
            let mut input = || match c.kind {
                Kind::Int | Kind::Wide => rng.int(),
                Kind::Fl | Kind::WideFl => rng.single() | rng.single() << 32,
                _ => rng.double(),
            };
            let (a, mut b) = (input(), input());
            if rng.next().is_multiple_of(6) {
                b = a;
            }
            let mut out = Out([0; 256]);
            let p = out.0.as_mut_ptr().cast();
            if c.kind == Kind::Fp { host::fp(base + u64::from(at), a, b, p) } else { host::int(base + u64::from(at), a, b, p) }
            for w in [a, b].iter().chain(&out.0[..WORDS]) {
                full.write_all(&w.to_le_bytes()).unwrap();
                *hash = (*hash ^ w).wrapping_mul(0x100_0000_01b3);
                *hash ^= *hash >> 29;
            }
        }
    }
    full.flush().unwrap();
    let names: Vec<&str> = cases.iter().filter(|c| c.kind != Kind::Helper).map(|c| c.name.as_str()).collect();
    std::fs::write(dir.join("names.txt"), names.join("\n")).unwrap();
    let hashes: Vec<String> = hashes.iter().map(|(n, h)| format!("{n} {h:016x}")).collect();
    std::fs::write(dir.join("x86.txt"), hashes.join("\n") + "\n").unwrap();
    let known: std::collections::HashSet<&str> = fixture.lines().collect();
    let wrong: Vec<_> = hashes.iter().filter(|l| !known.contains(l.as_str())).collect();
    assert!(wrong.is_empty(), "{} differ from x86 (all results: {}): {wrong:?}", wrong.len(), dir.display());
    assert_eq!(hashes.len(), known.len());
    eprintln!("{} snippets x {inputs} inputs matched", cases.len());
}

#[test]
fn translated_instruction_classes_match_x86() {
    let mut cases = vec![];
    int_cases(&mut cases);
    fp_cases(&mut cases);
    more_cases(&mut cases);
    for add in [
        lock_cases, bt_cases, bmi_cases, misc_cases, legacy_cases, aes_cases, arith_cases, imm_cases, move_cases, lane_cases,
        shift_cases, flag_cases, convert_cases, fma_cases,
    ] {
        add(&mut cases);
    }
    check::<32>("jit", &cases, 300, false, include_str!("fixtures/jit_x86.txt"));
}

/// Every form of every instruction the translator has (registers, immediates, the same register twice, aligned and
/// misaligned memory), with all registers, the flags and a block of memory set before and compared after.
#[test]
fn every_translated_form_matches_x86() {
    let mut cases = vec![];
    for code in Code::values() {
        for (k, (_, _, ins)) in forms_of(code).into_iter().enumerate() {
            let Some(bytes) = encode(&ins) else { continue };
            let i = Decoder::new(64, &bytes, DecoderOptions::NONE).decode();
            // The result of `lea` is an address of this process.
            if !hayt_recomp::jit::supports(&i) || i.mnemonic() == Mnemonic::Lea {
                continue;
            }
            let class: &'static str = Box::leak(format!("{code:?}").into_boxed_str());
            let kind = kind_of(&format!("{:?}", code.mnemonic()).to_lowercase());
            cases.push(case(class, format!("{code:?}_{k}"), kind, snippet(bytes, defined_flags(&i))));
        }
    }
    check::<128>("jit_forms", &cases, 30, true, include_str!("fixtures/jit_forms_x86.txt"));
}

#[cfg(target_arch = "aarch64")]
mod stops {
    use super::*;

    fn load(f: impl FnOnce(Asm) -> Result<(), IcedError>) -> u64 {
        let mut a = CodeAssembler::new(64).unwrap();
        f(&mut a).unwrap();
        host::load(&a.assemble(0).unwrap())
    }

    #[test]
    fn an_unsupported_instruction_stops_only_when_it_is_reached() {
        let at = load(|a| {
            let mut skip = a.create_label();
            a.test(rcx, rcx)?;
            a.je(skip)?;
            a.mov(rax, rdx)?;
            a.fsin()?;
            a.set_label(&mut skip)?;
            a.mov(eax, 7)?;
            a.ret()
        });
        assert_eq!(host::call(at, |_| ()).unwrap().r[0], 7);
        let e = host::call(at, |c| c.r[1] = 1).err().unwrap();
        assert!(e.contains("fsin") && e.contains("not supported"), "{e}");
        for f in [
            (|a: Asm| a.std()) as fn(Asm) -> Result<(), IcedError>,
            |a| a.vaddps(zmm0, zmm1, zmm2),
            |a| a.vpcmpistri(xmm0, xmm1, 0),
            |a| a.mov(rax, qword_ptr(rcx).fs()),
            |a| a.fld1(),
            |a| a.int3(),
            |a| a.ud2(),
        ] {
            let e = host::call(load(f), |_| ()).err().unwrap();
            assert!(e.contains("not supported"), "{e}");
        }
    }

    #[test]
    fn divide_errors_missing_flags_and_the_end_of_the_code_stop() {
        let at = load(|a| {
            a.mov(rax, rcx)?;
            a.idiv(r8)?;
            a.ret()
        });
        let div = |lo: u64, hi: u64, by: u64| host::call(at, |c| (c.r[1], c.r[2], c.r[8]) = (lo, hi, by));
        assert_eq!(div(-7i64 as u64, u64::MAX, 2).unwrap().r[0] as i64, -3);
        for (lo, hi, by) in [(1, 0, 0), (1 << 63, u64::MAX, u64::MAX), (0, 5, 9)] {
            assert!(div(lo, hi, by).err().unwrap().contains("divides by zero"));
        }
        assert!(host::call(load(|a| a.div(cl)), |_| ()).err().unwrap().contains("divides by zero"));
        let e = host::call(load(|a| a.adc(rax, rcx)), |_| ()).err().unwrap();
        assert!(e.contains("needs flags"), "{e}");
        // Three bytes, then the end: that address goes to the dispatcher.
        let at = load(|a| a.add(rcx, rcx));
        host::LIFTED.set((at + 3, 0));
        assert_eq!(host::call(at, |c| c.r[1] = 4).unwrap().r[0], 1008);
    }

    /// Runs code with rcx, rdx and r8 set.
    fn run3(at: u64, a: u64, b: u64, c: u64) -> Result<host::Cpu, String> {
        host::call(at, |cpu| (cpu.r[1], cpu.r[2], cpu.r[8]) = (a, b, c))
    }

    #[test]
    fn accesses_at_every_misalignment() {
        let copy = load(|a| {
            a.mov(rax, qword_ptr(rcx))?;
            a.mov(qword_ptr(rdx), rax)?;
            a.mov(eax, dword_ptr(rcx + 8))?;
            a.mov(dword_ptr(rdx + 8), eax)?;
            a.movzx(eax, word_ptr(rcx + 12))?;
            a.mov(word_ptr(rdx + 12), ax)?;
            a.movups(xmm0, xmmword_ptr(rcx + 14))?;
            a.movups(xmmword_ptr(rdx + 14), xmm0)?;
            a.ret()
        });
        let add = load(|a| {
            a.mov(eax, 1)?;
            a.lock().xadd(qword_ptr(rcx), rax)?;
            a.ret()
        });
        #[repr(align(64))]
        struct Buf([u8; 128]);
        for at in 0..32 {
            let from = Buf(std::array::from_fn(|k| (k * 7 % 251 + 1) as u8));
            let mut to = Buf([0; 128]);
            run3(copy, from.0.as_ptr() as u64 + at, to.0.as_mut_ptr() as u64 + 31 - at, 0).unwrap();
            let (f, t) = (at as usize, 31 - at as usize);
            assert_eq!(to.0[t..t + 30], from.0[f..f + 30]);
            assert!(to.0[..t].iter().chain(&to.0[t + 30..]).all(|&b| b == 0));
            // A locked instruction works at any address inside a 16-byte line, and stops by name across two.
            let got = run3(add, to.0.as_mut_ptr() as u64 + at, 0, 0);
            if at % 16 <= 8 {
                got.unwrap();
            } else {
                assert!(got.err().unwrap().contains("crosses a 16-byte line"));
            }
        }
    }

    #[test]
    fn locked_instructions_do_not_lose_each_others_writes() {
        let at = load(|a| {
            let (mut top, mut again) = (a.create_label(), a.create_label());
            a.set_label(&mut top)?;
            a.lock().inc(dword_ptr(rcx))?;
            a.lock().add(word_ptr(rcx + 4), 3)?;
            a.mov(eax, dword_ptr(rcx + 8))?;
            a.set_label(&mut again)?;
            a.lea(r9d, ptr(rax + 5))?;
            a.lock().cmpxchg(dword_ptr(rcx + 8), r9d)?;
            a.jne(again)?;
            a.stc()?;
            a.lock().adc(qword_ptr(rcx + 16), 0)?;
            a.mov(eax, 1)?;
            a.lock().xadd(byte_ptr(rcx + 24), al)?;
            a.lock().neg(qword_ptr(rcx + 32))?;
            a.dec(rdx)?;
            a.jne(top)?;
            a.ret()
        });
        let mut m = [0u64, 0, 0, 0, 9];
        let p = m.as_mut_ptr() as u64;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| run3(at, p, 2000, 0).unwrap());
            }
        });
        assert_eq!(m, [8000 | (24000 & 0xffff) << 32, 40000, 8000, 8000 & 0xff, 9]);
    }

    #[test]
    fn repeated_moves_and_stores_are_bytewise_also_when_they_overlap() {
        let movs = load(|a| {
            a.mov(rdi, rcx)?;
            a.mov(rsi, rdx)?;
            a.mov(rcx, r8)?;
            a.rep().movsb()?;
            a.ret()
        });
        let stos = load(|a| {
            a.mov(rdi, rcx)?;
            a.mov(eax, edx)?;
            a.mov(rcx, r8)?;
            a.rep().stosd()?;
            a.ret()
        });
        let start: Vec<u8> = (0..512).map(|k| (k * 31 % 251) as u8).collect();
        for n in [0usize, 1, 31, 32, 33, 64, 100, 200] {
            for (to, from) in [(0usize, 256usize), (256, 0), (101, 100), (100, 101), (131, 100), (132, 100), (100, 132), (140, 100)] {
                let (mut got, mut want) = (start.clone(), start.clone());
                for k in 0..n {
                    want[to + k] = want[from + k];
                }
                let p = got.as_mut_ptr() as u64;
                let c = run3(movs, p + to as u64, p + from as u64, n as u64).unwrap();
                assert_eq!(got, want, "{n} bytes from {from} to {to}");
                assert_eq!((c.r[7], c.r[6], c.r[1]), (p + (to + n) as u64, p + (from + n) as u64, 0));
            }
            let mut got = start.clone();
            let c = run3(stos, got.as_mut_ptr() as u64 + 3, 0x0403_0201, n as u64 / 4).unwrap();
            let end = 3 + n / 4 * 4;
            assert!(got[3..end].iter().enumerate().all(|(k, &b)| b as usize == k % 4 + 1));
            assert!(got[..3] == start[..3] && got[end..] == start[end..]);
            assert_eq!(c.r[7], got.as_ptr() as u64 + end as u64);
        }
    }

    #[test]
    fn calls_and_jumps_to_lifted_code_go_to_the_dispatcher_and_gs_reads_the_teb() {
        let teb = [0u64, 0, 0, 0, 0, 0, 42];
        let mut lifted = 0;
        let at = load(|a| {
            a.sub(rsp, 40)?;
            a.call(rdx)?;
            a.add(rax, qword_ptr(0x30).gs())?;
            a.add(rsp, 40)?;
            a.mov(rcx, rax)?;
            a.jmp(rdx)
        });
        let c = host::call(at, |c| {
            lifted = at + 0x10_0000;
            host::LIFTED.set((lifted, 0));
            (c.r[1], c.r[2], c.gs_base) = (5, lifted, teb.as_ptr() as u64);
        })
        .unwrap();
        assert_eq!(c.r[0], 5 + 1000 + 42 + 1000);
        assert_eq!(host::LIFTED.get(), (lifted, 2));
    }
}
