//! Random instruction sequences, not single forms: made-up x86-64 programs of a few small functions (flags carried
//! across instructions and blocks, partial registers, calls with register summaries, jump tables, loops, tail calls,
//! stack and overlapping or page-crossing memory) run as x86-64 under Rosetta 2, as lifted arm64 built with the
//! native host's flags, and through the run-time translator. Registers, vector registers and memory must agree.
//!
//! One fixed seed by default. The long mode: `HAYT_FUZZ_SEQ=<first seed>:<batches> cargo test -p hayt-recomp
//! --test fuzz_seq -- --nocapture`. A failing program is minimised and printed.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::fmt::Write as _;
use std::process::Command;
use std::sync::{LazyLock, RwLock};

use common::*;
use hayt_recomp::analyze::find_jump_tables_with;
use hayt_recomp::image::Func;
use hayt_recomp::jit::run::{Jit, Runtime};
use hayt_recomp::lift::{Ctx, FuncIn, compute_summaries, lift_function, lift_unit, settle_fast_calls};
use iced_x86::code_asm::*;
use iced_x86::{
    BlockEncoderOptions, Code, Decoder, DecoderOptions, Encoder, EncodingKind, FlowControl, Formatter, IcedError,
    Instruction, InstructionInfoFactory, IntelFormatter, MemoryOperand, Mnemonic, OpAccess, OpCodeOperandKind, OpKind,
    Register, RepPrefixKind, RflagsBits,
};

const BASE: u64 = 0x1_4000_0000;
const DATA: u64 = 0x1000_0000_0000;
const STACK: u64 = 0x2000_0000_0000;
/// What r15 holds: 64 bytes before a 16 KiB boundary.
const D: u64 = DATA + 0x4000 - 64;
const SP: u64 = STACK + 0x8_0000;
const WINDOW: usize = 4096;
const STATE: usize = 16 * 8 + 16 * 32 + WINDOW;
const INPUTS: usize = 16;

const FIVE: u32 = RflagsBits::CF | RflagsBits::PF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3);
        r.next();
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn n(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.n(v.len())]
    }
    fn int(&mut self) -> u64 {
        match self.n(10) {
            0 => 0,
            1 => self.next() % 4,
            2 => u64::MAX - self.next() % 3,
            3 => (1u64 << 63).wrapping_add(self.next() % 3).wrapping_sub(1),
            4 => 0x7fff_ffff + self.next() % 3 - 1,
            5 => 0x8000_0000 + self.next() % 3 - 1,
            6 => self.next() & 0xff,
            7 => self.next() & 0xffff,
            _ => self.next(),
        }
    }
    fn single(&mut self) -> u32 {
        const SPECIAL: [u32; 14] = [
            0, 1 << 31, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 1, 0x007f_ffff, 0x7f7f_ffff, 0x4b00_0000,
            0xcf00_0000, 0x4eff_ffff, 0x0080_0000, 0x3f00_0000,
        ];
        let b = match self.n(4) {
            0 => self.pick(&SPECIAL),
            1 => ((self.next() % 2001) as f32 - 1000.0).to_bits(),
            2 => (self.next() as i64 as f32 / (1 + self.next() % 100_000) as f32).to_bits(),
            _ => self.next() as u32,
        };
        if f32::from_bits(b).is_nan() { b & 1 << 31 | 0x7fc0_0000 } else { b }
    }
    /// A vector or memory qword. No NaNs with payloads: which one propagates is no concern of this test.
    fn vec64(&mut self) -> u64 {
        let v = match self.n(3) {
            0 => self.int(),
            1 => {
                let d = match self.n(3) {
                    0 => (self.next() % 2001) as f64 - 1000.0,
                    1 => self.next() as i64 as f64 / (1 + self.next() % 100_000) as f64,
                    _ => f64::from(f32::from_bits(self.single())),
                };
                d.to_bits()
            }
            _ => u64::from(self.single()) | u64::from(self.single()) << 32,
        };
        let half = |h: u32| if f32::from_bits(h).is_nan() { 0x7fc0_0000 } else { h };
        let v = u64::from(half(v as u32)) | u64::from(half((v >> 32) as u32)) << 32;
        if f64::from_bits(v).is_nan() { 0x7ff8 << 48 } else { v }
    }
}

// ---- the program ----

#[derive(Clone)]
enum Node {
    /// Straight-line instructions that stay together.
    Op(Vec<Instruction>),
    /// `j<cc>` over the body.
    If(usize, Vec<Node>),
    /// `mov r13d, n`, the body, `dec r13d`, `jnz`.
    Loop(u32, Vec<Node>),
    /// A four-way switch through a table, on the low bits of a register.
    Switch(Register, Vec<Vec<Node>>),
    /// Call of function `n`, directly or through r11.
    Call(usize, bool),
}

#[derive(Clone)]
struct Function {
    /// Registers only: the shape that gets the direct `fc_` form.
    pure: bool,
    body: Vec<Node>,
    tail: Option<usize>,
}

#[derive(Clone)]
struct Program {
    funcs: Vec<Function>,
}

const GPRS: [Register; 13] = [
    Register::RAX, Register::RCX, Register::RDX, Register::RBX, Register::RBP, Register::RSI, Register::RDI,
    Register::R8, Register::R9, Register::R10, Register::R11, Register::R12, Register::R14,
];
const PURE_GPRS: [Register; 7] =
    [Register::RAX, Register::RCX, Register::RDX, Register::R8, Register::R9, Register::R10, Register::R11];
const NONVOLATILE: [Register; 7] =
    [Register::RBX, Register::RBP, Register::RSI, Register::RDI, Register::R12, Register::R13, Register::R14];
const VOLATILE: [Register; 6] = [Register::RCX, Register::RDX, Register::R8, Register::R9, Register::R10, Register::R11];

fn part(full: Register, bits: u32, high: bool) -> Register {
    let n = (full as u32) - Register::RAX as u32;
    match bits {
        64 => full,
        32 => Register::EAX + n,
        16 => Register::AX + n,
        _ if high => Register::AH + n,
        _ if n < 4 => Register::AL + n,
        _ if n < 8 => Register::SPL + (n - 4),
        _ => Register::R8L + (n - 8),
    }
}

fn reg_of(kind: OpCodeOperandKind, r: &mut Rng, pure: bool) -> Option<Register> {
    use OpCodeOperandKind as K;
    let pool: &[Register] = if pure { &PURE_GPRS } else { &GPRS };
    // Often the same few registers, so results feed later instructions and partial writes overlap.
    let few = |r: &mut Rng| if r.n(2) == 0 { pool[r.n(4)] } else { r.pick(pool) };
    let vec = |r: &mut Rng| if r.n(2) == 0 { r.n(5) } else { r.n(16) } as u32;
    Some(match kind {
        K::r8_or_mem | K::r8_reg | K::r8_opcode => {
            let f = few(r);
            let high = r.n(3) == 0 && matches!(f, Register::RAX | Register::RCX | Register::RDX | Register::RBX);
            part(f, 8, high)
        }
        K::r16_or_mem | K::r16_reg | K::r16_reg_mem | K::r16_rm | K::r16_opcode => part(few(r), 16, false),
        K::r32_or_mem | K::r32_reg | K::r32_reg_mem | K::r32_rm | K::r32_opcode | K::r32_vvvv => part(few(r), 32, false),
        K::r64_or_mem | K::r64_reg | K::r64_reg_mem | K::r64_rm | K::r64_opcode | K::r64_vvvv => few(r),
        K::xmm_or_mem | K::xmm_reg | K::xmm_rm | K::xmm_vvvv | K::xmm_is4 | K::xmm_is5 | K::xmmp3_vvvv if !pure => {
            Register::XMM0 + vec(r)
        }
        K::ymm_or_mem | K::ymm_reg | K::ymm_rm | K::ymm_vvvv | K::ymm_is4 | K::ymm_is5 if !pure => Register::YMM0 + vec(r),
        K::al => Register::AL,
        K::cl => Register::CL,
        K::ax => Register::AX,
        K::dx => Register::DX,
        K::eax => Register::EAX,
        K::rax => Register::RAX,
        _ => return None,
    })
}

fn has_mem_alt(k: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind as K;
    matches!(k, K::r8_or_mem | K::r16_or_mem | K::r32_or_mem | K::r64_or_mem | K::xmm_or_mem | K::ymm_or_mem | K::mem)
}

fn needs_alignment(code: Code) -> bool {
    let m = format!("{:?}", code.mnemonic()).to_lowercase();
    let size = code.op_code().memory_size().size();
    let unaligned_ok = matches!(code.mnemonic(), Mnemonic::Movups | Mnemonic::Movdqu | Mnemonic::Lddqu | Mnemonic::Movupd);
    m.contains("movap") || m.contains("movdqa") || m.contains("movnt")
        || (code.encoding() != EncodingKind::VEX && size >= 16 && !unaligned_ok)
}

/// `[r15 + disp]` or `[r15 + r14*s + disp]`, the latter with the mask that keeps it near.
fn memory(r: &mut Rng, align: bool, prefix: &mut Vec<Instruction>, pure: bool) -> MemoryOperand {
    // Around the 16 KiB boundary at +64, and few distinct places so that accesses overlap.
    let mut disp = match r.n(3) {
        0 => r.n(5) as i64 * 16,
        1 => 40 + r.n(48) as i64,
        _ => r.n(320) as i64 - 128,
    };
    let indexed = !pure && r.n(4) == 0;
    if align {
        disp &= !31;
    }
    if indexed {
        let mask = if align { 0x60 } else { 0x7f };
        prefix.push(Instruction::with2(Code::And_rm32_imm32, Register::R14D, mask).unwrap());
        let scale = r.pick(&[1u32, 1, 2]);
        MemoryOperand::new(Register::R15, Register::R14, scale, disp, 1, false, Register::None)
    } else {
        MemoryOperand::with_base_displ_size(Register::R15, disp, 1)
    }
}

fn normalise(i: &Instruction) -> Option<Instruction> {
    let mut e = Encoder::new(64);
    e.encode(i, 0x1000).ok()?;
    let b = e.take_buffer();
    Some(Decoder::with_ip(64, &b, 0x1000, DecoderOptions::NONE).decode())
}

/// A random instruction of `code`, with the instructions it needs before it. None if it cannot be built.
fn instance(code: Code, r: &mut Rng, pure: bool, want_mem: bool) -> Option<Vec<Instruction>> {
    use OpCodeOperandKind as K;
    let oc = code.op_code();
    let mut ins = Instruction::default();
    ins.set_code(code);
    let mut prefix = vec![];
    let mut mem_done = false;
    for i in 0..oc.op_count() {
        let kind = oc.op_kind(i);
        if has_mem_alt(kind) && !mem_done && (kind == K::mem || want_mem) {
            if pure && code.mnemonic() != Mnemonic::Lea {
                if kind == K::mem {
                    return None;
                }
            } else {
                let m = memory(r, needs_alignment(code), &mut prefix, pure);
                ins.set_op_kind(i, OpKind::Memory);
                ins.set_memory_base(m.base);
                ins.set_memory_index(m.index);
                ins.set_memory_index_scale(m.scale.max(1));
                ins.set_memory_displacement64(m.displacement as u64);
                ins.set_memory_displ_size(1);
                mem_done = true;
                continue;
            }
        }
        if let Some(reg) = reg_of(kind, r, pure) {
            ins.set_op_kind(i, OpKind::Register);
            ins.set_op_register(i, reg);
            continue;
        }
        let small = match r.n(4) {
            0 => r.pick(&[0u64, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255]),
            _ => r.next(),
        };
        match kind {
            K::imm8_const_1 => {
                ins.set_op_kind(i, OpKind::Immediate8);
                ins.set_immediate8(1);
            }
            K::imm8 => {
                ins.set_op_kind(i, OpKind::Immediate8);
                ins.set_immediate8(small as u8);
            }
            K::imm8sex16 => {
                ins.set_op_kind(i, OpKind::Immediate8to16);
                ins.set_immediate8to16(i16::from(small as i8));
            }
            K::imm8sex32 => {
                ins.set_op_kind(i, OpKind::Immediate8to32);
                ins.set_immediate8to32(i32::from(small as i8));
            }
            K::imm8sex64 => {
                ins.set_op_kind(i, OpKind::Immediate8to64);
                ins.set_immediate8to64(i64::from(small as i8));
            }
            K::imm16 => {
                ins.set_op_kind(i, OpKind::Immediate16);
                ins.set_immediate16(r.int() as u16);
            }
            K::imm32 => {
                ins.set_op_kind(i, OpKind::Immediate32);
                ins.set_immediate32(r.int() as u32);
            }
            K::imm32sex64 => {
                ins.set_op_kind(i, OpKind::Immediate32to64);
                ins.set_immediate32to64(i64::from(r.int() as i32));
            }
            K::imm64 => {
                ins.set_op_kind(i, OpKind::Immediate64);
                ins.set_immediate64(r.int());
            }
            _ => return None,
        }
    }
    let m = format!("{:?}", code.mnemonic()).to_lowercase();
    // Legacy compares define predicates 0..7 only, AVX ones 0..31.
    if m.starts_with("cmp") && oc.op_count() == 3 {
        ins.set_immediate8(r.n(8) as u8);
    }
    if m.starts_with("vcmp") {
        ins.set_immediate8(r.n(32) as u8);
    }
    // Exchanges lock the bus, so the memory forms are the template's, which keeps them aligned.
    if matches!(code.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd | Mnemonic::Cmpxchg) && mem_done {
        return None;
    }
    // A bit offset in a register reaches anywhere from the memory operand: the template bounds it.
    if matches!(code.mnemonic(), Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc)
        && mem_done
        && ins.op1_kind() == OpKind::Register
    {
        return None;
    }
    // A failed 32-bit `cmpxchg` into a register: Rosetta 2 zero-extends it, the processor the translator's
    // fixtures were taken on keeps the upper half.
    if code.mnemonic() == Mnemonic::Cmpxchg && oc.op_count() == 2 && ins.op0_kind() == OpKind::Register && ins.op0_register().size() == 4 {
        return None;
    }
    // The upper bits of the rounding immediates are reserved; Rosetta 2 does not ignore them.
    if matches!(code.mnemonic(), Mnemonic::Vcvtps2ph) {
        ins.set_immediate8(ins.immediate8() & 7);
    }
    if m.contains("round") {
        ins.set_immediate8(ins.immediate8() & 15);
    }
    // bsf/bsr of zero leave the destination undefined.
    if matches!(code.mnemonic(), Mnemonic::Bsf | Mnemonic::Bsr) {
        if ins.op1_kind() != OpKind::Register {
            return None;
        }
        let src = ins.op1_register();
        let or = match src.size() {
            2 => Code::Or_rm16_imm8,
            4 => Code::Or_rm32_imm8,
            _ => Code::Or_rm64_imm8,
        };
        prefix.push(Instruction::with2(or, src, 1).unwrap());
    }
    // 16-bit double shifts by more than 16 are undefined.
    if matches!(code.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd) {
        if ins.op0_kind() == OpKind::Memory && oc.memory_size().size() == 2 {
            return None;
        }
        if ins.op0_kind() == OpKind::Register && ins.op0_register().size() == 2 {
            if ins.op2_kind() == OpKind::Register {
                prefix.push(Instruction::with2(Code::And_rm8_imm8, Register::CL, 15).unwrap());
            } else {
                ins.set_immediate8(ins.immediate8() & 15);
            }
        }
    }
    prefix.push(normalise(&ins)?);
    Some(prefix)
}

fn skipped(code: Code) -> bool {
    let oc = code.op_code();
    let m = format!("{:?}", code.mnemonic()).to_lowercase();
    if !oc.mode64() || !matches!(code.encoding(), EncodingKind::Legacy | EncodingKind::VEX) {
        return true;
    }
    if oc.is_privileged() || code.flow_control() != FlowControl::Next || oc.is_stack_instruction() {
        return true;
    }
    if code.cpuid_features().iter().any(|f| {
        let f = format!("{f:?}");
        f.starts_with("FPU") || f.contains("MMX") || f == "D3NOW"
    }) {
        return true;
    }
    // Approximations differ between processors; the rest is system code, or has a template below.
    const EXACT: &[&str] = &[
        "div", "idiv", "cpuid", "rdtsc", "rdtscp", "rdrand", "rdseed", "rcpps", "rcpss", "rsqrtps", "rsqrtss", "vrcpps",
        "vrcpss", "vrsqrtps", "vrsqrtss", "nop", "pause", "lahf", "sahf", "std", "cli", "sti", "xgetbv", "ldmxcsr", "stmxcsr",
        "vldmxcsr", "vstmxcsr", "emms", "wait", "maskmovdqu", "vmaskmovdqu", "clzero", "enter", "leave", "xlatb", "ud0", "ud1",
        "ud2", "int1", "int3", "clflush", "clflushopt", "clwb", "popfq", "pushfq",
        // Which NaN comes out of a dot product is the processor's choice.
        "dpps", "dppd", "vdpps", "vdppd",
    ];
    // Rosetta 2 deviates from Intel's manual, so it is no reference: `movsxd` without REX.W zero-extends into the
    // whole register on a processor, Rosetta sign-extends to 64 bits; `vpsllvq`/`vpsrlvq` by 2^32 and more give 0 on
    // a processor, Rosetta takes the low half of the count.
    let deviates = matches!(code, Code::Movsxd_r32_rm32 | Code::Movsxd_r16_rm16)
        || matches!(code.mnemonic(), Mnemonic::Vpsllvq | Mnemonic::Vpsrlvq);
    if EXACT.contains(&m.as_str()) || deviates || matches!(code, Code::Bswap_r16) {
        return true;
    }
    oc.op_kinds().iter().any(|k| format!("{k:?}").starts_with("seg_") || format!("{k:?}").starts_with("es_"))
}

/// The codes both translators take.
struct Codes {
    gpr: Vec<Code>,
    vec: Vec<Code>,
    flag_users: Vec<Code>,
}

fn liftable(ins: &[Instruction]) -> bool {
    let mut a = CodeAssembler::new(64).unwrap();
    for i in ins {
        let mut i = *i;
        i.set_ip(0);
        a.add_instruction(i).unwrap();
    }
    a.ret().unwrap();
    let Ok(bytes) = a.assemble(BASE) else { return false };
    let decoded: Vec<_> = Decoder::with_ip(64, &bytes, BASE, DecoderOptions::NONE).into_iter().collect();
    if !decoded.iter().all(|i| i.flow_control() == FlowControl::Return || hayt_recomp::jit::supports(i)) {
        return false;
    }
    let f = FuncIn {
        begin_va: BASE,
        end_va: BASE + bytes.len() as u64,
        ins: &decoded,
        tables: BTreeMap::new(),
        extra: vec![],
        landing_pads: vec![],
        entries: vec![],
    };
    let none = |_: u64| false;
    lift_function(&Ctx { image_base: BASE, is_func: &none, is_ro_data: None, summaries: None }, &f).is_ok()
}

static CODES: LazyLock<Codes> = LazyLock::new(|| {
    let mut c = Codes { gpr: vec![], vec: vec![], flag_users: vec![] };
    let mut samples: Vec<(Code, Vec<Instruction>)> = vec![];
    for code in Code::values() {
        if skipped(code) {
            continue;
        }
        let mut r = Rng::new(code as u64);
        let mem_only = code.op_code().op_kinds().contains(&OpCodeOperandKind::mem);
        let Some(ok) = (0..6).find_map(|_| instance(code, &mut r, false, mem_only)) else { continue };
        if !liftable(&ok) {
            continue;
        }
        samples.push((code, ok));
    }
    // Rosetta lacks some of what both translators take.
    let lacking = rosetta_lacks(&samples);
    for (k, (code, ok)) in samples.iter().enumerate() {
        if lacking.contains(&k) {
            continue;
        }
        let code = *code;
        let last = ok.last().unwrap();
        let vector = (0..last.op_count())
            .any(|n| last.op_kind(n) == OpKind::Register && (last.op_register(n).is_xmm() || last.op_register(n).is_ymm()))
            || code.mnemonic() == Mnemonic::Vzeroupper;
        if vector {
            c.vec.push(code);
        } else {
            c.gpr.push(code);
            if last.rflags_read() & FIVE != 0 {
                c.flag_users.push(code);
            }
        }
    }
    c
});

/// Which of the samples raise an illegal instruction under Rosetta 2.
fn rosetta_lacks(samples: &[(Code, Vec<Instruction>)]) -> HashSet<usize> {
    let mut c = String::from(
        "#include <stdio.h>\n#include <signal.h>\n#include <setjmp.h>\n#include <string.h>\n#include <sys/mman.h>\n\
         static sigjmp_buf back; static void ill(int s) { siglongjmp(back, s); }\n\
         __attribute__((naked)) static void enter(void *code, void *data) { __asm__(\"pushq %rbx; pushq %rbp; pushq %r12; pushq %r13; pushq %r14; pushq %r15; \"\n  \
         \"movq %rsi, %r15; xorl %r14d, %r14d; subq $8, %rsp; call *%rdi; addq $8, %rsp; popq %r15; popq %r14; popq %r13; popq %r12; popq %rbp; popq %rbx; ret\"); }\n",
    );
    let mut sizes = vec![];
    c.push_str("static const unsigned char code[] = {");
    for (_, ins) in samples {
        let mut a = CodeAssembler::new(64).unwrap();
        let i = ins.last().unwrap();
        let mut i = *i;
        i.set_ip(0);
        a.add_instruction(i).unwrap();
        a.ret().unwrap();
        let bytes = a.assemble(0).unwrap();
        sizes.push(bytes.len());
        for b in bytes {
            write!(c, "{b},").unwrap();
        }
    }
    c.push_str("};\nstatic const int sizes[] = {");
    for n in &sizes {
        write!(c, "{n},").unwrap();
    }
    write!(
        c,
        "}};\nstatic unsigned char data[65536];\nint main(void) {{\n  \
         unsigned char *p = mmap(0, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);\n  \
         memcpy(p, code, sizeof code); mprotect(p, 1 << 20, PROT_READ | PROT_EXEC);\n  \
         signal(SIGILL, ill); signal(SIGSEGV, ill); signal(SIGBUS, ill); signal(SIGFPE, ill);\n  \
         for (int k = 0, at = 0; k < {n}; at += sizes[k], k++) {{\n    int s = sigsetjmp(back, 1);\n    \
         if (!s) enter(p + at, data + 32768);\n    else if (s == SIGILL) printf(\"%d\\n\", k);\n  }}\n  return 0;\n}}\n",
        n = samples.len()
    )
    .unwrap();
    let dir = workdir(&format!("fuzz_seq_probe_{}", std::process::id()));
    std::fs::write(dir.join("probe.c"), c).unwrap();
    run(Command::new("clang").current_dir(&dir).args(["-arch", "x86_64", "-O1", "-w", "-fomit-frame-pointer", "probe.c", "-o", "probe"]));
    let out = run(&mut Command::new(dir.join("probe")));
    let _ = std::fs::remove_dir_all(&dir);
    out.lines().map(|l| l.parse().unwrap()).collect()
}

// ---- flags ----

/// The flags defined after `i`, given those before; None if it reads one that is not.
fn flags_after(i: &Instruction, mut def: u32) -> Option<u32> {
    use Mnemonic as M;
    if i.rflags_read() & FIVE & !def != 0 {
        return None;
    }
    let m = i.mnemonic();
    let bits = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
        i.op0_register().size() as u32 * 8
    } else {
        i.memory_size().size() as u32 * 8
    };
    let count_in = |n: u32| {
        let mask = if bits == 64 { 63 } else { 31 };
        (i.op_kind(n) != OpKind::Register).then(|| i.immediate(n) as u32 & mask)
    };
    match m {
        M::Shl | M::Sal | M::Shr | M::Sar | M::Shld | M::Shrd => {
            let n = if matches!(m, M::Shld | M::Shrd) { 2 } else { 1 };
            let all = RflagsBits::CF | RflagsBits::PF | RflagsBits::ZF | RflagsBits::SF;
            Some(match count_in(n) {
                Some(0) => def,
                Some(c) => {
                    let mut d = def | all;
                    if c == 1 {
                        d |= RflagsBits::OF;
                    } else {
                        d &= !RflagsBits::OF;
                    }
                    if c >= bits && m != M::Sar {
                        d &= !RflagsBits::CF;
                    }
                    d
                }
                None => {
                    // The count may be zero: only what was defined before and is defined after stays.
                    let mut d = def & all;
                    if bits < 32 && m != M::Sar {
                        d &= !RflagsBits::CF;
                    }
                    d
                }
            })
        }
        M::Rol | M::Ror | M::Rcl | M::Rcr => Some(match count_in(1) {
            Some(0) => def,
            Some(1) => def | RflagsBits::CF | RflagsBits::OF,
            _ => def & !RflagsBits::OF,
        }),
        // A processor clears PF, SF and OF here; Rosetta 2 sets PF, and can leave SF as it was before.
        M::Ptest | M::Vptest | M::Vtestps | M::Vtestpd => {
            Some(def & !(RflagsBits::PF | RflagsBits::SF | RflagsBits::OF) | RflagsBits::CF | RflagsBits::ZF)
        }
        // Rosetta 2 sets CF, SF, OF and PF of `cmpxchg` as for the reversed compare: only ZF is a reference.
        M::Cmpxchg => Some(def & !(FIVE & !RflagsBits::ZF) | RflagsBits::ZF),
        _ => {
            def |= (i.rflags_written() | i.rflags_cleared() | i.rflags_set()) & FIVE;
            Some(def & !i.rflags_undefined())
        }
    }
}

const CC_READS: [u32; 16] = [
    RflagsBits::OF, RflagsBits::OF, RflagsBits::CF, RflagsBits::CF, RflagsBits::ZF, RflagsBits::ZF,
    RflagsBits::CF | RflagsBits::ZF, RflagsBits::CF | RflagsBits::ZF, RflagsBits::SF, RflagsBits::SF, RflagsBits::PF,
    RflagsBits::PF, RflagsBits::SF | RflagsBits::OF, RflagsBits::SF | RflagsBits::OF,
    RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF, RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF,
];

/// The flags defined after `nodes`, or None if something reads an undefined one.
fn simulate(nodes: &[Node], mut def: u32) -> Option<u32> {
    for n in nodes {
        match n {
            Node::Op(v) => {
                for i in v {
                    def = flags_after(i, def)?;
                }
            }
            Node::If(cc, body) => {
                if CC_READS[*cc] & !def != 0 {
                    return None;
                }
                def &= simulate(body, def)?;
            }
            Node::Loop(_, body) => {
                let mut head = def;
                loop {
                    // dec r13d keeps CF and defines the rest.
                    let end = simulate(body, head)? | (FIVE & !RflagsBits::CF);
                    if head & end == head {
                        def = end;
                        break;
                    }
                    head &= end;
                }
            }
            Node::Switch(_, cases) => {
                // The flags on entry hold an address.
                let mut out = FIVE;
                for c in cases {
                    out &= simulate(c, 0)?;
                }
                def = out;
            }
            Node::Call(..) => def = 0,
        }
    }
    Some(def)
}

// ---- generation ----

struct Gen {
    r: Rng,
}

fn ins2(c: Code, a: Register, b: Register) -> Instruction {
    Instruction::with2(c, a, b).unwrap()
}

impl Gen {
    fn template(&mut self, pure: bool) -> Option<Vec<Instruction>> {
        use Code as C;
        use Register as R;
        let r = &mut self.r;
        let mem = |d: i64| MemoryOperand::with_base_displ_size(R::R15, d, 1);
        let stack = |d: i64| MemoryOperand::with_base_displ_size(R::RSP, d, 1);
        let pool: &[R] = if pure { &PURE_GPRS } else { &GPRS };
        let mut v = vec![];
        match r.n(if pure { 2 } else { 6 }) {
            // Division that cannot fault.
            0 => {
                let src = r.pick(if pure { &[R::RCX, R::R8, R::R9, R::R10][..] } else { &[R::RCX, R::RBX, R::RSI, R::R8, R::R9, R::R12][..] });
                let signed = r.n(2) == 0;
                let bits = r.pick(&[8u32, 16, 32, 64]);
                // Rosetta 2 can lose the remainder `div r8` leaves in ah when a later instruction reads eax, so it
                // is no reference for the 8-bit divisions (the single-form tests cover them).
                if bits == 8 {
                    return None;
                }
                let s = part(src, bits, false);
                match (bits, signed) {
                    (_, false) => v.push(ins2(C::Xor_rm32_r32, R::EDX, R::EDX)),
                    (16, true) => {
                        v.push(Instruction::with2(C::And_rm16_imm16, R::AX, 0x7fff_u32).unwrap());
                        v.push(Instruction::with(C::Cwd));
                    }
                    (32, true) => {
                        v.push(Instruction::with2(C::And_rm32_imm32, R::EAX, 0x7fff_ffff_u32).unwrap());
                        v.push(Instruction::with(C::Cdq));
                    }
                    (_, true) => {
                        v.push(Instruction::with2(C::Shr_rm64_imm8, R::RAX, 1).unwrap());
                        v.push(Instruction::with(C::Cqo));
                    }
                }
                let or = match bits {
                    16 => C::Or_rm16_imm8,
                    32 => C::Or_rm32_imm8,
                    _ => C::Or_rm64_imm8,
                };
                v.push(Instruction::with2(or, s, 1).unwrap());
                // A dividend with a high half, below a divisor with its top bit set.
                if !signed && bits == 32 && r.n(2) == 0 {
                    v.push(Instruction::with2(C::Or_rm32_imm32, s, 0x8000_0000_u32).unwrap());
                    v.push(ins2(C::Mov_rm32_r32, R::EDX, R::EAX));
                    v.push(Instruction::with2(C::Shr_rm32_imm8, R::EDX, 1).unwrap());
                }
                let code = match (bits, signed) {
                    (16, false) => C::Div_rm16,
                    (16, true) => C::Idiv_rm16,
                    (32, false) => C::Div_rm32,
                    (32, true) => C::Idiv_rm32,
                    (_, false) => C::Div_rm64,
                    (_, true) => C::Idiv_rm64,
                };
                v.push(Instruction::with1(code, s).unwrap());
            }
            // push, push, pop, pop.
            1 => {
                let (a, b) = (r.pick(pool), r.pick(pool));
                let (c, d) = (r.pick(pool), r.pick(pool));
                v.push(Instruction::with1(C::Push_r64, a).unwrap());
                if r.n(3) == 0 {
                    v.push(Instruction::with1(C::Pushq_imm32, r.int() as i32).unwrap());
                } else {
                    v.push(Instruction::with1(C::Push_r64, b).unwrap());
                }
                v.push(Instruction::with1(C::Pop_r64, c).unwrap());
                v.push(Instruction::with1(C::Pop_r64, d).unwrap());
            }
            // The frame, by other widths and offsets than it was written with.
            2 => {
                let d = r.n(56) as i64;
                let x = r.pick(pool);
                let xm = R::XMM0 + r.n(16) as u32;
                v.push(match r.n(6) {
                    0 => Instruction::with2(C::Mov_rm64_r64, stack(d), x).unwrap(),
                    1 => Instruction::with2(C::Mov_rm8_r8, stack(d), part(x, 8, false)).unwrap(),
                    2 => Instruction::with2(C::Mov_rm32_r32, stack(d), part(x, 32, false)).unwrap(),
                    3 => Instruction::with2(C::Mov_r64_rm64, x, stack(d)).unwrap(),
                    4 => Instruction::with2(C::Movups_xmmm128_xmm, stack(d.min(48)), xm).unwrap(),
                    _ => Instruction::with2(C::Movups_xmm_xmmm128, xm, stack(d.min(48))).unwrap(),
                });
            }
            // String instructions with small counts.
            3 => {
                let s = r.n(96) as i64 - 16;
                let d = if r.n(2) == 0 { s + r.n(17) as i64 - 8 } else { r.n(96) as i64 + 32 };
                v.push(Instruction::with2(C::Lea_r64_m, R::RSI, mem(s)).unwrap());
                v.push(Instruction::with2(C::Lea_r64_m, R::RDI, mem(d)).unwrap());
                v.push(Instruction::with2(C::And_rm32_imm8, R::ECX, 15).unwrap());
                let which = r.n(5);
                let size = r.n(4);
                use RepPrefixKind as Rp;
                let rep = if r.n(5) == 0 { Rp::None } else { Rp::Repe };
                let rc = if r.n(2) == 0 { Rp::Repe } else { Rp::Repne };
                let n = R::None;
                if which >= 3 {
                    v.push(Instruction::with2(C::Or_rm32_imm8, R::ECX, 1).unwrap());
                }
                v.push(match (which, size) {
                    (0, 0) => Instruction::with_movsb(64, n, rep),
                    (0, 1) => Instruction::with_movsw(64, n, rep),
                    (0, 2) => Instruction::with_movsd(64, n, rep),
                    (0, _) => Instruction::with_movsq(64, n, rep),
                    (1, 0) => Instruction::with_stosb(64, rep),
                    (1, 1) => Instruction::with_stosw(64, rep),
                    (1, 2) => Instruction::with_stosd(64, rep),
                    (1, _) => Instruction::with_stosq(64, rep),
                    (2, 0) => Instruction::with_lodsb(64, n, Rp::None),
                    (2, 1) => Instruction::with_lodsw(64, n, Rp::None),
                    (2, 2) => Instruction::with_lodsd(64, n, Rp::None),
                    (2, _) => Instruction::with_lodsq(64, n, Rp::None),
                    (3, 0) => Instruction::with_cmpsb(64, n, rc),
                    (3, 1) => Instruction::with_cmpsw(64, n, rc),
                    (3, 2) => Instruction::with_cmpsd(64, n, rc),
                    (3, _) => Instruction::with_cmpsq(64, n, rc),
                    (_, 0) => Instruction::with_scasb(64, rc),
                    (_, 1) => Instruction::with_scasw(64, rc),
                    (_, 2) => Instruction::with_scasd(64, rc),
                    _ => Instruction::with_scasq(64, rc),
                }
                .unwrap());
            }
            // Bit strings in memory.
            4 => {
                let x = r.pick(&[R::RAX, R::RCX, R::RBX, R::R9]);
                let wide = r.n(2) == 0;
                v.push(ins2(C::Movsx_r64_rm8, x, part(x, 8, false)));
                let off = part(x, if wide { 64 } else { 32 }, false);
                let code = r.pick(if wide {
                    &[C::Bt_rm64_r64, C::Bts_rm64_r64, C::Btr_rm64_r64, C::Btc_rm64_r64]
                } else {
                    &[C::Bt_rm32_r32, C::Bts_rm32_r32, C::Btr_rm32_r32, C::Btc_rm32_r32]
                });
                v.push(Instruction::with2(code, mem(32), off).unwrap());
            }
            // Locked and exchange.
            _ => {
                let k = r.n(4);
                let reg = part(r.pick(pool), 8 << k, false);
                let m = mem(r.n(8) as i64 * 16);
                let table = [
                    [C::Add_rm8_r8, C::Add_rm16_r16, C::Add_rm32_r32, C::Add_rm64_r64],
                    [C::Adc_rm8_r8, C::Adc_rm16_r16, C::Adc_rm32_r32, C::Adc_rm64_r64],
                    [C::Sub_rm8_r8, C::Sub_rm16_r16, C::Sub_rm32_r32, C::Sub_rm64_r64],
                    [C::Xor_rm8_r8, C::Xor_rm16_r16, C::Xor_rm32_r32, C::Xor_rm64_r64],
                    [C::Xadd_rm8_r8, C::Xadd_rm16_r16, C::Xadd_rm32_r32, C::Xadd_rm64_r64],
                    [C::Cmpxchg_rm8_r8, C::Cmpxchg_rm16_r16, C::Cmpxchg_rm32_r32, C::Cmpxchg_rm64_r64],
                    [C::Xchg_rm8_r8, C::Xchg_rm16_r16, C::Xchg_rm32_r32, C::Xchg_rm64_r64],
                ];
                let op = r.n(table.len());
                // After a 32-bit `cmpxchg` that succeeds, a processor leaves rax alone; Rosetta 2 zero-extends eax.
                if op == 5 && k == 2 {
                    return None;
                }
                let mut i = Instruction::with2(table[op][k], m, reg).unwrap();
                if op != 6 && r.n(3) != 0 {
                    i.set_has_lock_prefix(true);
                }
                v.push(i);
            }
        }
        v.iter().map(normalise).collect()
    }

    fn op(&mut self, pure: bool, def: u32) -> Node {
        loop {
            let v = if self.r.n(10) == 0 {
                self.template(pure).filter(|v| liftable(v))
            } else {
                let mut code = if !pure && self.r.n(100) < 45 { self.r.pick(&CODES.vec) } else { self.r.pick(&CODES.gpr) };
                // Flag users are rare among the codes: ask for one more often when there are flags to use.
                if def != 0 && self.r.n(4) == 0 {
                    code = self.r.pick(&CODES.flag_users);
                }
                let want_mem = self.r.n(3) == 0;
                instance(code, &mut self.r, pure, want_mem)
            };
            if let Some(v) = v {
                let n = Node::Op(v);
                if simulate(std::slice::from_ref(&n), def).is_some() {
                    return n;
                }
            }
        }
    }

    /// `len` nodes that are valid after `def`, and the flags after them.
    fn block(&mut self, len: usize, mut def: u32, pure: bool, depth: u32, calls: &[usize]) -> (Vec<Node>, u32) {
        let mut out: Vec<Node> = vec![];
        for _ in 0..len {
            let n = match self.r.n(30) {
                0 | 1 if depth < 2 => {
                    let ok: Vec<usize> = (0..16).filter(|&c| CC_READS[c] & !def == 0).collect();
                    if ok.is_empty() {
                        self.op(pure, def)
                    } else {
                        let c = self.r.pick(&ok);
                        let len = 1 + self.r.n(4);
                        Node::If(c, self.block(len, def, pure, depth + 1, calls).0)
                    }
                }
                2 if depth == 0 && !pure => {
                    let len = 2 + self.r.n(6);
                    let count = 1 + self.r.n(5) as u32;
                    // A carry chain through the loop: the body starts with CF from before.
                    let head = if self.r.n(2) == 0 { def & RflagsBits::CF } else { 0 };
                    let n = Node::Loop(count, self.block(len, head, pure, depth + 2, calls).0);
                    if simulate(std::slice::from_ref(&n), def).is_none() { self.op(pure, def) } else { n }
                }
                3 if depth == 0 && !pure => {
                    let reg = self.r.pick(&GPRS);
                    let cases = (0..4)
                        .map(|_| {
                            let len = 1 + self.r.n(3);
                            self.block(len, 0, pure, depth + 2, calls).0
                        })
                        .collect();
                    Node::Switch(reg, cases)
                }
                4..=6 if !calls.is_empty() => Node::Call(self.r.pick(calls), self.r.n(6) == 0),
                _ => self.op(pure, def),
            };
            def = simulate(std::slice::from_ref(&n), def).expect("the generator reads only defined flags");
            out.push(n);
        }
        (out, def)
    }

    fn program(&mut self) -> Program {
        let n = 1 + self.r.n(4);
        let mut funcs: Vec<Function> = (0..n).map(|k| Function { pure: k > 0 && self.r.n(2) == 0, body: vec![], tail: None }).collect();
        for k in 0..n {
            let pure = funcs[k].pure;
            let calls: Vec<usize> = if pure { vec![] } else { (k + 1..n).collect() };
            let len = if k == 0 { 5 + self.r.n(40) } else { 3 + self.r.n(15) };
            funcs[k].body = self.block(len, 0, pure, 0, &calls).0;
            // Not from the outermost function: a register-only tail target leaves the volatile registers to the
            // caller's discretion, and here no caller would clear them.
            if !calls.is_empty() && self.r.n(8) == 0 && k > 0 {
                funcs[k].tail = Some(self.r.pick(&calls));
            }
        }
        Program { funcs }
    }
}

// ---- assembly ----

/// The registers `nodes` may write.
fn written(nodes: &[Node], prog: &Program, out: &mut HashSet<Register>) {
    let mut info = InstructionInfoFactory::new();
    for n in nodes {
        match n {
            Node::Op(v) => {
                for i in v {
                    for u in info.info(i).used_registers() {
                        let read_only = matches!(u.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess | OpAccess::None);
                        if u.register().is_gpr() && !read_only {
                            out.insert(u.register().full_register());
                        }
                    }
                }
            }
            Node::If(_, b) => written(b, prog, out),
            Node::Loop(_, b) => {
                out.insert(Register::R13);
                written(b, prog, out);
            }
            Node::Switch(_, cases) => {
                out.extend([Register::RAX, Register::R11]);
                cases.iter().for_each(|c| written(c, prog, out));
            }
            // A callee keeps the nonvolatile registers.
            Node::Call(t, indirect) => {
                if *indirect {
                    out.insert(Register::R11);
                }
                out.extend(clobbers(*t, prog));
            }
        }
    }
}

/// The volatile registers (and rax) a call of function `k` may change.
fn clobbers(k: usize, prog: &Program) -> HashSet<Register> {
    let f = &prog.funcs[k];
    let mut s = HashSet::new();
    written(&f.body, prog, &mut s);
    s.extend([Register::RAX, Register::R10, Register::R11]);
    if let Some(t) = f.tail {
        s.extend(clobbers(t, prog));
    }
    s.retain(|r| !NONVOLATILE.contains(r) && *r != Register::RSP);
    s
}

struct Emit<'a> {
    a: CodeAssembler,
    prog: &'a Program,
    entries: Vec<CodeLabel>,
    /// Each table: its label and the four case labels.
    tables: Vec<(CodeLabel, Vec<CodeLabel>)>,
}

fn jcc(a: &mut CodeAssembler, cc: usize, l: CodeLabel) -> Result<(), IcedError> {
    let f: [fn(&mut CodeAssembler, CodeLabel) -> Result<(), IcedError>; 16] = [
        |a, l| a.jo(l), |a, l| a.jno(l), |a, l| a.jb(l), |a, l| a.jae(l), |a, l| a.je(l), |a, l| a.jne(l),
        |a, l| a.jbe(l), |a, l| a.ja(l), |a, l| a.js(l), |a, l| a.jns(l), |a, l| a.jp(l), |a, l| a.jnp(l),
        |a, l| a.jl(l), |a, l| a.jge(l), |a, l| a.jle(l), |a, l| a.jg(l),
    ];
    f[cc](a, l)
}

fn asm64(r: Register) -> AsmRegister64 {
    get_gpr64(r).unwrap()
}

impl Emit<'_> {
    fn nodes(&mut self, nodes: &[Node]) -> Result<(), IcedError> {
        for n in nodes {
            match n {
                Node::Op(v) => {
                    for i in v {
                        let mut i = *i;
                        i.set_ip(0);
                        self.a.add_instruction(i)?;
                    }
                }
                Node::If(cc, body) => {
                    let mut over = self.a.create_label();
                    jcc(&mut self.a, *cc, over)?;
                    self.nodes(body)?;
                    self.a.set_label(&mut over)?;
                    self.a.nop()?;
                }
                Node::Loop(count, body) => {
                    let mut top = self.a.create_label();
                    self.a.mov(r13d, *count)?;
                    self.a.set_label(&mut top)?;
                    self.nodes(body)?;
                    self.a.dec(r13d)?;
                    self.a.jne(top)?;
                }
                Node::Switch(reg, cases) => {
                    let table = self.a.create_label();
                    let mut labels: Vec<CodeLabel> = (0..4).map(|_| self.a.create_label()).collect();
                    let (mut def, mut end) = (self.a.create_label(), self.a.create_label());
                    self.a.mov(rax, asm64(*reg))?;
                    self.a.and(eax, 3)?;
                    self.a.cmp(rax, 3)?;
                    self.a.ja(def)?;
                    self.a.lea(r11, ptr(table))?;
                    self.a.movsxd(rax, dword_ptr(r11 + rax * 4))?;
                    self.a.add(rax, r11)?;
                    self.a.jmp(rax)?;
                    for (k, c) in cases.iter().enumerate() {
                        self.a.set_label(&mut labels[k])?;
                        self.a.mov(eax, k as i32)?;
                        self.a.mov(r11d, 0)?;
                        self.nodes(c)?;
                        self.a.jmp(end)?;
                    }
                    self.tables.push((table, labels));
                    self.a.set_label(&mut def)?;
                    self.a.ud2()?;
                    self.a.set_label(&mut end)?;
                    self.a.nop()?;
                }
                Node::Call(t, indirect) => {
                    let to = self.entries[*t];
                    let mut c = clobbers(*t, self.prog);
                    if *indirect && self.prog.funcs[*t].pure {
                        self.a.lea(r11, ptr(to))?;
                        self.a.call(r11)?;
                        // The upper halves of the vector registers are volatile: clear them rather than compare
                        // what the ABI leaves open.
                        self.a.vzeroupper()?;
                        c.insert(Register::R11);
                    } else {
                        self.a.call(to)?;
                    }
                    for r in VOLATILE {
                        if c.contains(&r) {
                            self.a.mov(get_gpr32(Register::EAX + (r as u32 - Register::RAX as u32)).unwrap(), 0)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn function(&mut self, k: usize) -> Result<(), IcedError> {
        let f = &self.prog.funcs[k];
        let mut s = HashSet::new();
        written(&f.body, self.prog, &mut s);
        let saved: Vec<Register> = if k > 0 { NONVOLATILE.iter().copied().filter(|r| s.contains(r)).collect() } else { vec![] };
        for &r in &saved {
            self.a.push(asm64(r))?;
        }
        // 64 bytes or 72, so that rsp is 16-byte aligned at calls; every byte is written before it is read.
        let size = if saved.len() % 2 == 0 { 72 } else { 64 };
        if !f.pure {
            self.a.sub(rsp, size)?;
            for (j, r) in [rax, rcx, rdx, rbx, rsi, rdi, r8, r9].into_iter().enumerate() {
                self.a.mov(qword_ptr(rsp + 8 * j as i32), r)?;
            }
        }
        if k == 0 {
            // Reads memory, so this never has the register-only form and every register it leaves counts.
            self.a.mov(r13d, dword_ptr(r15))?;
        } else {
            // r10 and r11 are scratch, not arguments.
            self.a.mov(r10, rcx)?;
            self.a.mov(r11, rdx)?;
            if f.pure {
                self.a.mov(rax, rcx)?;
            }
        }
        self.nodes(&f.body)?;
        if !f.pure {
            self.a.add(rsp, size)?;
        }
        for &r in saved.iter().rev() {
            self.a.pop(asm64(r))?;
        }
        match f.tail {
            Some(t) => self.a.jmp(self.entries[t])?,
            None => self.a.ret()?,
        }
        Ok(())
    }
}

/// One image of many programs: the bytes, each function's span and each program's entry.
struct Built {
    blob: Vec<u8>,
    spans: Vec<(u32, u32)>,
    entry: Vec<u32>,
}

fn build(progs: &[Program]) -> Built {
    let mut table_vals: Vec<Vec<u32>> = vec![];
    for pass in 0..2 {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut spans = vec![];
        let mut entry = vec![];
        let mut tables = vec![];
        for p in progs {
            let entries: Vec<CodeLabel> = p.funcs.iter().map(|_| a.create_label()).collect();
            let mut e = Emit { a, prog: p, entries, tables: vec![] };
            for k in 0..p.funcs.len() {
                let mut start = e.entries[k];
                let mut end = e.a.create_label();
                e.a.set_label(&mut start).unwrap();
                e.entries[k] = start;
                e.function(k).unwrap();
                e.a.set_label(&mut end).unwrap();
                e.a.int3().unwrap();
                spans.push((start, end));
                if k == 0 {
                    entry.push(start);
                }
            }
            tables.append(&mut e.tables);
            a = e.a;
        }
        let mut heads: Vec<CodeLabel> = tables.iter().map(|t| t.0).collect();
        for (k, h) in heads.iter_mut().enumerate() {
            a.set_label(h).unwrap();
            a.dd(table_vals.get(k).map_or(&[0u32; 4][..], |v| &v[..])).unwrap();
            tables[k].0 = *h;
        }
        a.nop().unwrap();
        let res = a
            .assemble_options(BASE, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
            .unwrap_or_else(|e| panic!("assembling: {e}"));
        let ip = |l: &CodeLabel| res.label_ip(l).unwrap();
        if pass == 0 {
            table_vals = tables
                .iter()
                .map(|(t, cases)| cases.iter().map(|c| ip(c).wrapping_sub(ip(t)) as u32).collect())
                .collect();
        } else {
            let spans = spans.iter().map(|(s, e)| ((ip(s) - BASE) as u32, (ip(e) - BASE) as u32)).collect();
            let entry = entry.iter().map(|s| (ip(s) - BASE) as u32).collect();
            return Built { spans, entry, blob: res.inner.code_buffer };
        }
    }
    unreachable!()
}

/// The unit, as `lift_image` makes it.
fn lift(b: &Built) -> Result<String, String> {
    let blob = &b.blob;
    let read_u32 = |rva: u32| blob.get(rva as usize..rva as usize + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    let decoded: Vec<_> = b
        .spans
        .iter()
        .map(|&(s, e)| {
            let ins: Vec<_> = Decoder::with_ip(64, &blob[s as usize..e as usize], BASE + s as u64, DecoderOptions::NONE).into_iter().collect();
            let f = Func { begin: s, end: e, unwind: 0, chained: false };
            let tables: BTreeMap<u64, Vec<u64>> = find_jump_tables_with(BASE, &read_u32, &f, &ins)
                .iter()
                .map(|t| (BASE + t.jmp_rva as u64, t.targets.iter().map(|&r| BASE + r as u64).collect()))
                .collect();
            (s, e, ins, tables)
        })
        .collect();
    let starts: HashSet<u64> = b.spans.iter().map(|s| BASE + s.0 as u64).collect();
    let is_func = |va: u64| starts.contains(&va);
    let fins: Vec<FuncIn> = decoded
        .iter()
        .map(|(s, e, ins, t)| FuncIn {
            begin_va: BASE + *s as u64,
            end_va: BASE + *e as u64,
            ins,
            tables: t.clone(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        })
        .collect();
    let mut summaries = compute_summaries(&fins, &is_func);
    let plain = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
    settle_fast_calls(&plain, &fins, &mut summaries);
    let unit = lift_unit(&Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: Some(&summaries) }, &fins);
    if let Some((va, e)) = unit.failed.first() {
        return Err(format!("lift: not lifted at rva {:#x}: {e}", va - BASE));
    }
    Ok(unit.c)
}

// ---- running ----

const DRIVER: &str = r#"#include "harness.h"
#include <unistd.h>
#define D 0x100000003fc0ull
typedef struct { u64 r[16]; u64 y[16][4]; u8 mem[4096]; } State;
static void map_at(u64 at, u64 n) {
  if (mmap((void *)at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) != (void *)at) { fprintf(stderr, "no memory at %llx\n", at); exit(3); }
}
"#;

const TRAMPOLINE: &str = r#"
.text
.globl _run_x86
_run_x86:
  pushq %rbx; pushq %rbp; pushq %r12; pushq %r13; pushq %r14; pushq %r15
  movq %rsp, hostsp(%rip)
  movq %rdi, statep(%rip)
  movq %rsi, target(%rip)
  movq %rdi, %rax
  vmovdqu 128(%rax), %ymm0; vmovdqu 160(%rax), %ymm1; vmovdqu 192(%rax), %ymm2; vmovdqu 224(%rax), %ymm3
  vmovdqu 256(%rax), %ymm4; vmovdqu 288(%rax), %ymm5; vmovdqu 320(%rax), %ymm6; vmovdqu 352(%rax), %ymm7
  vmovdqu 384(%rax), %ymm8; vmovdqu 416(%rax), %ymm9; vmovdqu 448(%rax), %ymm10; vmovdqu 480(%rax), %ymm11
  vmovdqu 512(%rax), %ymm12; vmovdqu 544(%rax), %ymm13; vmovdqu 576(%rax), %ymm14; vmovdqu 608(%rax), %ymm15
  movq 32(%rax), %rsp
  movq 8(%rax), %rcx; movq 16(%rax), %rdx; movq 24(%rax), %rbx; movq 40(%rax), %rbp; movq 48(%rax), %rsi
  movq 56(%rax), %rdi; movq 64(%rax), %r8; movq 72(%rax), %r9; movq 80(%rax), %r10; movq 88(%rax), %r11
  movq 96(%rax), %r12; movq 104(%rax), %r13; movq 112(%rax), %r14; movq 120(%rax), %r15
  movq 0(%rax), %rax
  callq *target(%rip)
  movq %rax, saved(%rip)
  movq statep(%rip), %rax
  movq %rcx, 8(%rax); movq %rdx, 16(%rax); movq %rbx, 24(%rax); movq %rsp, 32(%rax); movq %rbp, 40(%rax)
  movq %rsi, 48(%rax); movq %rdi, 56(%rax); movq %r8, 64(%rax); movq %r9, 72(%rax); movq %r10, 80(%rax)
  movq %r11, 88(%rax); movq %r12, 96(%rax); movq %r13, 104(%rax); movq %r14, 112(%rax); movq %r15, 120(%rax)
  movq saved(%rip), %rcx; movq %rcx, 0(%rax)
  vmovdqu %ymm0, 128(%rax); vmovdqu %ymm1, 160(%rax); vmovdqu %ymm2, 192(%rax); vmovdqu %ymm3, 224(%rax)
  vmovdqu %ymm4, 256(%rax); vmovdqu %ymm5, 288(%rax); vmovdqu %ymm6, 320(%rax); vmovdqu %ymm7, 352(%rax)
  vmovdqu %ymm8, 384(%rax); vmovdqu %ymm9, 416(%rax); vmovdqu %ymm10, 448(%rax); vmovdqu %ymm11, 480(%rax)
  vmovdqu %ymm12, 512(%rax); vmovdqu %ymm13, 544(%rax); vmovdqu %ymm14, 576(%rax); vmovdqu %ymm15, 608(%rax)
  vzeroupper
  movq hostsp(%rip), %rsp
  popq %r15; popq %r14; popq %r13; popq %r12; popq %rbp; popq %rbx
  retq
.data
.p2align 3
hostsp: .quad 0
statep: .quad 0
target: .quad 0
saved: .quad 0
"#;

fn driver(entry: &[u32]) -> String {
    let mut s = String::from(DRIVER);
    s.push_str("#ifdef LIFTED\n");
    // Entered through rt_dispatch, as the host does: it sets the floating-point mode the lifted code expects.
    s.push_str("static const u32 rvas[] = {");
    for e in entry {
        write!(s, "{e:#x},").unwrap();
    }
    s.push_str(
        "};\nstatic void run(State *s, int p) {\n  Cpu c; memset(&c, 0, sizeof c); memcpy(c.r, s->r, 128);\n  \
         for (int k = 0; k < 16; k++) { memcpy(&c.x[k], s->y[k], 16); memcpy(&c.xh[k], s->y[k] + 2, 16); }\n  \
         c.r[4] -= 8; *(u64 *)c.r[4] = 0; rt_dispatch(&c, (u64)(IMG + rvas[p])); memcpy(s->r, c.r, 128);\n  \
         for (int k = 0; k < 16; k++) { memcpy(s->y[k], &c.x[k], 16); memcpy(s->y[k] + 2, &c.xh[k], 16); }\n}\n\
         #else\nvoid run_x86(State *s, void *target);\n",
    );
    s.push_str("static const u32 rvas[] = {");
    for e in entry {
        write!(s, "{e:#x},").unwrap();
    }
    s.push_str("};\n");
    s.push_str("static void run(State *s, int p) { run_x86(s, IMG + rvas[p]); }\n#endif\n");
    write!(
        s,
        "int main(int argc, char **argv) {{\n  (void)argc; alarm(20); load_image(argv[1]); map_at({DATA:#x}ull, 0xc000); \
         map_at({STACK:#x}ull, 0x100000);\n  static State in[{INPUTS}], s;\n  FILE *f = fopen(argv[2], \"rb\"); \
         if (!f || fread(in, sizeof(State), {INPUTS}, f) != {INPUTS}) return 4;\n  \
         for (int p = 0; p < {n}; p++) for (int k = 0; k < {INPUTS}; k++) {{\n    \
         s = in[k]; memcpy((void *)(D - 2048), s.mem, 4096); run(&s, p); memcpy(s.mem, (void *)(D - 2048), 4096);\n    \
         if (fwrite(&s, sizeof s, 1, stdout) != 1) return 5; fflush(stdout);\n  }}\n  return 0;\n}}\n",
        n = entry.len()
    )
    .unwrap();
    s
}

fn inputs(seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed ^ 0x5555);
    let mut out = vec![];
    for _ in 0..INPUTS {
        for k in 0..16 {
            let v = match k {
                4 => SP,
                15 => D,
                _ => r.int(),
            };
            out.extend(v.to_le_bytes());
        }
        for _ in 0..64 + WINDOW / 8 {
            out.extend(r.vec64().to_le_bytes());
        }
    }
    assert_eq!(out.len(), INPUTS * STATE);
    out
}

// ---- the run-time translator, in this process ----

#[repr(C)]
struct Cpu {
    r: [u64; 16],
    x: [[u64; 2]; 16],
    xh: [[u64; 2]; 16],
    gs_base: u64,
    rip: u64,
}

static CODE: RwLock<Vec<(u64, usize)>> = RwLock::new(vec![]);
fn resolves(_: u64) -> bool {
    false
}
fn code_at(t: u64) -> Option<(u64, usize)> {
    CODE.read().unwrap().iter().copied().find(|&(b, n)| (b..b + n as u64).contains(&t))
}
unsafe fn dispatch(cpu: *mut c_void, t: u64) {
    // SAFETY: what the runtime's fallback does.
    if let Err(e) = unsafe { JIT.run(cpu, t) } {
        panic!("{e}");
    }
}
static JIT: LazyLock<Jit> = LazyLock::new(|| Jit::new(Runtime { resolves, dispatch, code_at, ldmxcsr, stmxcsr }));

/// The generator leaves the mode alone (`diff_mxcsr.rs` covers it).
unsafe extern "C" fn ldmxcsr(_: u32) {}
unsafe extern "C" fn stmxcsr() -> u32 {
    0x1f80
}

/// Sets FPCR.AH when asked (a core without it ignores the bit); returns the FPCR from before.
fn fpcr_ah(on: bool) -> u64 {
    let old: u64;
    // SAFETY: reads and writes the calling thread's floating-point control register.
    unsafe {
        std::arch::asm!("mrs {}, fpcr", out(reg) old);
        if on {
            std::arch::asm!("msr fpcr, {}", in(reg) old | 2);
        }
    }
    old
}

fn fpcr_restore(v: u64) {
    // SAFETY: as above.
    unsafe { std::arch::asm!("msr fpcr, {}", in(reg) v) }
}

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
}

fn map(at: u64, len: usize) -> u64 {
    // SAFETY: a fresh anonymous mapping (MAP_PRIVATE | MAP_ANON).
    let p = unsafe { mmap(at as *mut c_void, len, 3, 0x1002, -1, 0) } as u64;
    assert!(p != u64::MAX && (at == 0 || p == at), "no memory at {at:#x}");
    p
}

static GUEST: LazyLock<()> = LazyLock::new(|| {
    map(DATA, 0xc000);
    map(STACK, 0x10_0000);
});

fn run_jit(b: &Built, input: &[u8]) -> Result<Vec<u8>, (usize, String)> {
    LazyLock::force(&GUEST);
    // One window and one guest stack: the tests of this file take turns.
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let len = b.blob.len().next_multiple_of(0x4000);
    let p = map(0, len);
    // SAFETY: a fresh mapping of at least the blob's length.
    unsafe { std::ptr::copy_nonoverlapping(b.blob.as_ptr(), p as *mut u8, b.blob.len()) };
    CODE.write().unwrap().push((p, b.blob.len()));
    let mut out = vec![];
    for (n, &e) in b.entry.iter().enumerate() {
        for k in 0..INPUTS {
            let s = &input[k * STATE..][..STATE];
            let q = |at: usize| u64::from_le_bytes(s[at..at + 8].try_into().unwrap());
            let mut c = Cpu { r: [0; 16], x: [[0; 2]; 16], xh: [[0; 2]; 16], gs_base: 0, rip: 0 };
            for j in 0..16 {
                c.r[j] = q(8 * j);
                c.x[j] = [q(128 + 32 * j), q(136 + 32 * j)];
                c.xh[j] = [q(144 + 32 * j), q(152 + 32 * j)];
            }
            c.r[4] -= 8;
            // SAFETY: the window is inside the mapping, the stack too.
            unsafe {
                std::ptr::copy_nonoverlapping(s[640..].as_ptr(), (D - 2048) as *mut u8, WINDOW);
                *(c.r[4] as *mut u64) = 0;
                // The host calls the translator from lifted code's dispatcher, where FPCR.AH is set on the cores
                // that have it: every other input runs so.
                let fpcr = fpcr_ah(k % 2 == 0);
                let ran = JIT.run((&raw mut c).cast(), p + e as u64);
                fpcr_restore(fpcr);
                ran.map_err(|x| (n * INPUTS + k, x))?;
            }
            for v in c.r {
                out.extend(v.to_le_bytes());
            }
            for j in 0..16 {
                for v in [c.x[j][0], c.x[j][1], c.xh[j][0], c.xh[j][1]] {
                    out.extend(v.to_le_bytes());
                }
            }
            // SAFETY: as above.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts((D - 2048) as *const u8, WINDOW) });
        }
    }
    Ok(out)
}

// ---- comparing ----

/// The first differing program and input.
struct Bad {
    program: usize,
    input: usize,
    what: String,
}

/// Vector and memory words that differ only in which NaN they hold.
fn same_but_for_nans(a: u64, b: u64) -> bool {
    let nan32 = |x: u32, y: u32| x == y || (f32::from_bits(x).is_nan() && f32::from_bits(y).is_nan());
    (f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan())
        || (nan32(a as u32, b as u32) && nan32((a >> 32) as u32, (b >> 32) as u32))
}

fn diff(want: &[u8], got: &[u8]) -> Option<String> {
    let q = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let mut s = String::new();
    for at in (0..STATE).step_by(8) {
        let (a, b) = (q(want, at), q(got, at));
        if a != b && !(at >= 128 && same_but_for_nans(a, b)) {
            let name = if at < 128 {
                format!("r{}", at / 8)
            } else if at < 640 {
                format!("ymm{}.q{}", (at - 128) / 32, (at - 128) % 32 / 8)
            } else {
                format!("[r15{:+}]", at as i64 - 640 - 2048)
            };
            write!(s, " {name}: {a:#x} != {b:#x};").unwrap();
            if s.len() > 300 {
                break;
            }
        }
    }
    (!s.is_empty()).then_some(s)
}

/// Builds and runs `progs` all three ways. `Err` is a finding.
fn compare(label: &str, progs: &[Program], input_seed: u64) -> Result<(), Bad> {
    let any = |what: String| Bad { program: usize::MAX, input: 0, what };
    let b = build(progs);
    let unit = lift(&b).map_err(any)?;
    let dir = workdir(label);
    write_runtime(&dir);
    let input = inputs(input_seed);
    std::fs::write(dir.join("image.bin"), &b.blob).unwrap();
    std::fs::write(dir.join("input.bin"), &input).unwrap();
    std::fs::write(dir.join("unit.c"), unit).unwrap();
    std::fs::write(dir.join("driver.c"), driver(&b.entry)).unwrap();
    std::fs::write(dir.join("tramp.s"), TRAMPOLINE).unwrap();
    run(Command::new("clang").current_dir(&dir).args(["-arch", "x86_64", "-O1", "-w", "driver.c", "tramp.s", "-o", "drv_x86"]));
    run(Command::new("clang")
        .current_dir(&dir)
        .args(hayt_recomp::native_cflags())
        .args(["-w", "-DLIFTED", "driver.c", "unit.c", "rt_host.c", "-o", "drv_arm"]));
    let size = progs.len() * INPUTS * STATE;
    let exec = |name: &str| {
        let out = Command::new(dir.join(name)).args(["image.bin", "input.bin"]).current_dir(&dir).output().unwrap();
        (out.stdout, out.status, String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let place = |n: usize, what: String| Bad { program: n / INPUTS, input: n % INPUTS, what };
    let (x86, st, err) = exec("drv_x86");
    if x86.len() != size {
        return Err(place(x86.len() / STATE, format!("reference stopped: {st} {err}")));
    }
    let check = |got: &[u8], who: &str| -> Result<(), Bad> {
        for (k, (w, g)) in x86.chunks(STATE).zip(got.chunks(STATE)).enumerate() {
            if w.len() == g.len()
                && let Some(d) = diff(w, g)
            {
                return Err(place(k, format!("{who}:{d}")));
            }
        }
        Ok(())
    };
    let (arm, st, err) = exec("drv_arm");
    check(&arm, "lifted")?;
    if arm.len() != size {
        return Err(place(arm.len() / STATE, format!("lifted stopped: {st} {err}")));
    }
    let jit = run_jit(&b, &input).map_err(|(n, e)| place(n, format!("run-time translator stopped: {e}")))?;
    check(&jit, "run-time translator")
}

// ---- minimising ----

/// Every list that is `nodes` with one thing less.
fn lists(nodes: &[Node]) -> Vec<Vec<Node>> {
    let mut out = vec![];
    let n = nodes.len();
    if n > 3 {
        out.push(nodes[n / 2..].to_vec());
        out.push(nodes[..n / 2].to_vec());
    }
    for k in (0..n).rev() {
        let mut v = nodes.to_vec();
        v.remove(k);
        out.push(v);
        let with = |x: Node| {
            let mut v = nodes.to_vec();
            v[k] = x;
            v
        };
        let splice = |body: &[Node]| {
            let mut v = nodes.to_vec();
            v.splice(k..=k, body.iter().cloned());
            v
        };
        match &nodes[k] {
            Node::Op(v) if v.len() > 1 => {
                for j in 0..v.len() {
                    let mut v = v.clone();
                    v.remove(j);
                    out.push(with(Node::Op(v)));
                }
            }
            Node::Op(_) => {}
            Node::If(c, b) => {
                out.push(splice(b));
                out.extend(lists(b).into_iter().map(|b| with(Node::If(*c, b))));
            }
            Node::Loop(c, b) => {
                out.push(splice(b));
                if *c > 1 {
                    out.push(with(Node::Loop(1, b.clone())));
                }
                out.extend(lists(b).into_iter().map(|b| with(Node::Loop(*c, b))));
            }
            Node::Switch(r, cases) => {
                for j in 0..cases.len() {
                    out.push(splice(&cases[j]));
                    for b in lists(&cases[j]) {
                        let mut c = cases.clone();
                        c[j] = b;
                        out.push(with(Node::Switch(*r, c)));
                    }
                }
            }
            Node::Call(t, indirect) => {
                if *indirect {
                    out.push(with(Node::Call(*t, false)));
                }
            }
        }
    }
    out
}

fn smaller(p: &Program) -> Vec<Program> {
    let mut out = vec![];
    for (k, f) in p.funcs.iter().enumerate() {
        if f.tail.is_some() {
            let mut q = p.clone();
            q.funcs[k].tail = None;
            out.push(q);
        }
        for body in lists(&f.body) {
            let mut q = p.clone();
            q.funcs[k].body = body;
            out.push(q);
        }
    }
    out.retain(|q| q.funcs.iter().all(|f| simulate(&f.body, 0).is_some()));
    out
}

fn listing(p: &Program) -> String {
    let b = build(std::slice::from_ref(p));
    let mut fmt = IntelFormatter::new();
    let mut s = String::new();
    for (k, &(from, to)) in b.spans.iter().enumerate() {
        writeln!(s, "function {k} (rva {from:#x}):").unwrap();
        for i in Decoder::with_ip(64, &b.blob[from as usize..to as usize], BASE + u64::from(from), DecoderOptions::NONE) {
            let mut t = String::new();
            fmt.format(&i, &mut t);
            writeln!(s, "  {:x}  {t}", i.ip() - BASE).unwrap();
        }
    }
    s
}

/// Who differed, and in what kind of place: minimising must not wander to another finding.
fn kind(what: &str) -> String {
    what.splitn(3, ':').take(2).collect::<Vec<_>>().join(":").chars().filter(|c| !c.is_ascii_digit()).collect::<String>()
}

const MINIMISE: u64 = 400;

fn minimise(label: &str, mut p: Program, input_seed: u64, mut what: String) -> (Program, String) {
    let budget = std::time::Instant::now();
    'again: while budget.elapsed().as_secs() < MINIMISE {
        for q in smaller(&p) {
            if let Err(b) = compare(label, std::slice::from_ref(&q), input_seed)
                && kind(&b.what) == kind(&what)
            {
                p = q;
                what = b.what;
                continue 'again;
            }
            if budget.elapsed().as_secs() >= MINIMISE {
                break;
            }
        }
        break;
    }
    (p, what)
}

fn batch(seed: u64, count: usize) -> Vec<Program> {
    (0..count).map(|k| Gen { r: Rng::new(seed * 1000 + k as u64) }.program()).collect()
}

#[test]
fn random_programs_match_x86() {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    let long = std::env::var("HAYT_FUZZ_SEQ").ok();
    let (first, batches, size) = match &long {
        Some(v) => {
            let mut p = v.split(':').map(|x| x.parse::<u64>().expect("HAYT_FUZZ_SEQ=<seed>:<batches>"));
            (p.next().unwrap(), p.next().unwrap_or(1), 50)
        }
        None => (1, 1, 40),
    };
    eprintln!("{} general and {} vector instruction forms", CODES.gpr.len(), CODES.vec.len());
    // Each process its own directory: several run side by side.
    let label = format!("fuzz_seq_{first}");
    let started = std::time::Instant::now();
    let mut findings = vec![];
    for seed in first..first + batches {
        // The long mode stops in time for its caller's limit and says where.
        if long.is_some() && started.elapsed().as_secs() > 60 {
            eprintln!("stopped before seed {seed}");
            break;
        }
        let progs = batch(seed, size);
        match compare(&label, &progs, seed) {
            Ok(()) => eprintln!("seed {seed}: {size} programs x {INPUTS} inputs matched"),
            Err(b) => {
                eprintln!("seed {seed} program {} input {}: {}", b.program, b.input, b.what);
                let Some(p) = progs.get(b.program) else {
                    findings.push(format!("seed {seed}: {}", b.what));
                    continue;
                };
                let (p, what) = minimise(&format!("{label}_min"), p.clone(), seed, b.what);
                findings.push(format!("seed {seed} program {}: {what}\n{}", b.program, listing(&p)));
                break;
            }
        }
    }
    assert!(findings.is_empty(), "{}", findings.join("\n"));
}

/// A function that only calls a register-only function and returns: the callee's `rax` is its result too.
#[test]
fn a_caller_returns_what_its_register_only_callee_returned() {
    if !have_tools() {
        return;
    }
    let function = |pure, body| Function { pure, body, tail: None };
    let p = Program { funcs: vec![function(false, vec![Node::Call(1, false)]), function(true, vec![])] };
    if let Err(b) = compare("fuzz_seq_rax", &[p], 1) {
        panic!("input {}: {}", b.input, b.what);
    }
}

/// A VEX write zeroes the whole register, which a caller has to learn of: it reads the result after the call.
#[test]
fn a_caller_sees_the_vector_register_a_vex_callee_wrote() {
    if !have_tools() {
        return;
    }
    let op = |i: Instruction| Node::Op(vec![normalise(&i).unwrap()]);
    let add = op(Instruction::with3(Code::VEX_Vpaddq_xmm_xmm_xmmm128, Register::XMM0, Register::XMM2, Register::XMM3).unwrap());
    let wide = op(Instruction::with3(Code::VEX_Vpaddq_ymm_ymm_ymmm256, Register::YMM1, Register::YMM2, Register::YMM3).unwrap());
    let read = op(Instruction::with2(Code::VEX_Vmovq_rm64_xmm, Register::RAX, Register::XMM0).unwrap());
    let upper = op(Instruction::with3(Code::VEX_Vextractf128_xmmm128_ymm_imm8, Register::XMM4, Register::YMM1, 1).unwrap());
    let function = |body| Function { pure: false, body, tail: None };
    let p = Program { funcs: vec![function(vec![Node::Call(1, false), read, upper]), function(vec![add, wide])] };
    if let Err(b) = compare("fuzz_seq_vex_call", &[p], 1) {
        panic!("input {}: {}", b.input, b.what);
    }
}

/// Scalar `vfnmadd` is `c - a * b`, on the path for cores with `FPCR.AH` too.
#[test]
fn scalar_negated_multiply_add_subtracts_the_product() {
    if !have_tools() {
        return;
    }
    let op = |code| {
        let i = Instruction::with3(code, Register::XMM2, Register::XMM13, Register::XMM11).unwrap();
        Function { pure: false, body: vec![Node::Op(vec![normalise(&i).unwrap()])], tail: None }
    };
    let programs: Vec<Program> = [Code::VEX_Vfnmadd213sd_xmm_xmm_xmmm64, Code::VEX_Vfnmadd231ss_xmm_xmm_xmmm32]
        .into_iter()
        .map(|c| Program { funcs: vec![op(c)] })
        .collect();
    if let Err(b) = compare("fuzz_seq_fnmadd", &programs, 1) {
        panic!("program {} input {}: {}", b.program, b.input, b.what);
    }
}
