//! Every instruction form, as a snippet: what `diff_forms.rs` and `jit.rs` share.

#![allow(clippy::needless_range_loop)]

use super::difftest::*;
use iced_x86::IcedError;
use iced_x86::code_asm::*;
use iced_x86::{Code, Encoder, FlowControl, Instruction, OpCodeOperandKind, OpKind, Register};

const A: i64 = 0x40; // aligned displacement from r14
const U: i64 = 0x43; // misaligned

/// One synthetic test: the encoded instruction and what to mask.
pub struct Form {
    pub name: String,
    pub code: Code,
    pub bytes: Vec<u8>,
    /// Flags the instruction leaves defined (compared).
    pub flag_mask: u32,
    pub kind: Kind,
}

fn skip_mnemonic(m: &str) -> bool {
    const EXACT: &[&str] = &[
        "div", "idiv", "cpuid", "rdtsc", "rdtscp", "xgetbv", "xsetbv", "syscall", "sysret", "sysenter", "sysexit", "int",
        "into", "int3", "int1", "ud0", "ud1", "ud2", "hlt", "rdrand", "rdseed", "rdpid", "ldmxcsr", "stmxcsr", "vldmxcsr",
        "vstmxcsr", "wait", "emms", "femms", "monitor", "mwait", "monitorx", "mwaitx", "clzero", "xlatb", "enter", "leave",
        "cmpxchg16b", "cmpxchg8b", "clflush", "clflushopt", "clwb", "maskmovdqu", "vmaskmovdqu", "maskmovq", "lfs", "lgs",
        "lss", "pause", "insertq", "extrq", "lahf", "sahf", "pushf", "popf", "cli", "sti", "std", "cld", "xend", "xabort",
        "xbegin", "xtest", "rdpmc", "rdmsr", "wrmsr", "in", "out", "iret", "lar", "lsl", "verr", "verw", "arpl", "bound",
        "invlpg", "invd", "wbinvd", "swapgs", "rdfsbase", "rdgsbase", "wrfsbase", "wrgsbase", "rdsspd", "rdsspq", "incsspd",
        "incsspq", "xchg", "nop", "fnstcw", "fldcw", "vzeroall", "mfence", "lfence", "sfence", "serialize", "ldtilecfg",
        "sttilecfg", "movdir64b", "movdiri",
    ];
    const PREFIX: &[&str] = &[
        "movs", "cmps", "scas", "lods", "stos", "ins", "outs", "prefetch", "f", "xsave", "xrstor", "fxsave", "fxrstor",
        "vgather", "vpgather", "vscatter", "vpscatter", "jmp", "call", "ret", "loop", "push", "pop", "cmov_",
    ];
    // `movsb/movsw/movsd/movsq` with no operands are the string forms; `movsd xmm, xmm` is the scalar double: the
    // string ones are dropped by operand kind (es_rDI) below.
    EXACT.contains(&m) || PREFIX.iter().any(|p| m.starts_with(p) && !matches!(m, "movsxd" | "movsx" | "movss" | "movsldup" | "movshdup" | "movsd" | "insertps" | "insertq" | "pinsrb" | "pinsrw" | "pinsrd" | "pinsrq" | "lddqu" | "popcnt" | "stosd_" ) && !(*p == "ins" && (m.starts_with("insert") || m == "insertps")) && !(*p == "f" && false))
}

/// Registers an operand kind can take, by a pool index.
fn reg_for(kind: OpCodeOperandKind, idx: usize) -> Option<Register> {
    use OpCodeOperandKind as K;
    // r14 is the memory base and r15 the output block; rsp is not touched.
    const R8: [Register; 12] = [
        Register::AL, Register::CL, Register::DL, Register::BL, Register::SIL, Register::DIL, Register::BPL, Register::R8L,
        Register::R9L, Register::R10L, Register::R11L, Register::R12L,
    ];
    const R16: [Register; 13] = [
        Register::AX, Register::CX, Register::DX, Register::BX, Register::BP, Register::SI, Register::DI, Register::R8W,
        Register::R9W, Register::R10W, Register::R11W, Register::R12W, Register::R13W,
    ];
    const R32: [Register; 13] = [
        Register::EAX, Register::ECX, Register::EDX, Register::EBX, Register::EBP, Register::ESI, Register::EDI,
        Register::R8D, Register::R9D, Register::R10D, Register::R11D, Register::R12D, Register::R13D,
    ];
    const R64: [Register; 13] = [
        Register::RAX, Register::RCX, Register::RDX, Register::RBX, Register::RBP, Register::RSI, Register::RDI,
        Register::R8, Register::R9, Register::R10, Register::R11, Register::R12, Register::R13,
    ];
    let xmm = |i: usize| Register::XMM0 + (i % 16) as u32;
    let ymm = |i: usize| Register::YMM0 + (i % 16) as u32;
    Some(match kind {
        K::r8_or_mem | K::r8_reg | K::r8_opcode => R8[idx % R8.len()],
        K::r16_or_mem | K::r16_reg | K::r16_reg_mem | K::r16_rm | K::r16_opcode => R16[idx % R16.len()],
        K::r32_or_mem | K::r32_reg | K::r32_reg_mem | K::r32_rm | K::r32_opcode | K::r32_vvvv => R32[idx % R32.len()],
        K::r64_or_mem | K::r64_reg | K::r64_reg_mem | K::r64_rm | K::r64_opcode | K::r64_vvvv => R64[idx % R64.len()],
        K::xmm_or_mem | K::xmm_reg | K::xmm_rm | K::xmm_vvvv | K::xmm_is4 | K::xmm_is5 | K::xmmp3_vvvv => xmm(idx),
        K::ymm_or_mem | K::ymm_reg | K::ymm_rm | K::ymm_vvvv | K::ymm_is4 | K::ymm_is5 => ymm(idx),
        K::al => Register::AL,
        K::cl => Register::CL,
        K::ax => Register::AX,
        K::dx => Register::DX,
        K::eax => Register::EAX,
        K::rax => Register::RAX,
        _ => return None,
    })
}

fn has_mem_alt(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind as K;
    matches!(
        kind,
        K::r8_or_mem | K::r16_or_mem | K::r32_or_mem | K::r64_or_mem | K::xmm_or_mem | K::ymm_or_mem | K::mem
    )
}

fn is_imm(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind as K;
    matches!(
        kind,
        K::imm8 | K::imm8_const_1 | K::imm8sex16 | K::imm8sex32 | K::imm8sex64 | K::imm16 | K::imm32 | K::imm32sex64 | K::imm64
    )
}

fn supported_kind(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind as K;
    reg_for(kind, 0).is_some() || has_mem_alt(kind) || is_imm(kind) || kind == K::None
}

#[derive(Clone, Copy, PartialEq)]
pub enum Variant {
    Reg,
    Alias,
    Mem(i64),
}

fn build_instruction(code: Code, var: Variant, imm_sel: usize, seed: usize) -> Option<Instruction> {
    let oc = code.op_code();
    let mut ins = Instruction::default();
    ins.set_code(code);
    let n = oc.op_count();
    let imm8 = [0x03u64, 0x1f, 0x41, 0xa5][imm_sel % 4];
    let imm16 = [0x1234u64, 0x00ff, 0x8001, 0x0020][imm_sel % 4];
    let imm32 = [0x1234_5678u64, 0xffff_ff00, 0x8000_0001, 0x0000_0020][imm_sel % 4];
    let imm64 = [0x0123_4567_89ab_cdefu64, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ff80, 0x20][imm_sel % 4];
    let mut reg_k = 0usize;
    for i in 0..n {
        let kind = oc.op_kind(i);
        use OpCodeOperandKind as K;
        let mem = matches!(var, Variant::Mem(_)) && has_mem_alt(kind);
        if mem {
            let Variant::Mem(disp) = var else { unreachable!() };
            ins.set_op_kind(i, OpKind::Memory);
            ins.set_memory_base(Register::R14);
            ins.set_memory_index(Register::None);
            ins.set_memory_index_scale(1);
            ins.set_memory_displacement64(disp as u64);
            ins.set_memory_displ_size(1);
        } else if let Some(r) = reg_for(kind, if var == Variant::Alias { seed } else { seed + reg_k * 3 }) {
            ins.set_op_kind(i, OpKind::Register);
            ins.set_op_register(i, r);
            if !matches!(kind, K::al | K::cl | K::ax | K::dx | K::eax | K::rax) {
                reg_k += 1;
            }
        } else if is_imm(kind) {
            match kind {
                K::imm8_const_1 => {
                    ins.set_op_kind(i, OpKind::Immediate8);
                    ins.set_immediate8(1);
                }
                K::imm8 => {
                    ins.set_op_kind(i, OpKind::Immediate8);
                    ins.set_immediate8(imm8 as u8);
                }
                K::imm8sex16 => {
                    ins.set_op_kind(i, OpKind::Immediate8to16);
                    ins.set_immediate8to16(imm8 as u8 as i8 as i16);
                }
                K::imm8sex32 => {
                    ins.set_op_kind(i, OpKind::Immediate8to32);
                    ins.set_immediate8to32(imm8 as u8 as i8 as i32);
                }
                K::imm8sex64 => {
                    ins.set_op_kind(i, OpKind::Immediate8to64);
                    ins.set_immediate8to64(imm8 as u8 as i8 as i64);
                }
                K::imm16 => {
                    ins.set_op_kind(i, OpKind::Immediate16);
                    ins.set_immediate16(imm16 as u16);
                }
                K::imm32 => {
                    ins.set_op_kind(i, OpKind::Immediate32);
                    ins.set_immediate32(imm32 as u32);
                }
                K::imm32sex64 => {
                    ins.set_op_kind(i, OpKind::Immediate32to64);
                    ins.set_immediate32to64(imm32 as u32 as i32 as i64);
                }
                _ => {
                    ins.set_op_kind(i, OpKind::Immediate64);
                    ins.set_immediate64(imm64);
                }
            }
        } else {
            return None;
        }
    }
    Some(ins)
}

fn aligned_only(code: Code, mnemonic: &str) -> bool {
    let size = code.op_code().memory_size().size();
    let vex = matches!(code.encoding(), iced_x86::EncodingKind::VEX);
    mnemonic.contains("movap")
        || mnemonic.contains("movdqa")
        || mnemonic.contains("movnt")
        || (!vex && size >= 16 && !matches!(mnemonic, "movups" | "movdqu" | "lddqu" | "movupd"))
}

/// All the forms to test for one `Code`.
pub fn forms_of(code: Code) -> Vec<(Variant, usize, Instruction)> {
    let oc = code.op_code();
    if !oc.mode64() || !matches!(code.encoding(), iced_x86::EncodingKind::Legacy | iced_x86::EncodingKind::VEX) {
        return vec![];
    }
    if oc.is_privileged() || code.flow_control() != FlowControl::Next || oc.is_stack_instruction() {
        return vec![];
    }
    if code.cpuid_features().iter().any(|f| format!("{f:?}").starts_with("FPU") || format!("{f:?}").contains("MMX") || format!("{f:?}") == "D3NOW") {
        return vec![];
    }
    let mnemonic = format!("{:?}", code.mnemonic()).to_lowercase();
    if skip_mnemonic(&mnemonic) {
        return vec![];
    }
    let n = oc.op_count();
    let kinds: Vec<_> = (0..n).map(|i| oc.op_kind(i)).collect();
    if !kinds.iter().all(|&k| supported_kind(k)) {
        return vec![];
    }
    let has_mem = kinds.iter().any(|&k| has_mem_alt(k));
    let has_imm = kinds.iter().any(|&k| is_imm(k) && k != OpCodeOperandKind::imm8_const_1);
    let seed = (code as usize).wrapping_mul(2654435761) >> 4;
    let mut plan: Vec<(Variant, usize)> = vec![(Variant::Reg, 0)];
    // The legacy compares take a predicate 0..7 only; other values are not defined.
    let legacy_cmp = matches!(code.encoding(), iced_x86::EncodingKind::Legacy) && mnemonic.starts_with("cmp") && n == 3;
    if has_imm && !legacy_cmp {
        plan.extend([(Variant::Reg, 1), (Variant::Reg, 2), (Variant::Reg, 3)]);
    }
    if kinds.iter().filter(|&&k| reg_for(k, 0).is_some()).count() >= 2 {
        plan.push((Variant::Alias, 0));
    }
    if has_mem && !mnemonic.starts_with("bt") {
        plan.push((Variant::Mem(A), 0));
        if has_imm && !legacy_cmp {
            plan.push((Variant::Mem(A), 2));
        }
        if !aligned_only(code, &mnemonic) {
            plan.push((Variant::Mem(U), 1));
        }
    }
    plan.into_iter()
        .filter_map(|(v, imm)| build_instruction(code, v, imm, seed).map(|i| (v, imm, i)))
        .collect()
}

pub fn encode(ins: &Instruction) -> Option<Vec<u8>> {
    let mut e = Encoder::new(64);
    e.encode(ins, 0x1000).ok()?;
    Some(e.take_buffer())
}

pub fn kind_of(mnemonic: &str) -> Kind {
    let ends = |s: &[&str]| s.iter().any(|x| mnemonic.ends_with(x));
    if ends(&["ss", "ps"]) && !mnemonic.contains("vpcmpestr") {
        Kind::WideFl
    } else if ends(&["sd", "pd"]) {
        Kind::WideDb
    } else {
        Kind::Wide
    }
}

/// The snippet: load every register from the inputs, run `bytes`, dump everything.
pub fn snippet(bytes: Vec<u8>, flag_mask: u32) -> impl Fn(&mut CodeAssembler, &mut Env) -> Result<(), IcedError> {
    move |a, _env| {
        let g = [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15];
        let xm = [xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15];
        let ym = [ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14, ymm15];
        for r in [rbx, rbp, rdi, rsi, r12, r13, r14, r15] {
            a.push(r)?;
        }
        a.sub(rsp, 0xc8)?;
        for i in 6..16 {
            a.vmovups(xmmword_ptr(rsp + 0x20 + 16 * (i - 6)), xm[i])?;
        }
        a.mov(r15, r8)?;
        // Inputs: slot j mixes a (rcx) and b (rdx); the first four are the values themselves, so edge values survive.
        let mix = |a: &mut CodeAssembler, j: i32| -> Result<(), IcedError> {
            let rot = if j < 4 { 0 } else { (j * 7) % 63 + 1 };
            match j % 4 {
                0 => {
                    a.mov(rax, rcx)?;
                    if rot != 0 {
                        a.rol(rax, rot)?;
                    }
                }
                1 => {
                    a.mov(rax, rdx)?;
                    if rot != 0 {
                        a.ror(rax, rot)?;
                    }
                }
                2 => {
                    a.mov(rax, rcx)?;
                    a.xor(rax, rdx)?;
                    if rot != 0 {
                        a.rol(rax, rot)?;
                    }
                }
                _ => {
                    a.mov(rax, rcx)?;
                    a.add(rax, rdx)?;
                    if rot != 0 {
                        a.ror(rax, rot)?;
                    }
                }
            }
            Ok(())
        };
        for j in 0..16 {
            mix(a, j)?;
            a.mov(qword_ptr(r15 + 0x400 + 8 * j), rax)?;
        }
        for j in 0..64 {
            mix(a, j + 16)?;
            a.mov(qword_ptr(r15 + 0x500 + 8 * j), rax)?;
        }
        for j in 0..16 {
            mix(a, j + 90)?;
            a.mov(qword_ptr(r15 + 0x340 + 8 * j), rax)?;
        }
        a.mov(rax, rcx)?;
        a.xor(rax, rdx)?;
        a.and(eax, 0x8d5)?;
        a.or(eax, 2)?;
        a.mov(qword_ptr(r15 + 0x3c8), rax)?;
        a.mov(rax, qword_ptr(r15 + 0x3c8))?;
        a.push(rax)?;
        a.popfq()?;
        for i in 0..16 {
            a.vmovups(ym[i], ymmword_ptr(r15 + 0x500 + 32 * i as i32))?;
        }
        a.lea(r14, qword_ptr(r15 + 0x340))?;
        for i in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13] {
            a.mov(g[i], qword_ptr(r15 + 0x400 + 8 * i as i32))?;
        }
        a.db(&bytes)?;
        a.pushfq()?;
        a.pop(qword_ptr(r15 + 0x80))?;
        a.and(qword_ptr(r15 + 0x80), flag_mask as i32)?;
        for i in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13] {
            a.mov(qword_ptr(r15 + 8 * i as i32), g[i])?;
        }
        for i in 0..16 {
            a.vmovups(ymmword_ptr(r15 + 0x100 + 32 * i as i32), ym[i])?;
        }
        for i in 6..16 {
            a.vmovups(xm[i], xmmword_ptr(rsp + 0x20 + 16 * (i as i32 - 6)))?;
        }
        a.add(rsp, 0xc8)?;
        for r in [r15, r14, r13, r12, rsi, rdi, rbp, rbx] {
            a.pop(r)?;
        }
        a.ret()
    }
}

/// CF, PF, ZF, SF and OF without those the instruction leaves undefined; never AF.
pub fn defined_flags(ins: &Instruction) -> u32 {
    let undefined = ins.rflags_undefined();
    let mut mask = 0x8c5;
    for (bit, flag) in [(1u32, 0x800u32), (2, 0x80), (4, 0x40), (0x10, 0x1), (0x20, 0x4)] {
        if undefined & bit != 0 {
            mask &= !flag;
        }
    }
    mask
}
