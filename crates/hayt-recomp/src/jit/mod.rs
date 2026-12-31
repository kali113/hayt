//! A small run-time x86-64 to arm64 translator: the fallback for a call or a jump to title code the ahead-of-time
//! pass has no function for. [`translate`] turns the code reachable from one address by direct branches (a region)
//! into arm64 words; `run::Jit` maps and runs them, and goes back to the runtime's dispatcher for everything that
//! is lifted code or an import.
//!
//! It covers a subset (integer and scalar code, SSE moves, bitwise and packed arithmetic, and the 128-bit VEX forms
//! of the same). An instruction outside it ends the run with its text when it is reached, never before and never
//! silently. What it does not do:
//! - no 256-bit vectors, no x87, no MXCSR changes, no direction flag;
//! - a locked instruction across a 16-byte line stops too: arm64 cannot do one in one piece;
//! - a fault inside translated code is not turned into a title exception, and a function with its own handler cannot
//!   catch what its callees raise (the runtime has no frame for it);
//! - a vector access not based on `rsp` or `gs:` has a barrier beside it: right, and slow. The others are
//!   load-acquire and store-release.
//!
//! The translated code follows the lifted code's rules, so both can call each other: guest addresses are host
//! addresses, a function takes the runtime's `Cpu` at its entry with the return address on the guest stack and pops
//! it when it returns, and flags and the high halves of the ymm registers do not live across a call.

mod a64;
mod int;
#[cfg(all(target_arch = "aarch64", unix))]
pub mod run;

use std::collections::{BTreeMap, HashMap};

use a64::*;
use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction, MemorySize, Mnemonic, OpKind,
    Register, RflagsBits,
};

/// Offsets in the runtime's `Cpu` (rt.h).
pub const CPU_R: u32 = 0;
pub const CPU_X: u32 = 128;
pub const CPU_XH: u32 = 384;
pub const CPU_GS_BASE: u32 = 640;
pub const CPU_SIZE: usize = 656;

/// Why a region was left (`Ctx::kind`).
pub mod exit {
    /// A jump to `target`, which is not in the region.
    pub const JUMP: u64 = 0;
    /// A call of `target`; the return address `next` is on the guest stack.
    pub const CALL: u64 = 1;
    /// A return; the return address is off the guest stack.
    pub const RET: u64 = 2;
    /// The instruction at `target` is not supported.
    pub const UNSUPPORTED: u64 = 3;
    /// The division at `target` faults on x86, or has a dividend wider than 64 bits.
    pub const DIVIDE: u64 = 4;
    /// The locked instruction at `target` crosses a 16-byte line.
    pub const SPLIT_LOCK: u64 = 5;
}

/// What a region reads its state from and leaves its exit in.
#[repr(C)]
pub struct Ctx {
    pub cpu: *mut std::ffi::c_void,
    /// CF ZF SF OF, where NZCV has C Z N V.
    pub flags: u64,
    /// A byte with the parity PF stands for.
    pub parity: u64,
    pub kind: u64,
    pub target: u64,
    pub next: u64,
}

pub struct Region {
    pub words: Vec<u32>,
    /// It may read a flag it was entered with.
    pub reads_flags: bool,
    /// It may leave by a jump with a flag still as it was at the entry.
    pub passes_flags: bool,
}

const MAX_INSNS: usize = 1500;
const TRACKED: u32 = RflagsBits::CF | RflagsBits::PF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF;

// Host registers: x0 Ctx, x1 Cpu, x2 NZCV, x3 parity byte, x4..x9 and x17 scratch, x16 the address of the memory
// operand. x18 is the platform's.
const CTX: u32 = 0;
const CPU: u32 = 1;
const FL: u32 = 2;
const PAR: u32 = 3;
const ADDR: u32 = 16;
const TMP: u32 = 17;
const G: [u32; 16] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 10, 11, 12, 13, 14, 15];
const RAX: u32 = G[0];
const RCX: u32 = G[1];
const RDX: u32 = G[2];
const RSP: u32 = G[4];
const RBP: u32 = G[5];
/// Guest xmm0..15 are v16..v31; v0..v7 are scratch.
const V0: u32 = 16;

/// Not supported.
struct No;
type R<T = ()> = Result<T, No>;

/// The instruction at `ip`, if it lies in `code`, which is mapped at `base`.
pub fn decode(code: &[u8], base: u64, ip: u64) -> Option<Instruction> {
    let at = usize::try_from(ip.checked_sub(base)?).ok()?;
    let bytes = code.get(at..)?;
    let i = Decoder::with_ip(64, &bytes[..bytes.len().min(15)], ip, DecoderOptions::NONE).decode();
    (!i.is_invalid()).then_some(i)
}

/// Translates what direct branches reach from `entry`. `code` is the executable memory at `base`; a branch out of it,
/// or to an address `resolves` says the dispatcher knows, leaves the region.
pub fn translate(code: &[u8], base: u64, entry: u64, resolves: &dyn Fn(u64) -> bool) -> Region {
    let mut insns: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut work = vec![entry];
    while let Some(mut ip) = work.pop() {
        while !insns.contains_key(&ip) && insns.len() < MAX_INSNS {
            let Some(i) = decode(code, base, ip) else { break };
            insns.insert(ip, i);
            if let Some(t) = direct_target(&i)
                && (t == entry || !resolves(t))
            {
                work.push(t);
            }
            if !falls_through(&i) {
                break;
            }
            ip = i.next_ip();
        }
    }
    let live = liveness(&insns, TRACKED);
    let direct = liveness(&insns, 0);
    let mut e = Emitter { a: Asm::default(), at: HashMap::new(), jumps: vec![], stops: vec![], leaves: vec![], split: vec![] };
    e.prologue();
    if insns.is_empty() {
        e.stop(exit::UNSUPPORTED, entry);
    } else {
        let first = e.a.b();
        e.jumps.push((first, entry));
    }
    for (&ip, i) in &insns {
        let word = e.a.here();
        e.at.insert(ip, word);
        let live_out = live.get(&ip).map_or(TRACKED, |l| l.1);
        let marks = (e.jumps.len(), e.stops.len(), e.leaves.len(), e.split.len());
        if e.instruction(i, live_out & written(i) != 0).is_err() {
            e.a.w.truncate(word);
            e.jumps.truncate(marks.0);
            e.stops.truncate(marks.1);
            e.leaves.truncate(marks.2);
            e.split.truncate(marks.3);
            e.stop(exit::UNSUPPORTED, ip);
            continue;
        }
        if falls_through(i) && insns.range(ip + 1..).next().map(|n| *n.0) != Some(i.next_ip()) {
            let site = e.a.b();
            e.jumps.push((site, i.next_ip()));
        }
    }
    e.finish();
    let at_entry = |l: &Live| l.get(&entry).is_some_and(|l| l.0 != 0);
    Region { words: e.a.w, reads_flags: at_entry(&direct), passes_flags: at_entry(&live) }
}

fn direct_target(i: &Instruction) -> Option<u64> {
    (matches!(i.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch)
        && i.op0_kind() == OpKind::NearBranch64)
        .then(|| i.near_branch64())
}

fn falls_through(i: &Instruction) -> bool {
    matches!(i.flow_control(), FlowControl::Next | FlowControl::ConditionalBranch)
}

fn written(i: &Instruction) -> u32 {
    i.rflags_modified() & TRACKED
}

/// Per instruction, the flags live before and after it.
type Live = HashMap<u64, (u32, u32)>;

/// `jump_out`: the flags a jump out of the region is taken to read. A call and a return read none.
fn liveness(insns: &BTreeMap<u64, Instruction>, jump_out: u32) -> Live {
    let mut live = Live::new();
    loop {
        let mut changed = false;
        for (&ip, i) in insns.iter().rev() {
            let into = |t: u64| {
                if insns.contains_key(&t) { live.get(&t).map_or(0, |l: &(u32, u32)| l.0) } else { jump_out }
            };
            let mut out = 0;
            if let Some(t) = direct_target(i) {
                out |= into(t);
            }
            if falls_through(i) {
                out |= into(i.next_ip());
            }
            if i.flow_control() == FlowControl::IndirectBranch {
                out |= jump_out;
            }
            // A shift by cl leaves the flags alone when the count is zero, and so does a repeated string instruction.
            // Nothing reads flags from before the function through one of those (`repne scasb` begins many a strlen),
            // so that alone does not count as reading them.
            let by_cl = |n: u32| i.op_kind(n) == OpKind::Register && i.op_register(n) == Register::CL;
            let kills = if is_shift(i) && by_cl(i.op_count() - 1) || i.is_string_instruction() && jump_out != 0 {
                0
            } else {
                written(i)
            };
            let new = (out & !kills | i.rflags_read() & TRACKED, out);
            if live.insert(ip, new) != Some(new) {
                changed = true;
            }
        }
        if !changed {
            return live;
        }
    }
}

fn is_shift(i: &Instruction) -> bool {
    use Mnemonic::*;
    matches!(i.mnemonic(), Shl | Sal | Shr | Sar | Rol | Ror | Shld | Shrd)
}

struct Emitter {
    a: Asm,
    /// Guest instruction to its first word.
    at: HashMap<u64, usize>,
    /// Branches to a guest address: into the region, or else a jump out of it.
    jumps: Vec<(usize, u64)>,
    /// Branches to a stop.
    stops: Vec<(usize, u64, u64)>,
    /// Branches to the epilogue.
    leaves: Vec<usize>,
    /// Ordered accesses that turned out to cross a 16-byte line: the branch, what to do, and the word to go on at.
    split: Vec<(usize, [u32; 2], usize)>,
}

fn bits(size: u32) -> u32 {
    size * 8
}
fn log2(size: u32) -> u32 {
    size.trailing_zeros()
}
fn xmm(r: Register) -> R<u32> {
    if r.is_xmm() && r.number() < 16 { Ok(V0 + r.number() as u32) } else { Err(No) }
}
fn is_high8(r: Register) -> bool {
    matches!(r, Register::AH | Register::BH | Register::CH | Register::DH)
}

impl Emitter {
    fn prologue(&mut self) {
        let a = &mut self.a;
        a.add_imm(ZR, ZR, -80);
        for k in 0..5 {
            a.stp(19 + 2 * k, 20 + 2 * k, ZR, 16 * k);
        }
        a.ldp(CPU, FL, CTX, 0);
        a.ldr(3, PAR, CTX, 16);
        for k in 0..8 {
            a.ldp(G[2 * k as usize], G[2 * k as usize + 1], CPU, CPU_R + 16 * k);
            a.ldp_q(V0 + 2 * k, V0 + 2 * k + 1, CPU, CPU_X + 32 * k);
        }
    }

    /// The out-of-line exits and the epilogue, and every branch to them.
    fn finish(&mut self) {
        let mut ok = true;
        let mut out: HashMap<u64, usize> = HashMap::new();
        for (site, ip) in std::mem::take(&mut self.jumps) {
            let to = match (self.at.get(&ip), out.get(&ip)) {
                (Some(&w), _) | (None, Some(&w)) => w,
                _ => {
                    let w = self.a.here();
                    self.a.imm(4, ip);
                    self.leave(exit::JUMP);
                    out.insert(ip, w);
                    w
                }
            };
            ok &= self.a.patch(site, to);
        }
        for (site, kind, ip) in std::mem::take(&mut self.stops) {
            let to = self.a.here();
            ok &= self.a.patch(site, to);
            self.stop(kind, ip);
        }
        for (site, words, back) in std::mem::take(&mut self.split) {
            let to = self.a.here();
            ok &= self.a.patch(site, to);
            self.a.w.extend(words);
            let b = self.a.b();
            ok &= self.a.patch(b, back);
        }
        let end = self.a.here();
        for site in std::mem::take(&mut self.leaves) {
            ok &= self.a.patch(site, end);
        }
        assert!(ok, "MAX_INSNS keeps every branch in reach");
        let a = &mut self.a;
        // x4 target, x5 next, x6 kind.
        a.stp(FL, PAR, CTX, 8);
        a.stp(6, 4, CTX, 24);
        a.str(3, 5, CTX, 40);
        for k in 0..8 {
            a.stp(G[2 * k as usize], G[2 * k as usize + 1], CPU, CPU_R + 16 * k);
            a.stp_q(V0 + 2 * k, V0 + 2 * k + 1, CPU, CPU_X + 32 * k);
        }
        for k in 0..5 {
            a.ldp(19 + 2 * k, 20 + 2 * k, ZR, 16 * k);
        }
        a.add_imm(ZR, ZR, 80);
        a.ret();
    }

    fn leave(&mut self, kind: u64) {
        self.a.imm(6, kind);
        let site = self.a.b();
        self.leaves.push(site);
    }

    fn stop(&mut self, kind: u64, ip: u64) {
        self.a.imm(4, ip);
        self.leave(kind);
    }

    // ---- operands ----

    /// The memory operand's address in x16. Returns whether other threads may see the memory (the lifter's rule:
    /// anything not based on rsp or gs:).
    fn address(&mut self, i: &Instruction, segment: bool) -> R<bool> {
        let (base, index) = (i.memory_base(), i.memory_index());
        let a = &mut self.a;
        let mut narrow = false;
        if base == Register::RIP {
            a.imm(ADDR, i.memory_displacement64());
        } else if base == Register::EIP || index.is_vector_register() {
            return Err(No);
        } else {
            let disp = i.memory_displacement64();
            let mut have = false;
            if base != Register::None {
                narrow |= base.size() == 4;
                a.mov(true, ADDR, G[base.number()]);
                have = true;
            }
            if index != Register::None {
                narrow |= index.size() == 4;
                let n = if have { ADDR } else { ZR };
                a.rrr_shift(ADD, true, ADDR, n, G[index.number()], 0, i.memory_index_scale().trailing_zeros());
                have = true;
            }
            if !have {
                a.imm(ADDR, disp);
            } else if disp != 0 {
                if (disp as i64).unsigned_abs() < 4096 {
                    a.add_imm(ADDR, ADDR, disp as i32);
                } else {
                    a.imm(TMP, disp);
                    a.rrr(ADD, true, ADDR, ADDR, TMP);
                }
            }
            if narrow {
                a.mov(false, ADDR, ADDR);
            }
        }
        if !segment {
            return Ok(true);
        }
        match i.memory_segment() {
            Register::GS => {
                a.ldr(3, TMP, CPU, CPU_GS_BASE);
                a.rrr(ADD, true, ADDR, ADDR, TMP);
                Ok(false)
            }
            Register::FS => Err(No),
            _ => Ok(base.full_register() != Register::RSP),
        }
    }

    fn load(&mut self, d: u32, size: u32, shared: bool) {
        if !shared {
            return self.a.ldr(log2(size), d, ADDR, 0);
        }
        let mut plain = Asm::default();
        plain.ldr(log2(size), d, ADDR, 0);
        plain.dmb_ishld();
        self.ordered(size, plain, |a| a.ldapr(log2(size), d, ADDR));
    }
    fn store(&mut self, s: u32, size: u32, shared: bool) {
        if !shared {
            return self.a.str(log2(size), s, ADDR, 0);
        }
        let mut plain = Asm::default();
        plain.dmb_ish();
        plain.str(log2(size), s, ADDR, 0);
        self.ordered(size, plain, |a| a.stlr(log2(size), s, ADDR));
    }

    /// The load-acquire and store-release instructions order an access as x86 does and cost next to nothing, but fault
    /// where it crosses a 16-byte line (every Mac takes any other misalignment). There, out of line, a plain access
    /// with a barrier does it. Changes the host's flags.
    fn ordered(&mut self, size: u32, plain: Asm, access: impl FnOnce(&mut Asm)) {
        let crosses = (size > 1).then(|| {
            self.a.low_bits(TMP, ADDR, 4);
            self.a.cmp_imm(TMP, 16 - size);
            self.a.b_cond(cc::HI)
        });
        access(&mut self.a);
        if let Some(site) = crosses {
            self.split.push((site, [plain.w[0], plain.w[1]], self.a.here()));
        }
    }

    fn size(&self, i: &Instruction, n: u32) -> R<u32> {
        let s = match i.op_kind(n) {
            OpKind::Register if i.op_register(n).is_gpr() => i.op_register(n).size(),
            OpKind::Memory => i.memory_size().size(),
            _ => return Err(No),
        };
        if matches!(s, 1 | 2 | 4 | 8) { Ok(s as u32) } else { Err(No) }
    }

    /// Operand `n` in a register, `tmp` unless it is in one already; the bits above its size are anything. A memory
    /// operand leaves its address in x16, and the second value says whether it is shared memory.
    fn read(&mut self, i: &Instruction, n: u32, tmp: u32) -> R<(u32, bool)> {
        match i.op_kind(n) {
            OpKind::Register => {
                let r = i.op_register(n);
                if !r.is_gpr() {
                    return Err(No);
                }
                let g = G[r.full_register().number()];
                if is_high8(r) {
                    self.a.ubfx(true, tmp, g, 8, 8);
                    return Ok((tmp, false));
                }
                Ok((g, false))
            }
            OpKind::Memory => {
                let size = self.size(i, n)?;
                let shared = self.address(i, true)?;
                self.load(tmp, size, shared);
                Ok((tmp, shared))
            }
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                self.a.imm(tmp, i.immediate(n));
                Ok((tmp, false))
            }
            _ => Err(No),
        }
    }

    fn write_reg(&mut self, r: Register, s: u32) -> R {
        if !r.is_gpr() {
            return Err(No);
        }
        let g = G[r.full_register().number()];
        match r.size() {
            8 => self.a.mov(true, g, s),
            4 => self.a.mov(false, g, s),
            2 => self.a.bfi(true, g, s, 0, 16),
            _ => self.a.bfi(true, g, s, if is_high8(r) { 8 } else { 0 }, 8),
        }
        Ok(())
    }

    /// Writes operand 0 (a memory operand whose address is still in x16).
    fn write(&mut self, i: &Instruction, s: u32, shared: bool) -> R {
        match i.op0_kind() {
            OpKind::Register => self.write_reg(i.op0_register(), s),
            OpKind::Memory => {
                let size = self.size(i, 0)?;
                self.store(s, size, shared);
                Ok(())
            }
            _ => Err(No),
        }
    }

    fn extend(&mut self, d: u32, s: u32, size: u32, signed: bool) {
        match (size, signed) {
            (8, _) => self.a.mov(true, d, s),
            (_, true) => self.a.sbfx(true, d, s, 0, bits(size)),
            (_, false) => self.a.ubfx(true, d, s, 0, bits(size)),
        }
    }

    fn push(&mut self, s: u32) {
        self.a.add_imm(RSP, RSP, -8);
        self.a.str(3, s, RSP, 0);
    }

    /// Operand `n` as a vector register: a guest xmm, or v0 loaded with the operand's `size` bytes.
    fn vread(&mut self, i: &Instruction, n: u32, size: u32) -> R<u32> {
        match i.op_kind(n) {
            OpKind::Register => xmm(i.op_register(n)),
            OpKind::Memory => {
                let shared = self.address(i, true)?;
                self.a.ldr_v(log2(size), 0, ADDR, 0);
                if shared {
                    self.a.dmb_ishld();
                }
                Ok(0)
            }
            _ => Err(No),
        }
    }
    fn vstore(&mut self, i: &Instruction, s: u32, size: u32) -> R {
        // Every load is ordered before this already.
        if self.address(i, true)? {
            self.a.dmb_ishst();
        }
        self.a.str_v(log2(size), s, ADDR, 0);
        Ok(())
    }

    // ---- flags ----

    /// Z, N and the parity from `r`; C and V clear.
    fn flags_of(&mut self, r: u32, size: u32) {
        if size < 4 {
            self.a.lsl(false, 9, r, 32 - bits(size));
            self.a.rrr(ANDS, false, ZR, 9, 9);
        } else {
            self.a.rrr(ANDS, size == 8, ZR, r, r);
        }
        self.a.mrs_nzcv(FL);
        self.a.mov(false, PAR, r);
    }
    fn set_c(&mut self, bit: u32) {
        self.a.bfi(true, FL, bit, 29, 1);
    }
    fn set_v(&mut self, bit: u32) {
        self.a.bfi(true, FL, bit, 28, 1);
    }

    /// Loads the flags so that the arm64 condition returned means the x86 one.
    fn condition(&mut self, c: ConditionCode) -> R<u32> {
        use ConditionCode as C;
        let cond = match c {
            C::o => cc::VS,
            C::no => cc::VC,
            C::b => cc::CS,
            C::ae => cc::CC,
            C::e => cc::EQ,
            C::ne => cc::NE,
            C::s => cc::MI,
            C::ns => cc::PL,
            C::l => cc::LT,
            C::ge => cc::GE,
            C::le => cc::LE,
            C::g => cc::GT,
            C::be | C::a => {
                self.a.flip_bit(TMP, FL, 29);
                self.a.msr_nzcv(TMP);
                return Ok(if c == C::be { cc::LS } else { cc::HI });
            }
            C::p | C::np => {
                self.odd_parity(TMP);
                self.a.rrr(SUBS, true, ZR, TMP, ZR);
                return Ok(if c == C::p { cc::EQ } else { cc::NE });
            }
            C::None => return Err(No),
        };
        self.a.msr_nzcv(FL);
        Ok(cond)
    }

    // ---- instructions ----

    fn instruction(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        if !matches!(i.encoding(), EncodingKind::Legacy | EncodingKind::VEX) {
            return Err(No);
        }
        if i.is_string_instruction() {
            return self.string(i);
        }
        // `xchg` with memory is locked without the prefix. The other two are not, and may be.
        if i.has_lock_prefix()
            || i.op0_kind() == OpKind::Memory
                && matches!(i.mnemonic(), M::Xchg | M::Xadd | M::Cmpxchg | M::Cmpxchg8b | M::Cmpxchg16b)
        {
            return self.locked(i, flags);
        }
        match i.mnemonic() {
            M::Nop | M::Endbr64 | M::Prefetchnta | M::Prefetcht0 | M::Prefetcht1 | M::Prefetcht2 | M::Prefetchw | M::Pause => {}
            M::Mfence | M::Lfence | M::Sfence => self.a.dmb_ish(),
            M::Add | M::Sub | M::Adc | M::Sbb | M::Cmp | M::And | M::Or | M::Xor | M::Test => self.alu(i, flags)?,
            M::Inc | M::Dec | M::Neg | M::Not => self.unary(i, flags)?,
            M::Shl | M::Sal | M::Shr | M::Sar => self.shift(i, flags)?,
            M::Rol | M::Ror => self.rotate(i, flags)?,
            M::Imul if i.op_count() > 1 => self.imul(i, flags)?,
            M::Mul | M::Imul => self.wide_mul(i, flags)?,
            M::Div | M::Idiv => self.div(i)?,
            M::Mov => {
                if i.op1_kind() == OpKind::Register && !i.op1_register().is_gpr() {
                    return Err(No);
                }
                let (s, _) = self.read(i, 1, 4)?;
                let shared = i.op0_kind() == OpKind::Memory && self.address(i, true)?;
                self.write(i, s, shared)?;
            }
            M::Movzx | M::Movsx | M::Movsxd => {
                let size = self.size(i, 1)?;
                let (s, _) = self.read(i, 1, 4)?;
                self.extend(4, s, size, i.mnemonic() != M::Movzx);
                self.write(i, 4, false)?;
            }
            M::Lea => {
                self.address(i, false)?;
                self.write(i, ADDR, false)?;
            }
            M::Push => {
                if i.stack_pointer_increment() != -8 {
                    return Err(No);
                }
                let (s, _) = self.read(i, 0, 4)?;
                self.a.mov(true, 4, s);
                self.push(4);
            }
            M::Pop => {
                if i.stack_pointer_increment() != 8 {
                    return Err(No);
                }
                self.a.ldr(3, 4, RSP, 0);
                self.a.add_imm(RSP, RSP, 8);
                // An address based on rsp takes the new one.
                let shared = i.op0_kind() == OpKind::Memory && self.address(i, true)?;
                self.write(i, 4, shared)?;
            }
            M::Pushfq => {
                self.pack_flags();
                self.push(4);
            }
            M::Popfq => {
                self.a.ldr(3, 4, RSP, 0);
                self.a.add_imm(RSP, RSP, 8);
                self.unpack_flags(true);
            }
            M::Lahf => {
                self.pack_flags();
                self.write_reg(Register::AH, 4)?;
            }
            M::Sahf => {
                self.a.ubfx(true, 4, RAX, 8, 8);
                self.unpack_flags(false);
            }
            M::Clc | M::Stc => {
                self.a.imm(4, u64::from(i.mnemonic() == M::Stc));
                self.set_c(4);
            }
            M::Cmc => self.a.flip_bit(FL, FL, 29),
            M::Cld => {}
            M::Leave if i.code() == Code::Leaveq => {
                self.a.mov(true, RSP, RBP);
                self.a.ldr(3, RBP, RSP, 0);
                self.a.add_imm(RSP, RSP, 8);
            }
            M::Xchg => {
                if i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                    return Err(No);
                }
                let (x, _) = self.read(i, 0, 4)?;
                self.a.mov(true, 4, x);
                let (y, _) = self.read(i, 1, 5)?;
                self.a.mov(true, 5, y);
                self.write_reg(i.op0_register(), 5)?;
                self.write_reg(i.op1_register(), 4)?;
            }
            M::Cbw => {
                self.a.sbfx(true, 4, RAX, 0, 8);
                self.write_reg(Register::AX, 4)?;
            }
            M::Cwde => {
                self.a.sbfx(true, 4, RAX, 0, 16);
                self.write_reg(Register::EAX, 4)?;
            }
            M::Cdqe => self.a.sbfx(true, RAX, RAX, 0, 32),
            M::Cwd => {
                self.a.sbfx(true, 4, RAX, 15, 1);
                self.write_reg(Register::DX, 4)?;
            }
            M::Cdq => {
                self.a.sbfx(true, 4, RAX, 31, 1);
                self.write_reg(Register::EDX, 4)?;
            }
            M::Cqo => self.a.asr(true, RDX, RAX, 63),
            M::Bswap if i.op0_register().size() >= 4 => {
                let g = G[i.op0_register().number()];
                self.a.rev(i.op0_register().size() == 8, g, g);
            }
            M::Xadd | M::Cmpxchg => self.exchange_add(i, flags)?,
            M::Shld | M::Shrd => self.double_shift(i, flags)?,
            M::Movbe => self.movbe(i)?,
            M::Movnti => {
                let (s, _) = self.read(i, 1, 4)?;
                let shared = self.address(i, true)?;
                self.write(i, s, shared)?;
            }
            M::Crc32 => self.crc32(i)?,
            M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt | M::Popcnt => self.bit_scan(i, flags)?,
            M::Bt | M::Bts | M::Btr | M::Btc => self.bit_test(i, flags)?,
            M::Call => {
                self.branch_target(i)?;
                self.a.imm(5, i.next_ip());
                self.push(5);
                self.leave(exit::CALL);
            }
            M::Jmp => {
                if let Some(t) = direct_target(i) {
                    let site = self.a.b();
                    self.jumps.push((site, t));
                } else {
                    self.branch_target(i)?;
                    self.leave(exit::JUMP);
                }
            }
            M::Ret => {
                let extra = if i.op_count() == 1 { i.immediate(0) } else { 0 };
                if extra > 4000 {
                    return Err(No);
                }
                self.a.add_imm(RSP, RSP, 8 + extra as i32);
                self.leave(exit::RET);
            }
            _ if i.is_jcc_short_or_near() => {
                let t = direct_target(i).ok_or(No)?;
                let c = self.condition(i.condition_code())?;
                let site = self.a.b_cond(c);
                self.jumps.push((site, t));
            }
            _ if i.condition_code() != ConditionCode::None && i.op_count() == 1 && i.encoding() == EncodingKind::Legacy => {
                let c = self.condition(i.condition_code())?;
                self.a.cset(4, c);
                let shared = i.op0_kind() == OpKind::Memory && self.address(i, true)?;
                self.write(i, 4, shared)?;
            }
            _ if i.condition_code() != ConditionCode::None && i.op_count() == 2 && i.encoding() == EncodingKind::Legacy => {
                let size = self.size(i, 0)?;
                let (s, _) = self.read(i, 1, 4)?;
                let g = G[i.op0_register().number()];
                let c = self.condition(i.condition_code())?;
                self.a.csel(size == 8, 4, s, g, c);
                self.write(i, 4, false)?;
            }
            _ if self.bmi(i, flags)? => {}
            _ => self.vector(i, flags)?,
        }
        Ok(())
    }

    /// The target of a call or an indirect jump, in x4.
    fn branch_target(&mut self, i: &Instruction) -> R {
        match i.op0_kind() {
            OpKind::NearBranch64 => self.a.imm(4, i.near_branch64()),
            OpKind::Register if i.op0_register().is_gpr64() => self.a.mov(true, 4, G[i.op0_register().number()]),
            OpKind::Memory if i.memory_size() == MemorySize::QwordOffset => {
                let shared = self.address(i, true)?;
                self.load(4, 8, shared);
            }
            _ => return Err(No),
        }
        Ok(())
    }

    fn alu(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let size = self.size(i, 0)?;
        let m = i.mnemonic();
        // At most one operand is in memory, so x16 is its address afterwards.
        let (x, s0) = self.read(i, 0, 4)?;
        let (y, _) = self.read(i, 1, 5)?;
        let sf = size == 8;
        if matches!(m, M::And | M::Or | M::Xor | M::Test) {
            let op = match m {
                M::Or => ORR,
                M::Xor => EOR,
                _ => AND,
            };
            self.a.rrr(op, sf, 6, x, y);
            if flags {
                self.flags_of(6, size);
            }
            return if m == M::Test { Ok(()) } else { self.write(i, 6, s0) };
        }
        let (carry, minus) = (matches!(m, M::Adc | M::Sbb), matches!(m, M::Sub | M::Sbb | M::Cmp));
        self.add_sub(x, y, size, carry, minus, flags);
        if m == M::Cmp { Ok(()) } else { self.write(i, 6, s0) }
    }

    /// x6 = x + y or x - y, with or without the carry. An 8- or 16-bit sum is done at the top of a word, so the
    /// host's flags are the guest's; a carry in reaches it through ones below, a borrow through zeros.
    fn add_sub(&mut self, x: u32, y: u32, size: u32, carry: bool, minus: bool, flags: bool) {
        let sf = size == 8;
        let up = if size < 4 { 32 - bits(size) } else { 0 };
        let (mut p, mut q) = (x, y);
        if up != 0 {
            self.a.lsl(false, 7, x, up);
            self.a.lsl(false, 8, y, up);
            (p, q) = (7, 8);
            if carry && !minus {
                self.a.imm(TMP, (1 << up) - 1);
                self.a.rrr(ORR, false, 8, 8, TMP);
            }
        }
        if carry {
            // arm64 subtracts the inverse of its carry.
            let f = if minus { TMP } else { FL };
            if minus {
                self.a.flip_bit(TMP, FL, 29);
            }
            self.a.msr_nzcv(f);
        }
        let op = match (carry, minus) {
            (false, false) => ADDS,
            (false, true) => SUBS,
            (true, false) => ADCS,
            (true, true) => SBCS,
        };
        self.a.rrr(op, sf, 6, p, q);
        if flags {
            self.a.mrs_nzcv(FL);
            if minus {
                self.a.flip_bit(FL, FL, 29);
            }
        }
        if up != 0 {
            self.a.lsr(false, 6, 6, up);
            if carry && flags {
                self.a.rrr(ANDS, false, ZR, 6, 6);
                self.a.cset(TMP, cc::EQ);
                self.a.bfi(true, FL, TMP, 30, 1);
            }
        }
        if flags {
            self.a.mov(false, PAR, 6);
        }
    }

    fn unary(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let size = self.size(i, 0)?;
        let (x, shared) = self.read(i, 0, 4)?;
        match i.mnemonic() {
            M::Not => self.a.rrr(ORN, true, 6, ZR, x),
            M::Neg => self.add_sub(ZR, x, size, false, true, flags),
            m => self.step(x, size, m == M::Dec, flags),
        }
        self.write(i, 6, shared)
    }

    /// x6 = x + 1 or x - 1; CF stays.
    fn step(&mut self, x: u32, size: u32, down: bool, flags: bool) {
        if flags {
            self.a.ubfx(true, 9, FL, 29, 1);
        }
        self.a.imm(5, 1);
        self.add_sub(x, 5, size, false, down, flags);
        if flags {
            self.set_c(9);
        }
    }

    /// The count of a shift or rotate: `Some(n)` known (masked), or in w5 with a branch to patch past the
    /// instruction for zero.
    fn count(&mut self, i: &Instruction, size: u32) -> R<(Option<u32>, Option<usize>)> {
        let mask = if size == 8 { 63 } else { 31 };
        if i.op1_kind() == OpKind::Register {
            self.a.ubfx(true, 5, RCX, 0, if size == 8 { 6 } else { 5 });
            return Ok((None, Some(self.a.cbz(false, 5))));
        }
        let n = i.immediate(1) as u32 & mask;
        self.a.imm(5, n.into());
        Ok((Some(n), None))
    }

    fn shift(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let size = self.size(i, 0)?;
        let m = i.mnemonic();
        let (x, shared) = self.read(i, 0, 4)?;
        self.extend(4, x, size, m == M::Sar);
        if size == 4 && i.op0_kind() == OpKind::Register {
            self.write(i, 4, false)?; // clears the upper half even for a count of zero
        }
        let (n, skip) = self.count(i, size)?;
        if n == Some(0) {
            return Ok(());
        }
        let a = &mut self.a;
        // x7 is the last bit shifted out, x8 the OF of a shift by one.
        if m == M::Shl || m == M::Sal {
            a.rrr(LSLV, true, 6, 4, 5);
            if size == 8 {
                a.rrr(SUB, true, 7, ZR, 5);
                a.rrr(LSRV, true, 7, 4, 7);
            } else {
                a.lsr(true, 7, 6, bits(size));
            }
            a.lsr(true, 8, 6, bits(size) - 1);
            a.rrr(EOR, true, 8, 8, 7);
        } else {
            let op = if m == M::Sar { ASRV } else { LSRV };
            a.rrr(op, true, 6, 4, 5);
            a.add_imm(7, 5, -1);
            a.rrr(op, true, 7, 4, 7);
            if m == M::Sar {
                a.imm(8, 0);
            } else {
                a.lsr(true, 8, 4, bits(size) - 1);
            }
        }
        if flags {
            self.flags_of(6, size);
            self.set_c(7);
            self.set_v(8);
        }
        self.write(i, 6, shared)?;
        if let Some(s) = skip {
            self.a.land(s);
        }
        Ok(())
    }

    fn rotate(&mut self, i: &Instruction, flags: bool) -> R {
        let size = self.size(i, 0)?;
        let left = i.mnemonic() == Mnemonic::Rol;
        let (x, shared) = self.read(i, 0, 4)?;
        self.extend(4, x, size, false);
        if size == 4 && i.op0_kind() == OpKind::Register {
            self.write(i, 4, false)?;
        }
        let (n, skip) = self.count(i, size)?;
        if n == Some(0) {
            return Ok(());
        }
        let a = &mut self.a;
        // A narrow value is repeated through the word, which then rotates as the value does.
        let mut width = bits(size);
        while width < 32 {
            a.rrr_shift(ORR, false, 4, 4, 4, 0, width);
            width *= 2;
        }
        if left {
            a.rrr(SUB, false, 5, ZR, 5);
        }
        a.rrr(RORV, size == 8, 6, 4, 5);
        if flags {
            a.lsr(true, 7, 6, if left { 0 } else { bits(size) - 1 });
            a.lsr(true, 8, 6, bits(size) - if left { 1 } else { 2 });
            a.rrr(EOR, true, 8, 8, 7);
            self.set_c(7);
            self.set_v(8);
        }
        self.write(i, 6, shared)?;
        if let Some(s) = skip {
            self.a.land(s);
        }
        Ok(())
    }

    /// CF = OF = the host's `cond`; the flags the multiplication leaves undefined come out clear.
    fn overflow_flags(&mut self, cond: u32) {
        self.a.cset(8, cond);
        self.a.imm(FL, 0);
        self.set_c(8);
        self.set_v(8);
        self.a.mov(false, PAR, 6);
    }

    fn imul(&mut self, i: &Instruction, flags: bool) -> R {
        let size = self.size(i, 0)?;
        if size == 1 {
            return Err(No);
        }
        let first = if i.op_count() == 3 { 1 } else { 0 };
        let (x, _) = self.read(i, first, 4)?;
        self.extend(4, x, size, true);
        let (y, _) = self.read(i, first + 1, 5)?;
        self.extend(5, y, size, true);
        let a = &mut self.a;
        a.mul(true, 6, 4, 5);
        if flags {
            if size == 8 {
                a.rrr(SMULH, true, 7, 4, 5);
                a.rrr_shift(SUBS, true, ZR, 7, 6, 2, 63);
            } else {
                a.sbfx(true, 7, 6, 0, bits(size));
                a.rrr(SUBS, true, ZR, 7, 6);
            }
            self.overflow_flags(cc::NE);
        }
        self.write(i, 6, false)
    }

    fn wide_mul(&mut self, i: &Instruction, flags: bool) -> R {
        let size = self.size(i, 0)?;
        let signed = i.mnemonic() == Mnemonic::Imul;
        let (x, _) = self.read(i, 0, 4)?;
        self.extend(4, x, size, signed);
        self.extend(5, RAX, size, signed);
        let a = &mut self.a;
        a.mul(true, 6, 4, 5);
        match (size, signed) {
            (8, true) => {
                a.rrr(SMULH, true, 7, 4, 5);
                a.rrr_shift(SUBS, true, ZR, 7, 6, 2, 63);
            }
            (8, false) => {
                a.rrr(UMULH, true, 7, 4, 5);
                a.rrr(SUBS, true, ZR, 7, ZR);
            }
            (_, true) => {
                a.sbfx(true, 7, 6, 0, bits(size));
                a.rrr(SUBS, true, ZR, 7, 6);
                a.lsr(true, 7, 6, bits(size));
            }
            (_, false) => {
                a.lsr(true, 7, 6, bits(size));
                a.rrr(SUBS, true, ZR, 7, ZR);
            }
        }
        if flags {
            self.overflow_flags(cc::NE);
        }
        match size {
            1 => self.write_reg(Register::AX, 6),
            2 => self.write_reg(Register::AX, 6).and_then(|()| self.write_reg(Register::DX, 7)),
            4 => self.write_reg(Register::EAX, 6).and_then(|()| self.write_reg(Register::EDX, 7)),
            _ => self.write_reg(Register::RAX, 6).and_then(|()| self.write_reg(Register::RDX, 7)),
        }
    }

    fn div(&mut self, i: &Instruction) -> R {
        let size = self.size(i, 0)?;
        let signed = i.mnemonic() == Mnemonic::Idiv;
        let (x, _) = self.read(i, 0, 5)?;
        self.extend(5, x, size, signed);
        let mut stops = vec![self.a.cbz(true, 5)];
        let a = &mut self.a;
        let op = if signed { SDIV } else { UDIV };
        if size < 8 {
            // The dividend is ax, or half in dx and half in ax.
            let n = bits(size);
            a.mov(true, 4, RAX);
            if size > 1 {
                a.bfi(true, 4, RDX, n, n);
            }
            if signed {
                a.sbfx(true, 4, 4, 0, 2 * n);
            } else {
                a.ubfx(true, 4, 4, 0, 2 * n);
            }
            a.rrr(op, true, 6, 4, 5);
            // The quotient has to fit.
            if signed {
                a.sbfx(true, 7, 6, 0, n);
                a.rrr(SUBS, true, ZR, 7, 6);
                stops.push(a.b_cond(cc::NE));
            } else {
                a.lsr(true, 7, 6, n);
                stops.push(a.cbnz(true, 7));
            }
        } else {
            a.mov(true, 4, RAX);
            if signed {
                a.rrr_shift(SUBS, true, ZR, RDX, RAX, 2, 63);
                stops.push(a.b_cond(cc::NE));
                a.add_imm(7, 5, 1);
                let fine = a.cbnz(true, 7);
                a.rrr(SUBS, true, ZR, ZR, RAX);
                stops.push(a.b_cond(cc::VS));
                a.land(fine);
            } else {
                stops.push(a.cbnz(true, RDX));
            }
            a.rrr(op, true, 6, 4, 5);
        }
        a.msub(true, 7, 6, 5, 4);
        let (quotient, rest) = match size {
            1 => (Register::AL, Register::AH),
            2 => (Register::AX, Register::DX),
            4 => (Register::EAX, Register::EDX),
            _ => (Register::RAX, Register::RDX),
        };
        self.write_reg(quotient, 6)?;
        self.write_reg(rest, 7)?;
        self.stops.extend(stops.into_iter().map(|s| (s, exit::DIVIDE, i.ip())));
        Ok(())
    }

    fn bit_scan(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let size = self.size(i, 0)?;
        // A 16-bit value is scanned as a word with a one just above it (from below) or as the word's upper half.
        let narrow = size == 2;
        if size == 1 {
            return Err(No);
        }
        let sf = size == 8;
        let (x, _) = self.read(i, 1, 4)?;
        self.extend(4, x, size, false);
        let a = &mut self.a;
        match i.mnemonic() {
            M::Popcnt => {
                a.fmov_from_gpr(true, 0, 4);
                a.v_popcnt(0, 0);
                a.fmov_to_gpr(false, 6, 0);
                if flags {
                    self.flags_of(6, size);
                    self.a.imm(PAR, 1); // PF clear
                }
            }
            M::Lzcnt | M::Tzcnt => {
                if i.mnemonic() == M::Tzcnt {
                    a.mov(true, 6, 4);
                    if narrow {
                        a.imm(7, 1 << 16);
                        a.rrr(ORR, false, 6, 6, 7);
                    }
                    a.rbit(sf, 6, 6);
                    a.clz(sf, 6, 6);
                } else {
                    a.clz(sf, 6, 4);
                    if narrow {
                        a.add_imm(6, 6, -16);
                    }
                }
                if flags {
                    self.flags_of(6, size);
                    self.a.rrr(SUBS, true, ZR, 4, ZR);
                    self.a.cset(7, cc::EQ);
                    self.set_c(7);
                }
            }
            m => {
                if m == M::Bsf {
                    a.rbit(sf, 6, 4);
                    a.clz(sf, 6, 6);
                } else {
                    a.clz(sf, 6, 4);
                    a.imm(7, if sf { 63 } else { 31 });
                    a.rrr(SUB, true, 6, 7, 6);
                }
                if flags {
                    self.flags_of(4, size);
                }
                // A source of zero leaves the destination as it was.
                let g = G[i.op0_register().number()];
                let a = &mut self.a;
                if narrow {
                    a.mov(true, 7, g);
                    a.bfi(true, 7, 6, 0, 16);
                    a.mov(true, 6, 7);
                }
                a.rrr(SUBS, true, ZR, 4, ZR);
                a.csel(true, g, g, 6, cc::EQ);
                return Ok(());
            }
        }
        self.write(i, 6, false)
    }

    /// `bt` and the three that change the bit, locked or not.
    fn bit_test(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let size = self.size(i, 0)?;
        let by_reg = i.op1_kind() == OpKind::Register;
        let lg = log2(size) + 3;
        let mem = i.op0_kind() == OpKind::Memory;
        let shared = mem && self.address(i, true)?;
        if by_reg {
            let g = G[i.op1_register().number()];
            if mem {
                // The bit can be outside the operand: move the address by whole operands.
                self.extend(4, g, size, true);
                self.a.asr(true, 4, 4, lg);
                self.a.rrr_shift(ADD, true, ADDR, ADDR, 4, 0, log2(size));
            }
            self.a.ubfx(true, 5, g, 0, lg);
        } else {
            self.a.imm(5, i.immediate(1) & u64::from(bits(size) - 1));
        }
        self.a.imm(8, 1);
        self.a.rrr(LSLV, true, 8, 8, 5);
        let x = if i.has_lock_prefix() {
            self.whole(i, size);
            let op = match i.mnemonic() {
                M::Bts => LDSET,
                M::Btr => LDCLR,
                _ => LDEOR,
            };
            self.a.amo(op, log2(size), 8, 4, ADDR);
            4
        } else if mem {
            self.load(4, size, shared);
            4
        } else {
            G[i.op0_register().number()]
        };
        if flags {
            self.a.rrr(LSRV, true, 7, x, 5);
            self.set_c(7);
        }
        let op = match i.mnemonic() {
            _ if i.has_lock_prefix() => return Ok(()),
            M::Bts => ORR,
            M::Btr => BIC,
            M::Btc => EOR,
            _ => return Ok(()),
        };
        self.a.rrr(op, true, 6, x, 8);
        self.write(i, 6, shared)
    }

    // ---- SSE, and VEX with 128-bit registers ----

    fn vector(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        let vex = i.encoding() == EncodingKind::VEX;
        for n in 0..i.op_count() {
            if i.op_kind(n) == OpKind::Register && !i.op_register(n).is_xmm() && !i.op_register(n).is_gpr() {
                return Err(No);
            }
        }
        let to_mem = i.op_count() > 0 && i.op0_kind() == OpKind::Memory;
        let to_xmm = i.op_count() > 0 && i.op0_kind() == OpKind::Register && i.op0_register().is_xmm();
        // The two sources: VEX names both, the older form reads its destination.
        let (s1, s2) = if i.op_count() == 3 { (1, 2) } else { (0, 1) };
        let dbl = matches!(
            i.mnemonic(),
            M::Addsd | M::Subsd | M::Mulsd | M::Divsd | M::Minsd | M::Maxsd | M::Sqrtsd | M::Addpd | M::Subpd | M::Mulpd | M::Divpd
                | M::Vaddsd | M::Vsubsd | M::Vmulsd | M::Vdivsd | M::Vminsd | M::Vmaxsd | M::Vsqrtsd | M::Vaddpd | M::Vsubpd | M::Vmulpd
                | M::Vdivpd | M::Ucomisd | M::Comisd | M::Vucomisd | M::Vcomisd | M::Movsd | M::Vmovsd | M::Movq | M::Vmovq
                | M::Cvttsd2si | M::Vcvttsd2si | M::Cvtsi2sd | M::Vcvtsi2sd
        );
        let low = if dbl { 8 } else { 4 };
        match i.mnemonic() {
            M::Movaps | M::Movups | M::Movapd | M::Movupd | M::Movdqa | M::Movdqu | M::Vmovaps | M::Vmovups | M::Vmovapd | M::Vmovupd
            | M::Vmovdqa | M::Vmovdqu => {
                let s = self.vread(i, 1, 16)?;
                if to_mem {
                    self.vstore(i, s, 16)?;
                } else {
                    self.a.v_mov(xmm(i.op0_register())?, s);
                }
            }
            M::Movss | M::Movsd | M::Vmovss | M::Vmovsd => {
                if to_mem {
                    let s = self.vread(i, 1, low)?;
                    self.vstore(i, s, low)?;
                } else if i.op1_kind() == OpKind::Memory {
                    let s = self.vread(i, 1, low)?;
                    self.a.v_mov(xmm(i.op0_register())?, s);
                } else {
                    let (x, y) = (self.vread(i, s1, low)?, self.vread(i, s2, low)?);
                    self.a.v_mov(1, x);
                    self.a.v_ins_low(dbl, 1, y);
                    self.a.v_mov(xmm(i.op0_register())?, 1);
                }
            }
            M::Movd | M::Movq | M::Vmovd | M::Vmovq => {
                if to_xmm {
                    let d = xmm(i.op0_register())?;
                    if i.op1_kind() == OpKind::Register && i.op1_register().is_gpr() {
                        self.a.fmov_from_gpr(dbl, d, G[i.op1_register().number()]);
                    } else {
                        let s = self.vread(i, 1, low)?;
                        self.a.fmov(dbl, d, s);
                    }
                } else {
                    let s = xmm(i.op1_register())?;
                    if to_mem {
                        self.vstore(i, s, low)?;
                    } else {
                        self.a.fmov_to_gpr(dbl, G[i.op0_register().number()], s);
                    }
                }
            }
            M::Pxor | M::Xorps | M::Xorpd | M::Pand | M::Andps | M::Andpd | M::Pandn | M::Andnps | M::Andnpd | M::Por | M::Orps | M::Orpd
            | M::Vpxor | M::Vxorps | M::Vxorpd | M::Vpand | M::Vandps | M::Vandpd | M::Vpandn | M::Vandnps | M::Vandnpd | M::Vpor | M::Vorps
            | M::Vorpd => {
                let (x, y) = (self.vread(i, s1, 16)?, self.vread(i, s2, 16)?);
                let d = xmm(i.op0_register())?;
                match i.mnemonic() {
                    M::Pxor | M::Xorps | M::Xorpd | M::Vpxor | M::Vxorps | M::Vxorpd => self.a.v_bits(V_EOR, d, x, y),
                    M::Pand | M::Andps | M::Andpd | M::Vpand | M::Vandps | M::Vandpd => self.a.v_bits(V_AND, d, x, y),
                    M::Por | M::Orps | M::Orpd | M::Vpor | M::Vorps | M::Vorpd => self.a.v_bits(V_ORR, d, x, y),
                    _ => self.a.v_bits(V_BIC, d, y, x), // the first operand is the inverted one
                }
            }
            M::Addss | M::Addsd | M::Vaddss | M::Vaddsd => self.scalar(i, Fp::Add, dbl, s1, s2)?,
            M::Subss | M::Subsd | M::Vsubss | M::Vsubsd => self.scalar(i, Fp::Sub, dbl, s1, s2)?,
            M::Mulss | M::Mulsd | M::Vmulss | M::Vmulsd => self.scalar(i, Fp::Mul, dbl, s1, s2)?,
            M::Divss | M::Divsd | M::Vdivss | M::Vdivsd => self.scalar(i, Fp::Div, dbl, s1, s2)?,
            M::Addps | M::Addpd | M::Vaddps | M::Vaddpd => self.packed(i, Fp::Add, dbl, s1, s2)?,
            M::Subps | M::Subpd | M::Vsubps | M::Vsubpd => self.packed(i, Fp::Sub, dbl, s1, s2)?,
            M::Mulps | M::Mulpd | M::Vmulps | M::Vmulpd => self.packed(i, Fp::Mul, dbl, s1, s2)?,
            M::Divps | M::Divpd | M::Vdivps | M::Vdivpd => self.packed(i, Fp::Div, dbl, s1, s2)?,
            M::Sqrtss | M::Sqrtsd | M::Vsqrtss | M::Vsqrtsd => {
                let y = self.vread(i, s2, low)?;
                self.a.fsqrt(dbl, 1, y);
                self.nan_low(dbl, y, y);
                self.merge_low(i, dbl, s1)?;
            }
            M::Minss | M::Minsd | M::Maxss | M::Maxsd | M::Vminss | M::Vminsd | M::Vmaxss | M::Vmaxsd => {
                // The second operand unless the first is strictly smaller (greater): also for NaNs and two zeros.
                let min = matches!(i.mnemonic(), M::Minss | M::Minsd | M::Vminss | M::Vminsd);
                let (x, y) = (self.vread(i, s1, low)?, self.vread(i, s2, low)?);
                self.a.fcmp(dbl, x, y);
                self.a.fcsel(dbl, 1, x, y, if min { cc::MI } else { cc::GT });
                self.merge_low(i, dbl, s1)?;
            }
            M::Ucomiss | M::Ucomisd | M::Comiss | M::Comisd | M::Vucomiss | M::Vucomisd | M::Vcomiss | M::Vcomisd => {
                if !flags {
                    return Ok(());
                }
                let (x, y) = (self.vread(i, 0, low)?, self.vread(i, 1, low)?);
                let a = &mut self.a;
                a.fcmp(dbl, x, y);
                // Unordered sets ZF, PF and CF; below sets CF; equal sets ZF.
                a.cset(4, cc::VS);
                a.cset(5, cc::EQ);
                a.cset(6, cc::LT); // less or unordered
                a.rrr(ORR, true, 5, 5, 4);
                a.imm(FL, 0);
                a.bfi(true, FL, 5, 30, 1);
                a.bfi(true, FL, 6, 29, 1);
                a.imm(5, 1);
                a.rrr(EOR, true, PAR, 4, 5);
            }
            M::Cvtsi2ss | M::Cvtsi2sd | M::Vcvtsi2ss | M::Vcvtsi2sd => {
                let size = self.size(i, s2)?;
                let (y, _) = self.read(i, s2, 4)?;
                self.a.scvtf(size == 8, dbl, 1, y);
                self.merge_low(i, dbl, s1)?;
            }
            M::Cvttss2si | M::Cvttsd2si | M::Vcvttss2si | M::Vcvttsd2si => {
                let sf = self.size(i, 0)? == 8;
                let x = self.vread(i, 1, low)?;
                let a = &mut self.a;
                // Too large and NaN give the most negative number; arm64 already gives that for too small.
                let limit = match (sf, dbl) {
                    (true, true) => 0x43e0_0000_0000_0000,
                    (true, false) => 0x5f00_0000,
                    (false, true) => 0x41e0_0000_0000_0000,
                    (false, false) => 0x4f00_0000,
                };
                a.imm(TMP, limit);
                a.fmov_from_gpr(dbl, 1, TMP);
                a.fcvtzs(sf, dbl, 4, x);
                a.imm(5, if sf { 1 << 63 } else { 1 << 31 });
                a.fcmp(dbl, x, 1);
                a.csel(sf, 4, 4, 5, cc::MI);
                self.write(i, 4, false)?;
            }
            M::Cvtss2sd | M::Vcvtss2sd => {
                let y = self.vread(i, s2, 4)?;
                self.a.fcvt(true, 1, y);
                self.merge_low(i, true, s1)?;
            }
            M::Cvtsd2ss | M::Vcvtsd2ss => {
                let y = self.vread(i, s2, 8)?;
                self.a.fcvt(false, 1, y);
                self.merge_low(i, false, s1)?;
            }
            _ => return Err(No),
        }
        if vex && to_xmm {
            self.a.stp(ZR, ZR, CPU, CPU_XH + 16 * i.op0_register().number() as u32);
        }
        Ok(())
    }

    /// Operand 0 = v1's low lane over operand `s1`'s other lanes.
    fn merge_low(&mut self, i: &Instruction, dbl: bool, s1: u32) -> R {
        let (d, x) = (xmm(i.op0_register())?, xmm(i.op_register(s1))?);
        if d != x {
            self.a.v_mov(d, x);
        }
        self.a.v_ins_low(dbl, d, 1);
        Ok(())
    }

    fn scalar(&mut self, i: &Instruction, op: Fp, dbl: bool, s1: u32, s2: u32) -> R {
        let low = if dbl { 8 } else { 4 };
        let (x, y) = (self.vread(i, s1, low)?, self.vread(i, s2, low)?);
        self.a.f3(op, dbl, 1, x, y);
        self.nan_low(dbl, x, y);
        self.merge_low(i, dbl, s1)
    }

    fn nan_low(&mut self, dbl: bool, x: u32, y: u32) {
        self.a.fcmp(dbl, 1, 1);
        let fine = self.a.b_cond(cc::VC);
        self.nans(dbl, x, y);
        self.a.land(fine);
    }

    fn packed(&mut self, i: &Instruction, op: Fp, dbl: bool, s1: u32, s2: u32) -> R {
        let (x, y) = (self.vread(i, s1, 16)?, self.vread(i, s2, 16)?);
        self.a.v3(op, dbl, 1, x, y);
        self.nans(dbl, x, y);
        self.a.v_mov(xmm(i.op0_register())?, 1);
        Ok(())
    }

    /// Replaces the NaN lanes of v1 (a result of x and y) by x86's choice: the first operand if it is a NaN, made
    /// quiet, else the second, else the negative default NaN. arm64 prefers a signalling one, and its default is
    /// positive.
    fn nans(&mut self, dbl: bool, x: u32, y: u32) {
        let a = &mut self.a;
        let (quiet, default) = if dbl { (1u64 << 51, 0xfff8 << 48) } else { (1u64 << 22, 0xffc0_0000) };
        a.imm(TMP, quiet);
        a.v_dup(dbl, 4, TMP);
        a.imm(TMP, default);
        a.v_dup(dbl, 5, TMP);
        a.v_fcmeq(dbl, 6, y, y);
        a.v_bits(V_ORR, 7, y, 4);
        a.v_bits(V_BSL, 6, 5, 7);
        a.v_fcmeq(dbl, 5, x, x);
        a.v_bits(V_ORR, 7, x, 4);
        a.v_bits(V_BSL, 5, 6, 7);
        a.v_fcmeq(dbl, 6, 1, 1);
        a.v_bits(V_BSL, 6, 1, 5);
        a.v_mov(1, 6);
    }
}
