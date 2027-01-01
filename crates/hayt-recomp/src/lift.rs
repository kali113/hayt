//! x86-64 -> C lifter. Each guest function becomes `void f_<rva>(Cpu *c)`:
//! registers live in C locals (so clang can allocate them freely), EFLAGS are
//! lazy (`Fl`), and memory is host memory addressed 1:1. See `docs/recompiler.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use iced_x86::{ConditionCode, Instruction, Mnemonic, OpKind, Register};

pub const RT_HEADER: &str = concat!(include_str!("rt.h"), include_str!("rt_vec.h"));

mod bits;
mod legacy;
mod vex;

pub struct FuncIn<'a> {
    pub begin_va: u64,
    pub end_va: u64,
    pub ins: &'a [Instruction],
    /// Jump-table dispatches: `jmp reg` address -> target addresses (all VAs).
    pub tables: BTreeMap<u64, Vec<u64>>,
    /// Chained `.pdata` parts (cold blocks, funclets) merged into this function: `[begin, end)` VAs.
    /// Their instructions follow the parent's in `ins`, so a jump into them is a `goto`.
    pub extra: Vec<(u64, u64)>,
    /// Addresses an unwinder resumes at (the `__except` blocks of `__try`): VAs inside the function. Such a
    /// function gets a frame record and an entry at each, so the host can drop the frames below it and
    /// continue there with the registers of the unwound context (`docs/recompiler.md`, "Exceptions").
    pub landing_pads: Vec<u64>,
    /// Addresses inside the function that code outside it jumps or calls to directly (hand-written CRT routines
    /// share their tails): VAs of its instructions. Each gets a function of its own, `f_<rva>`, the same body
    /// entered there. (Not with landing pads: such functions have none.)
    pub entries: Vec<u64>,
}

impl FuncIn<'_> {
    pub fn contains(&self, va: u64) -> bool {
        (va >= self.begin_va && va < self.end_va) || self.extra.iter().any(|&(b, e)| va >= b && va < e)
    }
}

pub struct Ctx<'a> {
    pub image_base: u64,
    /// Is this VA the start of a function in the unit (direct call target)?
    pub is_func: &'a (dyn Fn(u64) -> bool + Sync),
    /// Set if the VA lies in an immutable (non-writable, non-IAT) PE section so pure RIP-relative reads
    /// can omit acquire barriers under `-DRT_TSO`.
    pub is_ro_data: Option<&'a (dyn Fn(u64) -> bool + Sync)>,
    /// Optional interprocedural call summaries (Part B.1/B.2), keyed by function start VA.
    pub summaries: Option<&'a std::collections::HashMap<u64, FuncSummary>>,
}

/// Interprocedural register effect summary for a lifted function (Part B.1).
#[derive(Clone, Copy, Debug)]
pub struct FuncSummary {
    /// Guest registers whose value on normal return may differ from entry.
    pub mod_regs: RegSet,
    /// Guest registers read before being written (needed in `Cpu *c` on entry).
    pub reads: RegSet,
    /// True if this function or anything it calls may fault, unwind, trap, or run an unknown/indirect call.
    pub can_fault: bool,
    /// True if this function or anything it calls has an unknown/indirect call or landing pad.
    pub has_unknown_call: bool,
    /// True if every normal exit is `ret` (no imm8) with net stack delta 0 (so `r4` returns caller's pre-call `rsp`).
    pub balanced_rsp: bool,
    /// True if eligible for direct C-argument companion `fc_<rva>` (Part B.3).
    pub fast_call: bool,
}

impl Default for FuncSummary {
    fn default() -> Self {
        Self {
            mod_regs: RegSet::ALL,
            reads: RegSet::ALL,
            can_fault: true,
            has_unknown_call: true,
            balanced_rsp: false,
            fast_call: false,
        }
    }
}

impl FuncSummary {
    /// Whether callers may call this function as `fc_<rva>`, with its arguments as C arguments.
    fn direct(&self) -> bool {
        self.fast_call
            && (self.reads.g & !0x316u16) == 0
            && self.reads.x == 0
            && self.reads.xh == 0
            && self.mod_regs.x == 0
            && self.mod_regs.xh == 0
    }
}

#[derive(Default)]
pub struct Unit {
    pub c: String,
    pub lifted: Vec<u64>,
    pub failed: Vec<(u64, String)>,
}

/// The call [`lift_core`] puts after a store [`told_store`] accepts.
pub const TOLD_MARK: &str = "rt_told_mark(";

/// What a unit with such a store needs: the cells the host fills (`native::told_slots::Cells` in `hayt-gpu`; a
/// zero length marks nothing) and the mark. Kept out of rt.h, which every unit of a title is built against. The slot's
/// byte, then its chunk's, are released after the store, so whoever takes a mark sees the record. The host publishes
/// `len` last.
const TOLD_C: &str = "typedef struct { u64 start, len; u8 *slots, *chunks; } RtTold;
extern RtTold rt_told;
static inline void rt_told_mark(const void *p) {
  u64 len = __atomic_load_n(&rt_told.len, __ATOMIC_ACQUIRE), at = (u64)p - rt_told.start;
  if (at >= len) return;
  __atomic_store_n(&rt_told.slots[at >> 5], 1, __ATOMIC_RELEASE);
  __atomic_store_n(&rt_told.chunks[at >> 12], 1, __ATOMIC_RELEASE);
}
";

/// The definition of the cells and `n`, the number of stores that mark, for the one unit that holds them.
pub fn told_definition(n: usize) -> String {
    format!("{TOLD_C}RtTold rt_told;\nconst unsigned rt_told_n = {n};\n")
}

/// Whether the last of `ins` is the title's plain store of a descriptor record into a table of a shader-visible heap,
/// which no device call reports: `and r32, 7FE0h` (the slot's byte offset in the table), `vmovups ymm, [record]`,
/// `vmovups [table + r], ymm`. The shape and what it means are from WinMac (sahib453/WinMac, GPL-3.0-or-later),
/// crates/winmac-loader/src/descriptor_sites.rs, which found these stores to be the only ones of that shape.
pub fn told_store(ins: &[Instruction]) -> bool {
    let [.., and, load, store] = ins else { return false };
    and.mnemonic() == Mnemonic::And
        && and.op0_register().is_gpr32()
        && matches!(and.op1_kind(), OpKind::Immediate32 | OpKind::Immediate8to32)
        && and.immediate(1) as u32 == 0x7fe0
        && and.next_ip() == load.ip()
        && load.next_ip() == store.ip()
        && load.code() == iced_x86::Code::VEX_Vmovups_ymm_ymmm256
        && load.op1_kind() == OpKind::Memory
        && store.code() == iced_x86::Code::VEX_Vmovups_ymmm256_ymm
        && store.op0_kind() == OpKind::Memory
        && store.op1_register() == load.op0_register()
        && [store.memory_base(), store.memory_index()].contains(&and.op0_register().full_register())
}

/// One translation unit of a split build: bodies only, `#include "rt.h"`, declarations just for the
/// functions it calls. The dispatch table is emitted once by `table_unit`.
pub fn lift_part(ctx: &Ctx, funcs: &[FuncIn]) -> Unit {
    let mut u = Unit::default();
    let mut body = String::new();
    for f in funcs {
        match lift_function(ctx, f) {
            Ok(s) => {
                body.push_str(&s);
                u.lifted.push(f.begin_va);
            }
            Err(e) => {
                for va in std::iter::once(f.begin_va).chain(f.entries.iter().copied()) {
                    let _ = writeln!(
                        body,
                        "void {}(Cpu *c) {{ (void)c; rt_trap(\"unlifted function {:#x}: {}\"); }}",
                        name(va, ctx.image_base),
                        f.begin_va - ctx.image_base,
                        e.replace('"', "'")
                    );
                }
                body.push_str(&pad_defs(ctx, f));
                u.failed.push((f.begin_va, e));
            }
        }
    }
    let mut called = BTreeSet::new();
    let mut called_fc = BTreeSet::new();
    let b = body.as_bytes();
    let mut k = 0;
    while k + 3 < b.len() {
        if b[k] == b'f'
            && b[k + 1] == b'_'
            && (k == 0 || !(b[k - 1].is_ascii_alphanumeric() || b[k - 1] == b'_'))
        {
            let mut e = k + 2;
            while e < b.len() && b[e].is_ascii_hexdigit() {
                e += 1;
            }
            if e > k + 2 && body[e..].starts_with("(c)") {
                called.insert(body[k..e].to_string());
            }
            k = e;
        } else if k + 4 < b.len()
            && b[k] == b'f'
            && b[k + 1] == b'c'
            && b[k + 2] == b'_'
            && (k == 0 || !(b[k - 1].is_ascii_alphanumeric() || b[k - 1] == b'_'))
        {
            let mut e = k + 3;
            while e < b.len() && b[e].is_ascii_hexdigit() {
                e += 1;
            }
            if e > k + 3 && body[e..].starts_with('(') {
                called_fc.insert(body[k..e].to_string());
            }
            k = e;
        } else {
            k += 1;
        }
    }
    let _ = writeln!(u.c, "#define IMAGE_BASE {:#x}ull\n#include \"rt.h\"", ctx.image_base);
    if body.contains(TOLD_MARK) {
        u.c.push_str(TOLD_C);
    }
    for n in &called {
        let _ = writeln!(u.c, "void {n}(Cpu *c);");
    }
    for n in &called_fc {
        let _ = writeln!(u.c, "u64 {n}(u64, u64, u64, u64, u64);");
    }
    u.c.push_str(&body);
    u
}

/// The dispatch table for a split build: every function declared, sorted by RVA.
pub fn table_unit(image_base: u64, starts: &[u64], pads: &[(u64, u64)]) -> String {
    let mut c = format!("#define IMAGE_BASE {image_base:#x}ull\n#include \"rt.h\"\n");
    let mut sorted = starts.to_vec();
    sorted.sort_unstable();
    for va in &sorted {
        let _ = writeln!(c, "void {}(Cpu *c);", name(*va, image_base));
    }
    let mut pads = pads.to_vec();
    pads.sort_unstable_by_key(|p| p.1);
    pads.dedup_by_key(|p| p.1);
    for &(f, p) in &pads {
        let _ = writeln!(c, "void {}(Cpu *c);", pad_name(f, p, image_base));
    }
    let mut entries: Vec<(u64, String, u32)> = sorted.iter().map(|&va| (va, name(va, image_base), 0)).collect();
    entries.extend(pads.iter().map(|&(f, p)| (p, pad_name(f, p, image_base), 1)));
    entries.sort_unstable_by_key(|e| e.0);
    let _ = writeln!(c, "const RtEntry rt_table[] = {{");
    for (va, n, pad) in &entries {
        let _ = writeln!(c, "  {{ {:#x}, {n}, {pad} }},", va - image_base);
    }
    let _ = writeln!(c, "}};\nconst unsigned rt_table_n = {};", entries.len());
    c
}

fn pad_name(func: u64, pad: u64, base: u64) -> String {
    format!("pad_{:x}_{:x}", func - base, pad - base)
}

/// What a jump to a landing pad of `f` does: resume the function's frame there, with the registers the jumper has
/// (`rt_resume`, with no return address: it is not a call). One per pad, whether or not the body could be lifted.
fn pad_defs(ctx: &Ctx, f: &FuncIn) -> String {
    let mut o = String::new();
    let mut pads = f.landing_pads.clone();
    pads.sort_unstable();
    pads.dedup();
    for p in pads {
        let _ = writeln!(
            o,
            "void {}(Cpu *c) {{ rt_resume(c->r, c->x, (u64)H({p:#x}ull), 0); }}",
            pad_name(f.begin_va, p, ctx.image_base)
        );
    }
    o
}

fn name(va: u64, base: u64) -> String {
    format!("f_{:x}", va - base)
}

/// Lifts a set of functions into one C translation unit (runtime header
/// included, jump-table dispatch table emitted).
pub fn lift_unit(ctx: &Ctx, funcs: &[FuncIn]) -> Unit {
    let mut u = Unit::default();
    let _ = writeln!(
        u.c,
        "#define IMAGE_BASE {:#x}ull\n{RT_HEADER}\n{TOLD_C}RtTold rt_told;",
        ctx.image_base
    );
    for f in funcs {
        let _ = writeln!(u.c, "void {}(Cpu *c);", name(f.begin_va, ctx.image_base));
        if ctx.summaries.and_then(|s| s.get(&f.begin_va)).is_some_and(|s| s.fast_call) {
            let _ = writeln!(u.c, "u64 fc_{:x}(u64, u64, u64, u64, u64);", f.begin_va - ctx.image_base);
        }
    }
    for f in funcs {
        match lift_function(ctx, f) {
            Ok(s) => {
                u.c.push_str(&s);
                u.lifted.push(f.begin_va);
            }
            Err(e) => {
                let _ = writeln!(
                    u.c,
                    "void {}(Cpu *c) {{ (void)c; rt_trap(\"unlifted function {:#x}: {}\"); }}",
                    name(f.begin_va, ctx.image_base),
                    f.begin_va - ctx.image_base,
                    e.replace('"', "'")
                );
                u.c.push_str(&pad_defs(ctx, f));
                u.failed.push((f.begin_va, e));
            }
        }
    }
    let starts: Vec<u64> = funcs.iter().map(|f| f.begin_va).collect();
    let pads: Vec<(u64, u64)> = funcs.iter().flat_map(|f| f.landing_pads.iter().map(|&p| (f.begin_va, p))).collect();
    // The table (and `IMG`) are the same text a split build puts in table.c.
    let table = table_unit(ctx.image_base, &starts, &pads);
    u.c.push_str(table.split_once("#include \"rt.h\"\n").map_or("", |t| t.1));
    u
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct RegSet {
    pub g: u16,
    pub x: u16,
    pub xh: u16,
}

impl RegSet {
    pub const EMPTY: Self = Self { g: 0, x: 0, xh: 0 };
    pub const ALL: Self = Self { g: 0xFFFF, x: 0xFFFF, xh: 0xFFFF };
    /// Win64 volatile scratch registers that are never Win64 / `__vectorcall` / `__chkstk`
    /// arguments and never callee-saved (`r10`, `r11`, `xh6..xh15`): dead before indirect calls
    /// when also dead after the call.
    const WIN64_SCRATCH_PRE_CALL: Self = Self {
        g: (1 << 10) | (1 << 11),
        x: 0,
        xh: 0xFFC0,
    };

    #[inline]
    pub fn union(self, o: Self) -> Self {
        Self { g: self.g | o.g, x: self.x | o.x, xh: self.xh | o.xh }
    }

    #[inline]
    pub fn inter(self, o: Self) -> Self {
        Self { g: self.g & o.g, x: self.x & o.x, xh: self.xh & o.xh }
    }

    #[inline]
    pub fn diff(self, o: Self) -> Self {
        Self { g: self.g & !o.g, x: self.x & !o.x, xh: self.xh & !o.xh }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        (self.g | self.x | self.xh) == 0
    }
}

/// Computes conservative interprocedural register summaries for `funcs` via fixed-point iteration.
/// Unknown, indirect, and landing-pad targets conservatively modify all registers.
pub fn compute_summaries(
    funcs: &[FuncIn],
    is_func: &(dyn Fn(u64) -> bool + Sync),
) -> std::collections::HashMap<u64, FuncSummary> {
    use iced_x86::{EncodingKind, FlowControl as FC, InstructionInfoFactory, OpAccess};
    let mut factory = InstructionInfoFactory::new();
    let mut raw: std::collections::HashMap<u64, (RegSet, RegSet, u16, bool, bool, bool, bool, Vec<u64>)> =
        std::collections::HashMap::with_capacity(funcs.len());
    let mut reg_only_set = std::collections::HashSet::new();

    for f in funcs {
        let mut writes = RegSet::EMPTY;
        let mut reads = RegSet::EMPTY;
        let mut has_unknown = !f.landing_pads.is_empty() || !f.entries.is_empty();
        let mut can_fault = has_unknown;
        let mut callees = Vec::new();
        let mut non_stack_mem = false;
        let mut touches_gs = false;
        let mut touches_vec = false;
        let mut has_non_plain_ret = false;
        let mut has_ret = false;

        // Detect simple balanced entry `push r` / exit `pop r` sequences (only valid when no indirect calls / escaping rsp).
        let mut pushed: Vec<u8> = Vec::new();
        let mut entry_end = 0usize;
        for (k, i) in f.ins.iter().enumerate() {
            if i.mnemonic() == Mnemonic::Push && i.op0_kind() == OpKind::Register && i.op0_register().is_gpr64() && i.op0_register() != Register::RSP {
                let idx = (i.op0_register() as usize - Register::RAX as usize) as u8;
                if pushed.contains(&idx) {
                    break;
                }
                pushed.push(idx);
                entry_end = k + 1;
            } else {
                break;
            }
        }
        // Check that `entry_end` is followed by at most one `sub rsp, imm` and no branch jumps into `1..entry_end`.
        let mut pushes_safe = !pushed.is_empty() && !has_unknown;
        if pushes_safe {
            let mut rsp_delta = pushed.len() as i64 * 8;
            let mut body_start = entry_end;
            if let Some(i) = f.ins.get(body_start) {
                if i.mnemonic() == Mnemonic::Sub
                    && i.op0_kind() == OpKind::Register
                    && i.op0_register() == Register::RSP
                    && matches!(i.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate8 | OpKind::Immediate32)
                {
                    rsp_delta += i.immediate(1) as i64;
                    body_start += 1;
                }
            }
            let body_ips: std::collections::HashSet<u64> = f.ins[body_start..].iter().map(|i| i.ip()).collect();
            let mut ret_count = 0usize;
            for (k, i) in f.ins.iter().enumerate() {
                if k > 0 && k < body_start {
                    // Check no branch jumps into prologue
                    for b in f.ins.iter() {
                        if matches!(b.flow_control(), FC::ConditionalBranch | FC::UnconditionalBranch)
                            && b.op0_kind() == OpKind::NearBranch64
                            && b.near_branch_target() == i.ip()
                        {
                            pushes_safe = false;
                        }
                    }
                }
                if k >= body_start {
                    // Check rsp is never written except matching `add rsp, imm` right before `pop`s.
                    if i.mnemonic() == Mnemonic::Ret {
                        ret_count += 1;
                        if i.op_count() != 0 {
                            pushes_safe = false;
                        }
                        // Verify exact matching `pop` sequence (and optional `add rsp, frame`) right before `ret`.
                        let p_len = pushed.len();
                        if k < body_start + p_len {
                            pushes_safe = false;
                        } else {
                            let pop_start = k - p_len;
                            for (m, &reg_idx) in pushed.iter().rev().enumerate() {
                                let pi = &f.ins[pop_start + m];
                                if pi.mnemonic() != Mnemonic::Pop
                                    || pi.op0_kind() != OpKind::Register
                                    || pi.op0_register() as usize - Register::RAX as usize != reg_idx as usize
                                {
                                    pushes_safe = false;
                                }
                            }
                            let frame = rsp_delta - pushed.len() as i64 * 8;
                            if frame != 0 {
                                if pop_start == 0 {
                                    pushes_safe = false;
                                } else {
                                    let ai = &f.ins[pop_start - 1];
                                    if !(ai.mnemonic() == Mnemonic::Add
                                        && ai.op0_kind() == OpKind::Register
                                        && ai.op0_register() == Register::RSP
                                        && matches!(ai.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate8 | OpKind::Immediate32)
                                        && ai.immediate(1) as i64 == frame)
                                    {
                                        pushes_safe = false;
                                    }
                                }
                            }
                        }
                    } else if i.mnemonic() == Mnemonic::Push || i.mnemonic() == Mnemonic::Pop {
                        // Allow only the matching epilogue pops right before `ret`.
                        let mut in_epi = false;
                        for j in (k + 1)..f.ins.len().min(k + 1 + pushed.len()) {
                            if f.ins[j].mnemonic() == Mnemonic::Ret {
                                in_epi = true;
                                break;
                            }
                        }
                        if !in_epi {
                            pushes_safe = false;
                        }
                    } else if i.op0_kind() == OpKind::Register && i.op0_register().full_register() == Register::RSP {
                        let is_epi_add = k + pushed.len() + 1 <= f.ins.len()
                            && f.ins.get(k + pushed.len() + 1).is_some_and(|r| r.mnemonic() == Mnemonic::Ret)
                            && i.mnemonic() == Mnemonic::Add;
                        if !is_epi_add {
                            pushes_safe = false;
                        }
                    } else if i.op0_kind() == OpKind::Memory && !matches!(i.mnemonic(), Mnemonic::Lea | Mnemonic::Nop) {
                        // Any memory store inside the body could clobber the saved stack slots.
                        pushes_safe = false;
                    } else if matches!(i.mnemonic(), Mnemonic::Lea) && i.memory_base() == Register::RSP {
                        pushes_safe = false;
                    }
                    let _ = body_ips.len();
                }
            }
            if ret_count == 0 {
                pushes_safe = false;
            }
        }
        let saved_mask: u16 = if pushes_safe {
            pushed.iter().fold(0u16, |acc, &idx| acc | (1u16 << idx))
        } else {
            0
        };

        let mut rsp_written_outside_call_ret = false;
        let mut stack_only_mem = true;
        let mut reads_ret_addr = false;
        let mut entry_killed = RegSet::EMPTY;
        let mut in_entry_bb = true;
        let branch_targets: std::collections::HashSet<u64> = f
            .ins
            .iter()
            .filter(|i| {
                matches!(i.flow_control(), FC::ConditionalBranch | FC::UnconditionalBranch)
                    && i.op0_kind() == OpKind::NearBranch64
            })
            .map(|i| i.near_branch_target())
            .collect();
        let entry_rsp_depth = if pushes_safe {
            let mut d = pushed.len() as i64 * 8;
            if let Some(i) = f.ins.get(entry_end) {
                if i.mnemonic() == Mnemonic::Sub
                    && i.op0_kind() == OpKind::Register
                    && i.op0_register() == Register::RSP
                    && matches!(i.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate8 | OpKind::Immediate32)
                {
                    d += i.immediate(1) as i64;
                }
            }
            d
        } else {
            0
        };
        for (ins_idx, i) in f.ins.iter().enumerate() {
            if matches!(i.flow_control(), FC::Call) && i.op0_kind() == OpKind::NearBranch64 && !is_func(i.near_branch_target()) {
                // Unknown call may read anything.
                reads = RegSet::ALL;
            }
            if ins_idx > 0
                && (branch_targets.contains(&i.ip())
                    || !matches!(f.ins[ins_idx - 1].flow_control(), FC::Next | FC::Call))
            {
                in_entry_bb = false;
            }
            // A preceding straight-line direct call (Win64 ABI) defines rax (`r0`) before any subsequent read.
            if ins_idx > 0
                && matches!(f.ins[ins_idx - 1].flow_control(), FC::Call)
                && f.ins[ins_idx - 1].op0_kind() == OpKind::NearBranch64
                && is_func(f.ins[ins_idx - 1].near_branch_target())
                && in_entry_bb
            {
                entry_killed.g |= 1 << 0;
            }
            if i.segment_prefix() == Register::GS {
                touches_gs = true;
                can_fault = true;
                non_stack_mem = true;
                stack_only_mem = false;
            }
            let info = factory.info(i);
            let is_vex = i.code().encoding() == EncodingKind::VEX;
            let is_self_zero = !i.has_lock_prefix()
                && matches!(i.mnemonic(), Mnemonic::Xor | Mnemonic::Sub)
                && i.op_count() == 2
                && i.op0_kind() == OpKind::Register
                && i.op1_kind() == OpKind::Register
                && i.op0_register() == i.op1_register()
                && i.op0_register().size() >= 4;
            let mut written_here = RegSet::EMPTY;
            for ur in info.used_registers() {
                let r = ur.register();
                // A VEX write zeroes the bits above, and iced then names the ZMM register: those count like the others,
                // or a caller never learns that the callee changed the register.
                let wide = r.is_ymm() || r.is_zmm();
                if r.is_xmm() || wide {
                    touches_vec = true;
                    let idx = r.number();
                    if idx >= 16 {
                        has_unknown = true;
                        continue;
                    }
                    let bit = 1u16 << idx;
                    match ur.access() {
                        OpAccess::Read | OpAccess::CondRead => {
                            if (entry_killed.x & bit) == 0 { reads.x |= bit; }
                            if wide && (entry_killed.xh & bit) == 0 { reads.xh |= bit; }
                        }
                        OpAccess::Write | OpAccess::CondWrite => {
                            writes.x |= bit;
                            written_here.x |= bit;
                            if is_vex || wide { writes.xh |= bit; written_here.xh |= bit; }
                        }
                        OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                            if (entry_killed.x & bit) == 0 { reads.x |= bit; }
                            writes.x |= bit;
                            if wide && (entry_killed.xh & bit) == 0 { reads.xh |= bit; }
                            if is_vex || wide { writes.xh |= bit; }
                        }
                        _ => {}
                    }
                } else if r.is_gpr() {
                    let full = r.full_register();
                    let idx = full as usize - Register::RAX as usize;
                    if idx >= 16 { continue; }
                    let bit = 1u16 << idx;
                    if is_self_zero && idx == (i.op0_register().full_register() as usize - Register::RAX as usize) {
                        writes.g |= bit;
                        written_here.g |= bit;
                        continue;
                    }
                    if full == Register::RSP && matches!(i.mnemonic(), Mnemonic::Call | Mnemonic::Ret) {
                        writes.g |= 1 << 4;
                        continue;
                    }
                    match ur.access() {
                        OpAccess::Read | OpAccess::CondRead => {
                            if (entry_killed.g & bit) == 0 { reads.g |= bit; }
                        }
                        OpAccess::Write | OpAccess::CondWrite => {
                            writes.g |= bit;
                            if r.size() >= 4 { written_here.g |= bit; }
                        }
                        OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                            if (entry_killed.g & bit) == 0 { reads.g |= bit; }
                            writes.g |= bit;
                        }
                        _ => {}
                    }
                    if full == Register::RSP
                        && !matches!(i.mnemonic(), Mnemonic::Call | Mnemonic::Ret | Mnemonic::Push | Mnemonic::Pop)
                        && !matches!(ur.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess)
                    {
                        rsp_written_outside_call_ret = true;
                    }
                }
            }
            if in_entry_bb {
                entry_killed = entry_killed.union(written_here);
            }
            if !matches!(i.mnemonic(), Mnemonic::Lea | Mnemonic::Nop)
                && (0..i.op_count()).any(|op| i.op_kind(op) == OpKind::Memory)
            {
                can_fault = true;
                if i.memory_base() != Register::RSP || i.memory_index() != Register::None {
                    non_stack_mem = true;
                    stack_only_mem = false;
                } else {
                    // Check this `[rsp + disp]` access never reads the return address slot `[entry_rsp]`.
                    let disp = i.memory_displacement64() as i64;
                    let rel = disp - entry_rsp_depth;
                    let sz = i.memory_size().size() as i64;
                    if rel < 8 && rel + sz > 0 {
                        reads_ret_addr = true;
                    }
                }
            }
            if matches!(
                i.mnemonic(),
                Mnemonic::Div | Mnemonic::Idiv | Mnemonic::Int | Mnemonic::Int1 | Mnemonic::Int3
                    | Mnemonic::Ud2 | Mnemonic::Hlt | Mnemonic::Cpuid | Mnemonic::Xgetbv
                    | Mnemonic::Rdtsc | Mnemonic::Pushfq | Mnemonic::Popfq | Mnemonic::Enter | Mnemonic::Leave
            ) {
                can_fault = true;
                has_unknown = true;
            }
            match i.flow_control() {
                FC::Call => {
                    if i.op0_kind() == OpKind::NearBranch64 {
                        let t = i.near_branch_target();
                        if is_func(t) {
                            callees.push(t);
                        } else {
                            has_unknown = true;
                            can_fault = true;
                        }
                    } else {
                        has_unknown = true;
                        can_fault = true;
                    }
                }
                FC::IndirectCall => {
                    has_unknown = true;
                    can_fault = true;
                }
                FC::UnconditionalBranch if i.op0_kind() == OpKind::NearBranch64 => {
                    let t = i.near_branch_target();
                    if !f.contains(t) {
                        if is_func(t) {
                            callees.push(t);
                        } else {
                            has_unknown = true;
                            can_fault = true;
                        }
                    }
                }
                FC::IndirectBranch => {
                    if let Some(ts) = f.tables.get(&i.ip()) {
                        for &t in ts {
                            if !f.contains(t) {
                                if is_func(t) {
                                    callees.push(t);
                                } else {
                                    has_unknown = true;
                                    can_fault = true;
                                }
                            }
                        }
                    } else {
                        has_unknown = true;
                        can_fault = true;
                    }
                }
                FC::Return => {
                    has_ret = true;
                    if i.op_count() != 0 {
                        has_non_plain_ret = true;
                    }
                }
                _ => {}
            }
        }
        // Any balanced push/pop register is restored on return (and not considered read from caller).
        let balanced_rsp = has_ret && !has_non_plain_ret && !has_unknown && (!rsp_written_outside_call_ret || pushes_safe);
        let fast_call = !has_unknown
            && !touches_gs
            && !touches_vec
            && !non_stack_mem
            && stack_only_mem
            && !reads_ret_addr
            && balanced_rsp
            && (writes.g & 1) != 0
            && (reads.g & !saved_mask & !0x316u16) == 0
            && f.landing_pads.is_empty()
            && f.entries.is_empty()
            && f.ins.iter().all(|i| !matches!(i.flow_control(), FC::UnconditionalBranch if i.op0_kind() == OpKind::NearBranch64 && !f.contains(i.near_branch_target())));
        if !can_fault {
            reg_only_set.insert(f.begin_va);
        }
        // Ensure `reads` never omits `r4` when the function uses push/pop/ret/stack reads.
        if f.ins.iter().any(|i| i.memory_base() == Register::RSP || matches!(i.mnemonic(), Mnemonic::Push | Mnemonic::Pop | Mnemonic::Ret)) {
            reads.g |= 1 << 4;
        }
        writes.g |= 1 << 4;
        raw.insert(f.begin_va, (writes, reads, saved_mask, can_fault, has_unknown, balanced_rsp, fast_call, callees));
    }

    // Fixed-point propagation over direct call graph.
    let mut out: std::collections::HashMap<u64, FuncSummary> = std::collections::HashMap::with_capacity(raw.len());
    for (&va, &(w, r, saved, cf, unk, bal, fc, _)) in &raw {
        let mod_regs = if unk {
            RegSet::ALL
        } else {
            RegSet { g: w.g & !saved, x: w.x, xh: w.xh }
        };
        let eff_reads = if unk {
            RegSet::ALL
        } else {
            RegSet { g: r.g & !saved, x: r.x, xh: r.xh }
        };
        out.insert(va, FuncSummary {
            mod_regs,
            reads: eff_reads,
            can_fault: cf,
            has_unknown_call: unk,
            balanced_rsp: bal,
            fast_call: fc,
        });
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (&va, &(_w, _r, saved, _cf, _unk, _bal, _fc, ref callees)) in &raw {
            let mut cur = out[&va];
            for &cal in callees {
                let cs = out.get(&cal).copied().unwrap_or_default();
                let callee_mod = RegSet { g: cs.mod_regs.g & !saved, x: cs.mod_regs.x, xh: cs.mod_regs.xh };
                let callee_rd = RegSet { g: cs.reads.g & !saved, x: cs.reads.x, xh: cs.reads.xh };
                let next_unk = cur.has_unknown_call || cs.has_unknown_call;
                let next_cf = cur.can_fault || cs.can_fault;
                let next_bal = cur.balanced_rsp && cs.balanced_rsp && !next_unk;
                let next_fc = cur.fast_call && cs.fast_call && !next_unk;
                let (next_mod, next_rd) = if next_unk {
                    (RegSet::ALL, RegSet::ALL)
                } else {
                    (cur.mod_regs.union(callee_mod), cur.reads.union(callee_rd))
                };
                if next_mod != cur.mod_regs
                    || next_rd != cur.reads
                    || next_unk != cur.has_unknown_call
                    || next_cf != cur.can_fault
                    || next_bal != cur.balanced_rsp
                    || next_fc != cur.fast_call
                {
                    cur = FuncSummary {
                        mod_regs: next_mod,
                        reads: next_rd,
                        can_fault: next_cf,
                        has_unknown_call: next_unk,
                        balanced_rsp: next_bal,
                        fast_call: next_fc,
                    };
                    changed = true;
                }
            }
            out.insert(va, cur);
        }
    }
    out
}

/// Clears `fast_call` wherever the `fc_<rva>` form cannot be emitted. A caller writes a direct call from the callee's
/// summary alone, so the summary must be true: a function that leaves by anything but `ret` (a conditional tail call,
/// running into the next function), or that needs `Cpu *c` for one of its own calls, has no `fc_` form. Clearing one
/// can take the form from its callers, so this repeats until nothing changes.
pub fn settle_fast_calls(
    ctx: &Ctx,
    funcs: &[FuncIn],
    summaries: &mut std::collections::HashMap<u64, FuncSummary>,
) {
    loop {
        let candidates: Vec<&FuncIn> = funcs
            .iter()
            .filter(|f| summaries.get(&f.begin_va).is_some_and(FuncSummary::direct))
            .collect();
        if candidates.is_empty() {
            return;
        }
        let now = Ctx {
            image_base: ctx.image_base,
            is_func: ctx.is_func,
            is_ro_data: ctx.is_ro_data,
            summaries: Some(&*summaries),
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let failed: Vec<u64> = std::thread::scope(|sc| {
            let handles: Vec<_> = candidates
                .chunks(candidates.len().div_ceil(threads))
                .map(|part| {
                    let now = &now;
                    sc.spawn(move || {
                        part.iter()
                            .filter(|f| !has_direct_form(now, f))
                            .map(|f| f.begin_va)
                            .collect::<Vec<u64>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        if failed.is_empty() {
            return;
        }
        for va in failed {
            if let Some(s) = summaries.get_mut(&va) {
                s.fast_call = false;
            }
        }
    }
}

/// Whether lifting `f` gives a `fc_<rva>` that compiles and leaves only by returning.
fn has_direct_form(ctx: &Ctx, f: &FuncIn) -> bool {
    use iced_x86::FlowControl as FC;
    let rva = f.begin_va - ctx.image_base;
    let Ok(out) = lift_function(ctx, f) else {
        return false;
    };
    if !out.contains(&format!("u64 fc_{rva:x}(u64 r1,")) {
        return false;
    }
    let Some((body, _wrapper)) = out.split_once(&format!("void f_{rva:x}(Cpu *c)")) else {
        return false;
    };
    // The wrapper's own `noinline` attribute may precede it; it names no `c`.
    if uses_cpu(body) || body.contains("return;") || body.contains("goto JT;") {
        return false;
    }
    // Running on past the last decoded instruction, or over a gap, would be written as a return.
    let seen = reachable(f);
    !f.ins.iter().enumerate().any(|(k, i)| {
        seen.contains(&i.ip())
            && !matches!(i.flow_control(), FC::Return | FC::UnconditionalBranch | FC::IndirectBranch)
            && !matches!(i.mnemonic(), Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Int | Mnemonic::Hlt)
            && f.ins.get(k + 1).is_none_or(|n| n.ip() != i.next_ip())
    })
}

/// Whether C code names the variable `c`, outside comments and string literals.
fn uses_cpu(code: &str) -> bool {
    let b = code.as_bytes();
    let word = |x: u8| x.is_ascii_alphanumeric() || x == b'_';
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"/*") {
            i += 2;
            while i < b.len() && !b[i..].starts_with(b"*/") {
                i += 1;
            }
            i += 2;
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
        } else if word(b[i]) {
            let from = i;
            while i < b.len() && word(b[i]) {
                i += 1;
            }
            if &b[from..i] == b"c" {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn parse_reg_ident(tok: &str) -> Option<(u8, u8)> {
    let (kind, rest) = if let Some(rest) = tok.strip_prefix("xh") {
        (2u8, rest)
    } else if let Some(rest) = tok.strip_prefix('r') {
        (0u8, rest)
    } else {
        (1u8, tok.strip_prefix('x')?)
    };
    if rest.is_empty() || rest.len() > 2 || (rest.len() == 2 && rest.starts_with('0')) {
        return None;
    }
    if !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u8 = rest.parse().ok()?;
    (idx < 16).then_some((kind, idx))
}

fn regset_insert(s: &mut RegSet, kind: u8, idx: u8) {
    let bit = 1u16 << idx;
    match kind {
        0 => s.g |= bit,
        1 => s.x |= bit,
        _ => s.xh |= bit,
    }
}

fn regset_remove(s: &mut RegSet, kind: u8, idx: u8) {
    let bit = 1u16 << idx;
    match kind {
        0 => s.g &= !bit,
        1 => s.x &= !bit,
        _ => s.xh &= !bit,
    }
}

/// Scans an emitted C statement for guest register reads, writes, and unconditional full-register kills.
/// Returns `(c_used, reads, writes, kills)` where `c_used` is every local variable referenced in C.
fn scan_stmt_regs(s: &str, i: &Instruction) -> (RegSet, RegSet, RegSet, RegSet) {
    let b = s.as_bytes();
    let mut reads = RegSet::EMPTY;
    let mut writes = RegSet::EMPTY;
    let mut has_branch = false;
    let mut k = 0;
    while k < b.len() {
        if b[k] == b'"' {
            k += 1;
            while k < b.len() {
                if b[k] == b'\\' {
                    k += 2;
                } else if b[k] == b'"' {
                    k += 1;
                    break;
                } else {
                    k += 1;
                }
            }
            continue;
        }
        if k + 1 < b.len() && b[k] == b'/' && b[k + 1] == b'*' {
            k += 2;
            while k + 1 < b.len() && !(b[k] == b'*' && b[k + 1] == b'/') {
                k += 1;
            }
            k = (k + 2).min(b.len());
            continue;
        }
        if b[k] == b'?' {
            has_branch = true;
            k += 1;
            continue;
        }
        if b[k].is_ascii_alphabetic() || b[k] == b'_' {
            let start = k;
            while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                k += 1;
            }
            let tok = &s[start..k];
            if matches!(tok, "if" | "while" | "switch") {
                has_branch = true;
                continue;
            }
            let prev = if start > 0 { Some(b[start - 1]) } else { None };
            if matches!(prev, Some(b'.' | b'>')) {
                continue;
            }
            let Some((kind, idx)) = parse_reg_ident(tok) else {
                continue;
            };
            let mut p = k;
            while p < b.len() && matches!(b[p], b' ' | b'\t') {
                p += 1;
            }
            if p < b.len() && b[p] == b'=' && (p + 1 >= b.len() || b[p + 1] != b'=') {
                regset_insert(&mut writes, kind, idx);
            } else if p + 1 < b.len()
                && ((b[p] == b'+' && matches!(b[p + 1], b'=' | b'+'))
                    || (b[p] == b'-' && matches!(b[p + 1], b'=' | b'-')))
            {
                regset_insert(&mut writes, kind, idx);
                regset_insert(&mut reads, kind, idx);
            } else if p < b.len() && b[p] == b'.' {
                // Member access like `x0.f[0] = ...` (partial write) vs RHS read.
                let mut q = p + 1;
                while q < b.len() && (b[q].is_ascii_alphanumeric() || b[q] == b'_') {
                    q += 1;
                }
                if q < b.len() && b[q] == b'[' {
                    let mut depth = 1usize;
                    q += 1;
                    while q < b.len() && depth > 0 {
                        if b[q] == b'[' {
                            depth += 1;
                        } else if b[q] == b']' {
                            depth -= 1;
                        }
                        q += 1;
                    }
                }
                while q < b.len() && matches!(b[q], b' ' | b'\t') {
                    q += 1;
                }
                if q < b.len()
                    && ((b[q] == b'=' && (q + 1 >= b.len() || b[q + 1] != b'='))
                        || (q + 1 < b.len() && matches!(b[q], b'+' | b'-') && b[q + 1] == b'='))
                {
                    regset_insert(&mut writes, kind, idx);
                    regset_insert(&mut reads, kind, idx);
                } else {
                    regset_insert(&mut reads, kind, idx);
                }
            } else {
                regset_insert(&mut reads, kind, idx);
            }
        } else {
            k += 1;
        }
    }
    let c_used = reads.union(writes);
    let mut kills = if has_branch {
        RegSet::EMPTY
    } else {
        writes.diff(reads)
    };
    // Recognize register-zeroing idioms and full-register lane-zeroing moves so dead volatiles
    // immediately overwritten after a call are not spuriously reloaded.
    if !i.has_lock_prefix() {
        match i.mnemonic() {
            Mnemonic::Xor | Mnemonic::Sub
                if i.op_count() == 2
                    && i.op0_kind() == OpKind::Register
                    && i.op1_kind() == OpKind::Register
                    && i.op0_register() == i.op1_register() =>
            {
                if let Ok((idx, bits, _)) = gpr(i.op0_register()) {
                    if bits >= 32 {
                        regset_remove(&mut reads, 0, idx as u8);
                        regset_insert(&mut kills, 0, idx as u8);
                    }
                }
            }
            Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Psubb | Mnemonic::Psubw | Mnemonic::Psubd | Mnemonic::Psubq
                if i.op_count() == 2
                    && i.op0_kind() == OpKind::Register
                    && i.op1_kind() == OpKind::Register
                    && i.op0_register() == i.op1_register()
                    && i.op0_register().is_xmm() =>
            {
                let idx = i.op0_register().number() as u8;
                regset_remove(&mut reads, 1, idx);
                regset_insert(&mut kills, 1, idx);
            }
            Mnemonic::Vpxor | Mnemonic::Vxorps | Mnemonic::Vxorpd | Mnemonic::Vpsubb | Mnemonic::Vpsubw | Mnemonic::Vpsubd | Mnemonic::Vpsubq
                if i.op_count() == 3
                    && i.op0_kind() == OpKind::Register
                    && i.op1_kind() == OpKind::Register
                    && i.op2_kind() == OpKind::Register
                    && i.op1_register() == i.op2_register()
                    && (i.op0_register().is_xmm() || i.op0_register().is_ymm()) =>
            {
                let dst = i.op0_register().number() as u8;
                let src = i.op1_register().number() as u8;
                regset_remove(&mut reads, 1, src);
                regset_remove(&mut reads, 2, src);
                regset_insert(&mut kills, 1, dst);
                regset_insert(&mut kills, 2, dst);
            }
            Mnemonic::Movss | Mnemonic::Movsd
                if i.op0_kind() == OpKind::Register
                    && i.op0_register().is_xmm()
                    && i.op1_kind() == OpKind::Memory =>
            {
                let idx = i.op0_register().number() as u8;
                regset_remove(&mut reads, 1, idx);
                regset_insert(&mut kills, 1, idx);
            }
            Mnemonic::Movd | Mnemonic::Movq
                if i.op0_kind() == OpKind::Register
                    && i.op0_register().is_xmm()
                    && (i.op1_kind() != OpKind::Register || i.op1_register() != i.op0_register()) =>
            {
                let idx = i.op0_register().number() as u8;
                regset_remove(&mut reads, 1, idx);
                regset_insert(&mut kills, 1, idx);
            }
            _ => {}
        }
    }
    (c_used, reads, writes, kills)
}

fn format_prologue(used: RegSet, load: RegSet, has_jt: bool) -> String {
    let mut out = String::new();
    if used.is_empty() {
        out.push_str("(void)c; ");
    } else {
        if used.g != 0 {
            out.push_str("u64 ");
            let mut first = true;
            for k in 0..16u16 {
                if used.g & (1 << k) != 0 {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    if load.g & (1 << k) != 0 {
                        let _ = write!(out, "r{k}=c->r[{k}]");
                    } else {
                        let _ = write!(out, "r{k}=0");
                    }
                }
            }
            out.push_str("; ");
        }
        if used.x != 0 {
            out.push_str("X128 ");
            let mut first = true;
            for k in 0..16u16 {
                if used.x & (1 << k) != 0 {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    if load.x & (1 << k) != 0 {
                        let _ = write!(out, "x{k}=c->x[{k}]");
                    } else {
                        let _ = write!(out, "x{k}=xz()");
                    }
                }
            }
            out.push_str("; ");
        }
        if used.xh != 0 {
            out.push_str("X128 ");
            let mut first = true;
            for k in 0..16u16 {
                if used.xh & (1 << k) != 0 {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    if load.xh & (1 << k) != 0 {
                        let _ = write!(out, "xh{k}=c->xh[{k}]");
                    } else {
                        let _ = write!(out, "xh{k}=xz()");
                    }
                }
            }
            out.push_str("; ");
        }
    }
    out.push_str("Fl F = {0}; (void)F");
    if has_jt {
        out.push_str("; u64 jt = 0; (void)jt");
    }
    out
}

fn format_spill(regs: RegSet) -> String {
    if regs.is_empty() {
        return "(void)0".into();
    }
    let mut out = String::from("do { ");
    for k in 0..16u16 {
        if regs.g & (1 << k) != 0 {
            let _ = write!(out, "c->r[{k}]=r{k};");
        }
    }
    for k in 0..16u16 {
        if regs.x & (1 << k) != 0 {
            let _ = write!(out, "c->x[{k}]=x{k};");
        }
    }
    for k in 0..16u16 {
        if regs.xh & (1 << k) != 0 {
            let _ = write!(out, "c->xh[{k}]=xh{k};");
        }
    }
    out.push_str(" } while (0)");
    out
}

fn format_reload(regs: RegSet) -> String {
    if regs.is_empty() {
        return "(void)0".into();
    }
    let mut out = String::from("do { ");
    for k in 0..16u16 {
        if regs.g & (1 << k) != 0 {
            let _ = write!(out, "r{k}=c->r[{k}];");
        }
    }
    for k in 0..16u16 {
        if regs.x & (1 << k) != 0 {
            let _ = write!(out, "x{k}=c->x[{k}];");
        }
    }
    for k in 0..16u16 {
        if regs.xh & (1 << k) != 0 {
            let _ = write!(out, "xh{k}=c->xh[{k}];");
        }
    }
    out.push_str(" } while (0)");
    out
}

/// True when `f` establishes `rbp` as a stack frame pointer in its entry block and never reuses `rbp`
/// for non-stack pointers, so `[rbp + disp]` accesses are provably thread-local stack slots.
fn rbp_is_frame_ptr(f: &FuncIn, labels: &BTreeSet<u64>) -> bool {
    use iced_x86::FlowControl as FC;
    if !f.entries.is_empty() || !f.landing_pads.is_empty() || f.ins.is_empty() {
        return false;
    }
    let writes_rbp = |i: &Instruction| -> bool {
        let is_rbp = |r: Register| r.is_gpr() && r.full_register() == Register::RBP;
        match i.mnemonic() {
            Mnemonic::Pop | Mnemonic::Enter | Mnemonic::Leave => {
                i.mnemonic() != Mnemonic::Pop || (i.op0_kind() == OpKind::Register && is_rbp(i.op0_register()))
            }
            Mnemonic::Xchg | Mnemonic::Xadd => {
                (i.op0_kind() == OpKind::Register && is_rbp(i.op0_register()))
                    || (i.op1_kind() == OpKind::Register && is_rbp(i.op1_register()))
            }
            Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push => false,
            _ => i.op_count() > 0 && i.op0_kind() == OpKind::Register && is_rbp(i.op0_register()),
        }
    };
    let is_frame_setup = |i: &Instruction| -> bool {
        match i.mnemonic() {
            Mnemonic::Mov => {
                i.op0_kind() == OpKind::Register
                    && i.op0_register() == Register::RBP
                    && i.op1_kind() == OpKind::Register
                    && i.op1_register() == Register::RSP
            }
            Mnemonic::Lea => {
                i.op0_kind() == OpKind::Register
                    && i.op0_register() == Register::RBP
                    && i.memory_base() == Register::RSP
                    && i.memory_index() == Register::None
            }
            Mnemonic::Enter => true,
            _ => false,
        }
    };
    // Find frame setup in the entry basic block before any branch, call, or `[rbp]` access.
    let mut setup_idx = None;
    for (k, i) in f.ins.iter().enumerate() {
        if k > 0 && (labels.contains(&i.ip()) || i.ip() != f.ins[k - 1].next_ip()) {
            break;
        }
        if is_frame_setup(i) {
            setup_idx = Some(k);
            break;
        }
        if i.memory_base() == Register::RBP || writes_rbp(i) {
            return false;
        }
        if !matches!(i.flow_control(), FC::Next) {
            break;
        }
    }
    let Some(setup) = setup_idx else {
        return false;
    };
    // After setup, `rbp` may only be written in an epilogue restore (`pop rbp` or `mov rbp, [rsp+d]`)
    // that runs straight into `ret` or a tail jump without touching `[rbp]`.
    let is_epilogue_restore = |i: &Instruction| -> bool {
        (i.mnemonic() == Mnemonic::Pop && i.op0_kind() == OpKind::Register && i.op0_register() == Register::RBP)
            || (i.mnemonic() == Mnemonic::Mov
                && i.op0_kind() == OpKind::Register
                && i.op0_register() == Register::RBP
                && i.op1_kind() == OpKind::Memory
                && i.memory_base() == Register::RSP
                && i.memory_index() == Register::None)
    };
    for (k, i) in f.ins.iter().enumerate().skip(setup + 1) {
        if !writes_rbp(i) {
            continue;
        }
        if !is_epilogue_restore(i) {
            return false;
        }
        // Verify straight-line epilogue ending in `ret` or tail-call with no `[rbp]` access.
        let mut ended = false;
        let mut prev_next = i.next_ip();
        for tail in &f.ins[k + 1..] {
            if tail.ip() != prev_next || labels.contains(&tail.ip()) {
                return false;
            }
            if tail.memory_base() == Register::RBP {
                return false;
            }
            match tail.flow_control() {
                FC::Return => {
                    ended = true;
                    break;
                }
                FC::UnconditionalBranch => {
                    if tail.op0_kind() == OpKind::NearBranch64 && f.contains(tail.near_branch_target()) {
                        return false;
                    }
                    ended = true;
                    break;
                }
                FC::Next => {
                    if !matches!(tail.mnemonic(), Mnemonic::Pop | Mnemonic::Add | Mnemonic::Lea | Mnemonic::Nop) {
                        return false;
                    }
                    prev_next = tail.next_ip();
                }
                _ => return false,
            }
        }
        if !ended {
            return false;
        }
    }
    true
}

struct L<'a> {
    ctx: &'a Ctx<'a>,
    f: &'a FuncIn<'a>,
    o: String,
    /// `rbp` is proven to be a thread-local stack frame pointer throughout `f`.
    rbp_frame: bool,
    /// Addresses of this function's instructions: the only valid `goto` targets.
    ips: std::collections::HashSet<u64>,
    /// Stack reads that are shared accesses all the same ([`spin_reads`]).
    spin: std::collections::HashSet<u64>,
    /// The cases of the function's tables of addresses, which its `JT` switch takes.
    jt: BTreeSet<u64>,
}

type R<T> = Result<T, String>;

/// Reads of a fixed stack slot (`[rsp + d]`) in a polling loop: a short loop that only reads memory and tests what
/// it read (loads, compares, branches; no call, no store, no register arithmetic, so nothing of its own changes from
/// one turn to the next). Only another thread can end it: a waiter spins on a counter it handed out by address
/// (rva 0x9dd0da: workers `lock inc` it, the waiter does `mov eax, [rsp + 0x48]` / `cmp eax, 8` / `jne` back), and
/// as a plain access clang takes the read as loop-invariant and the loop as endless (`b .`). These are emitted as
/// shared accesses, which it must repeat (and which order what follows them, as the spin's exit must). (A loop
/// with `pause` keeps its reads in any case: `pause` is a compiler barrier.)
fn spin_reads(ins: &[Instruction]) -> std::collections::HashSet<u64> {
    use iced_x86::FlowControl as FC;
    let at: std::collections::HashMap<u64, usize> = ins.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let mut out = std::collections::HashSet::new();
    for (b, j) in ins.iter().enumerate() {
        if !matches!(j.flow_control(), FC::ConditionalBranch | FC::UnconditionalBranch) || j.op0_kind() != OpKind::NearBranch64 {
            continue;
        }
        let t = j.near_branch_target();
        let Some(&s) = at.get(&t).filter(|_| t <= j.ip()) else { continue };
        let body = &ins[s..=b];
        let polls = body.len() <= 16
            && body.iter().all(|i| {
                let load = matches!(i.mnemonic(), Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd)
                    && i.op0_kind() == OpKind::Register
                    && i.op1_kind() == OpKind::Memory;
                load || matches!(i.mnemonic(), Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Nop)
                    || matches!(i.flow_control(), FC::ConditionalBranch | FC::UnconditionalBranch)
                        && i.op0_kind() == OpKind::NearBranch64
            });
        if polls {
            out.extend(
                body.iter()
                    .filter(|i| matches!(i.memory_base(), Register::RSP | Register::RBP) && i.memory_index() == Register::None)
                    .filter(|i| (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory))
                    .map(|i| i.ip()),
            );
        }
    }
    out
}

fn gpr(r: Register) -> R<(usize, u32, bool)> {
    if !r.is_gpr() {
        return Err(format!("register {r:?}"));
    }
    let full = r.full_register();
    let idx = full as usize - Register::RAX as usize;
    let high = matches!(r, Register::AH | Register::CH | Register::DH | Register::BH);
    Ok((idx, r.size() as u32 * 8, high))
}

fn mask(bits: u32) -> String {
    if bits == 64 {
        "~0ull".into()
    } else {
        format!("{:#x}ull", (1u64 << bits) - 1)
    }
}

impl L<'_> {
    fn sp_exit(&self) -> &'static str {
        "/*SP_EXIT*/"
    }
    fn sp_call(&self) -> &'static str {
        "/*SP_CALL*/"
    }
    fn rl_call(&self) -> &'static str {
        "/*RL_CALL*/"
    }

    fn emit(&mut self, s: &str) {
        self.o.push_str(s);
        self.o.push('\n');
    }

    fn addr(&self, i: &Instruction) -> R<String> {
        if i.is_ip_rel_memory_operand() {
            let a = format!("H({:#x}ull)", i.ip_rel_memory_address());
            return Ok(if i.segment_prefix() == Register::GS {
                format!("(u8*)((u64){a})")
            } else {
                a
            });
        }
        let mut p = vec![];
        if i.memory_base() != Register::None {
            if !i.memory_base().is_gpr64() {
                return Err("32-bit address size".into());
            }
            p.push(format!("r{}", gpr(i.memory_base())?.0));
        }
        if i.memory_index() != Register::None {
            if !i.memory_index().is_gpr64() {
                return Err("32-bit address size".into());
            }
            p.push(format!(
                "r{}*{}",
                gpr(i.memory_index())?.0,
                i.memory_index_scale()
            ));
        }
        p.push(format!("(u64)(s64){}ll", i.memory_displacement64() as i64));
        let sum = p.join(" + ");
        Ok(match i.segment_prefix() {
            Register::GS => format!("(u8*)(c->gs_base + {sum})"),
            Register::None | Register::DS | Register::ES | Register::SS | Register::CS => {
                format!("(u8*)({sum})")
            }
            s => return Err(format!("segment {s:?}")),
        })
    }

    fn mem_bits(i: &Instruction) -> u32 {
        i.memory_size().size() as u32 * 8
    }

    /// Operand `n` as a zero-extended u64 expression. `bits` sizes immediates.
    fn rd(&self, i: &Instruction, n: u32, bits: u32) -> R<String> {
        Ok(match i.op_kind(n) {
            OpKind::Register => {
                let (idx, b, high) = gpr(i.op_register(n))?;
                match (b, high) {
                    (64, _) => format!("r{idx}"),
                    (_, true) => format!("(u64)(u8)(r{idx}>>8)"),
                    _ => format!("(u64)(u{b})r{idx}"),
                }
            }
            OpKind::Memory => {
                let a = self.addr(i)?;
                match Self::mem_bits(i) {
                    8 => format!("(u64)ld8({a})"),
                    16 => format!("(u64)ld16({a})"),
                    32 => format!("(u64)ld32({a})"),
                    64 => format!("ld64({a})"),
                    b => return Err(format!("memory size {b}")),
                }
            }
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                let v = i.immediate(n);
                let v = if bits == 64 {
                    v
                } else {
                    v & ((1u64 << bits) - 1)
                };
                format!("{v:#x}ull")
            }
            k => return Err(format!("operand kind {k:?}")),
        })
    }

    fn wr(&self, i: &Instruction, n: u32, v: &str) -> R<String> {
        Ok(match i.op_kind(n) {
            OpKind::Register => {
                let (idx, b, high) = gpr(i.op_register(n))?;
                match (b, high) {
                    (64, _) => format!("r{idx} = {v};"),
                    (32, _) => format!("r{idx} = (u32)({v});"),
                    (_, true) => format!("r{idx} = (r{idx} & ~0xff00ull) | ((u64)(u8)({v}) << 8);"),
                    (b, _) => format!("r{idx} = (r{idx} & ~{}) | (u{b})({v});", mask(b)),
                }
            }
            OpKind::Memory => {
                let a = self.addr(i)?;
                match Self::mem_bits(i) {
                    8 => format!("st8({a}, {v});"),
                    16 => format!("st16({a}, {v});"),
                    32 => format!("st32({a}, {v});"),
                    64 => format!("st64({a}, {v});"),
                    b => return Err(format!("memory size {b}")),
                }
            }
            k => return Err(format!("write operand kind {k:?}")),
        })
    }

    fn bits0(i: &Instruction) -> R<u32> {
        match i.op0_kind() {
            OpKind::Register => Ok(gpr(i.op0_register())?.1),
            OpKind::Memory => Ok(Self::mem_bits(i)),
            k => Err(format!("operand kind {k:?}")),
        }
    }

    fn cond(i: &Instruction) -> R<String> {
        let (cf, zf, sf, of, pf) = (
            "fl_cf(&F)",
            "fl_zf(&F)",
            "fl_sf(&F)",
            "fl_of(&F)",
            "fl_pf(&F)",
        );
        Ok(match i.condition_code() {
            ConditionCode::o => of.into(),
            ConditionCode::no => format!("!{of}"),
            ConditionCode::b => cf.into(),
            ConditionCode::ae => format!("!{cf}"),
            ConditionCode::e => zf.into(),
            ConditionCode::ne => format!("!{zf}"),
            ConditionCode::be => format!("({cf} || {zf})"),
            ConditionCode::a => format!("(!{cf} && !{zf})"),
            ConditionCode::s => sf.into(),
            ConditionCode::ns => format!("!{sf}"),
            ConditionCode::p => pf.into(),
            ConditionCode::np => format!("!{pf}"),
            ConditionCode::l => format!("({sf} != {of})"),
            ConditionCode::ge => format!("({sf} == {of})"),
            ConditionCode::le => format!("({zf} || {sf} != {of})"),
            ConditionCode::g => format!("(!{zf} && {sf} == {of})"),
            ConditionCode::None => return Err("no condition".into()),
        })
    }

    /// Statement that transfers control to guest address `t`.
    /// Whether `t` is inside this function (its range or a chained part).
    fn inside(&self, t: u64) -> bool {
        (self.f.begin_va..self.f.end_va).contains(&t) || self.f.extra.iter().any(|&(b, e)| (b..e).contains(&t))
    }

    fn jump_to(&self, t: u64, _labels: &BTreeSet<u64>) -> String {
        if self.ips.contains(&t) {
            format!("goto L_{t:x};")
        } else if (self.ctx.is_func)(t) {
            format!(
                "{{ {}; {}(c); return; }}",
                self.sp_exit(),
                name(t, self.ctx.image_base)
            )
        } else {
            format!("{{ {}; rt_dispatch(c, (u64)H({t:#x}ull)); return; }}", self.sp_exit())
        }
    }

    fn call(&mut self, i: &Instruction) -> R<()> {
        let ret = i.next_ip();
        let push = format!("r4 -= 8; st64((u8*)r4, (u64)H({ret:#x}ull));");
        match i.op0_kind() {
            OpKind::NearBranch64 => {
                let t = i.near_branch_target();
                if let Some(s) = self.ctx.summaries.and_then(|m| m.get(&t)) {
                    if s.direct() {
                        // Direct call passing Win64 argument regs + rsp as real C arguments, returning rax (Part B.3).
                        self.emit(&format!("/*FC_CALL:{t:#x}*/{{ {push} {}; {}(c); {}; }}", self.sp_call(), name(t, self.ctx.image_base), self.rl_call()));
                        return Ok(());
                    }
                }
                let callee = if (self.ctx.is_func)(t) {
                    format!("{}(c);", name(t, self.ctx.image_base))
                } else {
                    format!("rt_dispatch(c, (u64)H({t:#x}ull));")
                };
                self.emit(&format!("{{ {push} {}; {callee} {}; }}", self.sp_call(), self.rl_call()));
            }
            _ => {
                let t = self.rd(i, 0, 64)?;
                self.emit(&format!(
                    "{{ u64 t = {t}; {push} {}; rt_dispatch(c, t); {}; }}",
                    self.sp_call(),
                    self.rl_call()
                ));
            }
        }
        Ok(())
    }

    fn alu(&mut self, i: &Instruction, kind: &str, expr: &str, write: bool, carry: bool) -> R<()> {
        let bits = Self::bits0(i)?;
        let (a, b) = (self.rd(i, 0, bits)?, self.rd(i, 1, bits)?);
        let w = if write {
            self.wr(i, 0, "r")?
        } else {
            String::new()
        };
        let cin = if carry {
            "u64 cin = fl_cf(&F); "
        } else {
            "u64 cin = 0; "
        };
        self.emit(&format!(
            "{{ u64 a = {a}, b = {b}; {cin}(void)cin; u64 r = ({expr}) & {m}; {w} F.k = {kind}; F.sz = {bits}; F.a = a; F.b = b; F.r = r; F.c = cin; }}",
            m = mask(bits)
        ));
        Ok(())
    }

    fn shift(&mut self, i: &Instruction, op: &str) -> R<()> {
        let bits = Self::bits0(i)?;
        let a = self.rd(i, 0, bits)?;
        let cnt = if i.op_count() > 1 {
            format!(
                "({} & {})",
                self.rd(i, 1, 8)?,
                if bits == 64 { 63 } else { 31 }
            )
        } else {
            "1".into()
        };
        let w = self.wr(i, 0, "r")?;
        let m = mask(bits);
        let body = match op {
            "shl" => format!(
                "r = (a << cnt) & {m}; int cf = cnt <= {bits} ? (a >> ({bits} - cnt)) & 1 : 0; int of = (int)(((r >> {s}) & 1) ^ cf);",
                s = bits - 1
            ),
            "shr" => format!(
                "r = a >> cnt; int cf = (a >> (cnt - 1)) & 1; int of = (int)((a >> {s}) & 1);",
                s = bits - 1
            ),
            "sar" => format!(
                "s64 sa = (s64)sx(a, {bits}); r = (u64)(sa >> (cnt > 63 ? 63 : cnt)) & {m}; int cf = (int)((sa >> (cnt > 64 ? 63 : cnt - 1)) & 1); int of = 0;"
            ),
            _ => unreachable!(),
        };
        self.emit(&format!("{{ u64 a = {a}; u64 cnt = {cnt}; u64 r = a; if (cnt) {{ {body} fl_set_raw(&F, {bits}, r, cf, of); }} {w} }}"));
        Ok(())
    }

    fn rotate(&mut self, i: &Instruction, left: bool) -> R<()> {
        let bits = Self::bits0(i)?;
        let a = self.rd(i, 0, bits)?;
        let cnt = if i.op_count() > 1 {
            format!(
                "({} & {})",
                self.rd(i, 1, 8)?,
                if bits == 64 { 63 } else { 31 }
            )
        } else {
            "1".into()
        };
        let w = self.wr(i, 0, "r")?;
        let m = mask(bits);
        let s = bits - 1;
        let body = if left {
            format!(
                "u64 k = cnt % {bits}; r = k ? ((a << k) | (a >> ({bits} - k))) & {m} : a; int cf = r & 1; int of = (int)(((r >> {s}) & 1) ^ cf);"
            )
        } else {
            format!(
                "u64 k = cnt % {bits}; r = k ? ((a >> k) | (a << ({bits} - k))) & {m} : a; int cf = (int)((r >> {s}) & 1); int of = (int)(((r >> {s}) ^ (r >> {})) & 1);",
                bits.saturating_sub(2)
            )
        };
        self.emit(&format!("{{ u64 a = {a}; u64 cnt = {cnt}; u64 r = a; if (cnt) {{ {body} fl_set_cfof(&F, cf, of); }} {w} }}"));
        Ok(())
    }

    // ---- SSE helpers ----
    fn xreg(i: &Instruction, n: u32) -> R<String> {
        let r = i.op_register(n);
        if i.op_kind(n) == OpKind::Register && r.is_xmm() {
            Ok(format!("x{}", r.number()))
        } else {
            Err(format!("xmm operand {r:?}"))
        }
    }
    /// Source operand as 128-bit value.
    fn x128(&self, i: &Instruction, n: u32) -> R<String> {
        match i.op_kind(n) {
            OpKind::Register => Self::xreg(i, n),
            OpKind::Memory => Ok(format!("ld128({})", self.addr(i)?)),
            k => Err(format!("operand kind {k:?}")),
        }
    }
    /// Scalar source: `f32`/`f64` lane 0 or memory.
    fn xscalar(&self, i: &Instruction, n: u32, dbl: bool) -> R<String> {
        match i.op_kind(n) {
            OpKind::Register => Ok(format!(
                "{}.{}[0]",
                Self::xreg(i, n)?,
                if dbl { "g" } else { "f" }
            )),
            OpKind::Memory => Ok(format!(
                "{}({})",
                if dbl { "ldg" } else { "ldf" },
                self.addr(i)?
            )),
            k => Err(format!("operand kind {k:?}")),
        }
    }

    fn sse_arith(&mut self, i: &Instruction, op: &str, dbl: bool, packed: bool) -> R<()> {
        let d = Self::xreg(i, 0)?;
        let lane = if dbl { "g" } else { "f" };
        if packed {
            let s = self.x128(i, 1)?;
            let fn_op = match op {
                "+" => "add",
                "-" => "sub",
                "*" => "mul",
                "/" => "div",
                _ => return Err(format!("unsupported packed fp op {op}")),
            };
            let suf = if dbl { "pd" } else { "ps" };
            self.emit(&format!("{d} = h_v{fn_op}{suf}({d}, {s});"));
        } else {
            let s = self.xscalar(i, 1, dbl)?;
            let t = if dbl { "d" } else { "f" };
            self.emit(&format!("{{ {ty} s = {s}; {d}.{lane}[0] = nanfix_{t}({d}.{lane}[0] {op} s, {d}.{lane}[0], s); }}", ty = if dbl { "double" } else { "float" }));
        }
        Ok(())
    }

    fn sse(&mut self, i: &Instruction) -> R<bool> {
        use Mnemonic as M;
        let m = i.mnemonic();
        match m {
            M::Addss => self.sse_arith(i, "+", false, false)?,
            M::Subss => self.sse_arith(i, "-", false, false)?,
            M::Mulss => self.sse_arith(i, "*", false, false)?,
            M::Divss => self.sse_arith(i, "/", false, false)?,
            M::Addsd => self.sse_arith(i, "+", true, false)?,
            M::Subsd => self.sse_arith(i, "-", true, false)?,
            M::Mulsd => self.sse_arith(i, "*", true, false)?,
            M::Divsd => self.sse_arith(i, "/", true, false)?,
            M::Addps => self.sse_arith(i, "+", false, true)?,
            M::Subps => self.sse_arith(i, "-", false, true)?,
            M::Mulps => self.sse_arith(i, "*", false, true)?,
            M::Divps => self.sse_arith(i, "/", false, true)?,
            M::Addpd => self.sse_arith(i, "+", true, true)?,
            M::Subpd => self.sse_arith(i, "-", true, true)?,
            M::Mulpd => self.sse_arith(i, "*", true, true)?,
            M::Divpd => self.sse_arith(i, "/", true, true)?,
            M::Sqrtss | M::Sqrtsd => {
                let dbl = m == M::Sqrtsd;
                let (d, s) = (Self::xreg(i, 0)?, self.xscalar(i, 1, dbl)?);
                let (l, f) = if dbl { ("g", "sqrt") } else { ("f", "sqrtf") };
                let (ty, t) = if dbl { ("double", "d") } else { ("float", "f") };
                self.emit(&format!(
                    "{{ {ty} s = {s}; {d}.{l}[0] = nanfix_{t}({f}(s), s, s); }}"
                ));
            }
            M::Minss | M::Maxss | M::Minsd | M::Maxsd => {
                let dbl = matches!(m, M::Minsd | M::Maxsd);
                let cmp = if matches!(m, M::Minss | M::Minsd) {
                    "<"
                } else {
                    ">"
                };
                let l = if dbl { "g" } else { "f" };
                let (d, s) = (Self::xreg(i, 0)?, self.xscalar(i, 1, dbl)?);
                // x86 returns the second operand when either is NaN or both are equal.
                self.emit(&format!(
                    "{{ {ty} s = {s}; {d}.{l}[0] = ({d}.{l}[0] {cmp} s) ? {d}.{l}[0] : s; }}",
                    ty = if dbl { "double" } else { "float" }
                ));
            }
            M::Cvtsi2ss | M::Cvtsi2sd => {
                let bits = if i.op1_kind() == OpKind::Register {
                    gpr(i.op1_register())?.1
                } else {
                    Self::mem_bits(i)
                };
                let v = self.rd(i, 1, bits)?;
                let d = Self::xreg(i, 0)?;
                let (l, t) = if m == M::Cvtsi2sd {
                    ("g", "double")
                } else {
                    ("f", "float")
                };
                self.emit(&format!("{d}.{l}[0] = ({t})(s64)sx({v}, {bits});"));
            }
            M::Cvttss2si | M::Cvttsd2si => {
                let dbl = m == M::Cvttsd2si;
                let bits = gpr(i.op0_register())?.1;
                let s = self.xscalar(i, 1, dbl)?;
                let w = self.wr(i, 0, &format!("(u64)cvtt{bits}((double){s})"))?;
                self.emit(&w);
            }
            M::Cvtss2sd => {
                let (d, s) = (Self::xreg(i, 0)?, self.xscalar(i, 1, false)?);
                self.emit(&format!("{d}.g[0] = (double){s};"));
            }
            M::Cvtsd2ss => {
                let (d, s) = (Self::xreg(i, 0)?, self.xscalar(i, 1, true)?);
                self.emit(&format!("{d}.f[0] = (float){s};"));
            }
            M::Ucomiss | M::Comiss | M::Ucomisd | M::Comisd => {
                let dbl = matches!(m, M::Ucomisd | M::Comisd);
                let (a, b) = (self.xscalar(i, 0, dbl)?, self.xscalar(i, 1, dbl)?);
                self.emit(&format!("fl_set_ucomi(&F, (double){a}, (double){b});"));
            }
            M::Movss | M::Movsd
                if i.op0_kind() == OpKind::Register && i.op0_register().is_xmm()
                    || i.op1_kind() == OpKind::Register && i.op1_register().is_xmm() =>
            {
                let dbl = m == M::Movsd;
                let (l, sz) = if dbl { ("g", 64) } else { ("f", 32) };
                if i.op0_kind() == OpKind::Memory {
                    let (a, s) = (self.addr(i)?, Self::xreg(i, 1)?);
                    self.emit(&format!(
                        "st{}({a}, {s}.{l}[0]);",
                        if dbl { "g" } else { "f" }
                    ));
                } else {
                    let d = Self::xreg(i, 0)?;
                    if i.op1_kind() == OpKind::Memory {
                        let a = self.addr(i)?;
                        self.emit(&format!(
                            "{d}.q[0] = 0; {d}.q[1] = 0; {d}.{l}[0] = ld{}({a});",
                            if dbl { "g" } else { "f" }
                        ));
                    } else {
                        let s = Self::xreg(i, 1)?;
                        self.emit(&format!("{d}.{l}[0] = {s}.{l}[0];"));
                    }
                }
                let _ = sz;
            }
            M::Movntps | M::Movntpd | M::Movntdq => {
                let (a, s) = (self.addr(i)?, Self::xreg(i, 1)?);
                self.emit(&format!("st128({a}, {s});"));
            }
            M::Movntdqa => {
                let (d, s) = (Self::xreg(i, 0)?, self.x128(i, 1)?);
                self.emit(&format!("{d} = {s};"));
            }
            M::Movnti => {
                let bits = Self::bits0(i)?;
                let v = self.rd(i, 1, bits)?;
                let w = self.wr(i, 0, &v)?;
                self.emit(&w);
            }
            M::Movaps | M::Movups | M::Movapd | M::Movupd | M::Movdqa | M::Movdqu => {
                if i.op0_kind() == OpKind::Memory {
                    let (a, s) = (self.addr(i)?, Self::xreg(i, 1)?);
                    self.emit(&format!("st128({a}, {s});"));
                } else {
                    let (d, s) = (Self::xreg(i, 0)?, self.x128(i, 1)?);
                    self.emit(&format!("{d} = {s};"));
                }
            }
            M::Movhps | M::Movhpd => {
                if i.op0_kind() == OpKind::Memory {
                    let (a, s) = (self.addr(i)?, Self::xreg(i, 1)?);
                    self.emit(&format!("st64({a}, {s}.q[1]);"));
                } else {
                    let (d, a) = (Self::xreg(i, 0)?, self.addr(i)?);
                    self.emit(&format!("{d}.q[1] = ld64({a});"));
                }
            }
            M::Movlps | M::Movlpd => {
                if i.op0_kind() == OpKind::Memory {
                    let (a, s) = (self.addr(i)?, Self::xreg(i, 1)?);
                    self.emit(&format!("st64({a}, {s}.q[0]);"));
                } else {
                    let (d, a) = (Self::xreg(i, 0)?, self.addr(i)?);
                    self.emit(&format!("{d}.q[0] = ld64({a});"));
                }
            }
            M::Movd | M::Movq if i.op0_register().is_xmm() || i.op1_register().is_xmm() => {
                let to_xmm = i.op0_kind() == OpKind::Register && i.op0_register().is_xmm();
                let bits = if m == M::Movd { 32 } else { 64 };
                if to_xmm {
                    let d = Self::xreg(i, 0)?;
                    let v = if i.op1_kind() == OpKind::Register && i.op1_register().is_xmm() {
                        format!("{}.q[0]", Self::xreg(i, 1)?)
                    } else {
                        self.rd(i, 1, bits)?
                    };
                    self.emit(&format!("{d}.q[0] = {v} & {}; {d}.q[1] = 0;", mask(bits)));
                } else {
                    let s = Self::xreg(i, 1)?;
                    let w = self.wr(i, 0, &format!("{s}.q[0] & {}", mask(bits)))?;
                    self.emit(&w);
                }
            }
            M::Pxor
            | M::Xorps
            | M::Xorpd
            | M::Pand
            | M::Andps
            | M::Andpd
            | M::Por
            | M::Orps
            | M::Orpd
            | M::Pandn
            | M::Andnps
            | M::Andnpd => {
                let d = Self::xreg(i, 0)?;
                let s = self.x128(i, 1)?;
                let e = |op: &str, inv: bool| {
                    format!(
                        "{{ X128 s = {s}; for (int k = 0; k < 2; k++) {d}.q[k] = {}{d}.q[k] {op} s.q[k]; }}",
                        if inv { "~" } else { "" }
                    )
                };
                let st = match m {
                    M::Pxor | M::Xorps | M::Xorpd => e("^", false),
                    M::Pand | M::Andps | M::Andpd => e("&", false),
                    M::Por | M::Orps | M::Orpd => e("|", false),
                    _ => e("&", true),
                };
                self.emit(&st);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Lifts one instruction. Memory accesses that are not provably thread-local (not based on rsp, not
    /// `gs:`) are emitted as `sld*`/`sst*`, which the C header turns into acquire/release accesses under
    /// `-DRT_TSO`; the rest stay plain `ld*`/`st*`.
    fn insn(&mut self, i: &Instruction, labels: &BTreeSet<u64>) -> R<()> {
        let start = self.o.len();
        self.insn_inner(i, labels)?;
        let is_rip_ro_read = i.memory_base() == Register::RIP
            && i.memory_index() == Register::None
            && !i.has_lock_prefix()
            && !matches!(
                i.mnemonic(),
                Mnemonic::Xchg | Mnemonic::Cmpxchg | Mnemonic::Cmpxchg8b | Mnemonic::Cmpxchg16b
            )
            && i.op_kind(0) != OpKind::Memory
            && self
                .ctx
                .is_ro_data
                .is_some_and(|f| f(i.memory_displacement64()));
        let local = ((i.segment_prefix() == Register::GS
            || i.memory_base() == Register::RSP
            || (self.rbp_frame && i.memory_base() == Register::RBP))
            || is_rip_ro_read)
            && !self.spin.contains(&i.ip());
        if !local && (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory) {
            let tail = shared_accesses(&self.o[start..]);
            self.o.truncate(start);
            self.o.push_str(&tail);
        }
        Ok(())
    }

    fn insn_inner(&mut self, i: &Instruction, labels: &BTreeSet<u64>) -> R<()> {
        use Mnemonic as M;
        if i.has_lock_prefix()
            || i.has_rep_prefix()
            || i.has_repe_prefix()
            || i.has_repne_prefix()
            // A string instruction on its own (one element, direction flag clear).
            || matches!(
                i.mnemonic(),
                M::Scasb | M::Scasw | M::Scasd | M::Scasq | M::Stosb | M::Stosw | M::Stosq | M::Lodsb | M::Lodsw
                    | M::Lodsd | M::Lodsq | M::Movsb | M::Movsw | M::Movsq | M::Cmpsb | M::Cmpsw | M::Cmpsq
            )
        {
            return self.prefixed(i);
        }
        let m = i.mnemonic();
        if self.sse(i)? || self.vex(i)? || self.bits(i)? || self.legacy(i)? {
            return Ok(());
        }
        match m {
            M::Nop => {}
            // A spin-wait hint: ARM's own, and a compiler barrier, so a waiting loop reads memory again on every turn
            // (clang would otherwise keep a plain read of a loop that writes nothing in a register, and spin forever).
            M::Pause => self.emit("__asm__ volatile(\"yield\" ::: \"memory\");"),
            M::Mfence | M::Sfence | M::Lfence => self.emit("__atomic_thread_fence(__ATOMIC_SEQ_CST);"),
            M::Int3 | M::Ud2 => self.emit("rt_trap(\"int3/ud2\");"),
            M::Mov => {
                let bits = Self::bits0(i)?;
                let v = self.rd(i, 1, bits)?;
                let w = self.wr(i, 0, &v)?;
                self.emit(&w);
            }
            M::Movzx | M::Movsx | M::Movsxd => {
                let sb = if i.op1_kind() == OpKind::Register {
                    gpr(i.op1_register())?.1
                } else {
                    Self::mem_bits(i)
                };
                let v = self.rd(i, 1, sb)?;
                let v = if m == M::Movzx {
                    v
                } else {
                    format!("sx({v}, {sb})")
                };
                let dbits = Self::bits0(i)?;
                let w = self.wr(i, 0, &format!("({v}) & {}", mask(dbits)))?;
                self.emit(&w);
            }
            M::Lea => {
                let a = self.addr(i)?;
                let w = self.wr(i, 0, &format!("(u64)({a})"))?;
                self.emit(&w);
            }
            M::Xchg if i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register => {
                let (a, b) = (self.rd(i, 0, 64)?, self.rd(i, 1, 64)?);
                let (w0, w1) = (self.wr(i, 0, "tb")?, self.wr(i, 1, "ta")?);
                self.emit(&format!("{{ u64 ta = {a}, tb = {b}; {w0} {w1} }}"));
            }
            M::Add => self.alu(i, "FK_ADD", "a + b", true, false)?,
            M::Adc => self.alu(i, "FK_ADC", "a + b + cin", true, true)?,
            M::Sub => self.alu(i, "FK_SUB", "a - b", true, false)?,
            M::Sbb => self.alu(i, "FK_SBB", "a - b - cin", true, true)?,
            M::Cmp => self.alu(i, "FK_SUB", "a - b", false, false)?,
            M::And => self.alu(i, "FK_LOGIC", "a & b", true, false)?,
            M::Or => self.alu(i, "FK_LOGIC", "a | b", true, false)?,
            M::Xor => self.alu(i, "FK_LOGIC", "a ^ b", true, false)?,
            M::Test => self.alu(i, "FK_LOGIC", "a & b", false, false)?,
            M::Inc | M::Dec | M::Neg | M::Not => {
                let bits = Self::bits0(i)?;
                let a = self.rd(i, 0, bits)?;
                let w = self.wr(i, 0, "r")?;
                let m_ = mask(bits);
                let st = match m {
                    M::Inc => format!(
                        "u64 r = (a + 1) & {m_}; F.c = (u64)fl_cf(&F); F.k = FK_INC; F.sz = {bits}; F.r = r;"
                    ),
                    M::Dec => format!(
                        "u64 r = (a - 1) & {m_}; F.c = (u64)fl_cf(&F); F.k = FK_DEC; F.sz = {bits}; F.r = r;"
                    ),
                    M::Neg => format!(
                        "u64 r = (0 - a) & {m_}; F.k = FK_SUB; F.sz = {bits}; F.a = 0; F.b = a; F.r = r; F.c = 0;"
                    ),
                    _ => format!("u64 r = ~a & {m_};"),
                };
                // The write must come after reading flags but flag fields are independent of it.
                self.emit(&format!("{{ u64 a = {a}; {st} {w} }}"));
            }
            M::Shl | M::Sal => self.shift(i, "shl")?,
            M::Shr => self.shift(i, "shr")?,
            M::Sar => self.shift(i, "sar")?,
            M::Rol => self.rotate(i, true)?,
            M::Ror => self.rotate(i, false)?,
            M::Imul if i.op_count() >= 2 => {
                let bits = Self::bits0(i)?;
                let (a, b) = if i.op_count() == 3 {
                    (self.rd(i, 1, bits)?, self.rd(i, 2, bits)?)
                } else {
                    (self.rd(i, 0, bits)?, self.rd(i, 1, bits)?)
                };
                let w = self.wr(i, 0, "r")?;
                self.emit(&format!(
                    "{{ s64 sa = (s64)sx({a}, {bits}), sb = (s64)sx({b}, {bits}); s64 p; int ov = __builtin_mul_overflow(sa, sb, &p); u64 r = (u64)p & {m}; if ({bits} != 64) ov = (s64)sx(r, {bits}) != p; {w} fl_set_raw(&F, {bits}, r, ov, ov); }}",
                    m = mask(bits)
                ));
            }
            M::Imul | M::Mul => {
                let bits = Self::bits0(i)?;
                let s = self.rd(i, 0, bits)?;
                let sgn = m == M::Imul;
                let (ty, wide) = if sgn {
                    ("__int128", "(__int128)(s64)")
                } else {
                    ("unsigned __int128", "(unsigned __int128)")
                };
                let (lo, hi) = match bits {
                    8 => ("r0 = (r0 & ~0xffffull) | (u16)p".to_string(), String::new()),
                    16 => (
                        "r0 = (r0 & ~0xffffull) | (u16)p".into(),
                        "r2 = (r2 & ~0xffffull) | (u16)(p >> 16)".into(),
                    ),
                    32 => ("r0 = (u32)p".into(), "r2 = (u32)(p >> 32)".into()),
                    _ => ("r0 = (u64)p".into(), "r2 = (u64)(p >> 64)".into()),
                };
                let (av, sv) = if sgn {
                    (
                        format!("sx(r0 & {m}, {bits})", m = mask(bits)),
                        format!("sx({s}, {bits})"),
                    )
                } else {
                    (format!("(r0 & {m})", m = mask(bits)), s.clone())
                };
                let ovf = if sgn {
                    format!("p != ({ty})(s64)sx((u64)p & {m}, {bits})", m = mask(bits))
                } else {
                    format!("(p >> {bits}) != 0")
                };
                self.emit(&format!("{{ {ty} p = {wide}({av}) * {wide}({sv}); {lo}; {hi}; int ov = {ovf}; fl_set_raw(&F, {bits}, (u64)p, ov, ov); }}"));
            }
            M::Div | M::Idiv => {
                let bits = Self::bits0(i)?;
                let ip = i.ip();
                let s = self.rd(i, 0, bits)?;
                let sgn = m == M::Idiv;
                let de = format!("do {{ /*SP_DE*/; rt_de(c, ({ip:#x}ull) - IMAGE_BASE + (u64)IMG, d != 0); }} while (0)");
                let body = match (bits, sgn) {
                    (8, _) | (16, _) => return Err("8/16-bit div".into()),
                    (32, false) => format!(
                        "u64 n = (r2 << 32) | (u32)r0; u64 d = {s}; if (!d || n / d > 0xffffffffull) {de}; r0 = (u32)(n / d); r2 = (u32)(n % d);"
                    ),
                    (32, true) => format!(
                        "s64 n = (s64)(((u64)(u32)r2 << 32) | (u32)r0); s64 d = (s32){s}; if (!d || n / d > INT32_MAX || n / d < INT32_MIN) {de}; r0 = (u32)(s32)(n / d); r2 = (u32)(s32)(n % d);"
                    ),
                    (_, false) => format!(
                        "unsigned __int128 n = ((unsigned __int128)r2 << 64) | r0; u64 d = {s}; if (!d || n / d > ~0ull) {de}; r0 = (u64)(n / d); r2 = (u64)(n % d);"
                    ),
                    (_, true) => format!(
                        "__int128 n = (__int128)(((unsigned __int128)r2 << 64) | r0); s64 d = (s64){s}; if (!d) {de}; __int128 q = n / d; if (q > INT64_MAX || q < INT64_MIN) {de}; r0 = (u64)(s64)q; r2 = (u64)(s64)(n % d);"
                    ),
                };
                self.emit(&format!("{{ {body} }}"));
            }
            M::Cdq => self.emit("r2 = (u32)((s32)r0 >> 31);"),
            M::Cqo => self.emit("r2 = (u64)((s64)r0 >> 63);"),
            M::Cdqe => self.emit("r0 = (u64)(s64)(s32)r0;"),
            M::Cwde => self.emit("r0 = (u32)(s32)(s16)r0;"),
            M::Bsf | M::Bsr | M::Popcnt => {
                let bits = Self::bits0(i)?;
                let s = self.rd(i, 1, bits)?;
                let cur = self.rd(i, 0, bits)?;
                let (expr, undef) = match m {
                    M::Bsf => ("(u64)__builtin_ctzll(s)", true),
                    M::Bsr => ("(u64)(63 - __builtin_clzll(s))", true),
                    _ => ("(u64)__builtin_popcountll(s)", false),
                };
                let w = self.wr(i, 0, "res")?;
                // bsf/bsr leave the whole destination register untouched on a zero source (even for
                // 32-bit forms); popcnt always writes.
                let guard = if undef { "if (s) " } else { "" };
                let _ = cur;
                self.emit(&format!("{{ u64 s = {s}; u64 res = s ? {expr} : 0; {guard}{{ {w} }} F.k = FK_RAW; F.c = (s == 0) << 1; }}"));
            }
            M::Push => {
                let v = self.rd(i, 0, 64)?;
                self.emit(&format!("{{ u64 v = {v}; r4 -= 8; st64((u8*)r4, v); }}"));
            }
            M::Pop => {
                let w = self.wr(i, 0, "v")?;
                self.emit(&format!("{{ u64 v = ld64((u8*)r4); r4 += 8; {w} }}"));
            }
            M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg
            | M::Seto
            | M::Setno => {
                let c = Self::cond(i)?;
                let w = self.wr(i, 0, &format!("(u64)({c})"))?;
                self.emit(&w);
            }
            M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg
            | M::Cmovo
            | M::Cmovno => {
                let bits = Self::bits0(i)?;
                let (c, s, cur) = (Self::cond(i)?, self.rd(i, 1, bits)?, self.rd(i, 0, bits)?);
                // A 32-bit cmov zero-extends even when the condition is false.
                let w = self.wr(i, 0, &format!("({c}) ? {s} : {cur}"))?;
                self.emit(&w);
            }
            M::Call => self.call(i)?,
            M::Ret => {
                let extra = if i.op_count() == 1 { i.immediate(0) } else { 0 };
                self.emit(&format!("r4 += {}; {}; return;", 8 + extra, self.sp_exit()));
            }
            M::Jmp => match i.op0_kind() {
                OpKind::NearBranch64 => {
                    let s = self.jump_to(i.near_branch_target(), labels);
                    self.emit(&s);
                }
                OpKind::Register => {
                    let r = self.rd(i, 0, 64)?;
                    // No recovered table: a tail call through a register (or a switch we could not
                    // decode); hand it to the dispatcher, which logs it if it is not a function start.
                    // Cases that fall inside the function but on no instruction (the table ran on into other data) are left
                    // out; one that is hit anyway traps.
                    let usable: Option<Vec<u64>> = self.f.tables.get(&i.ip()).map(|ts| {
                        ts.iter().copied().filter(|t| self.ips.contains(t) || !self.inside(*t)).collect()
                    });
                    let Some(ts) = usable.filter(|ts| !ts.is_empty()) else {
                        self.emit(&format!("{{ u64 t = {r}; {}; rt_dispatch(c, t); return; }}", self.sp_exit()));
                        return Ok(());
                    };
                    let mut sw = format!("switch ({r} - (u64)IMG + IMAGE_BASE) {{ ");
                    for t in ts.iter().collect::<BTreeSet<_>>() {
                        if self.ips.contains(t) {
                            let _ = write!(sw, "case {t:#x}ull: goto L_{t:x}; ");
                        } else {
                            // A case that is another function: a tail call.
                            let _ = write!(sw, "case {t:#x}ull: {{ {}; rt_dispatch(c, {r}); return; }} ", self.sp_exit());
                        }
                    }
                    sw.push_str("default: rt_trap(\"jump table index out of range\"); }");
                    self.emit(&sw);
                }
                _ => {
                    let t = self.rd(i, 0, 64)?;
                    let cases: Vec<u64> = self
                        .f
                        .tables
                        .get(&i.ip())
                        .map(|ts| ts.iter().copied().filter(|t| self.ips.contains(t)).collect())
                        .unwrap_or_default();
                    if cases.is_empty() {
                        self.emit(&format!(
                            "{{ u64 t = {t}; {}; rt_dispatch(c, t); return; }}",
                            self.sp_exit()
                        ));
                    } else {
                        // `jmp [base + 8*idx]` through a table of addresses: an interpreter's dispatch, at the end of
                        // each of its handlers. One switch for the function, after its body (`JT`, [`lift_core`]).
                        self.jt.extend(cases);
                        self.emit(&format!("{{ jt = {t}; goto JT; }}"));
                    }
                }
            },
            _ if i.flow_control() == iced_x86::FlowControl::ConditionalBranch => {
                let c = Self::cond(i)?;
                let j = self.jump_to(i.near_branch_target(), labels);
                self.emit(&format!("if ({c}) {j}"));
            }
            _ => return Err(format!("{m:?}")),
        }
        Ok(())
    }
}

/// Accessors whose shared (possibly ordered) form is the same name with an `s` in front.
const ACCESSORS: [&str; 18] = [
    "ld8", "st8", "ld16", "ld32", "ld64", "st16", "st32", "st64", "ld128", "st128", "ldf", "ldg", "stf", "stg",
    "ldx8", "ldx16", "ldx32", "ldx64",
];

/// Renames the accessor calls in `code` to their shared forms, except the implicit stack accesses
/// (`ld64((u8*)r4)` and friends: push, pop, call, ret).
fn shared_accesses(code: &str) -> String {
    let b = code.as_bytes();
    let mut out = String::with_capacity(code.len() + 16);
    let mut k = 0;
    while k < b.len() {
        let word_start = b[k].is_ascii_alphabetic() && (k == 0 || !(b[k - 1].is_ascii_alphanumeric() || b[k - 1] == b'_'));
        if word_start {
            let mut e = k;
            while e < b.len() && (b[e].is_ascii_alphanumeric() || b[e] == b'_') {
                e += 1;
            }
            let w = &code[k..e];
            let stack = code[e..].starts_with("((u8*)r4");
            if ACCESSORS.contains(&w) && code[e..].starts_with('(') && !stack {
                out.push('s');
            }
            out.push_str(w);
            k = e;
        } else {
            out.push(b[k] as char);
            k += 1;
        }
    }
    out
}

/// Straight-line FP block classification for deferred NaN checking (Part A.1).
#[derive(Clone, Copy, PartialEq, Eq)]
enum FpOpKind {
    /// Checked FP op (f32 or f64): NaN propagates from inputs to output.
    Prop { is_dbl: bool },
    /// Pure 128/256-bit vector load (no side effects besides reading memory once).
    Load,
    /// Vanishing consumer (min/max/cmp/bitwise/blend): NaN in a tainted input can vanish here.
    Vanish,
}

/// Parses a single `h_<name>(args...)` call inside an emitted statement if it contains only pure
/// register-to-register vector ops or standalone vector loads. Returns `(kind, dst_regs, src_regs)`.
fn classify_fp_stmt(stmt: &str, reads: RegSet, writes: RegSet) -> Option<(FpOpKind, Vec<u8>, Vec<u8>)> {
    // Exclude anything touching GPR writes, flags, control flow, stores, or mixed non-vector ops.
    if writes.g != 0
        || stmt.contains("st128")
        || stmt.contains("sst128")
        || stmt.contains("st32")
        || stmt.contains("st64")
        || stmt.contains("stf(")
        || stmt.contains("stg(")
        || stmt.contains("/*SP_")
        || stmt.contains("goto ")
        || stmt.contains("return")
        || stmt.contains("F.")
        || stmt.contains("fl_")
        || stmt.contains("rt_")
        || stmt.contains("TOLD_MARK")
    {
        return None;
    }
    let reg_list = |rs: RegSet| -> Vec<u8> {
        let mut v = Vec::new();
        for k in 0..16u8 {
            if rs.x & (1 << k) != 0 {
                v.push(k);
            }
        }
        for k in 0..16u8 {
            if rs.xh & (1 << k) != 0 {
                v.push(16 + k);
            }
        }
        v
    };
    let dst = reg_list(writes);
    let src = reg_list(reads);
    if dst.is_empty() {
        return None;
    }
    // Only allow pure standalone loads (no FP helper call on the same line).
    if !stmt.contains("h_") {
        if (stmt.contains("sld128(") || stmt.contains("ld128("))
            && !stmt.contains("ldx")
            && !stmt.contains("ld32")
            && !stmt.contains("ld64")
        {
            return Some((FpOpKind::Load, dst, src));
        }
        return None;
    }
    // Must not combine a memory operand directly inside an FP helper (loads are standalone).
    if stmt.contains("ld128(") || stmt.contains("sld128(") || stmt.contains("ldx") {
        return None;
    }
    const PROP_F32: &[&str] = &[
        "h_vaddps(", "h_vsubps(", "h_vmulps(", "h_vdivps(", "h_vsqrtps(", "h_fma_ps(",
        "h_vaddss(", "h_vsubss(", "h_vmulss(", "h_vdivss(", "h_vsqrtss(", "h_fma_ss(",
    ];
    const PROP_F64: &[&str] = &[
        "h_vaddpd(", "h_vsubpd(", "h_vmulpd(", "h_vdivpd(", "h_vsqrtpd(", "h_fma_pd(",
        "h_vaddsd(", "h_vsubsd(", "h_vmulsd(", "h_vdivsd(", "h_vsqrtsd(", "h_fma_sd(",
    ];
    const VANISH: &[&str] = &[
        "h_vminps(", "h_vmaxps(", "h_vminpd(", "h_vmaxpd(",
        "h_vcmpps(", "h_vcmppd(",
        "h_vandps(", "h_vandpd(", "h_vorps(", "h_vorpd(", "h_vxorps(", "h_vxorpd(",
        "h_vandnps(", "h_vandnpd(", "h_vpand(", "h_vpor(", "h_vpxor(", "h_vpandn(",
        "h_vblendvps(", "h_vblendvpd(", "h_vpblendvb(", "h_vblendps(", "h_vblendpd(", "h_vpblendw(",
    ];
    if PROP_F32.iter().any(|p| stmt.contains(p)) {
        return Some((FpOpKind::Prop { is_dbl: false }, dst, src));
    }
    if PROP_F64.iter().any(|p| stmt.contains(p)) {
        return Some((FpOpKind::Prop { is_dbl: true }, dst, src));
    }
    if VANISH.iter().any(|p| stmt.contains(p)) {
        return Some((FpOpKind::Vanish, dst, src));
    }
    None
}

fn vec_name(id: u8) -> String {
    if id < 16 { format!("x{id}") } else { format!("xh{}", id - 16) }
}

/// Replaces `h_<op>` calls with `nh_afp_<op>` for execution under hardware `FPCR.AH` (`FEAT_AFP`).
fn rewrite_to_afp(stmt: &str) -> String {
    stmt.replace("h_vaddps(", "nh_afp_vaddps(")
        .replace("h_vsubps(", "nh_afp_vsubps(")
        .replace("h_vmulps(", "nh_afp_vmulps(")
        .replace("h_vdivps(", "nh_afp_vdivps(")
        .replace("h_vminps(", "nh_afp_vminps(")
        .replace("h_vmaxps(", "nh_afp_vmaxps(")
        .replace("h_vsqrtps(", "nh_afp_vsqrtps(")
        .replace("h_fma_ps(", "nh_afp_fma_ps(")
        .replace("h_vaddpd(", "nh_afp_vaddpd(")
        .replace("h_vsubpd(", "nh_afp_vsubpd(")
        .replace("h_vmulpd(", "nh_afp_vmulpd(")
        .replace("h_vdivpd(", "nh_afp_vdivpd(")
        .replace("h_vminpd(", "nh_afp_vminpd(")
        .replace("h_vmaxpd(", "nh_afp_vmaxpd(")
        .replace("h_vsqrtpd(", "nh_afp_vsqrtpd(")
        .replace("h_fma_pd(", "nh_afp_fma_pd(")
        .replace("h_vaddss(", "nh_afp_vaddss(")
        .replace("h_vsubss(", "nh_afp_vsubss(")
        .replace("h_vmulss(", "nh_afp_vmulss(")
        .replace("h_vdivss(", "nh_afp_vdivss(")
        .replace("h_vminss(", "nh_afp_vminss(")
        .replace("h_vmaxss(", "nh_afp_vmaxss(")
        .replace("h_vsqrtss(", "nh_afp_vsqrtss(")
        .replace("h_fma_ss(", "nh_afp_fma_ss(")
        .replace("h_vaddsd(", "nh_afp_vaddsd(")
        .replace("h_vsubsd(", "nh_afp_vsubsd(")
        .replace("h_vmulsd(", "nh_afp_vmulsd(")
        .replace("h_vdivsd(", "nh_afp_vdivsd(")
        .replace("h_vminsd(", "nh_afp_vminsd(")
        .replace("h_vmaxsd(", "nh_afp_vmaxsd(")
        .replace("h_vsqrtsd(", "nh_afp_vsqrtsd(")
        .replace("h_fma_sd(", "nh_afp_fma_sd(")
}

/// Replaces `h_<op>` propagating calls with `nh_raw_<op>` for the unchecked fast path.
fn rewrite_to_raw(stmt: &str) -> String {
    stmt.replace("h_vaddps(", "nh_raw_vaddps(")
        .replace("h_vsubps(", "nh_raw_vsubps(")
        .replace("h_vmulps(", "nh_raw_vmulps(")
        .replace("h_vdivps(", "nh_raw_vdivps(")
        .replace("h_vsqrtps(", "nh_raw_vsqrtps(")
        .replace("h_fma_ps(", "nh_raw_fma_ps(")
        .replace("h_vaddpd(", "nh_raw_vaddpd(")
        .replace("h_vsubpd(", "nh_raw_vsubpd(")
        .replace("h_vmulpd(", "nh_raw_vmulpd(")
        .replace("h_vdivpd(", "nh_raw_vdivpd(")
        .replace("h_vsqrtpd(", "nh_raw_vsqrtpd(")
        .replace("h_fma_pd(", "nh_raw_fma_pd(")
}

/// Extracts `(saved_decl_stmt, replay_stmt)` for a standalone 128/256-bit load statement so the
/// cold replay uses the already-loaded values instead of re-reading shared memory.
fn rewrite_load_save(stmt: &str, load_idx: &mut usize) -> Option<(String, String)> {
    // 256-bit: `{ X128 vl_ = <lo>; X128 vh_ = <hi>; xD = vl_; xhD = vh_; }`
    if let Some(rest) = stmt.trim().strip_prefix("{ X128 vl_ = ") {
        let (lo_expr, after_lo) = rest.split_once("; X128 vh_ = ")?;
        let (hi_expr, tail) = after_lo.split_once("; ")?;
        let assigns = tail.strip_suffix('}')?.trim();
        let i0 = *load_idx;
        let i1 = i0 + 1;
        *load_idx += 2;
        let fast = format!(
            "X128 _ld{i0}_ = {lo_expr}; X128 _ld{i1}_ = {hi_expr}; {}\n",
            assigns
                .replace("vl_", &format!("_ld{i0}_"))
                .replace("vh_", &format!("_ld{i1}_"))
        );
        let replay = format!(
            "{{ X128 vl_ = _ld{i0}_; X128 vh_ = _ld{i1}_; {assigns} }}\n"
        );
        return Some((fast, replay));
    }
    // 128-bit: `xD = <expr>; xhD = xz();` or `xD = <expr>;`
    let t = stmt.trim();
    let (lhs, rhs_all) = t.split_once(" = ")?;
    let (expr, rest) = rhs_all.split_once(';')?;
    let i0 = *load_idx;
    *load_idx += 1;
    let fast = format!("X128 _ld{i0}_ = {expr}; {lhs} = _ld{i0}_;{rest}\n");
    let replay = format!("{lhs} = _ld{i0}_;{rest}\n");
    Some((fast, replay))
}

fn regset_vec_mask(rs: RegSet) -> u32 {
    u32::from(rs.x) | (u32::from(rs.xh) << 16)
}

/// Emits a deferred-NaN straight-line FP block for `stmts[start..end]` if profitable.
/// When `afp_only` is `Some(true)`, emits pure `nh_afp_*` ops without branches (for `_afp` clones).
/// When `afp_only` is `Some(false)`, emits only the deferred-NaN check block (for `_sw` clones).
fn try_emit_fp_block(
    stmts: &[String],
    kinds: &[(FpOpKind, Vec<u8>, Vec<u8>)],
    reads: &[RegSet],
    writes: &[RegSet],
    live_after_end: RegSet,
    afp_only: Option<bool>,
) -> Option<String> {
    // Also emit a runtime FPCR.AH fast path on single propagating FP ops (e.g. loop-body h_fma_pd)
    // and scalar FP ops when FEAT_AFP is detected at run time.
    let prop_count = kinds.iter().filter(|(k, _, _)| matches!(k, FpOpKind::Prop { .. })).count();
    if prop_count == 0 {
        return None;
    }
    if afp_only == Some(true) {
        let mut afp_body = String::new();
        for s in stmts {
            afp_body.push_str(&rewrite_to_afp(s));
        }
        return Some(afp_body);
    }
    let mut afp_body = String::new();
    if afp_only.is_none() {
        for s in stmts {
            afp_body.push_str(&rewrite_to_afp(s));
        }
    }
    if prop_count < 2 {
        if afp_only == Some(false) {
            return None;
        }
        let mut out = String::new();
        out.push_str("if (__builtin_expect(_afp_, 1)) {\n");
        out.push_str(&afp_body);
        out.push_str("} else {\n");
        for s in stmts {
            out.push_str(s);
        }
        out.push_str("}\n");
        return Some(out);
    }
    let n = stmts.len();
    // Save live-in vector registers that are read before being written and also written in the block.
    let mut written_mask = 0u32;
    let mut save_mask = 0u32;
    let mut load_count = 0usize;
    for k in 0..n {
        if matches!(kinds[k].0, FpOpKind::Load) {
            load_count += if stmts[k].contains("vl_ = ") { 2 } else { 1 };
        }
        let r = regset_vec_mask(reads[k]);
        let w = regset_vec_mask(writes[k]);
        save_mask |= r & !written_mask;
        written_mask |= w;
    }
    save_mask &= written_mask;
    if load_count > 12 {
        return None;
    }

    let mut out = String::new();
    if afp_only.is_none() {
        out.push_str("if (__builtin_expect(_afp_, 1)) {\n");
        out.push_str(&afp_body);
        out.push_str("} else { ");
    } else {
        out.push_str("{ ");
    }
    for id in 0..32u8 {
        if save_mask & (1u32 << id) != 0 {
            let vn = vec_name(id);
            let _ = write!(out, "X128 _sv_{vn}_ = {vn}; ");
        }
    }
    out.push_str("NhOk _ok_ = nh_ok_init();\n");

    let mut taint_f = 0u32;
    let mut taint_d = 0u32;
    let mut has_check = false;
    let mut load_idx = 0usize;
    let mut replay_stmts = Vec::with_capacity(n);

    for k in 0..n {
        let (kind, ref dsts, ref srcs) = kinds[k];
        match kind {
            FpOpKind::Load => {
                let (fast, replay) = rewrite_load_save(&stmts[k], &mut load_idx)?;
                out.push_str(&fast);
                replay_stmts.push(replay);
                // Freshly loaded values are not tainted.
                for &d in dsts {
                    taint_f &= !(1u32 << d);
                    taint_d &= !(1u32 << d);
                }
            }
            FpOpKind::Prop { is_dbl } => {
                // If a source is tainted in the *other* float width, check it before reinterpreting.
                let other = if is_dbl { taint_f } else { taint_d };
                for &s in srcs {
                    let bit = 1u32 << s;
                    if other & bit != 0 {
                        let vn = vec_name(s);
                        let fn_ok = if is_dbl { "nh_ok_f" } else { "nh_ok_d" };
                        let _ = writeln!(out, "_ok_ = {fn_ok}(_ok_, {vn});");
                        has_check = true;
                    }
                }
                out.push_str(&rewrite_to_raw(&stmts[k]));
                replay_stmts.push(stmts[k].clone());
                let is_zero_hi = stmts[k].contains(" = xz();");
                for &d in dsts {
                    let bit = 1u32 << d;
                    if is_zero_hi && d >= 16 {
                        taint_f &= !bit;
                        taint_d &= !bit;
                    } else if is_dbl {
                        taint_d |= bit;
                        taint_f &= !bit;
                    } else {
                        taint_f |= bit;
                        taint_d &= !bit;
                    }
                }
            }
            FpOpKind::Vanish => {
                for &s in srcs {
                    let bit = 1u32 << s;
                    let vn = vec_name(s);
                    if taint_f & bit != 0 {
                        let _ = writeln!(out, "_ok_ = nh_ok_f(_ok_, {vn});");
                        has_check = true;
                    }
                    if taint_d & bit != 0 {
                        let _ = writeln!(out, "_ok_ = nh_ok_d(_ok_, {vn});");
                        has_check = true;
                    }
                }
                out.push_str(&stmts[k]);
                replay_stmts.push(stmts[k].clone());
                // After inputs were folded into _ok_, the exact helper output is clean.
                for &d in dsts {
                    let bit = 1u32 << d;
                    taint_f &= !bit;
                    taint_d &= !bit;
                }
            }
        }
    }

    // Check any tainted values that remain live leaving the block.
    let live_mask = regset_vec_mask(live_after_end);
    for id in 0..32u8 {
        let bit = 1u32 << id;
        if live_mask & bit == 0 {
            continue;
        }
        let vn = vec_name(id);
        if taint_f & bit != 0 {
            let _ = writeln!(out, "_ok_ = nh_ok_f(_ok_, {vn});");
            has_check = true;
        }
        if taint_d & bit != 0 {
            let _ = writeln!(out, "_ok_ = nh_ok_d(_ok_, {vn});");
            has_check = true;
        }
    }
    if has_check {
        out.push_str("if (nh_ok_bad(_ok_)) {\n");
        for id in 0..32u8 {
            if save_mask & (1u32 << id) != 0 {
                let vn = vec_name(id);
                let _ = writeln!(out, "{vn} = _sv_{vn}_;");
            }
        }
        for r in &replay_stmts {
            out.push_str(r);
        }
        out.push_str("}\n");
    }
    out.push_str("}\n");
    Some(out)
}

/// Promotes pure whole-register vector locals (`x<k>`/`xh<k>`) to `RtV` (`uint64x2_t` under NEON)
/// so LLVM keeps loop-carried vector PHIs in NEON registers instead of splitting `union X128`
/// into scalar GPR pairs (`fmov`/`bfi`/`mov.d`/`lsr`).
fn promote_vec_locals(src: &str) -> String {
    let b = src.as_bytes();
    // Pass 1: find which x<k>/xh<k> locals are eligible (no address-of `&v`, no partial field write `v.f[i] =`).
    let mut eligible = 0xFFFF_FFFFu32;
    let mut k = 0usize;
    while k < b.len() {
        if b[k].is_ascii_alphabetic() || b[k] == b'_' {
            let start = k;
            while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                k += 1;
            }
            let prev = if start > 0 { Some(b[start - 1]) } else { None };
            if matches!(prev, Some(b'.' | b'>')) {
                continue;
            }
            let Some((kind, idx)) = parse_reg_ident(&src[start..k]) else { continue };
            if kind == 0 {
                continue;
            }
            let id = if kind == 1 { idx } else { 16 + idx };
            let mut pk = start;
            while pk > 0 && matches!(b[pk - 1], b' ' | b'\t') {
                pk -= 1;
            }
            if pk > 0 && b[pk - 1] == b'&' {
                eligible &= !(1u32 << id);
                continue;
            }
            let mut q = k;
            while q < b.len() && matches!(b[q], b' ' | b'\t') {
                q += 1;
            }
            if q < b.len() && b[q] == b'.' {
                q += 1;
                while q < b.len() && (b[q].is_ascii_alphanumeric() || b[q] == b'_') {
                    q += 1;
                }
                if q < b.len() && b[q] == b'[' {
                    let mut depth = 1usize;
                    q += 1;
                    while q < b.len() && depth > 0 {
                        if b[q] == b'[' { depth += 1; } else if b[q] == b']' { depth -= 1; }
                        q += 1;
                    }
                }
                while q < b.len() && matches!(b[q], b' ' | b'\t') {
                    q += 1;
                }
                if q < b.len()
                    && ((b[q] == b'=' && (q + 1 >= b.len() || b[q + 1] != b'='))
                        || (q + 1 < b.len() && matches!(b[q], b'+' | b'-' | b'|' | b'&' | b'^') && b[q + 1] == b'='))
                {
                    eligible &= !(1u32 << id);
                }
            }
        } else {
            k += 1;
        }
    }
    if eligible == 0 {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len() + 512);
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'"' {
            let s = i;
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' { i += 2; } else if b[i] == b'"' { i += 1; break; } else { i += 1; }
            }
            out.push_str(&src[s..i.min(b.len())]);
            continue;
        }
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            let s = i;
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') { i += 1; }
            i = (i + 2).min(b.len());
            out.push_str(&src[s..i]);
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let tok = &src[start..i];
            let prev = if start > 0 { Some(b[start - 1]) } else { None };
            if matches!(prev, Some(b'.' | b'>')) {
                out.push_str(tok);
                continue;
            }
            let Some((kind, idx)) = parse_reg_ident(tok) else {
                out.push_str(tok);
                continue;
            };
            if kind == 0 {
                out.push_str(tok);
                continue;
            }
            let id = if kind == 1 { idx } else { 16 + idx };
            if eligible & (1u32 << id) == 0 {
                out.push_str(tok);
                continue;
            }
            let mut p = i;
            while p < b.len() && matches!(b[p], b' ' | b'\t') { p += 1; }
            if p < b.len() && b[p] == b'=' && (p + 1 >= b.len() || b[p + 1] != b'=') {
                let mut back = start;
                while back > 0 && matches!(b[back - 1], b' ' | b'\t') { back -= 1; }
                let is_decl_item = (back >= 4 && &src[back - 4..back] == "X128")
                    || (back > 0 && b[back - 1] == b',');
                if is_decl_item {
                    let rhs_start = p + 1;
                    let mut q = rhs_start;
                    let mut paren = 0usize;
                    let mut brace = 0usize;
                    while q < b.len() {
                        match b[q] {
                            b'(' => paren += 1,
                            b')' => paren = paren.saturating_sub(1),
                            b'{' => brace += 1,
                            b'}' => brace = brace.saturating_sub(1),
                            b',' | b';' if paren == 0 && brace == 0 => break,
                            _ => {}
                        }
                        q += 1;
                    }
                    let rhs = src[rhs_start..q].trim();
                    let _ = write!(out, "{tok}=rtv_from({rhs})");
                    i = q;
                    continue;
                }
                let rhs_start = p + 1;
                let mut q = rhs_start;
                while q < b.len() && b[q] != b';' { q += 1; }
                let rhs = src[rhs_start..q].trim();
                let rhs_rewritten = promote_vec_rhs(rhs, eligible);
                let _ = write!(out, "{tok} = rtv_from({rhs_rewritten})");
                i = q;
                continue;
            }
            let _ = write!(out, "rtv_to({tok})");
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    let mut fixed = String::with_capacity(out.len());
    for (ln_idx, line) in out.lines().enumerate() {
        if ln_idx == 0 && line.contains("X128 ") {
            let mut rest = line;
            let mut rebuilt = String::new();
            while let Some(pos) = rest.find("X128 ") {
                rebuilt.push_str(&rest[..pos]);
                let after = &rest[pos + 5..];
                if let Some(semi) = after.find(';') {
                    let decls = &after[..semi];
                    let mut v_items = Vec::new();
                    let mut x_items = Vec::new();
                    let mut cur = 0usize;
                    let mut depth = 0usize;
                    let db = decls.as_bytes();
                    for j in 0..=db.len() {
                        if j < db.len() {
                            match db[j] {
                                b'(' | b'{' => depth += 1,
                                b')' | b'}' => depth = depth.saturating_sub(1),
                                _ => {}
                            }
                        }
                        if j == db.len() || (db[j] == b',' && depth == 0) {
                            let item = decls[cur..j].trim();
                            if !item.is_empty() {
                                let name_end = item.find('=').unwrap_or(item.len());
                                let vname = item[..name_end].trim();
                                let is_elig = parse_reg_ident(vname).is_some_and(|(kind, idx)| {
                                    kind != 0 && eligible & (1u32 << (if kind == 1 { idx } else { 16 + idx })) != 0
                                });
                                if is_elig {
                                    v_items.push(item);
                                } else {
                                    x_items.push(item);
                                }
                            }
                            cur = j + 1;
                        }
                    }
                    if !v_items.is_empty() {
                        let _ = write!(rebuilt, "RtV {}; ", v_items.join(","));
                    }
                    if !x_items.is_empty() {
                        let _ = write!(rebuilt, "X128 {};", x_items.join(","));
                    } else if rebuilt.ends_with("; ") {
                        rebuilt.pop();
                    }
                    rest = &after[semi + 1..];
                } else {
                    rebuilt.push_str("X128 ");
                    rebuilt.push_str(after);
                    rest = "";
                    break;
                }
            }
            rebuilt.push_str(rest);
            fixed.push_str(&rebuilt);
            fixed.push('\n');
        } else {
            fixed.push_str(line);
            fixed.push('\n');
        }
    }
    fixed
}

fn promote_vec_rhs(rhs: &str, eligible: u32) -> String {
    let b = rhs.as_bytes();
    let mut out = String::with_capacity(rhs.len() + 32);
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let tok = &rhs[start..i];
            let prev = if start > 0 { Some(b[start - 1]) } else { None };
            if !matches!(prev, Some(b'.' | b'>')) {
                if let Some((kind, idx)) = parse_reg_ident(tok) {
                    if kind != 0 {
                        let id = if kind == 1 { idx } else { 16 + idx };
                        if eligible & (1u32 << id) != 0 {
                            let _ = write!(out, "rtv_to({tok})");
                            continue;
                        }
                    }
                }
            }
            out.push_str(tok);
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

pub fn lift_function(ctx: &Ctx, f: &FuncIn) -> Result<String, String> {
    let (o, errs) = lift_core(ctx, f, false);
    match errs.into_iter().next() {
        Some(e) => {
            // Data inside the function's range (a jump table or constants after the `ret`) decodes as junk the lifter
            // cannot take; if it is not reachable from the entry, leave it out and lift the code.
            let live = reachable(f);
            if live.len() == f.ins.len() {
                return Err(e);
            }
            let ins: Vec<Instruction> = f.ins.iter().filter(|i| live.contains(&i.ip())).copied().collect();
            let pruned = FuncIn {
                begin_va: f.begin_va,
                end_va: f.end_va,
                ins: &ins,
                tables: f.tables.clone(),
                extra: f.extra.clone(),
                landing_pads: f.landing_pads.clone(),
                entries: f.entries.clone(),
            };
            let (o, errs) = lift_core(ctx, &pruned, false);
            match errs.into_iter().next() {
                Some(_) => Err(e),
                None => Ok(o),
            }
        }
        None => Ok(o),
    }
}

/// Code that runs on from the end of a stretch of instructions into `next`, which is not this function's: a tail call
/// when a function starts there (the extent of the one before was cut short), else a trap.
fn fall_on(ctx: &Ctx, next: u64, why: &str, spill: RegSet) -> String {
    if (ctx.is_func)(next) {
        format!("{{ {}; {}(c); return; }}", format_spill(spill), name(next, ctx.image_base))
    } else {
        format!("rt_trap(\"{why}\");")
    }
}

/// Reachable instructions of `f` whose flow runs on (not a jump, return, trap or call) into an address that is neither
/// its next decoded instruction nor a function start: each traps at run time if it is reached (`fell off end of
/// function`, `fell into a merged part`, undecodable bytes). The addresses run into, as VAs.
pub fn fall_offs(ctx: &Ctx, f: &FuncIn) -> Vec<u64> {
    use iced_x86::FlowControl as FC;
    let seen = reachable(f);
    let mut out = vec![];
    for (k, i) in f.ins.iter().enumerate() {
        let ends = matches!(i.flow_control(), FC::Return | FC::UnconditionalBranch | FC::IndirectBranch | FC::Call | FC::IndirectCall)
            || matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Ud2 | Mnemonic::Hlt | Mnemonic::Int);
        if ends || !seen.contains(&i.ip()) {
            continue;
        }
        // MSVC puts a `nop` after a call that does not return (`_CxxThrowException`, `__fastfail` wrappers).
        if i.mnemonic() == Mnemonic::Nop && k > 0 && f.ins[k - 1].next_ip() == i.ip() && matches!(f.ins[k - 1].flow_control(), FC::Call | FC::IndirectCall) {
            continue;
        }
        let next = i.next_ip();
        if f.ins.get(k + 1).is_some_and(|n| n.ip() == next) || (ctx.is_func)(next) {
            continue;
        }
        out.push(next);
    }
    out
}

/// The instructions reachable from the entry, the landing pads and the chained parts by falling through, branching and
/// the recovered jump tables.
pub fn reachable(f: &FuncIn) -> std::collections::HashSet<u64> {
    use iced_x86::FlowControl as FC;
    let at: std::collections::HashMap<u64, usize> = f.ins.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let mut seen = std::collections::HashSet::new();
    let mut work: Vec<u64> = vec![f.begin_va];
    work.extend(f.landing_pads.iter().copied());
    work.extend(f.entries.iter().copied());
    work.extend(f.extra.iter().map(|&(b, _)| b));
    while let Some(ip) = work.pop() {
        let Some(&k) = at.get(&ip) else { continue };
        for i in &f.ins[k..] {
            if !seen.insert(i.ip()) {
                break;
            }
            match i.flow_control() {
                FC::ConditionalBranch => {
                    work.push(i.near_branch_target());
                }
                FC::UnconditionalBranch => {
                    if i.op0_kind() == OpKind::NearBranch64 {
                        work.push(i.near_branch_target());
                    } else if let Some(ts) = f.tables.get(&i.ip()) {
                        work.extend(ts.iter().copied());
                    }
                    break;
                }
                FC::IndirectBranch => {
                    if let Some(ts) = f.tables.get(&i.ip()) {
                        work.extend(ts.iter().copied());
                    }
                    break;
                }
                FC::Return => break,
                // They trap (`rt_trap`): what follows is not reached from here.
                _ if matches!(i.mnemonic(), Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Int | Mnemonic::Hlt) => break,
                _ => {}
            }
        }
    }
    seen
}

/// Every unsupported-instruction error in `f` (not just the first), for ranking what to lift next.
pub fn unsupported(ctx: &Ctx, f: &FuncIn) -> Vec<String> {
    lift_core(ctx, f, true).1
}

fn lift_core(ctx: &Ctx, f: &FuncIn, all: bool) -> (String, Vec<String>) {
    use iced_x86::FlowControl as FC;
    // Leaders: branch targets inside the function and jump-table targets.
    let mut labels = BTreeSet::new();
    for i in f.ins {
        if matches!(
            i.flow_control(),
            FC::ConditionalBranch | FC::UnconditionalBranch
        ) && i.op0_kind() == OpKind::NearBranch64
        {
            labels.insert(i.near_branch_target());
        }
    }
    let ipset: std::collections::HashSet<u64> = f.ins.iter().map(|i| i.ip()).collect();
    let ip_to_idx: std::collections::HashMap<u64, usize> =
        f.ins.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    for ts in f.tables.values() {
        labels.extend(ts.iter().copied().filter(|t| ipset.contains(t)));
    }
    let pads: Vec<u64> = f.landing_pads.iter().copied().filter(|p| ipset.contains(p)).collect();
    labels.extend(pads.iter().copied());
    // Every entry must get its function (the dispatch table names it): one that is no instruction here traps.
    let entries: Vec<u64> = if pads.is_empty() { f.entries.clone() } else { vec![] };
    labels.extend(entries.iter().copied().filter(|e| ipset.contains(e)));
    // In a function with landing pads, a fault in the guarded code is recorded with every register (`c->rip`), and the
    // instruction is a resume point too: an exception handler that continues execution re-runs it with the registers it
    // chose. (EFLAGS are not carried: the lifted flags start clean, which an instruction reading them would notice.)
    let marked = |i: &Instruction| {
        !pads.is_empty()
            && (matches!(i.mnemonic(), Mnemonic::Div | Mnemonic::Idiv)
                || (!matches!(i.mnemonic(), Mnemonic::Lea | Mnemonic::Nop)
                    && (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory)))
    };
    let resume_points: BTreeSet<u64> = pads.iter().copied().chain(f.ins.iter().filter(|i| marked(i)).map(|i| i.ip())).collect();
    labels.extend(resume_points.iter().copied());
    let mut l = L {
        ctx,
        f,
        o: String::new(),
        rbp_frame: rbp_is_frame_ptr(f, &labels),
        ips: ipset.clone(),
        spin: spin_reads(f.ins),
        jt: BTreeSet::new(),
    };
    let n = f.ins.len();
    let mut stmts = Vec::with_capacity(n);
    let mut errs = vec![];
    for (k, i) in f.ins.iter().enumerate() {
        l.o.clear();
        let lifted = l.insn(i, &labels).and_then(|()| {
            if told_store(&f.ins[..=k]) {
                let at = l.addr(i)?;
                l.emit(&format!("{TOLD_MARK}{at});"));
            }
            Ok(())
        });
        if let Err(e) = lifted {
            errs.push(format!("{:#x}: {e}", i.ip() - ctx.image_base));
            if !all {
                return (String::new(), errs);
            }
        }
        stmts.push(std::mem::take(&mut l.o));
    }
    if !errs.is_empty() {
        return (String::new(), errs);
    }

    // Per-instruction register use/def/kill sets and CFG edges.
    let mut used = RegSet::EMPTY;
    let mut reads = Vec::with_capacity(n);
    let mut writes = Vec::with_capacity(n);
    let mut kills = Vec::with_capacity(n);
    let mut is_call = vec![false; n];
    let mut is_indirect_call = vec![false; n];
    let mut call_summary: Vec<FuncSummary> = vec![FuncSummary::default(); n];
    let mut is_marked = vec![false; n];
    let mut has_de = vec![false; n];
    let mut has_exit = vec![false; n];
    let mut jumps_to_jt = vec![false; n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (k, i) in f.ins.iter().enumerate() {
        let (cu, r, w, kl) = scan_stmt_regs(&stmts[k], i);
        used = used.union(cu);
        reads.push(r);
        writes.push(w);
        kills.push(kl);
        is_marked[k] = marked(i);
        has_de[k] = stmts[k].contains("/*SP_DE*/");
        jumps_to_jt[k] = stmts[k].contains("goto JT;");
        let fallthrough = f.ins.get(k + 1).is_some_and(|next| next.ip() == i.next_ip());
        match i.flow_control() {
            FC::Call | FC::IndirectCall => {
                is_call[k] = true;
                is_indirect_call[k] = i.op0_kind() != OpKind::NearBranch64;
                if i.op0_kind() == OpKind::NearBranch64 {
                    if let Some(sums) = ctx.summaries {
                        if let Some(&s) = sums.get(&i.near_branch_target()) {
                            call_summary[k] = s;
                        }
                    }
                }
                if fallthrough {
                    succs[k].push(k + 1);
                } else {
                    has_exit[k] = true;
                }
            }
            FC::Return => {
                has_exit[k] = true;
            }
            FC::UnconditionalBranch => {
                if i.op0_kind() == OpKind::NearBranch64 {
                    if let Some(&t) = ip_to_idx.get(&i.near_branch_target()) {
                        succs[k].push(t);
                    } else {
                        has_exit[k] = true;
                    }
                } else if let Some(ts) = f.tables.get(&i.ip()) {
                    for &t in ts {
                        if let Some(&idx) = ip_to_idx.get(&t) {
                            succs[k].push(idx);
                        } else if !l.inside(t) {
                            has_exit[k] = true;
                        }
                    }
                    if succs[k].is_empty() && !jumps_to_jt[k] {
                        has_exit[k] = true;
                    }
                } else {
                    has_exit[k] = true;
                }
            }
            FC::IndirectBranch => {
                if let Some(ts) = f.tables.get(&i.ip()) {
                    for &t in ts {
                        if let Some(&idx) = ip_to_idx.get(&t) {
                            succs[k].push(idx);
                        } else if !l.inside(t) {
                            has_exit[k] = true;
                        }
                    }
                    if succs[k].is_empty() && !jumps_to_jt[k] {
                        has_exit[k] = true;
                    }
                } else {
                    has_exit[k] = true;
                }
            }
            FC::ConditionalBranch => {
                if i.op0_kind() == OpKind::NearBranch64 {
                    if let Some(&t) = ip_to_idx.get(&i.near_branch_target()) {
                        succs[k].push(t);
                    } else {
                        has_exit[k] = true;
                    }
                }
                if fallthrough {
                    succs[k].push(k + 1);
                } else {
                    has_exit[k] = true;
                }
            }
            _ if matches!(i.mnemonic(), Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Int | Mnemonic::Hlt) => {}
            _ => {
                if fallthrough {
                    succs[k].push(k + 1);
                } else {
                    has_exit[k] = true;
                }
            }
        }
    }

    // Only keep `is_fast_call_site[k]` active when the callee modifies no live register outside `{r0, r4}`
    // (since `fc_<rva>` passes `r1, r2, r4, r8, r9` by value and returns only `r0`).
    let mut is_fast_call_site: Vec<Option<u64>> = (0..n)
        .map(|k| {
            if is_call[k] && !is_indirect_call[k] && stmts[k].starts_with("/*FC_CALL:") {
                Some(f.ins[k].near_branch_target())
            } else {
                None
            }
        })
        .collect();
    let mut self_fc = ctx
        .summaries
        .and_then(|m| m.get(&f.begin_va))
        .is_some_and(FuncSummary::direct);
    // Conservative check: reject `fc_` at call site `k` if any register in `mod_regs` besides `{r0, r4}` is
    // live after `k`. In `self_fc` functions only `r0` escapes at `ret`; otherwise use dirty-at-exit regs.
    {
        let mut pre_dirty_in = vec![RegSet::EMPTY; n];
        let mut pre_dirty_out = vec![RegSet::EMPTY; n];
        let mut dch = true;
        while dch {
            dch = false;
            for k in 0..n {
                let out = if is_call[k] {
                    pre_dirty_in[k].union(writes[k])
                } else {
                    pre_dirty_in[k].union(writes[k])
                };
                if out != pre_dirty_out[k] {
                    pre_dirty_out[k] = out;
                    dch = true;
                }
                for &s in &succs[k] {
                    let merged = pre_dirty_in[s].union(out);
                    if merged != pre_dirty_in[s] {
                        pre_dirty_in[s] = merged;
                        dch = true;
                    }
                }
            }
        }
        let mut pre_live_in = vec![RegSet::EMPTY; n];
        let mut pre_live_after = vec![RegSet::EMPTY; n];
        let mut ch = true;
        while ch {
            ch = false;
            for k in (0..n).rev() {
                let mut out = RegSet::EMPTY;
                for &s in &succs[k] {
                    out = out.union(pre_live_in[s]);
                }
                if has_exit[k] {
                    if self_fc && f.ins[k].mnemonic() == Mnemonic::Ret {
                        out = out.union(RegSet { g: 1, x: 0, xh: 0 });
                    } else {
                        out = out.union(pre_dirty_out[k]);
                    }
                }
                if jumps_to_jt[k] {
                    out = out.union(RegSet::ALL);
                }
                pre_live_after[k] = out;
                let lin = if is_call[k] {
                    reads[k]
                        .union(RegSet { g: 0x316, x: 0, xh: 0 })
                        .union(out.diff(call_summary[k].mod_regs))
                } else {
                    reads[k].union(out.diff(kills[k]))
                };
                if lin != pre_live_in[k] {
                    pre_live_in[k] = lin;
                    ch = true;
                }
            }
        }
        for k in 0..n {
            if is_fast_call_site[k].is_some() {
                let needed = pre_live_after[k].inter(call_summary[k].mod_regs);
                if (needed.g & !((1 << 0) | (1 << 4))) != 0 || needed.x != 0 || needed.xh != 0 {
                    is_fast_call_site[k] = None;
                    if self_fc {
                        self_fc = false;
                    }
                }
            }
        }
    }
    // Pass 1 (forward): track which registers may have been modified since entry / last call (`dirty`).
    // Any register not in `dirty` already matches `Cpu *c`, so it never needs to be spilled.
    // For direct calls with a known interprocedural summary (Part B.1/B.2), pure callees only need
    // their read registers spilled; untouched dirty registers remain dirty in host registers.
    let spill_pre_for = |k: usize, din: RegSet| -> RegSet {
        if is_fast_call_site[k].is_some() {
            return RegSet::EMPTY;
        }
        let full = din.union(writes[k]);
        let s = call_summary[k];
        if !is_indirect_call[k] && !s.can_fault && !s.has_unknown_call {
            full.inter(s.reads)
        } else {
            full
        }
    };
    let mut dirty_in = vec![RegSet::EMPTY; n];
    let mut dirty_out = vec![RegSet::EMPTY; n];
    let mut changed = true;
    while changed {
        changed = false;
        for k in 0..n {
            let out = if is_call[k] {
                if is_fast_call_site[k].is_some() {
                    // Only r0 is assigned, to the caller's local: it joins the dirty regs, so that a caller which
                    // returns without reading it still returns the callee's rax.
                    dirty_in[k].union(writes[k]).union(RegSet { g: 1, x: 0, xh: 0 })
                } else {
                    let sp = spill_pre_for(k, dirty_in[k]);
                    dirty_in[k].union(writes[k]).diff(sp).diff(call_summary[k].mod_regs)
                }
            } else {
                dirty_in[k].union(writes[k])
            };
            if out != dirty_out[k] {
                dirty_out[k] = out;
                changed = true;
            }
            for &s in &succs[k] {
                let merged = dirty_in[s].union(out);
                if merged != dirty_in[s] {
                    dirty_in[s] = merged;
                    changed = true;
                }
            }
        }
    }

    let mut spill_pre: Vec<RegSet> = (0..n)
        .map(|k| if is_call[k] { spill_pre_for(k, dirty_in[k]) } else { RegSet::EMPTY })
        .collect();
    let spill_exit: Vec<RegSet> = (0..n)
        .map(|k| if has_exit[k] { dirty_out[k] } else { RegSet::EMPTY })
        .collect();
    let spill_mark: Vec<RegSet> = (0..n)
        .map(|k| if is_marked[k] { dirty_in[k] } else { RegSet::EMPTY })
        .collect();
    let spill_de: Vec<RegSet> = (0..n)
        .map(|k| if has_de[k] { dirty_in[k] } else { RegSet::EMPTY })
        .collect();
    let mut spill_jt = RegSet::EMPTY;
    for k in 0..n {
        if jumps_to_jt[k] {
            spill_jt = spill_jt.union(dirty_out[k]);
        }
    }

    // Pass 2 (backward): compute exact liveness to prune post-call reloads and prologue loads.
    let run_backward = |spill_pre: &[RegSet]| -> (Vec<RegSet>, Vec<RegSet>) {
        let mut live_in = vec![RegSet::EMPTY; n];
        let mut live_after = vec![RegSet::EMPTY; n];
        let mut ch = true;
        while ch {
            ch = false;
            for k in (0..n).rev() {
                let mut out = RegSet::EMPTY;
                for &s in &succs[k] {
                    out = out.union(live_in[s]);
                }
                if has_exit[k] {
                    out = out.union(spill_exit[k]);
                }
                if jumps_to_jt[k] {
                    out = out.union(spill_jt);
                }
                if out != live_after[k] {
                    live_after[k] = out;
                    ch = true;
                }
                let lin = if is_call[k] {
                    if is_fast_call_site[k].is_some() {
                        // Direct C-argument call reads r1, r2, r4, r8, r9 directly from locals and writes r0.
                        reads[k]
                            .union(RegSet { g: 0x316, x: 0, xh: 0 })
                            .union(spill_mark[k])
                            .union(out.diff(RegSet { g: 1, x: 0, xh: 0 }))
                    } else {
                        // Registers the callee cannot modify stay in host registers across the call (Part B.2).
                        reads[k]
                            .union(spill_pre[k])
                            .union(spill_mark[k])
                            .union(out.diff(call_summary[k].mod_regs))
                    }
                } else {
                    reads[k]
                        .union(spill_mark[k])
                        .union(spill_de[k])
                        .union(out.diff(kills[k]))
                };
                if lin != live_in[k] {
                    live_in[k] = lin;
                    ch = true;
                }
            }
        }
        (live_in, live_after)
    };

    let (mut live_in, mut live_after_call) = run_backward(&spill_pre);
    // For indirect calls (COM vtable / IAT / Win64 function pointers), omit dead Win64 volatile
    // scratch registers (`r10`, `r11`, `xh6..xh15`) from pre-call spills while keeping all modified
    // callee-saved registers and Win64/vectorcall argument registers spilled.
    let mut shrunk = false;
    for k in 0..n {
        if is_indirect_call[k] {
            let omit = RegSet::WIN64_SCRATCH_PRE_CALL.diff(live_after_call[k]);
            let next = spill_pre[k].diff(omit);
            if next != spill_pre[k] {
                spill_pre[k] = next;
                shrunk = true;
            }
        }
    }
    if shrunk {
        (live_in, live_after_call) = run_backward(&spill_pre);
    }

    let mut prologue_load = RegSet::EMPTY;
    if n > 0 {
        prologue_load = prologue_load.union(live_in[0]);
    }
    for &e in &entries {
        if let Some(&idx) = ip_to_idx.get(&e) {
            prologue_load = prologue_load.union(live_in[idx]);
        }
    }
    for &p in &resume_points {
        if let Some(&idx) = ip_to_idx.get(&p) {
            prologue_load = prologue_load.union(live_in[idx]);
        }
    }
    if is_fast_call_site.iter().any(Option::is_some) {
        prologue_load = prologue_load.union(RegSet { g: 0x317, x: 0, xh: 0 });
    }
    used = used.union(prologue_load);

    // Any function that may fault (memory access, div, trap) or call/unwind must not be inlined
    // into its caller: SEH fault dispatch uses `dladdr(pc)` to identify the faulting guest function
    // and expects the caller's pre-call `c->r[4]` (rsp) and callee-saved spills to be committed
    // before entering the callee. Pure register-only leaf functions remain inlineable.
    let noinline_fn = !pads.is_empty()
        || f.ins.iter().enumerate().any(|(k, i)| {
            is_call[k]
                || has_de[k]
                || matches!(
                    i.mnemonic(),
                    Mnemonic::Div
                        | Mnemonic::Idiv
                        | Mnemonic::Int
                        | Mnemonic::Int1
                        | Mnemonic::Int3
                        | Mnemonic::Ud2
                        | Mnemonic::Hlt
                        | Mnemonic::Push
                        | Mnemonic::Pop
                        | Mnemonic::Pushfq
                        | Mnemonic::Popfq
                        | Mnemonic::Enter
                        | Mnemonic::Leave
                        | Mnemonic::Clzero
                        | Mnemonic::Scasb
                        | Mnemonic::Scasw
                        | Mnemonic::Scasd
                        | Mnemonic::Scasq
                        | Mnemonic::Stosb
                        | Mnemonic::Stosw
                        | Mnemonic::Stosd
                        | Mnemonic::Stosq
                        | Mnemonic::Lodsb
                        | Mnemonic::Lodsw
                        | Mnemonic::Lodsd
                        | Mnemonic::Lodsq
                        | Mnemonic::Movsb
                        | Mnemonic::Movsw
                        | Mnemonic::Movsq
                        | Mnemonic::Cmpsb
                        | Mnemonic::Cmpsw
                        | Mnemonic::Cmpsq
                )
                || (!matches!(i.mnemonic(), Mnemonic::Lea | Mnemonic::Nop)
                    && (0..i.op_count()).any(|op| i.op_kind(op) == OpKind::Memory))
        });
    let fn_attr = if noinline_fn { "__attribute__((noinline)) " } else { "" };

    // A dispatch through a table of addresses (`jmp [base + 8*idx]`) passes the address to the `JT` switch in `jt`.
    let has_jt = !l.jt.is_empty();
    let prologue = format_prologue(used, prologue_load, has_jt);

    // Clone functions that run vector/scalar FP inside a loop into clean `_afp` (FPCR.AH) and `_sw`
    // (deferred-NaN) bodies so cold `else` branches never split vector PHI nodes inside hot loops.
    let has_backedge = (0..n).any(|k| succs[k].iter().any(|&s| s <= k));
    let has_fp_op = stmts.iter().any(|s| {
        s.contains("h_vaddps(") || s.contains("h_vsubps(") || s.contains("h_vmulps(") || s.contains("h_vdivps(")
            || s.contains("h_vsqrtps(") || s.contains("h_fma_ps(") || s.contains("h_vaddpd(") || s.contains("h_vsubpd(")
            || s.contains("h_vmulpd(") || s.contains("h_vdivpd(") || s.contains("h_vsqrtpd(") || s.contains("h_fma_pd(")
            || s.contains("h_vaddss(") || s.contains("h_vsubss(") || s.contains("h_vmulss(") || s.contains("h_vdivss(")
            || s.contains("h_vsqrtss(") || s.contains("h_fma_ss(") || s.contains("h_vaddsd(") || s.contains("h_vsubsd(")
            || s.contains("h_vmulsd(") || s.contains("h_vdivsd(") || s.contains("h_vsqrtsd(") || s.contains("h_fma_sd(")
    });
    let clone_fp = pads.is_empty() && entries.is_empty() && has_backedge && has_fp_op && n <= 800;

    if self_fc {
        // Emit direct C-argument companion `u64 fc_<rva>(u64 r1, u64 r2, u64 r4, u64 r8, u64 r9)` (Part B.3).
        // Wrapper `void f_<rva>(Cpu *c)` remains for indirect calls and `rt_table`.
        let rva = f.begin_va - ctx.image_base;
        let mut fc_decls = String::from("u64 ");
        let mut first = true;
        for reg in 0..16u16 {
            if (used.g & (1 << reg) != 0 || reg == 0) && !matches!(reg, 1 | 2 | 4 | 8 | 9) {
                if !first { fc_decls.push(','); }
                first = false;
                let _ = write!(fc_decls, "r{reg}=0");
            }
        }
        if first { fc_decls.clear(); } else { fc_decls.push_str("; "); }
        let mut fc_body = String::new();
        let mut expect = f.begin_va;
        for (k, i) in f.ins.iter().enumerate() {
            if i.ip() != expect {
                fc_body.push_str("return r0;\n");
            }
            expect = i.next_ip();
            if labels.contains(&i.ip()) {
                let _ = writeln!(fc_body, "L_{:x}:;", i.ip());
            }
            let stmt = &stmts[k];
            if i.mnemonic() == Mnemonic::Ret {
                fc_body.push_str("return r0;\n");
            } else if let Some(t) = is_fast_call_site[k] {
                let _ = writeln!(fc_body, "r0 = fc_{:x}(r1, r2, r4 - 8, r8, r9);", t - ctx.image_base);
            } else {
                fc_body.push_str(stmt);
            }
        }
        fc_body.push_str("return r0;\n");
        let fc_attr = if noinline_fn { "__attribute__((noinline)) " } else { "" };
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{fc_attr}u64 fc_{rva:x}(u64 r1, u64 r2, u64 r4, u64 r8, u64 r9) {{ {fc_decls}Fl F = {{0}}; (void)F; (void)r1; (void)r2; (void)r4; (void)r8; (void)r9;\n{fc_body}}}"
        );
        let _ = writeln!(
            out,
            "{fn_attr}void f_{rva:x}(Cpu *c) {{ c->r[0] = fc_{rva:x}(c->r[1], c->r[2], c->r[4], c->r[8], c->r[9]); c->r[4] += 8; }}"
        );
        return (out, errs);
    }

    let emit_body = |afp_only: Option<bool>| -> String {
        let mut out = String::new();
        let mut expect = f.begin_va;
        let mut k = 0usize;
        while k < n {
            let i = &f.ins[k];
            if i.ip() != expect {
                let prev_spill = if k > 0 { dirty_out[k - 1] } else { RegSet::EMPTY };
                out.push_str(&fall_on(ctx, expect, "fell into a merged part", prev_spill));
            }
            expect = i.next_ip();
            if labels.contains(&i.ip()) {
                let _ = writeln!(out, "L_{:x}:;", i.ip());
            }
            if !is_marked[k] && pads.is_empty() {
                let mut kinds = Vec::new();
                let mut e = k;
                while e < n {
                    if e > k && (labels.contains(&f.ins[e].ip()) || f.ins[e].ip() != f.ins[e - 1].next_ip()) {
                        break;
                    }
                    if is_marked[e] || is_call[e] || has_exit[e] || has_de[e] {
                        break;
                    }
                    if let Some(cl) = classify_fp_stmt(&stmts[e], reads[e], writes[e]) {
                        kinds.push(cl);
                        e += 1;
                        if e < n && (succs[e - 1].len() != 1 || succs[e - 1][0] != e) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if e > k {
                    if let Some(block) = try_emit_fp_block(
                        &stmts[k..e],
                        &kinds,
                        &reads[k..e],
                        &writes[k..e],
                        live_after_call[e - 1],
                        afp_only,
                    ) {
                        out.push_str(&block);
                        expect = f.ins[e - 1].next_ip();
                        k = e;
                        continue;
                    }
                }
            }
            if is_marked[k] {
                let _ = writeln!(
                    out,
                    "{}; c->rip = (u64)H({:#x}ull); __asm__ volatile(\"\" ::: \"memory\");",
                    format_spill(spill_mark[k]),
                    i.ip()
                );
            }
            let mut stmt = stmts[k].clone();
            if is_call[k] {
                if let Some(t) = is_fast_call_site[k] {
                    let needed = live_after_call[k].inter(call_summary[k].mod_regs);
                    let lhs = if (needed.g & 1) != 0 { "r0 = " } else { "(void)" };
                    stmt = format!("{lhs}fc_{:x}(r1, r2, r4 - 8, r8, r9);\n", t - ctx.image_base);
                } else {
                    stmt = stmt.replace("/*FC_CALL:", "/*");
                    if let Some(pos) = stmt.find("/*0x") {
                        if let Some(end) = stmt[pos..].find("*/") {
                            stmt.replace_range(pos..pos + end + 2, "");
                        }
                    }
                    stmt = stmt.replace("/*SP_CALL*/", &format_spill(spill_pre[k]));
                    stmt = stmt.replace("/*RL_CALL*/", &format_reload(live_after_call[k].inter(call_summary[k].mod_regs)));
                }
            }
            if stmt.contains("/*SP_EXIT*/") {
                stmt = stmt.replace("/*SP_EXIT*/", &format_spill(spill_exit[k]));
            }
            if has_de[k] {
                stmt = stmt.replace("/*SP_DE*/", &format_spill(spill_de[k]));
            }
            let is_sc_fp = stmt.contains("h_vaddss(") || stmt.contains("h_vsubss(") || stmt.contains("h_vmulss(")
                || stmt.contains("h_vdivss(") || stmt.contains("h_vsqrtss(") || stmt.contains("h_fma_ss(")
                || stmt.contains("h_vaddsd(") || stmt.contains("h_vsubsd(") || stmt.contains("h_vmulsd(")
                || stmt.contains("h_vdivsd(") || stmt.contains("h_vsqrtsd(") || stmt.contains("h_fma_sd(");
            let stmt = if !is_marked[k] && pads.is_empty() && is_sc_fp {
                match afp_only {
                    Some(true) => rewrite_to_afp(&stmt),
                    Some(false) => stmt,
                    None => format!("if (__builtin_expect(_afp_, 1)) {{ {} }} else {{ {} }}\n", rewrite_to_afp(&stmt), stmt),
                }
            } else {
                stmt
            };
            out.push_str(&stmt);
            k += 1;
        }
        let end_spill = if n > 0 { dirty_out[n - 1] } else { RegSet::EMPTY };
        let tail = fall_on(ctx, expect, "fell off end of function", end_spill);
        if l.jt.is_empty() {
            let _ = writeln!(out, "{tail} }}");
        } else {
            let mut sw = format!("{tail}\nJT:; switch (jt - (u64)IMG + IMAGE_BASE) {{ ");
            for t in &l.jt {
                let _ = write!(sw, "case {t:#x}ull: goto L_{t:x}; ");
            }
            let _ = writeln!(sw, "default: {{ {}; rt_dispatch(c, jt); return; }} }}\n}}", format_spill(spill_jt));
            out.push_str(&sw);
        }
        out
    };

    if clone_fp {
        let nm = name(f.begin_va, ctx.image_base);
        let afp_fn = promote_vec_locals(&format!("static __attribute__((noinline)) void {nm}_afp(Cpu *c) {{ {prologue};\n{}\n", emit_body(Some(true))));
        let sw_fn = promote_vec_locals(&format!("static __attribute__((noinline)) void {nm}_sw(Cpu *c) {{ {prologue};\n{}\n", emit_body(Some(false))));
        let mut out = String::new();
        out.push_str(&afp_fn);
        out.push_str(&sw_fn);
        let _ = writeln!(out, "{fn_attr}void {nm}(Cpu *c) {{ if (__builtin_expect(rt_has_afp, 1)) {nm}_afp(c); else {nm}_sw(c); }}");
        return (out, errs);
    }

    let mut out = String::new();
    let mut body_at = 0;
    if pads.is_empty() {
        let _ = writeln!(out, "{fn_attr}void {}(Cpu *c) {{ {prologue};", name(f.begin_va, ctx.image_base));
        body_at = out.len();
    } else {
        let _ = writeln!(
            out,
            "static void fb_{:x}(Cpu *c, int resume) {{ {prologue};\nif (resume) switch (rt_resume_va - (u64)IMG + IMAGE_BASE) {{",
            f.begin_va - ctx.image_base
        );
        for p in &resume_points {
            let _ = writeln!(out, "case {p:#x}ull: goto L_{p:x};");
        }
        out.push_str("default: rt_trap(\"resume at an address this function has no entry for (continuing after a fault needs landing pads in the function)\"); }\n");
    }
    out.push_str(&emit_body(None));
    let afp_decl = if out.contains("_afp_") { "const int _afp_ = rt_has_afp; (void)_afp_; " } else { "" };
    if !afp_decl.is_empty() {
        let insert_at = if pads.is_empty() { body_at } else { out.find("if (resume)").unwrap_or(0) };
        out.insert_str(insert_at, afp_decl);
        if pads.is_empty() {
            body_at += afp_decl.len();
        }
    }
    if !entries.is_empty() {
        // The same body for each inner entry, entered at its label (the prologue loads every register live at any
        // entry; nothing of the body before the label has run, as for the guest).
        let body = out[body_at..].to_string();
        for &e in &entries {
            if ipset.contains(&e) {
                let _ = write!(out, "{fn_attr}void {}(Cpu *c) {{ {prologue}; {afp_decl}\ngoto L_{e:x};\n{body}", name(e, ctx.image_base));
            } else {
                let _ = writeln!(
                    out,
                    "void {}(Cpu *c) {{ (void)c; rt_trap(\"entry {:#x} is inside an instruction of {:#x}\"); }}",
                    name(e, ctx.image_base),
                    e - ctx.image_base,
                    f.begin_va - ctx.image_base
                );
            }
        }
    }
    if !pads.is_empty() {
        for &e in &f.entries {
            let _ = writeln!(
                out,
                "void {}(Cpu *c) {{ (void)c; rt_trap(\"entry {:#x} into {:#x}, a function with landing pads\"); }}",
                name(e, ctx.image_base),
                e - ctx.image_base,
                f.begin_va - ctx.image_base
            );
        }
        let (n, rva) = (name(f.begin_va, ctx.image_base), f.begin_va - ctx.image_base);
        let _ = writeln!(
            out,
            "__attribute__((noinline)) void {n}(Cpu *c) {{ RtFrame fr; rt_frame_enter(&fr, c); if (_setjmp(fr.jb)) {{ if (rt_resume_call) rt_resume_enter(c); fb_{rva:x}(c, 1); }} else fb_{rva:x}(c, 0); rt_frame_leave(&fr); }}"
        );
    }
    out.push_str(&pad_defs(ctx, f));
    (out, errs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;
    use iced_x86::{BlockEncoderOptions, Decoder, DecoderOptions};

    fn made(at: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<Instruction> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a);
        let bytes = a.assemble(at).unwrap();
        Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect()
    }

    /// A caller writes `fc_<rva>(..)` from the callee's summary alone, so every summary that asks for one must get one.
    #[test]
    fn a_direct_call_is_only_written_where_the_callee_has_that_form() {
        const BASE: u64 = 0x1_4000_0000;
        let [other, cond, over_cond, clobber, keeps, over_keeps] = [1, 2, 3, 4, 5, 6].map(|n| BASE + n * 0x1000);
        let code = [
            (other, made(other, |a| {
                a.mov(eax, 1).unwrap();
                a.ret().unwrap();
            })),
            // A conditional tail call.
            (cond, made(cond, |a| {
                a.mov(eax, ecx).unwrap();
                a.test(ecx, ecx).unwrap();
                a.je(other).unwrap();
                a.ret().unwrap();
            })),
            (over_cond, made(over_cond, |a| {
                a.call(cond).unwrap();
                a.add(eax, 2).unwrap();
                a.ret().unwrap();
            })),
            (clobber, made(clobber, |a| {
                a.mov(r8d, ecx).unwrap();
                a.mov(eax, r8d).unwrap();
                a.ret().unwrap();
            })),
            // Reads `r8` after a callee that changes it, so this call cannot be a direct one.
            (keeps, made(keeps, |a| {
                a.mov(r8d, 5).unwrap();
                a.call(clobber).unwrap();
                a.add(eax, r8d).unwrap();
                a.ret().unwrap();
            })),
            (over_keeps, made(over_keeps, |a| {
                a.call(keeps).unwrap();
                a.add(eax, 3).unwrap();
                a.ret().unwrap();
            })),
        ];
        let is_func = |va: u64| code.iter().any(|(at, _)| *at == va);
        let fins: Vec<FuncIn> = code
            .iter()
            .map(|(at, ins)| FuncIn {
                begin_va: *at,
                end_va: ins.last().unwrap().next_ip(),
                ins,
                tables: Default::default(),
                extra: vec![],
                landing_pads: vec![],
                entries: vec![],
            })
            .collect();
        let mut summaries = compute_summaries(&fins, &is_func);
        let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
        settle_fast_calls(&ctx, &fins, &mut summaries);
        let direct: Vec<bool> = fins.iter().map(|f| summaries[&f.begin_va].direct()).collect();
        assert_eq!(direct, [true, false, false, true, false, false]);
        let ctx = Ctx { summaries: Some(&summaries), ..ctx };
        let c = lift_part(&ctx, &fins).c;
        for f in &fins {
            let rva = f.begin_va - BASE;
            if c.contains(&format!("= fc_{rva:x}(")) || c.contains(&format!("(void)fc_{rva:x}(")) {
                assert!(c.contains(&format!("u64 fc_{rva:x}(u64 r1,")), "{c}");
            }
        }
    }

    #[test]
    fn an_inner_entry_is_the_body_entered_at_its_label() {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        let mut tail = a.create_label();
        a.mov(eax, 1).unwrap();
        a.set_label(&mut tail).unwrap();
        a.add(eax, 2).unwrap();
        a.ret().unwrap();
        let r = a.assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let entry = r.label_ip(&tail).unwrap();
        let bytes = r.inner.code_buffer;
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect();
        let is_func = move |va: u64| va == at || va == entry;
        let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: BTreeMap::new(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![entry],
        };
        let c = lift_function(&ctx, &f).unwrap();
        assert!(c.contains(&format!("void f_{:x}(Cpu *c) {{", at - BASE)), "{c}");
        assert!(c.contains(&format!("void f_{:x}(Cpu *c) {{", entry - BASE)), "{c}");
        assert!(c.contains(&format!("goto L_{entry:x};")), "{c}");
        // The label in both bodies.
        assert_eq!(c.matches(&format!("L_{entry:x}:;")).count(), 2, "{c}");
        // An entry that is no instruction start still gets its function, one that traps.
        let f = FuncIn { entries: vec![entry + 1], ..f };
        let c = lift_function(&ctx, &f).unwrap();
        assert!(c.contains(&format!("void f_{:x}(Cpu *c) {{ (void)c; rt_trap(", entry + 1 - BASE)), "{c}");
    }

    #[test]
    fn a_descriptor_table_store_tells_its_slot_and_no_other_store_does() {
        const BASE: u64 = 0x1_4000_0000;
        let lifted = |mask: i32, stored: iced_x86::code_asm::AsmRegisterYmm| {
            let mut a = CodeAssembler::new(64).unwrap();
            a.and(r9d, mask).unwrap();
            a.vmovups(ymm0, ymmword_ptr(rax)).unwrap();
            a.vmovups(ymmword_ptr(r9 + rsi), stored).unwrap();
            a.ret().unwrap();
            let bytes = a.assemble(BASE).unwrap();
            let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, BASE, DecoderOptions::NONE).iter().collect();
            let is_func = |va: u64| va == BASE;
            let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
            let f = FuncIn { begin_va: BASE, end_va: BASE + bytes.len() as u64, ins: &ins, tables: BTreeMap::new(), extra: vec![], landing_pads: vec![], entries: vec![] };
            lift_part(&ctx, &[f]).c
        };
        let c = lifted(0x7fe0, ymm0);
        let body = &c[c.find("void f_0(Cpu *c) {").unwrap()..];
        assert_eq!(body.matches(TOLD_MARK).count(), 1, "{body}");
        assert!(body.find("+ 16, xh0)").unwrap() < body.find(TOLD_MARK).unwrap(), "the mark follows the store: {body}");
        assert!(!lifted(0x7fc0, ymm0).contains(TOLD_MARK));
        assert!(!lifted(0x7fe0, ymm1).contains(TOLD_MARK));
    }

    #[test]
    fn falling_off_the_end_tail_calls_a_function_there_and_traps_otherwise() {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        let bytes = a.assemble(at).unwrap();
        let next = at + bytes.len() as u64;
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect();
        let f = FuncIn { begin_va: at, end_va: next, ins: &ins, tables: BTreeMap::new(), extra: vec![], landing_pads: vec![], entries: vec![] };
        let with = move |va: u64| va == at || va == next;
        let ctx = Ctx { image_base: BASE, is_func: &with, is_ro_data: None, summaries: None };
        let c = lift_function(&ctx, &f).unwrap();
        assert!(c.contains(&format!("f_{:x}(c); return; }}", next - BASE)), "{c}");
        assert!(fall_offs(&ctx, &f).is_empty());
        let without = move |va: u64| va == at;
        let ctx = Ctx { image_base: BASE, is_func: &without, is_ro_data: None, summaries: None };
        assert!(lift_function(&ctx, &f).unwrap().contains("rt_trap(\"fell off end of function\")"));
        assert_eq!(fall_offs(&ctx, &f), vec![next]);
    }

    #[test]
    fn a_dispatch_through_a_table_of_addresses_goes_to_the_function_switch() {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        let (mut dispatch, mut h0, mut h1) = (a.create_label(), a.create_label(), a.create_label());
        a.set_label(&mut dispatch).unwrap();
        a.movzx(ebx, byte_ptr(rsi)).unwrap();
        a.jmp(qword_ptr(r12 + rbx * 8)).unwrap();
        a.set_label(&mut h0).unwrap();
        a.jmp(dispatch).unwrap();
        a.set_label(&mut h1).unwrap();
        a.ret().unwrap();
        let r = a.assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let (h0, h1) = (r.label_ip(&h0).unwrap(), r.label_ip(&h1).unwrap());
        let bytes = r.inner.code_buffer;
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect();
        let jmp = ins[1].ip();
        let is_func = move |va: u64| va == at;
        let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: BTreeMap::from([(jmp, vec![h0, h1, BASE + 0x9000])]),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        };
        let c = lift_function(&ctx, &f).unwrap();
        assert!(c.contains("u64 jt = 0;"), "{c}");
        assert!(c.contains("goto JT;"), "{c}");
        assert!(c.contains(&format!("JT:; switch (jt - (u64)IMG + IMAGE_BASE) {{ case {h0:#x}ull: goto L_{h0:x}; case {h1:#x}ull: goto L_{h1:x}; default:")), "{c}");
    }

    fn lifted(build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> String {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a).unwrap();
        let bytes = a.assemble(at).unwrap();
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect();
        let is_func = move |va: u64| va == at;
        let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: BTreeMap::new(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        };
        lift_function(&ctx, &f).unwrap()
    }

    #[test]
    fn a_stack_slot_a_loop_spins_on_is_read_as_shared() {
        // rva 0x9dd0da: the workers' counter, handed out by address, on the waiter's stack.
        let c = lifted(|a| {
            let mut spin = a.create_label();
            a.mov(dword_ptr(rsp + 0x48), 0)?;
            a.set_label(&mut spin)?;
            a.mov(eax, dword_ptr(rsp + 0x48))?;
            a.cmp(eax, 8)?;
            a.jne(spin)?;
            a.mov(ecx, dword_ptr(rsp + 0x50))?;
            a.ret()
        });
        assert!(c.contains("r0 = (u32)((u64)sld32((u8*)(r4 + (u64)(s64)72ll)));"), "{c}");
        // Outside the loop, and in one that writes the slot or calls, the stack stays plain.
        assert!(c.contains("ld32((u8*)(r4 + (u64)(s64)80ll))") && !c.contains("sld32((u8*)(r4 + (u64)(s64)80ll))"), "{c}");
        let c = lifted(|a| {
            let mut again = a.create_label();
            a.set_label(&mut again)?;
            a.mov(eax, dword_ptr(rsp + 0x48))?;
            a.inc(dword_ptr(rsp + 0x48))?;
            a.cmp(eax, 8)?;
            a.jne(again)?;
            a.ret()
        });
        assert!(!c.contains("sld32"), "{c}");
        let c = lifted(|a| {
            let (mut again, mut callee) = (a.create_label(), a.create_label());
            a.set_label(&mut again)?;
            a.call(callee)?;
            a.mov(eax, dword_ptr(rsp + 0x48))?;
            a.cmp(eax, 8)?;
            a.jne(again)?;
            a.set_label(&mut callee)?;
            a.ret()
        });
        assert!(!c.contains("sld32"), "{c}");
        // A search: the loop counts (its own state changes), its reads are its business.
        let c = lifted(|a| {
            let mut again = a.create_label();
            a.set_label(&mut again)?;
            a.mov(rdx, qword_ptr(rsp + 0x28))?;
            a.cmp(dword_ptr(rdx + rcx * 4), eax)?;
            a.inc(rcx)?;
            a.cmp(rcx, qword_ptr(rsp + 0x40))?;
            a.jb(again)?;
            a.ret()
        });
        assert!(!c.contains("sld64((u8*)(r4"), "{c}");
        // `pause` is a compiler barrier.
        let c = lifted(|a| {
            a.pause()?;
            a.ret()
        });
        assert!(c.contains("__asm__ volatile(\"yield\" ::: \"memory\");"), "{c}");
    }

    #[test]
    fn read_only_rip_loads_omit_tso_while_writable_and_iat_keep_it() {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        let (mut ro_lbl, mut rw_lbl) = (a.create_label(), a.create_label());
        a.mov(eax, dword_ptr(ro_lbl)).unwrap();
        a.mov(ecx, dword_ptr(rw_lbl)).unwrap();
        a.ret().unwrap();
        a.set_label(&mut ro_lbl).unwrap();
        a.dd(&[0x1111_1111]).unwrap();
        a.set_label(&mut rw_lbl).unwrap();
        a.dd(&[0x2222_2222]).unwrap();
        let r = a
            .assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
            .unwrap();
        let ro_target = r.label_ip(&ro_lbl).unwrap();
        let bytes = r.inner.code_buffer;
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE)
            .iter()
            .take(3)
            .collect();
        let is_func = move |va: u64| va == at;
        let is_ro = move |va: u64| va == ro_target;
        let ctx = Ctx {
            image_base: BASE,
            is_func: &is_func,
            is_ro_data: Some(&is_ro),
            summaries: None,
        };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: BTreeMap::new(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        };
        let c = lift_function(&ctx, &f).unwrap();
        assert!(c.contains("ld32(H("), "read-only RIP load should omit sld32: {c}");
        assert_eq!(c.matches("sld32(H(").count(), 1, "writable/IAT RIP load should keep sld32: {c}");
    }

    #[test]
    fn liveness_pruned_spill_omits_untouched_and_dead_volatiles_but_preserves_callee_saved_for_seh() {
        // Untouched GPRs (r12..r15) and all XMMs/XHs are never loaded or spilled;
        // dead Win64 volatile registers (r10, r11, rcx, rdx) are omitted from post-call reload
        // and r10/r11 are omitted from pre-indirect-call spill;
        // modified callee-saved rbx (r3) IS spilled before the potentially-unwinding call.
        let c = lifted(|a| {
            a.push(rbx)?;
            a.sub(rsp, 0x20)?;
            a.mov(rbx, rcx)?;
            a.mov(r10, qword_ptr(rcx))?;
            a.mov(rdx, 7u64)?;
            a.call(qword_ptr(r10 + 0x40))?;
            a.add(eax, dword_ptr(rbx + 8))?;
            a.add(rsp, 0x20)?;
            a.pop(rbx)?;
            a.ret()
        });
        // Untouched registers (r12..r15, x0..x15, xh0..xh15) never appear anywhere.
        for reg in ["r12", "r13", "r14", "r15", "x0", "x6", "xh0"] {
            assert!(!c.contains(reg), "untouched {reg} must not be loaded or spilled: {c}");
        }
        // Locate the indirect call block: `rt_dispatch(c, t);`
        let (before_call, after_call) = c
            .split_once("rt_dispatch(c, t);")
            .expect("expected indirect rt_dispatch call");
        // Pre-call spill keeps modified callee-saved r3 (rbx) + rsp (r4) + args (r2),
        // and omits dead Win64 volatile scratch r10.
        assert!(before_call.contains("c->r[3]=r3;"), "modified callee-saved rbx must be spilled before call: {c}");
        assert!(before_call.contains("c->r[4]=r4;"), "rsp must be spilled before call: {c}");
        assert!(!before_call.contains("c->r[10]=r10;"), "dead volatile scratch r10 should not be spilled before indirect call: {c}");
        // Post-call reload reloads live r0, r3, r4 and omits dead volatiles r1, r2, r10.
        let (post_reload, _) = after_call.split_once(";\n").expect("expected post-call reload");
        assert!(post_reload.contains("r0=c->r[0];"), "live return value r0 must be reloaded: {post_reload}");
        assert!(post_reload.contains("r3=c->r[3];"), "live r3 must be reloaded: {post_reload}");
        assert!(post_reload.contains("r4=c->r[4];"), "live r4 must be reloaded: {post_reload}");
        assert!(!post_reload.contains("r1=c->r[1]"), "dead volatile r1 must not be reloaded: {post_reload}");
        assert!(!post_reload.contains("r2=c->r[2]"), "dead volatile r2 must not be reloaded: {post_reload}");
        assert!(!post_reload.contains("r10=c->r[10]"), "dead volatile r10 must not be reloaded: {post_reload}");
    }

    #[test]
    fn landing_pad_function_spills_modified_regs_at_fault_and_leaves_untouched_in_cpu() {
        const BASE: u64 = 0x1_4000_0000;
        let at = BASE + 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        let mut pad = a.create_label();
        a.mov(eax, 100).unwrap();
        a.xor(edx, edx).unwrap();
        a.div(ecx).unwrap();
        a.ret().unwrap();
        a.set_label(&mut pad).unwrap();
        a.mov(eax, 777).unwrap();
        a.ret().unwrap();
        let r = a
            .assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
            .unwrap();
        let pad_ip = r.label_ip(&pad).unwrap();
        let bytes = r.inner.code_buffer;
        let ins: Vec<Instruction> = Decoder::with_ip(64, &bytes, at, DecoderOptions::NONE).iter().collect();
        let is_func = move |va: u64| va == at;
        let ctx = Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None };
        let f = FuncIn {
            begin_va: at,
            end_va: at + bytes.len() as u64,
            ins: &ins,
            tables: BTreeMap::new(),
            extra: vec![],
            landing_pads: vec![pad_ip],
            entries: vec![],
        };
        let c = lift_function(&ctx, &f).unwrap();
        // Untouched registers (r12..r15, xmm*) are untouched in Cpu *c.
        assert!(!c.contains("r12") && !c.contains("x0"), "untouched regs should not be touched: {c}");
        // At `div ecx` (a marked instruction and RT_DE), modified r0 and r2 are spilled before c->rip and rt_de.
        assert!(c.contains("c->r[0]=r0;") && c.contains("c->r[2]=r2;"), "modified regs must spill before div fault: {c}");
        assert!(c.contains("rt_de(c,"), "div must call rt_de with pruned spill: {c}");
        assert!(!c.contains("RT_DE("), "div must not invoke unpruned RT_DE macro: {c}");
        // Prologue must load r0, r1, r2, r4 because `div ecx` is a resume point for EXCEPTION_CONTINUE_EXECUTION.
        let prologue_line = c.lines().next().unwrap();
        for need in ["r0=c->r[0]", "r1=c->r[1]", "r2=c->r[2]", "r4=c->r[4]"] {
            assert!(prologue_line.contains(need), "resume-point live reg {need} must load in prologue: {prologue_line}");
        }
    }

    #[test]
    fn rbp_frame_locals_omit_tso_while_heap_rbp_keeps_tso() {
        let frame_fn = lifted(|a| {
            a.push(rbp)?;
            a.mov(rbp, rsp)?;
            a.sub(rsp, 0x20)?;
            a.mov(dword_ptr(rbp - 8), ecx)?;
            a.mov(eax, dword_ptr(rbp - 8))?;
            a.add(rsp, 0x20)?;
            a.pop(rbp)?;
            a.ret()
        });
        assert!(!frame_fn.contains("sld32") && !frame_fn.contains("sst32"), "rbp-frame locals should stay plain: {frame_fn}");

        let heap_rbp_fn = lifted(|a| {
            a.push(rbp)?;
            a.mov(rbp, rcx)?;
            a.mov(eax, dword_ptr(rbp + 8))?;
            a.pop(rbp)?;
            a.ret()
        });
        assert!(heap_rbp_fn.contains("sld32("), "non-frame heap rbp load must keep sld32: {heap_rbp_fn}");
    }

    #[test]
    fn fast_call_skips_ret_stub_that_preserves_rax() {
        let mut a = CodeAssembler::new(64).unwrap();
        a.ret().unwrap();
        let code = a.assemble(0x1_4000_1000).unwrap();
        let mut d = Decoder::with_ip(64, &code, 0x1_4000_1000, DecoderOptions::NONE);
        let ins: Vec<_> = d.iter().collect();
        let f = FuncIn {
            begin_va: 0x1_4000_1000,
            end_va: 0x1_4000_1000 + code.len() as u64,
            ins: &ins,
            tables: std::collections::BTreeMap::new(),
            landing_pads: vec![],
            entries: vec![],
            extra: vec![],
        };
        let summaries = compute_summaries(&[f], &|_| false);
        assert!(!summaries[&0x1_4000_1000].fast_call, "ret-only stub must not become fast_call (would clobber RAX with 0)");
    }
}
