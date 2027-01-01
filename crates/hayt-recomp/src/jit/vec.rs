//! The packed vector instructions of the run-time translator: SSE to AVX2, FMA, F16C, AES and carry-less multiply.
//!
//! The low half of a guest register lives in a host register, the high half of a ymm in the runtime's `Cpu`. NEON is
//! 128 bits wide, so a 256-bit instruction is its 128-bit form twice; the few that cross the halves are done by hand.
//! Most shuffles with a constant pattern are one table lookup.

use super::*;

/// Signature of what [`Emitter::lanes`] calls per half: the half and the registers with the operands' halves. It
/// leaves the result in v1 and may use v4 to v7, x4 to x9 and x17.
type Half<'a> = &'a mut dyn FnMut(&mut Emitter, u32, [u32; 3]) -> R;

/// A table index that gives zero.
const ZERO: u8 = 0xff;

fn vnum(r: Register) -> R<u32> {
    if (r.is_xmm() || r.is_ymm()) && r.number() < 16 { Ok(r.number() as u32) } else { Err(No) }
}

/// Instructions that are one NEON instruction on two operands; `true` when it takes them the other way round.
fn direct(n: &str) -> Option<(u32, bool)> {
    let size = |s: &str| "bwdq".find(s).map(|k| k as u32);
    let sized = |prefix: &str, max: u32| n.strip_prefix(prefix).and_then(size).filter(|&s| s <= max);
    for (prefix, u, opcode, max) in [
        ("padd", 0, 0x10, 3),
        ("psub", 1, 0x10, 3),
        ("padds", 0, 0x01, 1),
        ("paddus", 1, 0x01, 1),
        ("psubs", 0, 0x05, 1),
        ("psubus", 1, 0x05, 1),
        ("pavg", 1, 0x02, 1),
        ("pmins", 0, 0x0d, 2),
        ("pminu", 1, 0x0d, 2),
        ("pmaxs", 0, 0x0c, 2),
        ("pmaxu", 1, 0x0c, 2),
        ("pcmpeq", 1, 0x11, 3),
        ("pcmpgt", 0, 0x06, 3),
        ("phadd", 0, 0x17, 2),
    ] {
        if let Some(s) = sized(prefix, max) {
            return Some((same3(u, s, opcode), false));
        }
    }
    Some(match n {
        "pmullw" => (same3(0, 1, 0x13), false),
        "pmulld" => (same3(0, 2, 0x13), false),
        "pxor" | "xorps" | "xorpd" => (V_EOR, false),
        "pand" | "andps" | "andpd" => (V_AND, false),
        "por" | "orps" | "orpd" => (V_ORR, false),
        "pandn" | "andnps" | "andnpd" => (V_BIC, true),
        "punpcklbw" => (zip(0, false), false),
        "punpcklwd" => (zip(1, false), false),
        "punpckldq" | "unpcklps" => (zip(2, false), false),
        "punpcklqdq" | "unpcklpd" | "movlhps" => (zip(3, false), false),
        "punpckhbw" => (zip(0, true), false),
        "punpckhwd" => (zip(1, true), false),
        "punpckhdq" | "unpckhps" => (zip(2, true), false),
        "punpckhqdq" | "unpckhpd" => (zip(3, true), false),
        "movhlps" => (zip(3, true), true),
        _ => return None,
    })
}

/// The bytes a shuffle with an immediate takes from its two operands (0..16 and 16..32), for the given half. The
/// operands are those the instruction names, in order.
fn pattern(n: &str, imm: u32, h: u32) -> Option<[u8; 16]> {
    let lanes = |size: usize, pick: &dyn Fn(usize) -> Option<usize>| {
        std::array::from_fn(|b| pick(b / size).map_or(ZERO, |k| (k * size + b % size) as u8))
    };
    // The two-lane forms take the next two bits for the upper half, the blends the next lanes'.
    let (two, four) = (imm >> (2 * h) & 3, imm >> (4 * h) & 15);
    let two_bits = |k: usize| (imm >> (2 * k) & 3) as usize;
    let one = |k: usize| (two >> k & 1) as usize;
    Some(match n {
        "pshufd" | "permilps" => lanes(4, &|k| Some(two_bits(k))),
        "pshuflw" => lanes(2, &|k| Some(if k < 4 { two_bits(k) } else { k })),
        "pshufhw" => lanes(2, &|k| Some(if k < 4 { k } else { 4 + two_bits(k - 4) })),
        "shufps" => lanes(4, &|k| Some(two_bits(k) + if k < 2 { 0 } else { 4 })),
        "shufpd" => lanes(8, &|k| Some(one(k) + 2 * k)),
        "permilpd" => lanes(8, &|k| Some(one(k))),
        "blendps" | "pblendd" => lanes(4, &|k| Some(k + if four >> k & 1 != 0 { 4 } else { 0 })),
        "blendpd" => lanes(8, &|k| Some(k + 2 * one(k))),
        "pblendw" => lanes(2, &|k| Some(k + if imm >> k & 1 != 0 { 8 } else { 0 })),
        // The second operand is the low part.
        "palignr" => std::array::from_fn(|b| match b + imm as usize {
            k @ 0..16 => k as u8 + 16,
            k @ 16..32 => k as u8 - 16,
            _ => ZERO,
        }),
        "insertps" => lanes(4, &|k| {
            (imm >> k & 1 == 0).then_some(if k == (imm >> 4 & 3) as usize { 4 + (imm >> 6 & 3) as usize } else { k })
        }),
        "pslldq" => std::array::from_fn(|b| (b as u32).checked_sub(imm).map_or(ZERO, |k| k as u8)),
        "psrldq" => std::array::from_fn(|b| if b as u32 + imm < 16 { b as u8 + imm as u8 } else { ZERO }),
        "movddup" => lanes(8, &|_| Some(0)),
        "movsldup" => lanes(4, &|k| Some(k & !1)),
        "movshdup" => lanes(4, &|k| Some(k | 1)),
        _ => return None,
    })
}

impl Emitter {
    // ---- halves ----

    /// Half `h` of operand `n`, in its own register or in v`tmp`. A memory operand's address is in x16.
    fn half(&mut self, i: &Instruction, n: u32, h: u32, tmp: u32, shared: bool) -> R<u32> {
        match i.op_kind(n) {
            OpKind::Register => {
                let r = vnum(i.op_register(n))?;
                if h == 0 {
                    return Ok(V0 + r);
                }
                self.a.ldr_v(4, tmp, CPU, CPU_XH + 16 * r);
            }
            OpKind::Memory => {
                self.a.ldr_v(4, tmp, ADDR, 16 * h);
                if shared {
                    self.a.dmb_ishld();
                }
            }
            _ => return Err(No),
        }
        Ok(tmp)
    }

    fn set_half(&mut self, r: Register, h: u32, s: u32) -> R {
        let r = vnum(r)?;
        if h == 0 {
            self.a.v_mov(V0 + r, s);
        } else {
            self.a.str_v(4, s, CPU, CPU_XH + 16 * r);
        }
        Ok(())
    }

    /// What a VEX instruction with a 128-bit result does to the rest of the register; the older forms leave it.
    fn close(&mut self, i: &Instruction) -> R {
        let r = i.op0_register();
        if i.encoding() == EncodingKind::VEX && r.is_xmm() {
            self.clear_high(vnum(r)?);
        }
        Ok(())
    }

    /// Operand 0 = `f` of the operands `srcs`, half by half.
    fn lanes(&mut self, i: &Instruction, srcs: &[u32], f: Half) -> R {
        let shared = match srcs.iter().any(|&n| i.op_kind(n) == OpKind::Memory) {
            true => self.address(i, true)?,
            false => false,
        };
        let r = i.op0_register();
        for h in 0..=u32::from(r.is_ymm()) {
            let mut s = [0; 3];
            for (k, &n) in srcs.iter().enumerate() {
                s[k] = self.half(i, n, h, [0, 2, 3][k], shared)?;
            }
            f(self, h, s)?;
            self.set_half(r, h, 1)?;
        }
        self.close(i)
    }

    /// Operand 0's low lane = `f` of the operands' low lanes, over the other lanes of operand `keep`.
    fn low_lane(&mut self, i: &Instruction, dbl: bool, keep: u32, srcs: &[u32], f: Half) -> R {
        let mut s = [0; 3];
        for (k, &n) in srcs.iter().enumerate() {
            s[k] = self.low(i, n, [0, 2, 3][k], if dbl { 8 } else { 4 })?;
        }
        f(self, 0, s)?;
        self.merge_low(i, dbl, keep)?;
        self.close(i)
    }

    /// An xmm operand, or `size` bytes of memory in v`tmp`.
    fn low(&mut self, i: &Instruction, n: u32, tmp: u32, size: u32) -> R<u32> {
        if i.op_kind(n) == OpKind::Register {
            return Ok(V0 + vnum(i.op_register(n))?);
        }
        let shared = self.address(i, true)?;
        self.a.ldr_v(log2(size), tmp, ADDR, 0);
        if shared {
            self.a.dmb_ishld();
        }
        Ok(tmp)
    }

    /// Operand `n`, all of a memory operand or the low half of a register, always in v0.
    fn take(&mut self, i: &Instruction, n: u32) -> R {
        let size = if i.op_kind(n) == OpKind::Memory { i.memory_size().size() as u32 } else { 16 };
        if !matches!(size, 1 | 2 | 4 | 8 | 16) {
            return Err(No);
        }
        let s = self.low(i, n, 0, size)?;
        if s != 0 {
            self.a.v_mov(0, s);
        }
        Ok(())
    }

    // ---- building blocks: results in v1 ----

    /// Bytes of `x` (0..16) and `y` (16..32).
    fn shuffle(&mut self, x: u32, y: u32, idx: [u8; 16]) {
        let bytes = u128::from_le_bytes(idx);
        self.a.v_mov(6, x);
        self.a.v_mov(7, y);
        self.a.v_const(5, bytes as u64, (bytes >> 64) as u64, TMP);
        self.a.v_bits(0x4e00_2000, 1, 6, 5);
    }

    /// `v_dup` of a constant in 32-bit lanes.
    fn splat(&mut self, d: u32, v: u32) {
        self.a.imm(TMP, v.into());
        self.a.v_dup(false, d, TMP);
    }
    fn splat64(&mut self, d: u32, v: u64) {
        self.a.v_const(d, v, v, TMP);
    }

    /// The comparison `p` of cmpps and its kin.
    fn compare(&mut self, dbl: bool, p: u32, x: u32, y: u32) {
        let sz = u32::from(dbl) << 22;
        let (eq, ge, gt) = (0x4e20_e400 | sz, 0x6e20_e400 | sz, 0x6ea0_e400 | sz);
        let not = misc2(1, 1, 0, 0x05);
        let a = &mut self.a;
        match p & 15 {
            0 | 4 => a.v_bits(eq, 1, x, y),
            1 | 5 => a.v_bits(gt, 1, y, x),
            2 | 6 => a.v_bits(ge, 1, y, x),
            9 | 13 => a.v_bits(ge, 1, x, y),
            10 | 14 => a.v_bits(gt, 1, x, y),
            11 | 15 => a.v_bits(V_EOR, 1, 1, 1),
            _ => {
                // Ordered, and with 8 and 12 also different.
                a.v_bits(eq, 4, x, x);
                a.v_bits(eq, 5, y, y);
                a.v_bits(V_AND, 1, 4, 5);
                if p & 15 >= 8 {
                    a.v_bits(eq, 4, x, y);
                    a.v_bits(V_BIC, 1, 1, 4);
                }
            }
        }
        if matches!(p & 15, 3 | 4 | 5 | 6 | 8 | 9 | 10 | 15) {
            a.v2(not, 1, 1);
        }
    }

    /// Four floats to integers; what does not fit is the most negative one.
    fn round_to_int(&mut self, truncate: bool, x: u32) {
        if truncate {
            self.a.v2(misc2(1, 0, 2, 0x1b), 1, x);
        } else {
            // Rounded in the thread's mode (`frinti`), then cut.
            self.a.v2(misc2(1, 1, 2, 0x19), 1, x);
            self.a.v2(misc2(1, 0, 2, 0x1b), 1, 1);
        }
        self.splat(4, 0x4f00_0000);
        self.a.v_bits(0x6ea0_e400, 4, 4, x);
        self.splat(5, 1 << 31);
        self.a.v_bits(V_BSL, 4, 1, 5);
        self.a.v_mov(1, 4);
    }

    /// Two doubles to 32-bit integers in the low half, zeros above.
    fn doubles_to_int(&mut self, truncate: bool, x: u32) {
        let a = &mut self.a;
        if truncate {
            a.v_mov(6, x);
        } else {
            a.v2(misc2(1, 1, 3, 0x19), 6, x);
        }
        a.v2(misc2(1, 0, 3, 0x1b), 1, 6);
        a.v2(misc2(0, 0, 2, 0x14), 1, 1);
        self.splat64(4, 0x41e0 << 48);
        let a = &mut self.a;
        a.v_bits(0x6ee0_e400, 4, 4, 6);
        a.v2(misc2(0, 0, 2, 0x12), 4, 4);
        self.splat(5, 1 << 31);
        self.a.v_bits(V_BSL, 4, 1, 5);
        self.a.fmov(true, 1, 4);
    }

    /// Intel's 12-bit approximation of 1/x: a table over the top 11 bits of the fraction, which this division
    /// gives exactly (checked for each of the 2048).
    fn reciprocal(&mut self, x: u32) {
        let a = &mut self.a;
        a.v_shl(2, 4, x, 9);
        a.v_shr(false, 2, 4, 4, 21);
        a.v_shl(2, 4, 4, 1);
        self.splat(5, 4097);
        self.splat(6, 4095);
        let a = &mut self.a;
        a.v_bits(same3(0, 2, 0x10), 5, 5, 4);
        a.v_bits(same3(1, 2, 0x10), 6, 6, 4);
        a.v_shl(2, 6, 6, 12);
        a.v2(misc2(1, 0, 0, 0x1d), 5, 5);
        a.v2(misc2(1, 0, 0, 0x1d), 6, 6);
        a.v3(Fp::Div, false, 4, 6, 5);
        a.v2(misc2(1, 0, 0, 0x1a), 4, 4);
        a.v_shl(2, 1, 4, 11);
        // The exponent; too small a result is zero, and zero gives infinity.
        self.exponent(x, 6);
        self.splat(7, 253);
        let a = &mut self.a;
        a.v_bits(same3(1, 2, 0x10), 7, 7, 6);
        a.v_shl(2, 7, 7, 23);
        a.v_bits(V_ORR, 1, 1, 7);
        self.splat(7, 252);
        let a = &mut self.a;
        a.v_bits(same3(1, 2, 0x06), 7, 6, 7);
        a.v_bits(V_BIC, 1, 1, 7);
        self.infinite_where_zero(6);
        self.splat(7, 1 << 31);
        let a = &mut self.a;
        a.v_bits(V_AND, 7, 7, x);
        a.v_bits(V_ORR, 1, 1, 7);
        self.keep_nans(x);
    }

    /// The same for 1/sqrt(x): 10 bits of the fraction and the lowest of the exponent.
    fn reciprocal_root(&mut self, x: u32) {
        let a = &mut self.a;
        a.v_shl(2, 4, x, 9);
        a.v_shr(false, 2, 4, 4, 22);
        a.v_shl(2, 4, 4, 1);
        self.splat(5, 2049);
        let a = &mut self.a;
        a.v_bits(same3(0, 2, 0x10), 4, 4, 5);
        a.v2(misc2(1, 0, 0, 0x1d), 4, 4);
        a.v2(misc2(1, 1, 2, 0x1f), 4, 4);
        // 8192 * sqrt(2048) for an odd exponent, 4096 * sqrt(4096) for an even one.
        a.v_shl(2, 7, x, 8);
        a.v_shr(true, 2, 7, 7, 31);
        self.splat(5, 0x48b5_04f3);
        self.splat(6, 0x4880_0001);
        let a = &mut self.a;
        a.v_bits(V_BSL, 7, 5, 6);
        a.v3(Fp::Div, false, 4, 7, 4);
        a.v2(misc2(1, 0, 0, 0x1a), 4, 4);
        self.splat(5, 4096);
        let a = &mut self.a;
        a.v_bits(same3(1, 2, 0x10), 4, 4, 5);
        a.v_shl(2, 1, 4, 11);
        self.exponent(x, 6);
        self.splat(7, 380);
        let a = &mut self.a;
        a.v_bits(same3(1, 2, 0x10), 7, 7, 6);
        a.v_shr(false, 2, 7, 7, 1);
        a.v_shl(2, 7, 7, 23);
        a.v_bits(V_ORR, 1, 1, 7);
        self.splat(7, 255);
        let a = &mut self.a;
        a.v_bits(same3(1, 2, 0x11), 7, 7, 6);
        a.v_bits(V_BIC, 1, 1, 7);
        // A negative number has no root.
        a.v2(misc2(1, 0, 2, 0x0a), 7, x);
        self.splat(5, 0xffc0_0000);
        self.a.v_bits(V_BSL, 7, 5, 1);
        self.a.v_mov(1, 7);
        self.infinite_where_zero(6);
        // -0 and the negative denormals give -inf.
        self.splat(7, 1 << 31);
        let a = &mut self.a;
        a.v2(misc2(1, 0, 2, 0x09), 6, 6);
        a.v_bits(V_AND, 7, 7, x);
        a.v_bits(V_AND, 7, 7, 6);
        a.v_bits(V_ORR, 1, 1, 7);
        self.keep_nans(x);
    }
    fn exponent(&mut self, x: u32, d: u32) {
        self.a.v_shl(2, d, x, 1);
        self.a.v_shr(false, 2, d, d, 24);
    }
    fn infinite_where_zero(&mut self, e: u32) {
        self.splat(5, 0x7f80_0000);
        self.a.v2(misc2(1, 0, 2, 0x09), 7, e);
        self.a.v_bits(V_BSL, 7, 5, 1);
        self.a.v_mov(1, 7);
    }
    fn keep_nans(&mut self, x: u32) {
        self.splat(5, 0x0040_0000);
        self.a.v_bits(V_ORR, 5, 5, x);
        self.a.v_fcmeq(false, 7, x, x);
        self.a.v_bits(V_BSL, 7, 1, 5);
        self.a.v_mov(1, 7);
    }

    /// `a * b + c` with one rounding: `np` negates the product, `nc` says in which lanes c is negated (as the sign
    /// bits of the low and the high eight bytes).
    fn fused(&mut self, dbl: bool, [a, b, c]: [u32; 3], np: bool, nc: [u64; 2]) {
        if nc == [0; 2] {
            self.a.v_mov(1, c);
        } else {
            self.a.v_const(1, nc[0], nc[1], TMP);
            self.a.v_bits(V_EOR, 1, 1, c);
        }
        let op = if np { 0x4ea0_cc00 } else { 0x4e20_cc00 };
        self.a.v_bits(op | u32::from(dbl) << 22, 1, a, b);
        self.nans(dbl, &[a, b, c]);
    }

    // ---- instructions ----

    /// True when it took the instruction.
    pub(super) fn packed(&mut self, i: &Instruction, flags: bool) -> R<bool> {
        let vex = i.encoding() == EncodingKind::VEX;
        let name = format!("{:?}", i.mnemonic()).to_lowercase();
        let n = if vex { &name[1..] } else { &name[..] };
        let dbl = n.ends_with('d');
        let imm = if i.op_count() > 0 && i.op_kind(i.op_count() - 1) == OpKind::Immediate8 {
            u32::from(i.immediate8())
        } else {
            0
        };
        // The two sources: VEX names both, the older form reads its destination.
        let two: [u32; 2] = if vex { [1, 2] } else { [0, 1] };
        let to_mem = i.op_count() > 0 && i.op0_kind() == OpKind::Memory;

        if let Some((op, swap)) = direct(n) {
            self.lanes(i, &two, &mut |e, _, s| {
                e.a.v_bits(op, 1, s[usize::from(swap)], s[usize::from(!swap)]);
                Ok(())
            })?;
            return Ok(true);
        }
        if n.starts_with("fm") || n.starts_with("fnm") {
            return self.fma(i, n);
        }
        match n {
            "movaps" | "movups" | "movapd" | "movupd" | "movdqa" | "movdqu" | "lddqu" | "movntdqa" | "movntdq" | "movntps" | "movntpd" => {
                if !to_mem {
                    self.lanes(i, &[1], &mut |e, _, s| {
                        e.a.v_mov(1, s[0]);
                        Ok(())
                    })?;
                    return Ok(true);
                }
                if self.address(i, true)? {
                    self.a.dmb_ishst();
                }
                for h in 0..=u32::from(i.op1_register().is_ymm()) {
                    let s = self.half(i, 1, h, 0, false)?;
                    self.a.str_v(4, s, ADDR, 16 * h);
                }
            }
            "movlps" | "movlpd" | "movhps" | "movhpd" => {
                let at = u32::from(n.starts_with("movh"));
                if to_mem {
                    self.a.umov(3, 4, xmm(i.op1_register())?, at);
                    let shared = self.address(i, true)?;
                    self.store(4, 8, shared);
                } else {
                    let shared = self.address(i, true)?;
                    self.load(4, 8, shared);
                    self.lanes(i, &two[..1], &mut |e, _, s| {
                        e.a.v_mov(1, s[0]);
                        e.a.v_ins(3, 1, at, 4);
                        Ok(())
                    })?;
                }
            }
            "zeroupper" => {
                for k in 0..16 {
                    self.clear_high(k);
                }
            }

            // ---- floating point ----
            "addps" | "addpd" | "subps" | "subpd" | "mulps" | "mulpd" | "divps" | "divpd" => {
                let op = match &n[..3] {
                    "add" => Fp::Add,
                    "sub" => Fp::Sub,
                    "mul" => Fp::Mul,
                    _ => Fp::Div,
                };
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v3(op, dbl, 1, s[0], s[1]);
                    e.nans(dbl, &s[..2]);
                    Ok(())
                })?;
            }
            "haddps" | "haddpd" | "hsubps" | "hsubpd" => {
                let op = if n.starts_with("ha") { Fp::Add } else { Fp::Sub };
                let lg = 2 + u32::from(dbl);
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v_bits(uzp(lg, false), 3, s[0], s[1]);
                    e.a.v_bits(uzp(lg, true), 2, s[0], s[1]);
                    e.a.v3(op, dbl, 1, 3, 2);
                    e.nans(dbl, &[3, 2]);
                    Ok(())
                })?;
            }
            "addsubps" | "addsubpd" => self.lanes(i, &two, &mut |e, _, s| {
                let (lo, hi) = if dbl { (1 << 63, 0) } else { (1 << 31, 1 << 31) };
                e.a.v_const(1, lo, hi, TMP);
                e.a.v_bits(V_EOR, 1, 1, s[1]);
                e.a.v3(Fp::Add, dbl, 1, s[0], 1);
                e.nans(dbl, &s[..2]);
                Ok(())
            })?,
            "dpps" | "dppd" => {
                let lanes = if dbl { 2 } else { 4 };
                let mask = move |e: &mut Emitter, bits: u32| {
                    let m = (0..lanes).fold(0u128, |m, k| {
                        m | if bits >> k & 1 != 0 { (u128::MAX >> (128 - 128 / lanes)) << (k * 128 / lanes) } else { 0 }
                    });
                    e.a.v_const(4, m as u64, (m >> 64) as u64, TMP);
                    e.a.v_bits(V_AND, 1, 1, 4);
                };
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v3(Fp::Mul, dbl, 1, s[0], s[1]);
                    e.nans(dbl, &s[..2]);
                    mask(e, imm >> 4);
                    let lg = 2 + u32::from(dbl);
                    for _ in 0..if dbl { 1 } else { 2 } {
                        e.a.v_bits(uzp(lg, false), 0, 1, 1);
                        e.a.v_bits(uzp(lg, true), 2, 1, 1);
                        e.a.v3(Fp::Add, dbl, 1, 0, 2);
                        e.nans(dbl, &[0, 2]);
                    }
                    e.a.v_dup_low(lg, 1, 1);
                    mask(e, imm);
                    Ok(())
                })?;
            }
            "minps" | "minpd" | "maxps" | "maxpd" => {
                // The second operand unless the first is strictly smaller (greater).
                let gt = 0x6ea0_e400 | u32::from(dbl) << 22;
                let min = n.starts_with("min");
                self.lanes(i, &two, &mut |e, _, s| {
                    let (big, small) = if min { (s[1], s[0]) } else { (s[0], s[1]) };
                    e.a.v_bits(gt, 1, big, small);
                    e.a.v_bits(V_BSL, 1, s[0], s[1]);
                    Ok(())
                })?;
            }
            "sqrtps" | "sqrtpd" => self.lanes(i, &[1], &mut |e, _, s| {
                e.a.v2(misc2(1, 1, 2 + u32::from(dbl), 0x1f), 1, s[0]);
                e.nans(dbl, &s[..1]);
                Ok(())
            })?,
            "cmpps" | "cmppd" => self.lanes(i, &two, &mut |e, _, s| {
                e.compare(dbl, imm, s[0], s[1]);
                Ok(())
            })?,
            "cmpss" | "cmpsd" => self.low_lane(i, dbl, two[0], &two, &mut |e, _, s| {
                e.compare(dbl, imm, s[0], s[1]);
                Ok(())
            })?,
            "roundps" | "roundpd" | "roundss" | "roundsd" => {
                let sz = u32::from(dbl);
                // Bit 2 is "as MXCSR says": the thread's FPCR (`frinti`).
                let op = match if imm & 4 != 0 { 4 } else { imm & 3 } {
                    4 => misc2(1, 1, 2 + sz, 0x19),
                    0 => misc2(1, 0, sz, 0x18),
                    1 => misc2(1, 0, sz, 0x19),
                    2 => misc2(1, 0, 2 + sz, 0x18),
                    _ => misc2(1, 0, 2 + sz, 0x19),
                };
                let f: Half = &mut |e, _, s| {
                    e.a.v2(op, 1, s[0]);
                    Ok(())
                };
                if n.contains("ndp") { self.lanes(i, &[1], f)? } else { self.low_lane(i, dbl, two[0], &two[1..], f)? }
            }
            "rcpps" => self.lanes(i, &[1], &mut |e, _, s| {
                e.reciprocal(s[0]);
                Ok(())
            })?,
            "rsqrtps" => self.lanes(i, &[1], &mut |e, _, s| {
                e.reciprocal_root(s[0]);
                Ok(())
            })?,
            "rcpss" => self.low_lane(i, false, two[0], &two[1..], &mut |e, _, s| {
                e.reciprocal(s[0]);
                Ok(())
            })?,
            "rsqrtss" => self.low_lane(i, false, two[0], &two[1..], &mut |e, _, s| {
                e.reciprocal_root(s[0]);
                Ok(())
            })?,

            // ---- conversions ----
            "cvtdq2ps" => self.lanes(i, &[1], &mut |e, _, s| {
                e.a.v2(misc2(1, 0, 0, 0x1d), 1, s[0]);
                Ok(())
            })?,
            "cvtps2dq" | "cvttps2dq" => self.lanes(i, &[1], &mut |e, _, s| {
                e.round_to_int(n.starts_with("cvtt"), s[0]);
                Ok(())
            })?,
            "cvtps2pd" | "cvtph2ps" | "cvtdq2pd" => {
                self.take(i, 1)?;
                self.lanes(i, &[], &mut |e, h, _| {
                    if n == "cvtdq2pd" {
                        e.a.op(0x0f20_a400 | h << 30 | 1);
                        e.a.v2(misc2(1, 0, 1, 0x1d), 1, 1);
                    } else {
                        e.a.v2(misc2(h, 0, u32::from(n == "cvtps2pd"), 0x17), 1, 0);
                    }
                    Ok(())
                })?;
            }
            "cvtpd2ps" | "cvtpd2dq" | "cvttpd2dq" => {
                let wide = i.op1_register().is_ymm() || i.op1_kind() == OpKind::Memory && i.memory_size().size() == 32;
                let shared = i.op1_kind() == OpKind::Memory && self.address(i, true)?;
                let narrow = |e: &mut Emitter, s: u32| match n {
                    "cvtpd2ps" => e.a.v2(misc2(0, 0, 1, 0x16), 1, s),
                    _ => e.doubles_to_int(n.starts_with("cvtt"), s),
                };
                let s = self.half(i, 1, 0, 0, shared)?;
                narrow(self, s);
                if wide {
                    self.a.v_mov(2, 1);
                    let s = self.half(i, 1, 1, 0, shared)?;
                    narrow(self, s);
                    self.a.v_bits(zip(3, false), 1, 2, 1);
                }
                self.set_half(i.op0_register(), 0, 1)?;
                self.close(i)?;
            }
            "cvtps2ph" => {
                let wide = i.op1_register().is_ymm();
                let (lo, hi) = (self.half(i, 1, 0, 0, false)?, if wide { self.half(i, 1, 1, 2, false)? } else { 0 });
                // Down, up and towards zero, in the host's order of modes.
                // The immediate's own mode replaces the thread's (bit 2: the thread's).
                let named = (imm & 4 == 0).then(|| [0, 2, 1, 3][imm as usize & 3]);
                if let Some(mode) = named {
                    self.a.op(0xd53b_4400 | 4);
                    self.a.mov(true, 5, 4);
                    self.a.imm(TMP, mode);
                    self.a.bfi(true, 5, TMP, 22, 2);
                    self.a.op(0xd51b_4400 | 5);
                }
                self.a.v2(misc2(0, 0, 0, 0x16), 1, lo);
                if wide {
                    self.a.v2(misc2(1, 0, 0, 0x16), 1, hi);
                }
                if named.is_some() {
                    self.a.op(0xd51b_4400 | 4);
                }
                if to_mem {
                    self.vstore(i, 1, if wide { 16 } else { 8 })?;
                } else {
                    self.set_half(i.op0_register(), 0, 1)?;
                    self.close(i)?;
                }
            }

            // ---- integers ----
            "pmulhw" | "pmulhuw" | "pmulhrsw" => {
                let u = u32::from(n == "pmulhuw");
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v_bits(long3(0, u, 1, 0xc), 4, s[0], s[1]);
                    e.a.v_bits(long3(1, u, 1, 0xc), 5, s[0], s[1]);
                    if n == "pmulhrsw" {
                        // The product rounded and shifted down by 15, without the saturation of the host's own form.
                        e.a.op(0x0f11_8c00 | 4 << 5 | 1);
                        e.a.op(0x4f11_8c00 | 5 << 5 | 1);
                    } else {
                        e.a.v_bits(uzp(1, true), 1, 4, 5);
                    }
                    Ok(())
                })?;
            }
            "pmuludq" | "pmuldq" => {
                let u = u32::from(n == "pmuludq");
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v2(misc2(0, 0, 2, 0x12), 4, s[0]);
                    e.a.v2(misc2(0, 0, 2, 0x12), 5, s[1]);
                    e.a.v_bits(long3(0, u, 2, 0xc), 1, 4, 5);
                    Ok(())
                })?;
            }
            "pmaddwd" => self.lanes(i, &two, &mut |e, _, s| {
                e.a.v_bits(long3(0, 0, 1, 0xc), 4, s[0], s[1]);
                e.a.v_bits(long3(1, 0, 1, 0xc), 5, s[0], s[1]);
                e.a.v_bits(same3(0, 2, 0x17), 1, 4, 5);
                Ok(())
            })?,
            "pmaddubsw" => self.lanes(i, &two, &mut |e, _, s| {
                // Unsigned times signed bytes fit 16 bits; their sums saturate.
                for h in 0..2 {
                    e.a.op(0x2f08_a400 | h << 30 | s[0] << 5 | 4);
                    e.a.op(0x0f08_a400 | h << 30 | s[1] << 5 | 5);
                    e.a.v_bits(same3(0, 1, 0x13), 6 + h, 4, 5);
                }
                e.a.v_bits(uzp(1, false), 4, 6, 7);
                e.a.v_bits(uzp(1, true), 5, 6, 7);
                e.a.v_bits(same3(0, 1, 0x01), 1, 4, 5);
                Ok(())
            })?,
            "phsubw" | "phsubd" | "phaddsw" | "phsubsw" => {
                let (lg, op) = match n {
                    "phsubw" => (1, same3(1, 1, 0x10)),
                    "phsubd" => (2, same3(1, 2, 0x10)),
                    "phaddsw" => (1, same3(0, 1, 0x01)),
                    _ => (1, same3(0, 1, 0x05)),
                };
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v_bits(uzp(lg, false), 4, s[0], s[1]);
                    e.a.v_bits(uzp(lg, true), 5, s[0], s[1]);
                    e.a.v_bits(op, 1, 4, 5);
                    Ok(())
                })?;
            }
            "psadbw" => self.lanes(i, &two, &mut |e, _, s| {
                e.a.v_bits(same3(1, 0, 0x0e), 1, s[0], s[1]);
                for lg in 0..3 {
                    e.a.v2(misc2(1, 1, lg, 0x02), 1, 1);
                }
                Ok(())
            })?,
            "psignb" | "psignw" | "psignd" => {
                let lg = "bwd".find(&n[5..]).ok_or(No)? as u32;
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v2(misc2(1, 1, lg, 0x0b), 4, s[0]);
                    e.a.v2(misc2(1, 0, lg, 0x0a), 5, s[1]);
                    e.a.v_bits(V_BSL, 5, 4, s[0]);
                    e.a.v2(misc2(1, 0, lg, 0x09), 6, s[1]);
                    e.a.v_bits(V_BIC, 1, 5, 6);
                    Ok(())
                })?;
            }
            "pabsb" | "pabsw" | "pabsd" => {
                let lg = "bwd".find(&n[4..]).ok_or(No)? as u32;
                self.lanes(i, &[1], &mut |e, _, s| {
                    e.a.v2(misc2(1, 0, lg, 0x0b), 1, s[0]);
                    Ok(())
                })?;
            }
            "packsswb" | "packssdw" | "packuswb" | "packusdw" => {
                let lg = u32::from(n.ends_with("dw"));
                let (u, opcode) = if n.starts_with("packu") { (1, 0x12) } else { (0, 0x14) };
                self.lanes(i, &two, &mut |e, _, s| {
                    e.a.v2(misc2(0, u, lg, opcode), 4, s[0]);
                    e.a.v2(misc2(1, u, lg, opcode), 4, s[1]);
                    e.a.v_mov(1, 4);
                    Ok(())
                })?;
            }
            "phminposuw" => self.lanes(i, &[1], &mut |e, _, s| {
                // The value above its index: the smallest of those is the first smallest value.
                for h in 0..2u64 {
                    let at = |k: u64| 4 * h + k;
                    e.a.op(0x2f10_a400 | (h as u32) << 30 | s[0] << 5 | (4 + h as u32));
                    e.a.v_shl(2, 4 + h as u32, 4 + h as u32, 16);
                    e.a.v_const(6, at(0) | at(1) << 32, at(2) | at(3) << 32, TMP);
                    e.a.v_bits(V_ORR, 4 + h as u32, 4 + h as u32, 6);
                }
                e.a.v_bits(same3(1, 2, 0x0d), 4, 4, 5);
                e.a.v2(0x6eb1_a800, 4, 4);
                e.a.v2(misc2(1, 1, 1, 0), 1, 4);
                Ok(())
            })?,
            "psllw" | "pslld" | "psllq" | "psrlw" | "psrld" | "psrlq" | "psraw" | "psrad" => self.packed_shift(i, n, two)?,
            "psllvd" | "psllvq" | "psrlvd" | "psrlvq" | "psravd" => {
                let (left, signed, lg) = (n.starts_with("psl"), n.starts_with("psra"), if n.ends_with('q') { 3 } else { 2 });
                self.lanes(i, &two, &mut |e, _, s| {
                    if lg == 2 {
                        e.splat(4, if signed { 31 } else { 32 });
                        e.a.v_bits(same3(1, 2, 0x0d), 5, s[1], 4);
                    } else {
                        e.splat64(4, 63);
                        e.a.v_bits(same3(1, 3, 0x06), 4, s[1], 4);
                        e.a.v_mov(5, s[1]);
                    }
                    if !left {
                        e.a.v2(misc2(1, 1, lg, 0x0b), 5, 5);
                    }
                    e.a.v_bits(same3(u32::from(!signed), lg, 0x08), 1, s[0], 5);
                    if lg == 3 {
                        e.a.v_bits(V_BIC, 1, 1, 4);
                    }
                    Ok(())
                })?;
            }

            // ---- shuffles ----
            "permilps" | "permilpd" if i.op2_kind() != OpKind::Immediate8 => self.lanes(i, &two, &mut |e, _, s| {
                if dbl {
                    // Bit 1 picks.
                    e.a.v_shl(3, 4, s[1], 62);
                    e.a.v_shr(true, 3, 1, 4, 63);
                    e.a.v_bits(zip(3, true), 5, s[0], s[0]);
                    e.a.v_bits(zip(3, false), 6, s[0], s[0]);
                    e.a.v_bits(V_BSL, 1, 5, 6);
                } else {
                    e.splat(4, 3);
                    e.a.v_bits(V_AND, 4, 4, s[1]);
                    e.dword_table(4);
                    e.a.v_bits(0x4e00_0000, 1, s[0], 4);
                }
                Ok(())
            })?,
            "pshufb" => self.lanes(i, &two, &mut |e, _, s| {
                e.splat(4, 0x8f8f_8f8f);
                e.a.v_bits(V_AND, 4, 4, s[1]);
                e.a.v_bits(0x4e00_0000, 1, s[0], 4);
                Ok(())
            })?,
            "insertps" if i.op_kind(two[1]) == OpKind::Memory => {
                self.take(i, two[1])?;
                self.a.v_mov(2, 0);
                self.lanes(i, &two[..1], &mut |e, h, s| {
                    e.shuffle(s[0], 2, pattern(n, imm & 0x3f, h).ok_or(No)?);
                    Ok(())
                })?;
            }
            "movddup" if i.op1_kind() == OpKind::Memory && i.op0_register().is_xmm() => {
                self.take(i, 1)?;
                self.a.v_dup_low(3, 1, 0);
                self.set_half(i.op0_register(), 0, 1)?;
                self.close(i)?;
            }
            _ if pattern(n, imm, 0).is_some() => {
                // One source, or two; a shift of the older form shifts its destination.
                let vectors = i.op_count() - u32::from(i.op_kind(i.op_count() - 1) == OpKind::Immediate8);
                let one = [vectors - 1];
                let double = matches!(n, "shufps" | "shufpd" | "blendps" | "blendpd" | "pblendd" | "pblendw" | "palignr" | "insertps");
                self.lanes(i, if double { &two } else { &one }, &mut |e, h, s| {
                    e.shuffle(s[0], if double { s[1] } else { s[0] }, pattern(n, imm, h).ok_or(No)?);
                    Ok(())
                })?;
            }
            "blendvps" | "blendvpd" | "pblendvb" => {
                let lg = match n {
                    "pblendvb" => 0,
                    _ => 2 + u32::from(dbl),
                };
                // The older forms take the mask from xmm0 without naming it.
                let srcs: &[u32] = if vex { &[1, 2, 3] } else { &two };
                self.lanes(i, srcs, &mut |e, _, s| {
                    e.a.v_shr(true, lg, 1, if vex { s[2] } else { V0 }, (8 << lg) - 1);
                    e.a.v_bits(V_BSL, 1, s[1], s[0]);
                    Ok(())
                })?;
            }
            "pmovsxbw" | "pmovsxbd" | "pmovsxbq" | "pmovsxwd" | "pmovsxwq" | "pmovsxdq" | "pmovzxbw" | "pmovzxbd" | "pmovzxbq"
            | "pmovzxwd" | "pmovzxwq" | "pmovzxdq" => {
                let at = |k: usize| "bwdq".find(&n[k..=k]).map(|v| v as u32).ok_or(No);
                let (from, to) = (at(6)?, at(7)?);
                self.take(i, 1)?;
                self.lanes(i, &[], &mut |e, h, _| {
                    // The upper half's elements come right after the lower one's.
                    e.a.op(0x6e00_0000 | (h * (16 >> (to - from))) << 11 | 1);
                    for lg in from..to {
                        e.a.v_widen(&n[4..5] == "s", lg, 1, 1);
                    }
                    Ok(())
                })?;
            }
            "pbroadcastb" | "pbroadcastw" | "pbroadcastd" | "pbroadcastq" | "broadcastss" | "broadcastsd" => {
                let lg = match n {
                    "broadcastss" => 2,
                    "broadcastsd" => 3,
                    _ => "bwdq".find(&n[10..]).ok_or(No)? as u32,
                };
                self.take(i, 1)?;
                self.lanes(i, &[], &mut |e, _, _| {
                    e.a.v_dup_low(lg, 1, 0);
                    Ok(())
                })?;
            }
            "broadcastf128" | "broadcasti128" => {
                self.take(i, 1)?;
                self.lanes(i, &[], &mut |e, _, _| {
                    e.a.v_mov(1, 0);
                    Ok(())
                })?;
            }
            "extractf128" | "extracti128" => {
                let s = self.half(i, 1, imm & 1, 0, false)?;
                if to_mem {
                    self.vstore(i, s, 16)?;
                } else {
                    self.set_half(i.op0_register(), 0, s)?;
                    self.close(i)?;
                }
            }
            "insertf128" | "inserti128" => {
                self.take(i, 2)?;
                for h in 0..2 {
                    let s = if h == imm & 1 { 0 } else { self.half(i, 1, h, 1, false)? };
                    self.set_half(i.op0_register(), h, s)?;
                }
            }
            "perm2f128" | "perm2i128" => {
                let shared = i.op2_kind() == OpKind::Memory && self.address(i, true)?;
                for h in 0..2 {
                    let pick = imm >> (4 * h);
                    if pick & 8 != 0 {
                        self.a.v_bits(V_EOR, 1 + h, 1 + h, 1 + h);
                    } else {
                        let s = self.half(i, 1 + (pick >> 1 & 1), pick & 1, 1 + h, shared)?;
                        self.a.v_mov(1 + h, s);
                    }
                }
                self.set_half(i.op0_register(), 0, 1)?;
                self.set_half(i.op0_register(), 1, 2)?;
            }
            "permq" | "permpd" => {
                self.both_halves(i, 1)?;
                self.lanes(i, &[], &mut |e, h, _| {
                    let idx: [u8; 16] = std::array::from_fn(|b| {
                        let k = imm >> (2 * (2 * h as usize + b / 8)) & 3;
                        (k as usize * 8 + b % 8) as u8
                    });
                    e.shuffle(2, 3, idx);
                    Ok(())
                })?;
            }
            "permd" | "permps" => {
                // The indices first, then the table.
                self.both_halves(i, 2)?;
                self.lanes(i, &[1], &mut |e, _, s| {
                    e.splat(4, 7);
                    e.a.v_bits(V_AND, 4, 4, s[0]);
                    e.dword_table(4);
                    e.a.v_bits(0x4e00_2000, 1, 2, 4);
                    Ok(())
                })?;
            }

            // ---- to and from general registers, and flags ----
            "pextrb" | "pextrw" | "pextrd" | "pextrq" | "extractps" => {
                let lg = if n == "extractps" { 2 } else { "bwdq".find(&n[5..]).ok_or(No)? as u32 };
                self.a.umov(lg, 4, xmm(i.op1_register())?, imm & ((16 >> lg) - 1));
                if to_mem {
                    let shared = self.address(i, true)?;
                    self.store(4, 1 << lg, shared);
                } else {
                    self.write_reg(i.op0_register(), 4)?;
                }
            }
            "pinsrb" | "pinsrw" | "pinsrd" | "pinsrq" => {
                let lg = "bwdq".find(&n[5..]).ok_or(No)? as u32;
                let (g, _) = self.read(i, two[1], 5)?;
                self.lanes(i, &two[..1], &mut |e, _, s| {
                    e.a.v_mov(1, s[0]);
                    e.a.v_ins(lg, 1, imm & ((16 >> lg) - 1), g);
                    Ok(())
                })?;
            }
            "movmskps" | "movmskpd" | "pmovmskb" => {
                let per = match n {
                    "pmovmskb" => 16,
                    "movmskps" => 4,
                    _ => 2,
                };
                for h in 0..=u32::from(i.op1_register().is_ymm()) {
                    let s = self.half(i, 1, h, 0, false)?;
                    self.sign_mask(per, s, 4 + h);
                    if h == 1 {
                        self.a.rrr_shift(ORR, false, 4, 4, 5, 0, per);
                    }
                }
                self.write_reg(i.op0_register(), 4)?;
            }
            "ptest" | "testps" | "testpd" => {
                if !flags {
                    return Ok(true);
                }
                let shared = i.op1_kind() == OpKind::Memory && self.address(i, true)?;
                self.a.imm(4, 0);
                self.a.imm(5, 0);
                for h in 0..=u32::from(i.op0_register().is_ymm()) {
                    let (x, y) = (self.half(i, 0, h, 0, false)?, self.half(i, 1, h, 2, shared)?);
                    for (op, sum) in [(V_AND, 4), (V_BIC, 5)] {
                        self.a.v_bits(op, 4, y, x);
                        if n != "ptest" {
                            self.a.v_shr(false, 2 + u32::from(dbl), 4, 4, if dbl { 63 } else { 31 });
                        }
                        self.a.umov(3, 6, 4, 0);
                        self.a.umov(3, 7, 4, 1);
                        self.a.rrr(ORR, true, sum, sum, 6);
                        self.a.rrr(ORR, true, sum, sum, 7);
                    }
                }
                self.a.imm(FL, 0);
                for (sum, bit) in [(4, 30), (5, 29)] {
                    self.a.rrr(SUBS, true, ZR, sum, ZR);
                    self.a.cset(6, cc::EQ);
                    self.a.bfi(true, FL, 6, bit, 1);
                }
                self.a.imm(PAR, 1);
            }
            "maskmovps" | "maskmovpd" | "pmaskmovd" | "pmaskmovq" => {
                let lg = if matches!(n, "maskmovpd" | "pmaskmovq") { 3 } else { 2 };
                self.masked_move(i, lg)?;
            }

            // ---- cryptography ----
            "aesenc" | "aesenclast" | "aesdec" | "aesdeclast" => {
                let (round, mix) = if n.starts_with("aesenc") { (0x4e28_4800, 0x4e28_6800) } else { (0x4e28_5800, 0x4e28_7800) };
                self.lanes(i, &two, &mut |e, _, s| {
                    // The host adds the key first and the guest last: a key of zero, then the real one.
                    e.a.v_bits(V_EOR, 4, 4, 4);
                    e.a.v_mov(1, s[0]);
                    e.a.v2(round, 1, 4);
                    if !n.ends_with("last") {
                        e.a.v2(mix, 1, 1);
                    }
                    e.a.v_bits(V_EOR, 1, 1, s[1]);
                    Ok(())
                })?;
            }
            "aesimc" => self.lanes(i, &[1], &mut |e, _, s| {
                e.a.v2(0x4e28_7800, 1, s[0]);
                Ok(())
            })?,
            "aeskeygenassist" => self.lanes(i, &[1], &mut |e, _, s| {
                // Undo the row shift the host's round does with the substitution.
                let mut idx = [0; 16];
                for (r, c) in (0..16).map(|k| (k % 4, k / 4)) {
                    idx[r + 4 * ((c + r) % 4)] = (r + 4 * c) as u8;
                }
                e.shuffle(s[0], s[0], idx);
                e.a.v_bits(V_EOR, 4, 4, 4);
                e.a.v2(0x4e28_4800, 1, 4);
                e.shuffle(1, 1, [4, 5, 6, 7, 5, 6, 7, 4, 12, 13, 14, 15, 13, 14, 15, 12]);
                e.splat64(4, u64::from(imm) << 32);
                e.a.v_bits(V_EOR, 1, 1, 4);
                Ok(())
            })?,
            "pclmulqdq" => self.lanes(i, &two, &mut |e, _, s| {
                e.a.v2(0x4e08_0400 | (imm & 1) << 20, 4, s[0]);
                e.a.v2(0x4e08_0400 | (imm >> 4 & 1) << 20, 5, s[1]);
                e.a.v_bits(long3(0, 0, 3, 0xe), 1, 4, 5);
                Ok(())
            })?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Both halves of operand `n` in v2 and v3.
    fn both_halves(&mut self, i: &Instruction, n: u32) -> R {
        let shared = i.op_kind(n) == OpKind::Memory && self.address(i, true)?;
        for h in 0..2 {
            let s = self.half(i, n, h, 2 + h, shared)?;
            self.a.v_mov(2 + h, s);
        }
        Ok(())
    }

    /// v`d`'s 32-bit lane numbers become the byte numbers of a table lookup. Uses v5.
    fn dword_table(&mut self, d: u32) {
        self.splat(5, 0x0404_0404);
        self.a.v_bits(same3(0, 2, 0x13), d, d, 5);
        self.splat(5, 0x0302_0100);
        self.a.v_bits(same3(0, 2, 0x10), d, d, 5);
    }

    /// The sign bits of the `per` lanes of `s`, in x`d`.
    fn sign_mask(&mut self, per: u32, s: u32, d: u32) {
        let a = &mut self.a;
        match per {
            2 => {
                a.umov(3, d, s, 0);
                a.umov(3, 6, s, 1);
                a.lsr(true, d, d, 63);
                a.lsr(true, 6, 6, 63);
                a.rrr_shift(ORR, true, d, d, 6, 0, 1);
            }
            4 => {
                a.v_shr(true, 2, 4, s, 31);
                a.v_const(5, 1 | 2 << 32, 4 | 8 << 32, TMP);
                a.v_bits(V_AND, 4, 4, 5);
                a.v2(0x4eb1_b800, 4, 4);
                a.umov(2, d, 4, 0);
            }
            _ => {
                a.v_shr(true, 0, 4, s, 7);
                a.v_const(5, 0x8040_2010_0804_0201, 0x8040_2010_0804_0201, TMP);
                a.v_bits(V_AND, 4, 4, 5);
                for _ in 0..3 {
                    a.v_bits(same3(0, 0, 0x17), 4, 4, 4);
                }
                a.umov(1, d, 4, 0);
            }
        }
    }

    fn packed_shift(&mut self, i: &Instruction, n: &str, two: [u32; 2]) -> R {
        let (left, signed) = (n.starts_with("psl"), n.starts_with("psra"));
        let lg = "bwdq".find(&n[4..]).ok_or(No)? as u32;
        let width = 8 << lg;
        let most = if signed { width - 1 } else { width };
        if i.op_kind(two[1]) == OpKind::Immediate8 {
            let by = (i.immediate(two[1]) as u32 & 0xff).min(most);
            return self.lanes(i, &two[..1], &mut |e, _, s| {
                if by == 0 {
                    e.a.v_mov(1, s[0]);
                } else if left && by == width {
                    e.a.v_bits(V_EOR, 1, 1, 1);
                } else if left {
                    e.a.v_shl(lg, 1, s[0], by);
                } else {
                    e.a.v_shr(signed, lg, 1, s[0], by);
                }
                Ok(())
            });
        }
        // The count is the low quadword, for every lane.
        self.take(i, two[1])?;
        let a = &mut self.a;
        a.fmov_to_gpr(true, 5, 0);
        a.imm(4, most.into());
        a.rrr(SUBS, true, ZR, 5, 4);
        a.csel(true, 5, 5, 4, cc::LS);
        if !left {
            a.rrr(SUB, true, 5, ZR, 5);
        }
        a.v_dup_gpr(lg, 3, 5);
        self.lanes(i, &two[..1], &mut |e, _, s| {
            e.a.v_bits(same3(u32::from(!signed), lg, 0x08), 1, s[0], 3);
            Ok(())
        })
    }

    fn fma(&mut self, i: &Instruction, n: &str) -> R<bool> {
        let Some(at) = n.find(|c: char| c.is_ascii_digit()) else { return Ok(false) };
        let (op, order, ty) = (&n[..at], &n[at..at + 3], &n[at + 3..]);
        let dbl = ty.ends_with('d');
        // Which operands are multiplied, and which is added.
        let srcs: [u32; 3] = match order {
            "132" => [0, 2, 1],
            "213" => [1, 0, 2],
            _ => [1, 2, 0],
        };
        let (even, odd) = if dbl { ([1 << 63, 0], [0, 1 << 63]) } else { ([1 << 31; 2], [1 << 63; 2]) };
        let all = [even[0] | odd[0], even[1] | odd[1]];
        let (np, nc) = match op {
            "fmadd" => (false, [0; 2]),
            "fmsub" => (false, all),
            "fnmadd" => (true, [0; 2]),
            "fnmsub" => (true, all),
            "fmaddsub" => (false, even),
            "fmsubadd" => (false, odd),
            _ => return Err(No),
        };
        let f: Half = &mut |e, _, s| {
            e.fused(dbl, s, np, nc);
            Ok(())
        };
        if ty.starts_with('p') { self.lanes(i, &srcs, f)? } else { self.low_lane(i, dbl, 0, &srcs, f)? }
        Ok(true)
    }

    /// Lanes of `1 << lg` bytes whose mask has its sign bit set, to or from memory; the others are not touched and
    /// cannot fault.
    fn masked_move(&mut self, i: &Instruction, lg: u32) -> R {
        let store = i.op0_kind() == OpKind::Memory;
        let shared = self.address(i, true)?;
        let ymm = i.op1_register().is_ymm();
        if store && shared {
            self.a.dmb_ishst();
        }
        for h in 0..=u32::from(ymm) {
            let mask = self.half(i, 1, h, 2, false)?;
            let value = if store {
                self.half(i, 2, h, 0, false)?
            } else {
                self.a.v_bits(V_EOR, 1, 1, 1);
                1
            };
            for k in 0..16 >> lg {
                let a = &mut self.a;
                a.umov(lg, 4, mask, k);
                a.lsr(true, 4, 4, (8 << lg) - 1);
                let skip = a.cbz(true, 4);
                let off = 16 * h + (k << lg);
                if store {
                    a.umov(lg, 5, value, k);
                    a.str(lg, 5, ADDR, off);
                } else {
                    a.ldr(lg, 5, ADDR, off);
                    a.v_ins(lg, 1, k, 5);
                }
                a.land(skip);
            }
            if !store {
                self.set_half(i.op0_register(), h, 1)?;
            }
        }
        if store {
            return Ok(());
        }
        if shared {
            self.a.dmb_ishld();
        }
        self.close(i)
    }
}
