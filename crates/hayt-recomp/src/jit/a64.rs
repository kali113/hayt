//! The few arm64 encodings the run-time translator emits. `sf` picks the 64-bit form.

/// The zero register (or, in a base position, the stack pointer).
pub const ZR: u32 = 31;

pub mod cc {
    pub const EQ: u32 = 0;
    pub const NE: u32 = 1;
    pub const CS: u32 = 2;
    pub const CC: u32 = 3;
    pub const MI: u32 = 4;
    pub const PL: u32 = 5;
    pub const VS: u32 = 6;
    pub const VC: u32 = 7;
    pub const HI: u32 = 8;
    pub const LS: u32 = 9;
    pub const GE: u32 = 10;
    pub const LT: u32 = 11;
    pub const GT: u32 = 12;
    pub const LE: u32 = 13;
}

pub const ADD: u32 = 0x0b00_0000;
pub const ADDS: u32 = 0x2b00_0000;
pub const SUB: u32 = 0x4b00_0000;
pub const SUBS: u32 = 0x6b00_0000;
pub const ADCS: u32 = 0x3a00_0000;
pub const SBCS: u32 = 0x7a00_0000;
pub const AND: u32 = 0x0a00_0000;
pub const ORR: u32 = 0x2a00_0000;
pub const EOR: u32 = 0x4a00_0000;
pub const ANDS: u32 = 0x6a00_0000;
pub const BIC: u32 = 0x0a20_0000;
pub const ORN: u32 = 0x2a20_0000;
pub const LSLV: u32 = 0x1ac0_2000;
pub const LSRV: u32 = 0x1ac0_2400;
pub const ASRV: u32 = 0x1ac0_2800;
pub const RORV: u32 = 0x1ac0_2c00;
pub const UDIV: u32 = 0x1ac0_0800;
pub const SDIV: u32 = 0x1ac0_0c00;
/// `SMULH` / `UMULH` exist only as 64-bit instructions (`sf` set).
pub const SMULH: u32 = 0x1b40_7c00;
pub const UMULH: u32 = 0x1bc0_7c00;

pub const LDADD: u32 = 0;
pub const LDCLR: u32 = 0x1000;
pub const LDEOR: u32 = 0x2000;
pub const LDSET: u32 = 0x3000;
pub const SWP: u32 = 0x8000;

pub const V_AND: u32 = 0x4e20_1c00;
pub const V_BIC: u32 = 0x4e60_1c00;
pub const V_ORR: u32 = 0x4ea0_1c00;
pub const V_EOR: u32 = 0x6e20_1c00;
/// `BSL d, n, m`: where d has ones take n, else m.
pub const V_BSL: u32 = 0x6e60_1c00;

/// Vector instructions with three registers of equal lanes: `u` is the unsigned (or other) form, lanes are
/// `1 << log2` bytes.
pub const fn same3(u: u32, log2: u32, opcode: u32) -> u32 {
    0x4e20_0400 | u << 29 | log2 << 22 | opcode << 11
}
/// The same whose result lanes are twice as wide as the sources', from their low halves or their `high` ones.
pub const fn long3(high: u32, u: u32, log2: u32, opcode: u32) -> u32 {
    0x0e20_0000 | high << 30 | u << 29 | log2 << 22 | opcode << 12
}
/// Vector instructions with two registers; `high` is the form that writes the upper half when it narrows.
pub const fn misc2(high: u32, u: u32, log2: u32, opcode: u32) -> u32 {
    0x0e20_0800 | high << 30 | u << 29 | log2 << 22 | opcode << 12
}
/// Interleaving and picking even or odd lanes.
pub const fn zip(log2: u32, high: bool) -> u32 {
    0x4e00_3800 | log2 << 22 | (high as u32) << 14
}
pub const fn uzp(log2: u32, odd: bool) -> u32 {
    0x4e00_1800 | log2 << 22 | (odd as u32) << 14
}

#[derive(Default)]
pub struct Asm {
    pub w: Vec<u32>,
}

impl Asm {
    pub fn op(&mut self, w: u32) {
        self.w.push(w);
    }
    pub fn here(&self) -> usize {
        self.w.len()
    }
    /// Three-register integer forms (the constants above).
    pub fn rrr(&mut self, op: u32, sf: bool, d: u32, n: u32, m: u32) {
        self.op(op | (sf as u32) << 31 | m << 16 | n << 5 | d);
    }
    /// As [`Asm::rrr`], with the second operand shifted left (`kind` 0) or right (1).
    #[allow(clippy::too_many_arguments)]
    pub fn rrr_shift(&mut self, op: u32, sf: bool, d: u32, n: u32, m: u32, kind: u32, by: u32) {
        self.op(op | (sf as u32) << 31 | kind << 22 | m << 16 | by << 10 | n << 5 | d);
    }
    pub fn mov(&mut self, sf: bool, d: u32, m: u32) {
        self.rrr(ORR, sf, d, ZR, m);
    }
    /// `d = v`, in as few moves as its non-zero halfwords.
    pub fn imm(&mut self, d: u32, v: u64) {
        let mut first = true;
        for hw in 0..4 {
            let h = (v >> (16 * hw)) as u32 & 0xffff;
            if h != 0 || (hw == 3 && first) {
                self.op(if first { 0xd280_0000 } else { 0xf280_0000 } | hw << 21 | h << 5 | d);
                first = false;
            }
        }
    }
    /// `d = n + v` / `n - v` for `v < 4096`.
    pub fn add_imm(&mut self, d: u32, n: u32, v: i32) {
        let op = if v < 0 { 0xd100_0000 } else { 0x9100_0000 };
        debug_assert!(v.unsigned_abs() < 4096);
        self.op(op | v.unsigned_abs() << 10 | n << 5 | d);
    }
    /// Compares `n` with `v < 4096`, 64-bit.
    pub fn cmp_imm(&mut self, n: u32, v: u32) {
        self.op(0xf100_0000 | v << 10 | n << 5 | ZR);
    }
    fn bfm(&mut self, op32: u32, sf: bool, d: u32, n: u32, r: u32, s: u32) {
        let sf = if sf { 0x8040_0000 } else { 0 };
        self.op(op32 | sf | r << 16 | s << 10 | n << 5 | d);
    }
    /// `d = n[lsb..lsb+width]`, zero-extended.
    pub fn ubfx(&mut self, sf: bool, d: u32, n: u32, lsb: u32, width: u32) {
        self.bfm(0x5300_0000, sf, d, n, lsb, lsb + width - 1);
    }
    pub fn sbfx(&mut self, sf: bool, d: u32, n: u32, lsb: u32, width: u32) {
        self.bfm(0x1300_0000, sf, d, n, lsb, lsb + width - 1);
    }
    /// `d[lsb..lsb+width] = n[0..width]`, the rest of `d` kept.
    pub fn bfi(&mut self, sf: bool, d: u32, n: u32, lsb: u32, width: u32) {
        let bits = if sf { 64 } else { 32 };
        self.bfm(0x3300_0000, sf, d, n, (bits - lsb) % bits, width - 1);
    }
    pub fn lsl(&mut self, sf: bool, d: u32, n: u32, by: u32) {
        let bits = if sf { 64 } else { 32 };
        self.bfm(0x5300_0000, sf, d, n, (bits - by) % bits, bits - 1 - by);
    }
    pub fn lsr(&mut self, sf: bool, d: u32, n: u32, by: u32) {
        let bits = if sf { 64 } else { 32 };
        self.bfm(0x5300_0000, sf, d, n, by, bits - 1);
    }
    pub fn asr(&mut self, sf: bool, d: u32, n: u32, by: u32) {
        let bits = if sf { 64 } else { 32 };
        self.bfm(0x1300_0000, sf, d, n, by, bits - 1);
    }
    /// `d = n ^ (1 << bit)`.
    pub fn flip_bit(&mut self, d: u32, n: u32, bit: u32) {
        self.op(0xd240_0000 | ((64 - bit) % 64) << 16 | n << 5 | d);
    }
    /// `d = n & ((1 << ones) - 1)`, 64-bit.
    pub fn low_bits(&mut self, d: u32, n: u32, ones: u32) {
        self.op(0x9240_0000 | (ones - 1) << 10 | n << 5 | d);
    }
    pub fn csel(&mut self, sf: bool, d: u32, n: u32, m: u32, cond: u32) {
        self.op(0x1a80_0000 | (sf as u32) << 31 | m << 16 | cond << 12 | n << 5 | d);
    }
    /// `d = cond ? 1 : 0`.
    pub fn cset(&mut self, d: u32, cond: u32) {
        self.op(0x1a80_0400 | ZR << 16 | (cond ^ 1) << 12 | ZR << 5 | d);
    }
    pub fn mul(&mut self, sf: bool, d: u32, n: u32, m: u32) {
        self.op(0x1b00_0000 | (sf as u32) << 31 | m << 16 | ZR << 10 | n << 5 | d);
    }
    /// `d = a - n * m`.
    pub fn msub(&mut self, sf: bool, d: u32, n: u32, m: u32, a: u32) {
        self.op(0x1b00_8000 | (sf as u32) << 31 | m << 16 | a << 10 | n << 5 | d);
    }
    pub fn clz(&mut self, sf: bool, d: u32, n: u32) {
        self.op(0x5ac0_1000 | (sf as u32) << 31 | n << 5 | d);
    }
    pub fn rbit(&mut self, sf: bool, d: u32, n: u32) {
        self.op(0x5ac0_0000 | (sf as u32) << 31 | n << 5 | d);
    }
    pub fn rev(&mut self, sf: bool, d: u32, n: u32) {
        self.op(if sf { 0xdac0_0c00 } else { 0x5ac0_0800 } | n << 5 | d);
    }
    pub fn mrs_nzcv(&mut self, d: u32) {
        self.op(0xd53b_4200 | d);
    }
    pub fn msr_nzcv(&mut self, n: u32) {
        self.op(0xd51b_4200 | n);
    }
    pub fn dmb_ishld(&mut self) {
        self.op(0xd503_39bf);
    }
    pub fn dmb_ish(&mut self) {
        self.op(0xd503_3bbf);
    }
    pub fn dmb_ishst(&mut self) {
        self.op(0xd503_3abf);
    }
    /// Load-acquire (RCpc) and store-release of `1 << log2` bytes at `n`; both fault across a 16-byte line.
    pub fn ldapr(&mut self, log2: u32, t: u32, n: u32) {
        self.op(0x38bf_c000 | log2 << 30 | n << 5 | t);
    }
    pub fn stlr(&mut self, log2: u32, t: u32, n: u32) {
        self.op(0x089f_fc00 | log2 << 30 | n << 5 | t);
    }
    /// `t = [n]; [n] = t op s`, fully ordered ([`LDADD`] and so on).
    pub fn amo(&mut self, op: u32, log2: u32, s: u32, t: u32, n: u32) {
        self.op(0x38e0_0000 | op | log2 << 30 | s << 16 | n << 5 | t);
    }
    /// `if [n] == s { [n] = t }; s = the old [n]`, fully ordered.
    pub fn cas(&mut self, log2: u32, s: u32, t: u32, n: u32) {
        self.op(0x08e0_fc00 | log2 << 30 | s << 16 | n << 5 | t);
    }
    /// The same for the pairs `s, s + 1` and `t, t + 1`, both even; `sf` is 16 bytes, else 8.
    pub fn casp(&mut self, sf: bool, s: u32, t: u32, n: u32) {
        self.op(0x0860_fc00 | (sf as u32) << 30 | s << 16 | n << 5 | t);
    }
    /// Load / store of `1 << log2` bytes at `n`, then `n += by`.
    pub fn ldr_post(&mut self, log2: u32, t: u32, n: u32, by: u32) {
        self.op(0x3840_0400 | log2 << 30 | by << 12 | n << 5 | t);
    }
    pub fn str_post(&mut self, log2: u32, t: u32, n: u32, by: u32) {
        self.op(0x3800_0400 | log2 << 30 | by << 12 | n << 5 | t);
    }
    /// 32 bytes at `n` in or from two vector registers, then `n += 32`.
    pub fn ldp_q_post(&mut self, t: u32, t2: u32, n: u32) {
        self.op(0xacc1_0000 | t2 << 10 | n << 5 | t);
    }
    pub fn stp_q_post(&mut self, t: u32, t2: u32, n: u32) {
        self.op(0xac81_0000 | t2 << 10 | n << 5 | t);
    }
    /// Zero-extending load / store of `1 << log2` bytes at `n + off` (a multiple of the size).
    pub fn ldr(&mut self, log2: u32, t: u32, n: u32, off: u32) {
        self.op(0x3940_0000 | log2 << 30 | (off >> log2) << 10 | n << 5 | t);
    }
    pub fn str(&mut self, log2: u32, t: u32, n: u32, off: u32) {
        self.op(0x3900_0000 | log2 << 30 | (off >> log2) << 10 | n << 5 | t);
    }
    /// Loads / stores of a vector register's low 1 to 16 bytes; a load clears the rest.
    pub fn ldr_v(&mut self, log2: u32, t: u32, n: u32, off: u32) {
        let op = [0x3d40_0000, 0x7d40_0000, 0xbd40_0000, 0xfd40_0000, 0x3dc0_0000][log2 as usize];
        self.op(op | (off >> log2) << 10 | n << 5 | t);
    }
    pub fn str_v(&mut self, log2: u32, t: u32, n: u32, off: u32) {
        let op = [0x3d00_0000, 0x7d00_0000, 0xbd00_0000, 0xfd00_0000, 0x3d80_0000][log2 as usize];
        self.op(op | (off >> log2) << 10 | n << 5 | t);
    }
    pub fn ldp(&mut self, t: u32, t2: u32, n: u32, off: u32) {
        debug_assert!(off < 512);
        self.op(0xa940_0000 | (off / 8) << 15 | t2 << 10 | n << 5 | t);
    }
    pub fn stp(&mut self, t: u32, t2: u32, n: u32, off: u32) {
        debug_assert!(off < 512);
        self.op(0xa900_0000 | (off / 8) << 15 | t2 << 10 | n << 5 | t);
    }
    pub fn ldp_q(&mut self, t: u32, t2: u32, n: u32, off: u32) {
        self.op(0xad40_0000 | (off / 16) << 15 | t2 << 10 | n << 5 | t);
    }
    pub fn stp_q(&mut self, t: u32, t2: u32, n: u32, off: u32) {
        self.op(0xad00_0000 | (off / 16) << 15 | t2 << 10 | n << 5 | t);
    }
    pub fn ret(&mut self) {
        self.op(0xd65f_03c0);
    }
    /// Branches with the displacement left open for [`Asm::patch`]; the return value names the site.
    pub fn b(&mut self) -> usize {
        self.op(0x1400_0000);
        self.here() - 1
    }
    pub fn b_cond(&mut self, cond: u32) -> usize {
        self.op(0x5400_0000 | cond);
        self.here() - 1
    }
    pub fn cbz(&mut self, sf: bool, t: u32) -> usize {
        self.op(0x3400_0000 | (sf as u32) << 31 | t);
        self.here() - 1
    }
    pub fn cbnz(&mut self, sf: bool, t: u32) -> usize {
        self.op(0x3500_0000 | (sf as u32) << 31 | t);
        self.here() - 1
    }
    /// Points the branch at `site` to word `to`. False when it is out of the branch's reach.
    #[must_use]
    pub fn patch(&mut self, site: usize, to: usize) -> bool {
        let d = to as i64 - site as i64;
        let w = &mut self.w[site];
        if *w >> 26 == 0b000101 {
            *w |= d as u32 & 0x03ff_ffff;
            (-(1 << 25)..1 << 25).contains(&d)
        } else {
            *w |= (d as u32 & 0x7_ffff) << 5;
            (-(1 << 18)..1 << 18).contains(&d)
        }
    }
    /// Points `site` just past what was emitted so far (a skip of a few instructions).
    pub fn land(&mut self, site: usize) {
        let to = self.here();
        assert!(self.patch(site, to), "a short skip out of reach");
    }

    // ---- scalar and vector floating point; `dbl` picks f64 ----
    pub fn fmov_from_gpr(&mut self, sf: bool, vd: u32, n: u32) {
        self.op(if sf { 0x9e67_0000 } else { 0x1e27_0000 } | n << 5 | vd);
    }
    pub fn fmov_to_gpr(&mut self, sf: bool, d: u32, vn: u32) {
        self.op(if sf { 0x9e66_0000 } else { 0x1e26_0000 } | vn << 5 | d);
    }
    /// Copies the low lane and clears the rest of `d`.
    pub fn fmov(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(0x1e20_4000 | (dbl as u32) << 22 | n << 5 | d);
    }
    pub fn f3(&mut self, op: Fp, dbl: bool, d: u32, n: u32, m: u32) {
        let w = match op {
            Fp::Add => 0x1e20_2800,
            Fp::Sub => 0x1e20_3800,
            Fp::Mul => 0x1e20_0800,
            Fp::Div => 0x1e20_1800,
        };
        self.op(w | (dbl as u32) << 22 | m << 16 | n << 5 | d);
    }
    pub fn v3(&mut self, op: Fp, dbl: bool, d: u32, n: u32, m: u32) {
        let w = match op {
            Fp::Add => 0x4e20_d400,
            Fp::Sub => 0x4ea0_d400,
            Fp::Mul => 0x6e20_dc00,
            Fp::Div => 0x6e20_fc00,
        };
        self.op(w | (dbl as u32) << 22 | m << 16 | n << 5 | d);
    }
    pub fn fsqrt(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(0x1e21_c000 | (dbl as u32) << 22 | n << 5 | d);
    }
    pub fn frintn(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(0x1e24_4000 | (dbl as u32) << 22 | n << 5 | d);
    }
    /// Round to an integral value in FPCR's rounding mode.
    pub fn frinti(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(0x1e27_c000 | (dbl as u32) << 22 | n << 5 | d);
    }
    pub fn fcmp(&mut self, dbl: bool, n: u32, m: u32) {
        self.op(0x1e20_2000 | (dbl as u32) << 22 | m << 16 | n << 5);
    }
    pub fn fcsel(&mut self, dbl: bool, d: u32, n: u32, m: u32, cond: u32) {
        self.op(0x1e20_0c00 | (dbl as u32) << 22 | m << 16 | cond << 12 | n << 5 | d);
    }
    /// f32 to f64, or f64 to f32.
    pub fn fcvt(&mut self, to_dbl: bool, d: u32, n: u32) {
        self.op(if to_dbl { 0x1e22_c000 } else { 0x1e62_4000 } | n << 5 | d);
    }
    pub fn scvtf(&mut self, sf: bool, dbl: bool, vd: u32, n: u32) {
        self.op(0x1e22_0000 | (sf as u32) << 31 | (dbl as u32) << 22 | n << 5 | vd);
    }
    pub fn fcvtzs(&mut self, sf: bool, dbl: bool, d: u32, vn: u32) {
        self.op(0x1e38_0000 | (sf as u32) << 31 | (dbl as u32) << 22 | vn << 5 | d);
    }
    /// Every lane: ones where equal (so zeros for a NaN compared with itself).
    pub fn v_fcmeq(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.op(0x4e20_e400 | (dbl as u32) << 22 | m << 16 | n << 5 | d);
    }
    pub fn v_bits(&mut self, op: u32, d: u32, n: u32, m: u32) {
        self.op(op | m << 16 | n << 5 | d);
    }
    pub fn v_mov(&mut self, d: u32, n: u32) {
        self.v_bits(V_ORR, d, n, n);
    }
    /// `d`'s low lane from `n`'s, the other lanes kept.
    pub fn v_ins_low(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(if dbl { 0x6e08_0400 } else { 0x6e04_0400 } | n << 5 | d);
    }
    pub fn v_dup(&mut self, dbl: bool, d: u32, n: u32) {
        self.op(if dbl { 0x4e08_0c00 } else { 0x4e04_0c00 } | n << 5 | d);
    }
    /// `d = v` in every 64-bit lane pair: the low and the high half, through x`tmp`.
    pub fn v_const(&mut self, d: u32, lo: u64, hi: u64, tmp: u32) {
        self.imm(tmp, lo);
        if lo == hi {
            self.v_dup(true, d, tmp);
        } else {
            self.fmov_from_gpr(true, d, tmp);
            self.imm(tmp, hi);
            self.op(0x4e18_1c00 | tmp << 5 | d);
        }
    }
    /// `d = op n` for a two-operand vector instruction.
    pub fn v2(&mut self, op: u32, d: u32, n: u32) {
        self.op(op | n << 5 | d);
    }
    /// Lane `at` (of `1 << log2` bytes) of `n` in a general register, zero-extended, and back.
    pub fn umov(&mut self, log2: u32, d: u32, n: u32, at: u32) {
        self.op(0x0e00_3c00 | u32::from(log2 == 3) << 30 | (at << 1 | 1) << log2 << 16 | n << 5 | d);
    }
    pub fn v_ins(&mut self, log2: u32, d: u32, at: u32, s: u32) {
        self.op(0x4e00_1c00 | (at << 1 | 1) << log2 << 16 | s << 5 | d);
    }
    /// Every lane = the general register `s`, or lane 0 of `n`.
    pub fn v_dup_gpr(&mut self, log2: u32, d: u32, s: u32) {
        self.op(0x4e00_0c00 | 1 << log2 << 16 | s << 5 | d);
    }
    pub fn v_dup_low(&mut self, log2: u32, d: u32, n: u32) {
        self.op(0x4e00_0400 | 1 << log2 << 16 | n << 5 | d);
    }
    /// Lanes shifted by a constant: left by `0..bits`, right by `1..=bits`.
    pub fn v_shl(&mut self, log2: u32, d: u32, n: u32, by: u32) {
        self.op(0x4f00_5400 | ((8 << log2) + by) << 16 | n << 5 | d);
    }
    pub fn v_shr(&mut self, signed: bool, log2: u32, d: u32, n: u32, by: u32) {
        let op = if signed { 0x4f00_0400 } else { 0x6f00_0400 };
        self.op(op | ((16 << log2) - by) << 16 | n << 5 | d);
    }
    /// The low half's lanes of `1 << log2` bytes, twice as wide.
    pub fn v_widen(&mut self, signed: bool, log2: u32, d: u32, n: u32) {
        self.op(if signed { 0x0f00_a400 } else { 0x2f00_a400 } | (8 << log2) << 16 | n << 5 | d);
    }
    /// The population count of the low 8 bytes of `n`, in `d`.
    pub fn v_popcnt(&mut self, d: u32, n: u32) {
        self.op(0x0e20_5800 | n << 5 | d);
        self.op(0x0e31_b800 | d << 5 | d);
    }
}

#[derive(Clone, Copy)]
pub enum Fp {
    Add,
    Sub,
    Mul,
    Div,
}
