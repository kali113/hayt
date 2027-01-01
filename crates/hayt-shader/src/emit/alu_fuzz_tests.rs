//! Random console compute programs of scalar and vector arithmetic and
//! control flow, translated as the product does and run on this GPU
//! (`tools/metal/alu-fuzz/run.m`), against a CPU reference written from the ISA document
//! (`alu_fuzz/reference.rs`). A group of lanes takes its inputs from a buffer
//! and leaves its registers, VCC and SCC there.
//!
//! The test runs a few fixed seeds. For a long run:
//!
//! ```text
//! HAYT_GPU=metal HAYT_ALU_FUZZ=<first seed>:<seeds>[:plain] \
//!     cargo test -p hayt-shader --lib alu_fuzz -- --nocapture
//! ```
//!
//! `plain` translates with no clean-up passes and no fast forms. With
//! `HAYT_ALU_FUZZ_SHOW=1` a failing program is also printed whole, before it
//! is cut down. `MTL_SHADER_VALIDATION=1` reaches the runner.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::{EmitInput, Options, air, container, emit_pruned};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{dxbc, gfx10, io, range, resource};

#[path = "alu_fuzz/reference.rs"]
mod reference;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT: u32 = 0xBF8C_0000;
const VCC_LO: u8 = 106;
const EXEC_LO: u8 = 126;
const SCC_SRC: u8 = 253;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    B32,
    B64,
    I64,
    F32,
    F16,
    F64,
    I16,
}

impl Ty {
    fn dwords(self) -> usize {
        if matches!(self, Ty::B64 | Ty::I64 | Ty::F64) { 2 } else { 1 }
    }
    fn is16(self) -> bool {
        matches!(self, Ty::F16 | Ty::I16)
    }
    fn float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }
    fn of(c: u8) -> Ty {
        match c {
            b'b' => Ty::B32,
            b'q' => Ty::B64,
            b'l' => Ty::I64,
            b'f' => Ty::F32,
            b'h' => Ty::F16,
            b'd' => Ty::F64,
            b's' => Ty::I16,
            _ => panic!("type"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Src {
    V(u8),
    S(u8),
    Inline(u8),
    Lit(u32),
    Special(u8),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Enc {
    Sop2,
    Sop1,
    Sopc,
    Sopk,
    Vop1,
    Vop2,
    Vopc,
    Vop3,
    Vop3p,
}

#[derive(Clone, Copy, Debug)]
struct Sdwa {
    dst_sel: u8,
    dst_unused: u8,
    src_sel: [u8; 2],
    sext: [bool; 2],
}

#[derive(Clone, Copy, Debug)]
enum Dpp {
    Row(u16),
    Eight(u32),
}

impl Dpp {
    /// The lane read by lane `l` (`None`: none, which reads 0 as bound).
    fn lane(self, l: usize) -> Option<usize> {
        match self {
            Dpp::Eight(sel) => Some((l & !7) + (sel >> (3 * (l & 7)) & 7) as usize),
            Dpp::Row(c) => {
                let (row, pos) = (l & !15, l & 15);
                let n = usize::from(c & 15);
                match c {
                    0..=0xFF => Some((l & !3) + usize::from(c >> (2 * (l & 3)) & 3)),
                    0x101..=0x10F => (pos + n < 16).then_some(l + n),
                    0x111..=0x11F => (pos >= n).then(|| l - n),
                    0x121..=0x12F => Some(row | (pos.wrapping_sub(n) & 15)),
                    0x140 => Some(row | (15 - pos)),
                    0x141 => Some((l & !7) | (7 - (l & 7))),
                    0x150..=0x15F => Some(row | n),
                    _ => Some(row | (pos ^ n)),
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Inst {
    name: &'static str,
    enc: Enc,
    opcode: u16,
    dst: u8,
    sdst: u8,
    src: [Src; 3],
    ty: [Ty; 3],
    dty: Ty,
    /// Sources besides a carry or select mask.
    n: usize,
    carry_in: bool,
    carry_out: bool,
    neg: u8,
    abs: u8,
    omod: u8,
    clamp: bool,
    opsel: u8,
    opsel_hi: u8,
    neg_hi: u8,
    imm: u16,
    sdwa: Option<Sdwa>,
    dpp: Option<Dpp>,
}

impl Inst {
    fn new(name: &'static str, enc: Enc, opcode: u16) -> Inst {
        Inst {
            name,
            enc,
            opcode,
            dst: 1,
            sdst: VCC_LO,
            src: [Src::Inline(128); 3],
            ty: [Ty::B32; 3],
            dty: Ty::B32,
            n: 0,
            carry_in: false,
            carry_out: false,
            neg: 0,
            abs: 0,
            omod: 0,
            clamp: false,
            opsel: 0,
            opsel_hi: 7,
            neg_hi: 0,
            imm: 0,
            sdwa: None,
            dpp: None,
        }
    }

    fn code(s: Src) -> (u32, Option<u32>) {
        match s {
            Src::V(r) => (256 + u32::from(r), None),
            Src::S(r) => (u32::from(r), None),
            Src::Inline(c) | Src::Special(c) => (u32::from(c), None),
            Src::Lit(x) => (255, Some(x)),
        }
    }

    fn words(&self, wave64: bool) -> Vec<u32> {
        let op = u32::from(self.opcode);
        let dst = u32::from(self.dst);
        let mut lit = None;
        let mut code = |s: Src| {
            let (c, l) = Inst::code(s);
            if l.is_some() {
                assert!(lit.is_none() || lit == l, "one literal");
                lit = l;
            }
            c
        };
        let mut w = match self.enc {
            Enc::Sop2 => {
                let (a, b) = (code(self.src[0]), code(self.src[1]));
                vec![0x8000_0000 | op << 23 | dst << 16 | b << 8 | a]
            }
            Enc::Sop1 => vec![0xBE80_0000 | dst << 16 | op << 8 | code(self.src[0])],
            Enc::Sopc => {
                let (a, b) = (code(self.src[0]), code(self.src[1]));
                vec![0xBF00_0000 | op << 16 | b << 8 | a]
            }
            Enc::Sopk => vec![0xB000_0000 | op << 23 | dst << 16 | u32::from(self.imm)],
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
                let literal_src = match self.name {
                    "v_fmaak_f32" | "v_fmaak_f16" | "v_madak_f32" => Some(2),
                    "v_fmamk_f32" | "v_fmamk_f16" | "v_madmk_f32" => Some(1),
                    _ => None,
                };
                let mut src0 = code(self.src[0]);
                let src1 = match literal_src {
                    Some(1) => {
                        code(self.src[1]);
                        Some(self.src[2])
                    }
                    Some(_) => {
                        code(self.src[2]);
                        Some(self.src[1])
                    }
                    None => (self.n > 1).then_some(self.src[1]),
                };
                let mut ext = None;
                let mut vsrc1 = 0;
                if let Some(s) = self.sdwa {
                    let mut e = src0 & 0xFF;
                    e |= u32::from(s.src_sel[0]) << 16 | u32::from(s.sext[0]) << 19;
                    e |= u32::from(self.neg & 1) << 20 | u32::from(self.abs & 1) << 21;
                    e |= u32::from(src0 < 256) << 23;
                    e |= u32::from(s.src_sel[1]) << 24 | u32::from(s.sext[1]) << 27;
                    e |= u32::from(self.neg >> 1 & 1) << 28 | u32::from(self.abs >> 1 & 1) << 29;
                    if let Some(b) = src1 {
                        let c = Inst::code(b).0;
                        vsrc1 = c & 0xFF;
                        e |= u32::from(c < 256) << 31;
                    }
                    if self.enc != Enc::Vopc {
                        e |= u32::from(s.dst_sel) << 8 | u32::from(s.dst_unused) << 11;
                        e |= u32::from(self.clamp) << 13 | u32::from(self.omod) << 14;
                    }
                    ext = Some(e);
                    src0 = 0xF9;
                } else {
                    if let Some(b) = src1 {
                        let Src::V(r) = b else { panic!("src1 of {} is not a VGPR", self.name) };
                        vsrc1 = u32::from(r);
                    }
                    if let Some(d) = self.dpp {
                        let Src::V(r) = self.src[0] else { panic!("DPP source") };
                        match d {
                            Dpp::Row(ctrl) => {
                                let e = u32::from(r)
                                    | u32::from(ctrl) << 8
                                    | 1 << 19
                                    | u32::from(self.neg & 1) << 20
                                    | u32::from(self.abs & 1) << 21
                                    | u32::from(self.neg >> 1 & 1) << 22
                                    | u32::from(self.abs >> 1 & 1) << 23
                                    | 0xFF << 24;
                                ext = Some(e);
                                src0 = 0xFA;
                            }
                            Dpp::Eight(sel) => {
                                ext = Some(u32::from(r) | sel << 8);
                                src0 = 0xE9;
                            }
                        }
                    }
                }
                let head = match self.enc {
                    Enc::Vop1 => 0x7E00_0000 | dst << 17 | op << 9 | src0,
                    Enc::Vop2 => op << 25 | dst << 17 | vsrc1 << 9 | src0,
                    _ => 0x7C00_0000 | op << 17 | vsrc1 << 9 | src0,
                };
                let mut w = vec![head];
                w.extend(ext);
                w
            }
            Enc::Vop3 => {
                let n = if self.carry_in { 3 } else { self.n };
                let mut f = [0u32; 3];
                for (k, f) in f.iter_mut().enumerate().take(n) {
                    *f = code(self.src[k]);
                }
                // Compares write their mask where VOP3 has the destination.
                let dst = if self.name.starts_with("v_cmpx") {
                    u32::from(EXEC_LO)
                } else if self.name.starts_with("v_cmp") {
                    u32::from(self.sdst)
                } else {
                    dst
                };
                let mut w0 = 0xD400_0000 | op << 16 | u32::from(self.clamp) << 15 | dst;
                if self.carry_out {
                    w0 |= u32::from(self.sdst) << 8;
                } else {
                    w0 |= u32::from(self.abs) << 8 | u32::from(self.opsel) << 11;
                }
                let w1 = u32::from(self.neg) << 29 | u32::from(self.omod) << 27 | f[2] << 18 | f[1] << 9 | f[0];
                vec![w0, w1]
            }
            Enc::Vop3p => {
                let mut f = [0u32; 3];
                for (k, f) in f.iter_mut().enumerate().take(self.n) {
                    *f = code(self.src[k]);
                }
                let w0 = 0xCC00_0000
                    | op << 16
                    | u32::from(self.clamp) << 15
                    | u32::from(self.opsel_hi >> 2 & 1) << 14
                    | u32::from(self.opsel) << 11
                    | u32::from(self.neg_hi) << 8
                    | dst;
                let w1 = u32::from(self.neg) << 29 | u32::from(self.opsel_hi & 3) << 27 | f[2] << 18 | f[1] << 9 | f[0];
                vec![w0, w1]
            }
        };
        let _ = wave64;
        w.extend(lit);
        w
    }
}

#[derive(Clone, Debug)]
enum Node {
    Inst(Inst),
    /// `if` of the lanes VCC has after `cmp`, with an `else`.
    If { cmp: Inst, save: u8, then: Vec<Node>, other: Option<Vec<Node>> },
    /// `if` on SCC.
    Uniform { cmp: Inst, then: Vec<Node>, other: Vec<Node> },
    /// `times` rounds, counted in an SGPR.
    Loop { counter: u8, times: u32, body: Vec<Node> },
    /// Each lane goes round 0 to 3 times more than once, by `from`.
    Lanes { counter: u8, limit: u8, from: u8, save: u8, body: Vec<Node> },
}

fn sopp(op: u32, offset: i32) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(offset as u16)
}

fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}

fn sop1(op: u32, dst: u32, a: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | a
}

struct Ops {
    map: HashMap<&'static str, (Enc, u16)>,
}

fn probe() -> Ops {
    let mut map = HashMap::new();
    let mut add = |words: &[u32], enc: Enc, op: u16| {
        let mut w = words.to_vec();
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        if let Ok(list) = gfx10::decode(&code)
            && let Some(i) = list.first()
            && i.opcode == op
            && let Some(name) = i.name()
        {
            map.entry(name).or_insert((enc, op));
        }
    };
    for op in 0..0x80u32 {
        add(&[sop2(op, 12, 128, 128)], Enc::Sop2, op as u16);
        add(&[0xBF00_0000 | op << 16 | 128 << 8 | 128], Enc::Sopc, op as u16);
    }
    for op in 0..0x20u32 {
        add(&[0xB000_0000 | op << 23 | 12 << 16], Enc::Sopk, op as u16);
    }
    for op in 0..0x100u32 {
        add(&[sop1(op, 12, 128)], Enc::Sop1, op as u16);
        add(&[0x7E00_0000 | 1 << 17 | op << 9 | 128], Enc::Vop1, op as u16);
        add(&[0x7C00_0000 | op << 17 | 128], Enc::Vopc, op as u16);
    }
    for op in 0..0x40u32 {
        add(&[op << 25 | 1 << 17 | 128, 0], Enc::Vop2, op as u16);
    }
    for op in 0..0x400u32 {
        add(&[0xD400_0000 | op << 16 | 1, 128 | 128 << 9 | 128 << 18], Enc::Vop3, op as u16);
    }
    for op in 0..0x80u32 {
        add(&[0xCC00_0000 | op << 16 | 1, 128 | 128 << 9 | 128 << 18], Enc::Vop3p, op as u16);
    }
    Ops { map }
}

/// `name:sources>destination` with the types as [`Ty::of`] names them.
const SCALAR: &str = "
 s_add_u32:bb>b s_sub_u32:bb>b s_add_i32:bb>b s_sub_i32:bb>b s_addc_u32:bb>b s_subb_u32:bb>b
 s_min_i32:bb>b s_min_u32:bb>b s_max_i32:bb>b s_max_u32:bb>b s_cselect_b32:bb>b s_cselect_b64:qq>q
 s_and_b32:bb>b s_and_b64:qq>q s_or_b32:bb>b s_or_b64:qq>q s_xor_b32:bb>b s_xor_b64:qq>q
 s_andn2_b32:bb>b s_andn2_b64:qq>q s_orn2_b32:bb>b s_orn2_b64:qq>q s_nand_b32:bb>b s_nand_b64:qq>q
 s_nor_b32:bb>b s_nor_b64:qq>q s_xnor_b32:bb>b s_xnor_b64:qq>q s_lshl_b32:bb>b s_lshl_b64:qb>q
 s_lshr_b32:bb>b s_lshr_b64:qb>q s_ashr_i32:bb>b s_ashr_i64:qb>q s_bfm_b32:bb>b s_bfm_b64:bb>q
 s_mul_i32:bb>b s_bfe_u32:bb>b s_bfe_i32:bb>b s_bfe_u64:qb>q s_bfe_i64:qb>q s_absdiff_i32:bb>b
 s_lshl1_add_u32:bb>b s_lshl2_add_u32:bb>b s_lshl3_add_u32:bb>b s_lshl4_add_u32:bb>b
 s_pack_ll_b32_b16:bb>b s_pack_lh_b32_b16:bb>b s_pack_hh_b32_b16:bb>b s_mul_hi_u32:bb>b s_mul_hi_i32:bb>b
 s_mov_b32:b>b s_mov_b64:q>q s_cmov_b32:b>b s_cmov_b64:q>q s_not_b32:b>b s_not_b64:q>q
 s_brev_b32:b>b s_brev_b64:q>q s_bcnt0_i32_b32:b>b s_bcnt0_i32_b64:q>b s_bcnt1_i32_b32:b>b
 s_bcnt1_i32_b64:q>b s_ff0_i32_b32:b>b s_ff0_i32_b64:q>b s_ff1_i32_b32:b>b s_ff1_i32_b64:q>b
 s_flbit_i32_b32:b>b s_flbit_i32_b64:q>b s_flbit_i32:b>b s_flbit_i32_i64:q>b s_sext_i32_i8:b>b
 s_sext_i32_i16:b>b s_bitset0_b32:b>b s_bitset1_b32:b>b s_bitset0_b64:b>q s_bitset1_b64:b>q
 s_abs_i32:b>b s_wqm_b32:b>b s_wqm_b64:q>q
";

const VECTOR: &str = "
 v_mov_b32:b>b v_not_b32:b>b v_bfrev_b32:b>b v_ffbh_u32:b>b v_ffbl_b32:b>b v_ffbh_i32:b>b
 v_add_nc_u32:bb>b v_add_nc_i32:bb>b v_sub_nc_u32:bb>b v_sub_nc_i32:bb>b v_subrev_nc_u32:bb>b
 v_add_co_u32:bb>b v_sub_co_u32:bb>b v_subrev_co_u32:bb>b v_add_co_ci_u32:bb>b v_sub_co_ci_u32:bb>b
 v_subrev_co_ci_u32:bb>b v_cndmask_b32:bb>b
 v_min_i32:bb>b v_max_i32:bb>b v_min_u32:bb>b v_max_u32:bb>b v_min3_i32:bbb>b v_max3_i32:bbb>b
 v_med3_i32:bbb>b v_min3_u32:bbb>b v_max3_u32:bbb>b v_med3_u32:bbb>b
 v_lshlrev_b32:bb>b v_lshrrev_b32:bb>b v_ashrrev_i32:bb>b v_lshlrev_b64:bq>q v_lshrrev_b64:bq>q
 v_ashrrev_i64:bl>l v_and_b32:bb>b v_or_b32:bb>b v_xor_b32:bb>b v_xnor_b32:bb>b
 v_bfe_u32:bbb>b v_bfe_i32:bbb>b v_bfi_b32:bbb>b v_bfm_b32:bb>b v_alignbit_b32:bbb>b v_alignbyte_b32:bbb>b
 v_mul_lo_u32:bb>b v_mul_lo_i32:bb>b v_mul_hi_u32:bb>b v_mul_hi_i32:bb>b v_mul_i32_i24:bb>b
 v_mul_hi_i32_i24:bb>b v_mul_u32_u24:bb>b v_mul_hi_u32_u24:bb>b v_mad_i32_i24:bbb>b v_mad_u32_u24:bbb>b
 v_mad_u64_u32:bbq>q v_mad_i64_i32:bbl>l v_lerp_u8:bbb>b v_sad_u8:bbb>b v_sad_hi_u8:bbb>b v_msad_u8:bbb>b
 v_sad_u16:bbb>b v_sad_u32:bbb>b v_lshl_add_u32:bbb>b v_add_lshl_u32:bbb>b v_lshl_or_b32:bbb>b
 v_and_or_b32:bbb>b v_or3_b32:bbb>b v_xor3_b32:bbb>b v_add3_u32:bbb>b v_xad_u32:bbb>b v_perm_b32:bbb>b
 v_bcnt_u32_b32:bb>b v_mbcnt_lo_u32_b32:bb>b v_mbcnt_hi_u32_b32:bb>b
 v_add_nc_u16:ss>s v_add_nc_i16:ss>s v_sub_nc_u16:ss>s v_sub_nc_i16:ss>s v_mul_lo_u16:ss>s
 v_lshlrev_b16:ss>s v_lshrrev_b16:ss>s v_ashrrev_i16:ss>s v_min_u16:ss>s v_max_u16:ss>s v_min_i16:ss>s
 v_max_i16:ss>s v_mad_u16:sss>s v_mad_i16:sss>s v_mad_u32_u16:ssb>b v_mad_i32_i16:ssb>b v_min3_u16:sss>s
 v_max3_u16:sss>s v_med3_u16:sss>s v_min3_i16:sss>s v_max3_i16:sss>s v_med3_i16:sss>s v_pack_b32_f16:hh>b
 v_add_f32:ff>f v_sub_f32:ff>f v_subrev_f32:ff>f v_mul_f32:ff>f v_mul_legacy_f32:ff>f v_fma_f32:fff>f
 v_fmac_f32:ff>f v_fmaak_f32:fff>f v_fmamk_f32:fff>f v_min_f32:ff>f v_max_f32:ff>f v_min3_f32:fff>f
 v_max3_f32:fff>f v_med3_f32:fff>f v_floor_f32:f>f v_ceil_f32:f>f v_trunc_f32:f>f v_rndne_f32:f>f
 v_fract_f32:f>f v_frexp_exp_i32_f32:f>b v_frexp_mant_f32:f>f v_ldexp_f32:fb>f v_cvt_f32_i32:b>f
 v_cvt_f32_u32:b>f v_cvt_u32_f32:f>b v_cvt_i32_f32:f>b v_cvt_rpi_i32_f32:f>b v_cvt_flr_i32_f32:f>b
 v_cvt_off_f32_i4:b>f v_cvt_f32_ubyte0:b>f v_cvt_f32_ubyte1:b>f v_cvt_f32_ubyte2:b>f v_cvt_f32_ubyte3:b>f
 v_cvt_f16_f32:f>h v_cvt_f32_f16:h>f v_cvt_f16_u16:s>h v_cvt_f16_i16:s>h v_cvt_u16_f16:h>s v_cvt_i16_f16:h>s
 v_cvt_pkrtz_f16_f32:ff>b v_cvt_pk_u16_u32:bb>b v_cvt_pk_i16_i32:bb>b
 v_add_f16:hh>h v_sub_f16:hh>h v_subrev_f16:hh>h v_mul_f16:hh>h v_fma_f16:hhh>h v_fmac_f16:hh>h
 v_fmaak_f16:hhh>h v_fmamk_f16:hhh>h v_min_f16:hh>h v_max_f16:hh>h v_min3_f16:hhh>h v_max3_f16:hhh>h
 v_med3_f16:hhh>h v_floor_f16:h>h v_ceil_f16:h>h v_trunc_f16:h>h v_rndne_f16:h>h v_fract_f16:h>h
 v_ldexp_f16:hs>h
 v_add_f64:dd>d v_mul_f64:dd>d v_fma_f64:ddd>d v_min_f64:dd>d v_max_f64:dd>d v_floor_f64:d>d
 v_ceil_f64:d>d v_trunc_f64:d>d v_rndne_f64:d>d v_fract_f64:d>d v_ldexp_f64:db>d v_cvt_f64_f32:f>d
 v_cvt_f32_f64:d>f v_cvt_f64_i32:b>d v_cvt_f64_u32:b>d v_cvt_i32_f64:d>b v_cvt_u32_f64:d>b
 v_frexp_exp_i32_f64:d>b
 v_pk_add_f16:hh>b v_pk_mul_f16:hh>b v_pk_min_f16:hh>b v_pk_max_f16:hh>b v_pk_fma_f16:hhh>b
 v_pk_add_i16:ss>b v_pk_sub_i16:ss>b v_pk_add_u16:ss>b v_pk_sub_u16:ss>b v_pk_mul_lo_u16:ss>b
 v_pk_lshlrev_b16:ss>b v_pk_lshrrev_b16:ss>b v_pk_ashrrev_i16:ss>b v_pk_max_i16:ss>b v_pk_min_i16:ss>b
 v_pk_max_u16:ss>b v_pk_min_u16:ss>b v_pk_mad_i16:sss>b v_pk_mad_u16:sss>b
 v_readfirstlane_b32:b>b v_readlane_b32:bb>b v_writelane_b32:bb>b
";

struct Def {
    name: &'static str,
    ty: [Ty; 3],
    dty: Ty,
    n: usize,
    enc: Enc,
    opcode: u16,
}

fn defs(table: &'static str, ops: &Ops) -> Vec<Def> {
    table
        .split_whitespace()
        .filter_map(|t| {
            let (name, sig) = t.split_once(':').unwrap();
            let (s, d) = sig.split_once('>').unwrap();
            let (enc, opcode) = *ops.map.get(name)?;
            let mut ty = [Ty::B32; 3];
            for (k, c) in s.bytes().enumerate() {
                ty[k] = Ty::of(c);
            }
            Some(Def { name, ty, dty: Ty::of(d.as_bytes()[0]), n: s.len(), enc, opcode })
        })
        .collect()
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.next() >> 32) * u64::from(n) >> 32) as u32
    }
    fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
    fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len() as u32) as usize]
    }
}

const VALUES: &[u32] = &[
    0, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 0x7FFF, 0x8000, 0xFFFF, 0x1_0000,
    0x7F_FFFF, 0x80_0000, 0xFF_FFFF, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFFF, 0xFFFF_FFFE, 0xFFFF_0000,
    0x3F80_0000, 0xBF80_0000, 0x3F00_0000, 0x4020_0000, 0xC020_0000, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000,
    0x7FC0_0000, 0x0080_0000, 0x807F_FFFF, 0x0000_0001, 0x4B80_0001, 0x4F00_0000, 0x4F80_0000, 0xCF00_0000,
    0x3C00_3C00, 0x7C00_FC00, 0x7E00_0001, 0x8000_7BFF, 0x03FF_0400, 0x3C01_BC00, 0x477F_F000, 0x3380_0000,
    0x3FF0_0000, 0x7FF0_0000, 0xBFF0_0000, 0x4330_0000, 0x0010_0000,
];

fn value(r: &mut Rng) -> u32 {
    match r.below(4) {
        0 => r.next() as u32,
        1 => r.below(70),
        _ => *r.pick(VALUES),
    }
}

struct Gen<'a> {
    r: Rng,
    wave64: bool,
    /// Lanes of every wave exist.
    full: bool,
    scalar: &'a [Def],
    vector: &'a [Def],
    ops: &'a Ops,
    vcmp: &'a [&'static str],
    scmp: &'a [&'static str],
    depth: usize,
    lanes_depth: usize,
}

const WORK_V: u32 = 16;
const WORK_S: u32 = 12;
const FIRST_S: u8 = 12;

impl Gen<'_> {
    fn vreg(&mut self, dwords: usize) -> u8 {
        1 + self.r.below(WORK_V + 1 - dwords as u32) as u8
    }

    fn sreg(&mut self, dwords: usize) -> u8 {
        FIRST_S + if dwords == 2 { 2 * self.r.below(WORK_S / 2) as u8 } else { self.r.below(WORK_S) as u8 }
    }

    fn constant(&mut self, ty: Ty, literals: bool) -> Src {
        if literals && ty != Ty::B64 && self.r.one_in(2) {
            Src::Lit(if ty.is16() { value(&mut self.r) & 0xFFFF } else { value(&mut self.r) })
        } else if !ty.float() && self.r.one_in(2) {
            Src::Inline(128 + self.r.below(65) as u8)
        } else if !ty.float() && self.r.one_in(2) {
            // (An integer constant read as a float is a denormal or a NaN.)
            Src::Inline(193 + self.r.below(16) as u8)
        } else if !ty.float() {
            // (What a float constant is to an integer operation differs by
            // its size: not asked here.)
            Src::Inline(128 + self.r.below(65) as u8)
        } else {
            Src::Inline(240 + self.r.below(9) as u8)
        }
    }

    fn scalar_source(&mut self, ty: Ty, literals: bool) -> Src {
        // In a wave32 group that leaves lanes out, EXEC and VCC as data
        // beside other data lose those lanes' bits (a known limit).
        let partial = !self.wave64 && !self.full;
        match self.r.below(12) {
            2 if partial => Src::S(self.sreg(ty.dwords())),
            0..=1 => self.constant(ty, literals),
            2 => Src::S(if ty.dwords() == 2 {
                *self.r.pick(&[VCC_LO, EXEC_LO])
            } else if self.wave64 {
                *self.r.pick(&[VCC_LO, VCC_LO + 1, EXEC_LO, EXEC_LO + 1])
            } else {
                *self.r.pick(&[VCC_LO, EXEC_LO])
            }),
            3 if ty.dwords() == 1 && self.r.one_in(3) => Src::Special(SCC_SRC),
            _ => Src::S(self.sreg(ty.dwords())),
        }
    }

    fn salu(&mut self) -> Inst {
        if self.r.one_in(12) {
            let names = [
                "s_movk_i32", "s_addk_i32", "s_mulk_i32", "s_cmovk_i32", "s_cmpk_eq_i32", "s_cmpk_lg_i32",
                "s_cmpk_gt_i32", "s_cmpk_ge_i32", "s_cmpk_lt_i32", "s_cmpk_le_i32", "s_cmpk_eq_u32",
                "s_cmpk_lg_u32", "s_cmpk_gt_u32", "s_cmpk_ge_u32", "s_cmpk_lt_u32", "s_cmpk_le_u32",
            ];
            let name = *self.r.pick(&names);
            if let Some((&name, &(enc, op))) = self.ops.map.get_key_value(name) {
                let mut i = Inst::new(name, enc, op);
                i.dst = self.sreg(1);
                i.imm = value(&mut self.r) as u16;
                return i;
            }
        }
        if self.r.one_in(10) {
            return self.scmp_inst();
        }
        let scalar = self.scalar;
        let d = self.r.pick(scalar);
        let mut i = Inst::new(d.name, d.enc, d.opcode);
        (i.ty, i.dty, i.n) = (d.ty, d.dty, d.n);
        let mut literal = true;
        for k in 0..d.n {
            i.src[k] = self.scalar_source(d.ty[k], literal);
            if matches!(i.src[k], Src::Lit(_)) {
                literal = false;
            }
        }
        i.dst = self.sreg(d.dty.dwords());
        if self.r.one_in(8) {
            i.dst = VCC_LO;
        }
        i
    }

    fn scmp_inst(&mut self) -> Inst {
        let name = *self.r.pick(self.scmp);
        let (enc, op) = self.ops.map[name];
        let mut i = Inst::new(name, enc, op);
        let wide = name.ends_with("64") && !name.starts_with("s_bitcmp");
        let first = if name.ends_with("64") { Ty::B64 } else { Ty::B32 };
        let second = if wide { Ty::B64 } else { Ty::B32 };
        i.ty = [first, second, Ty::B32];
        i.n = 2;
        i.src[0] = self.scalar_source(first, true);
        i.src[1] = self.scalar_source(second, !matches!(i.src[0], Src::Lit(_)));
        i
    }

    /// A source of a vector instruction; `sgprs` counts the constant bus.
    fn vsrc(&mut self, ty: Ty, sgprs: &mut u32, literals: bool) -> Src {
        match self.r.below(12) {
            0 => {
                let c = self.constant(ty, literals && *sgprs == 0);
                if matches!(c, Src::Lit(_)) {
                    *sgprs += 2;
                }
                c
            }
            1 | 2 if *sgprs == 0 => {
                *sgprs += 1;
                Src::S(if self.r.one_in(6) { VCC_LO } else { self.sreg(ty.dwords()) })
            }
            _ => Src::V(self.vreg(ty.dwords())),
        }
    }

    fn vcmp_inst(&mut self, cmpx: bool) -> Inst {
        loop {
            let name = *self.r.pick(self.vcmp);
            if name.starts_with("v_cmpx") != cmpx {
                continue;
            }
            let (enc, op) = self.ops.map[name];
            let ty = match name.rsplit('_').next().unwrap() {
                "f32" => Ty::F32,
                "f16" => Ty::F16,
                "f64" => Ty::F64,
                "i16" | "u16" => Ty::I16,
                "i64" => Ty::I64,
                "u64" => Ty::B64,
                _ => Ty::B32,
            };
            let class = name.contains("_class_");
            let mut i = Inst::new(name, enc, op);
            i.ty = [ty, if class { Ty::B32 } else { ty }, Ty::B32];
            i.n = 2;
            let mut sgprs = 0;
            i.src[0] = self.vsrc(ty, &mut sgprs, true);
            i.src[1] = if class {
                Src::Lit(self.r.below(1024))
            } else {
                self.vsrc(ty, &mut sgprs, false)
            };
            if class {
                if sgprs != 0 {
                    i.src[0] = Src::V(self.vreg(ty.dwords()));
                }
                if self.r.one_in(2) {
                    i.src[1] = Src::V(self.vreg(1));
                }
            }
            let compact = matches!(i.src[1], Src::V(_)) && !self.r.one_in(4);
            if !compact {
                i.enc = Enc::Vop3;
                if ty.float() {
                    i.neg = if self.r.one_in(5) { self.r.below(4) as u8 } else { 0 };
                    i.abs = if self.r.one_in(5) { self.r.below(4) as u8 } else { 0 };
                    if class {
                        i.neg &= 1;
                        i.abs &= 1;
                    }
                }
                if !cmpx && self.r.one_in(4) {
                    i.sdst = self.sreg(if self.wave64 { 2 } else { 1 });
                }
            }
            return i;
        }
    }

    fn valu(&mut self) -> Inst {
        let vector = self.vector;
        let d = self.r.pick(vector);
        let mut i = Inst::new(d.name, d.enc, d.opcode);
        (i.ty, i.dty, i.n) = (d.ty, d.dty, d.n);
        let name = d.name;
        i.dst = self.vreg(d.dty.dwords());
        // Overlap the destination with a source often.
        let overlap = self.r.one_in(4);
        let mask = if self.wave64 { 2 } else { 1 };
        match name {
            "v_readfirstlane_b32" | "v_readlane_b32" => {
                i.dst = self.sreg(1);
                i.src[0] = Src::V(self.vreg(1));
                if name == "v_readlane_b32" {
                    i.src[1] = Src::Inline(128 + self.r.below(64) as u8);
                }
                return i;
            }
            "v_writelane_b32" => {
                i.src[0] = if self.r.one_in(3) { Src::Inline(128 + self.r.below(64) as u8) } else { Src::S(self.sreg(1)) };
                i.src[1] = Src::Inline(128 + self.r.below(32) as u8);
                return i;
            }
            _ => {}
        }
        let literal_slot = match name {
            "v_fmaak_f32" | "v_fmaak_f16" => Some(2),
            "v_fmamk_f32" | "v_fmamk_f16" => Some(1),
            _ => None,
        };
        let mut sgprs = u32::from(literal_slot.is_some()) * 2;
        i.carry_in = name.ends_with("_co_ci_u32") || name == "v_cndmask_b32";
        i.carry_out = name.contains("_co_") || name == "v_mad_u64_u32" || name == "v_mad_i64_i32";
        if i.carry_in {
            i.src[2] = Src::S(VCC_LO);
            sgprs += 1;
        }
        let one_sgpr = name.ends_with("_b64") || name.ends_with("_i64");
        for k in 0..d.n {
            if literal_slot == Some(k) {
                let v = value(&mut self.r);
                i.src[k] = Src::Lit(if d.ty[k].is16() { v & 0xFFFF } else { v });
                continue;
            }
            let mut budget = if one_sgpr && sgprs > 0 { 1 } else { sgprs };
            let before = budget;
            i.src[k] = self.vsrc(d.ty[k], &mut budget, literal_slot.is_none());
            sgprs += budget - before;
        }
        if let Some(slot) = literal_slot {
            // The other operand of the compact form is a VGPR.
            i.src[3 - slot] = Src::V(self.vreg(1));
        }
        if overlap && d.n > 0 && let Src::V(r) = i.src[self.r.below(d.n as u32) as usize] {
            i.dst = r.min((1 + WORK_V - d.dty.dwords() as u32) as u8);
        }
        if name.starts_with("v_pk_") {
            i.enc = Enc::Vop3p;
            // Packed operands: registers and inline constants.
            for k in 0..d.n {
                if matches!(i.src[k], Src::Lit(_) | Src::Inline(_)) {
                    i.src[k] = Src::V(self.vreg(1));
                }
            }
            if self.r.one_in(3) {
                i.opsel = self.r.below(8) as u8;
                i.opsel_hi = self.r.below(8) as u8;
            }
            if name.ends_with("f16") {
                if self.r.one_in(5) {
                    i.neg = self.r.below(8) as u8;
                    i.neg_hi = self.r.below(8) as u8;
                }
                i.clamp = self.r.one_in(10);
            }
            return i;
        }
        let mixed_sources = (0..d.n).any(|k| !matches!(i.src[k], Src::V(_)));
        let float_in = (0..d.n).all(|k| d.ty[k].float());
        let float_out = d.dty.float();
        let compact_ok = match d.enc {
            Enc::Vop2 => {
                let second = match literal_slot {
                    Some(1) => i.src[2],
                    _ => i.src[1],
                };
                matches!(second, Src::V(_))
            }
            Enc::Vop1 => true,
            _ => false,
        };
        let native_vop3 = d.enc == Enc::Vop3;
        let must_compact = literal_slot.is_some();
        let want_vop3 = !must_compact && (native_vop3 || !compact_ok || self.r.one_in(4));
        if want_vop3 {
            if d.enc == Enc::Vop2 {
                i.enc = Enc::Vop3;
                i.opcode = d.opcode + 0x100;
            } else if d.enc == Enc::Vop1 {
                i.enc = Enc::Vop3;
                i.opcode = d.opcode + 0x180;
            }
            if i.carry_in && self.r.one_in(3) {
                i.src[2] = Src::S(self.sreg(mask));
            }
            if i.carry_out && self.r.one_in(3) {
                i.sdst = self.sreg(mask);
            }
            if float_in || name == "v_cndmask_b32" {
                if self.r.one_in(5) {
                    i.neg = self.r.below(1 << d.n) as u8;
                }
                if self.r.one_in(5) {
                    i.abs = self.r.below(1 << d.n) as u8;
                }
            }
            if name == "v_ldexp_f32" || name == "v_ldexp_f64" || name == "v_ldexp_f16" {
                if self.r.one_in(5) {
                    i.neg = 1;
                }
            }
            if float_out && !name.contains("frexp") && self.r.one_in(8) {
                i.clamp = true;
            }
            if matches!(d.dty, Ty::F32 | Ty::F64) && !name.contains("cvt") && !name.contains("frexp") && self.r.one_in(12) {
                i.omod = 1 + self.r.below(3) as u8;
            }
            if matches!(name, "v_add_nc_u32" | "v_sub_nc_u32" | "v_add_nc_i32" | "v_sub_nc_i32") && self.r.one_in(8) {
                i.clamp = true;
            }
            let is16 = d.dty.is16() || d.ty[..d.n].iter().any(|t| t.is16());
            if native_vop3 && is16 && self.r.one_in(5) {
                i.opsel = self.r.below(16) as u8;
                for k in 0..3 {
                    if k >= d.n || !d.ty[k].is16() || !matches!(i.src[k], Src::V(_) | Src::S(_)) {
                        i.opsel &= !(1 << k);
                    }
                }
                if !d.dty.is16() {
                    i.opsel &= 7;
                }
            }
            return i;
        }
        // The compact forms' SDWA and DPP words.
        if must_compact || i.carry_out || d.dty.dwords() == 2 || d.ty[..d.n].iter().any(|t| t.dwords() == 2) || name.contains("mac_") {
            return i;
        }
        let no_literal = (0..d.n).all(|k| !matches!(i.src[k], Src::Lit(_)));
        if no_literal && self.r.one_in(6) {
            let mut s = Sdwa { dst_sel: 6, dst_unused: 0, src_sel: [6, 6], sext: [false, false] };
            for k in 0..d.n {
                match d.ty[k] {
                    Ty::B32 => {
                        s.src_sel[k] = self.r.below(7) as u8;
                        s.sext[k] = s.src_sel[k] < 6 && self.r.one_in(3);
                    }
                    Ty::F16 | Ty::I16 => s.src_sel[k] = if self.r.one_in(2) { 4 + self.r.below(2) as u8 } else { 4 },
                    _ => {}
                }
            }
            match d.dty {
                Ty::B32 if !float_out => {
                    s.dst_sel = self.r.below(7) as u8;
                    s.dst_unused = self.r.below(3) as u8;
                }
                Ty::F16 | Ty::I16 => {
                    s.dst_sel = 4 + self.r.below(2) as u8;
                    s.dst_unused = if self.r.one_in(2) { 2 } else { 0 };
                }
                Ty::F32 => i.clamp = self.r.one_in(8),
                _ => {}
            }
            if float_in {
                if self.r.one_in(5) {
                    i.neg = self.r.below(1 << d.n) as u8;
                }
                if self.r.one_in(5) {
                    i.abs = self.r.below(1 << d.n) as u8;
                }
            }
            i.sdwa = Some(s);
        } else if self.depth == 0 && self.full && !mixed_sources && !i.carry_in && d.n > 0 && self.r.one_in(8) {
            i.dpp = Some(if self.r.one_in(3) {
                Dpp::Eight(self.r.next() as u32 & 0xFF_FFFF)
            } else {
                let n = 1 + self.r.below(15) as u16;
                Dpp::Row(match self.r.below(8) {
                    0 => self.r.below(256) as u16,
                    1 => 0x100 + n,
                    2 => 0x110 + n,
                    3 => 0x120 + n,
                    4 => 0x140,
                    5 => 0x141,
                    6 => 0x150 + n,
                    _ => 0x160 + n,
                })
            });
            // DPP8 has no modifier bits.
            if float_in && matches!(i.dpp, Some(Dpp::Row(_))) {
                if self.r.one_in(5) {
                    i.neg = self.r.below(1 << d.n) as u8;
                }
                if self.r.one_in(5) {
                    i.abs = self.r.below(1 << d.n) as u8;
                }
            }
        }
        i
    }

    fn block(&mut self, count: u32) -> Vec<Node> {
        let mut out = Vec::new();
        for _ in 0..count {
            let kind = self.r.below(100);
            if kind < 7 && self.depth < 3 {
                out.push(self.nested());
            } else if kind < 13 {
                out.push(Node::Inst(self.vcmp_inst(false)));
            } else if kind < 15 && self.depth > 0 {
                out.push(Node::Inst(self.vcmp_inst(true)));
            } else if kind < 38 {
                out.push(Node::Inst(self.salu()));
            } else {
                out.push(Node::Inst(self.valu()));
            }
        }
        out
    }

    fn nested(&mut self) -> Node {
        let count = 1 + self.r.below(6);
        let kind = self.r.below(4);
        let d = self.depth as u8;
        self.depth += 1;
        let node = match kind {
            0 => {
                let mut cmp = self.vcmp_inst(false);
                cmp.sdst = VCC_LO;
                let save = 24 + 2 * d;
                let then = self.block(count);
                let other = self.r.one_in(2).then(|| self.block(count));
                Node::If { cmp, save, then, other }
            }
            1 => {
                let cmp = self.scmp_inst();
                Node::Uniform { cmp, then: self.block(count), other: self.block(count) }
            }
            2 => {
                let times = 1 + self.r.below(5);
                Node::Loop { counter: 32 + d, times, body: self.block(count) }
            }
            _ if self.lanes_depth < 2 => {
                let l = self.lanes_depth as u8;
                let from = self.vreg(1);
                self.lanes_depth += 1;
                let body = self.block(count);
                self.lanes_depth -= 1;
                Node::Lanes { counter: 26 + l, limit: 28 + l, from, save: 36 + 2 * l, body }
            }
            _ => Node::Inst(self.valu()),
        };
        self.depth -= 1;
        node
    }
}

#[derive(Clone)]
struct Case {
    seed: u64,
    wave64: bool,
    threads: u32,
    groups: u32,
    body: Vec<Node>,
}

fn encode(nodes: &[Node], wave64: bool) -> Vec<u32> {
    let w64 = u32::from(wave64);
    // s_mov, s_and_saveexec, s_or_saveexec, s_xor, s_or, s_and by width.
    let mov = 0x03 + w64;
    let and_save = if wave64 { 0x24 } else { 0x3C };
    let or_save = if wave64 { 0x25 } else { 0x3D };
    let (and, or, xor) = (0x0E + w64, 0x10 + w64, 0x12 + w64);
    let exec = u32::from(EXEC_LO);
    let mut w = Vec::new();
    for node in nodes {
        match node {
            Node::Inst(i) => w.extend(i.words(wave64)),
            Node::If { cmp, save, then, other } => {
                let save = u32::from(*save);
                w.extend(cmp.words(wave64));
                w.push(sop1(and_save, save, u32::from(VCC_LO)));
                if other.is_some() {
                    w.push(sop2(xor, save, exec, save));
                }
                let then = encode(then, wave64);
                w.push(sopp(0x08, then.len() as i32));
                w.extend(then);
                if let Some(other) = other {
                    let other = encode(other, wave64);
                    w.push(sop1(or_save, save, save));
                    w.push(sop2(xor, exec, exec, save));
                    w.push(sopp(0x08, other.len() as i32));
                    w.extend(other);
                }
                w.push(sop2(or, exec, exec, save));
                // SCC 0: the translator has no flag of an EXEC operation.
                w.push(0xBF07_8080);
            }
            Node::Uniform { cmp, then, other } => {
                w.extend(cmp.words(wave64));
                let (then, other) = (encode(then, wave64), encode(other, wave64));
                w.push(sopp(0x04, then.len() as i32 + 1));
                w.extend(then);
                w.push(sopp(0x02, other.len() as i32));
                w.extend(other);
            }
            Node::Loop { counter, times, body } => {
                let c = u32::from(*counter);
                w.push(sop1(0x03, c, 128));
                let mut body = encode(body, wave64);
                body.push(sop2(0x00, c, c, 129));
                body.push(0xBF0A_0000 | (128 + times) << 8 | c);
                let back = -(body.len() as i32 + 1);
                body.push(sopp(0x05, back));
                w.extend(body);
            }
            Node::Lanes { counter, limit, from, save, body } => {
                let (c, l, save) = (u32::from(*counter), u32::from(*limit), u32::from(*save));
                w.push(sop1(mov, save, exec));
                w.push(0x1B << 25 | l << 17 | u32::from(*from) << 9 | 131);
                w.push(0x7E00_0200 | c << 17 | 128);
                let mut body = encode(body, wave64);
                body.push(0x25 << 25 | c << 17 | c << 9 | 129);
                // v_cmp_gt_u32 vcc, limit, counter
                body.push(0x7C00_0000 | 0xC4 << 17 | c << 9 | (256 + l));
                body.push(sop2(and, exec, exec, u32::from(VCC_LO)));
                let back = -(body.len() as i32 + 1);
                body.push(sopp(0x09, back));
                w.extend(body);
                w.push(sop1(mov, exec, save));
                w.push(0xBF07_8080);
            }
        }
    }
    w
}

impl Case {
    fn vector_base(&self) -> u32 {
        0
    }
    /// Scalar register `k` of group `g` starts as `x ^ g * by`.
    fn scalar_input(&self, k: u32) -> (u32, u32) {
        let mut r = Rng(self.seed.wrapping_mul(977) ^ u64::from(k) << 32);
        (value(&mut r), if r.one_in(2) { 0 } else { 0x9E37_79B1 })
    }
    fn output_base(&self) -> u32 {
        self.vector_base() + self.groups * self.threads * 64
    }
    fn bytes(&self) -> usize {
        (self.output_base() + self.groups * self.threads * 128) as usize
    }

    fn words(&self) -> Vec<u32> {
        let mubuf = |op: u32, vdata: u32, vaddr: u32, soffset: u32, offset: u32| {
            [0xE000_1000 | op << 18 | offset, soffset << 24 | 1 << 16 | vdata << 8 | vaddr]
        };
        // s_mul_i32 sN, s2, literal
        let mul = |dst: u32, x: u32| [sop2(0x26, dst, 2, 255), x];
        let mut w = vec![sop1(0x03, 4, 0), sop1(0x03, 5, 1), sop1(0x03, 6, 193), sop1(0x03, 7, 255), 0x3101_6FAC];
        // The scalar registers: a constant, changed by the group.
        for k in 0..WORK_S {
            let (x, by) = self.scalar_input(k);
            w.extend(mul(30, by));
            w.extend([sop2(0x12, u32::from(FIRST_S) + k, 30, 255), x]);
        }
        w.extend(mul(9, self.threads * 64));
        w.extend([sop2(0x00, 9, 9, 255), self.vector_base()]);
        w.push(0x1A << 25 | 24 << 17 | 0 << 9 | 134);
        for k in 0..WORK_V {
            w.extend(mubuf(0x0C, 1 + k, 24, 9, 4 * k));
        }
        w.push(S_WAITCNT);
        // VCC 0 and SCC 0.
        // v_cmp_f_u32 vcc, 0, v0: a mask the translator knows.
        w.push(0x7C00_0000 | 0xC0 << 17 | 128);
        w.push(0xBF07_8080);
        w.extend(encode(&self.body, self.wave64));
        w.push(sop1(if self.wave64 { 0x04 } else { 0x03 }, u32::from(EXEC_LO), 193));
        w.push(sop2(0x0A, 30, 129, 128));
        // v_cndmask_b32 v17, 0, 1, vcc
        w.extend([0xD501_0000 | 17, 128 | 129 << 9 | u32::from(VCC_LO) << 18]);
        w.extend(mul(9, self.threads * 128));
        w.extend([sop2(0x00, 9, 9, 255), self.output_base()]);
        w.push(0x1A << 25 | 25 << 17 | 0 << 9 | 135);
        for k in 0..WORK_V {
            w.extend(mubuf(0x1C, 1 + k, 25, 9, 4 * k));
        }
        for k in 0..WORK_S + 1 {
            let s = if k == WORK_S { 30 } else { u32::from(FIRST_S) + k };
            w.push(0x7E00_0200 | 18 << 17 | s);
            let at = if k == WORK_S { 29 } else { 16 + k };
            w.extend(mubuf(0x1C, 18, 25, 9, 4 * at));
        }
        w.extend(mubuf(0x1C, 17, 25, 9, 4 * 28));
        w.extend([S_WAITCNT, S_ENDPGM]);
        w
    }

    fn native(&self) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: self.wave64,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 2,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                // Two user-data SGPRs, then the group id.
                rsrc2: 2 << 1 | 1 << 7,
                threads: [self.threads, 1, 1],
            }),
            code: self.words().iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The input buffer.
    fn input(&self) -> Vec<u32> {
        let mut r = Rng(self.seed ^ 0x1234_5678_9ABC);
        let mut b = vec![0u32; self.bytes() / 4];
        for x in &mut b[..self.output_base() as usize / 4] {
            *x = value(&mut r);
        }
        b
    }

    /// What the reference leaves in the output area, dword for dword, with
    /// what to compare it with.
    fn expect(&self, input: &[u32], loose: bool) -> Vec<(u32, u8)> {
        let width = if self.wave64 { 64 } else { 32 };
        let mut out = vec![(0u32, reference::OPEN); (self.groups * self.threads * 32) as usize];
        for g in 0..self.groups {
            for wave in 0..self.threads.div_ceil(width) {
                let first = wave * width;
                let lanes = (self.threads - first).min(width);
                let mut w = reference::Wave {
                    wave64: self.wave64,
                    lanes,
                    s: [0; 128],
                    st: [false; 128],
                    v: vec![[0; 64]; 32],
                    vt: vec![[0; 64]; 32],
                    scc: false,
                    scct: false,
                    lost: false,
                    loose,
                };
                w.s[2] = g;
                for k in 0..WORK_S {
                    let (x, by) = self.scalar_input(k);
                    w.s[(u32::from(FIRST_S) + k) as usize] = x ^ g.wrapping_mul(by);
                }
                for l in 0..lanes {
                    w.v[0][l as usize] = first + l;
                    let at = self.vector_base() / 4 + (g * self.threads + first + l) * 16;
                    for k in 0..WORK_V {
                        w.v[(1 + k) as usize][l as usize] = input[(at + k) as usize];
                    }
                }
                w.set_mask(EXEC_LO, w.all(), false);
                w.run(&self.body);
                if w.lost {
                    continue;
                }
                let vcc = u64::from(w.s[106]) | u64::from(w.s[107]) << 32;
                for l in 0..lanes as usize {
                    let at = ((g * self.threads + first) as usize + l) * 32;
                    let o = &mut out[at..at + 32];
                    for k in 0..16 {
                        o[k] = (w.v[1 + k][l], w.vt[1 + k][l]);
                    }
                    for k in 0..12 {
                        let s = usize::from(FIRST_S) + k;
                        o[16 + k] = (w.s[s], if w.st[s] { reference::OPEN } else { reference::EXACT });
                    }
                    let vt = if w.st[106] || w.wave64 && w.st[107] { reference::OPEN } else { reference::EXACT };
                    o[28] = ((vcc >> l & 1) as u32, vt);
                    o[29] = (u32::from(w.scc), if w.scct { reference::OPEN } else { reference::EXACT });
                }
            }
        }
        out
    }

    fn differences(&self, input: &[u32], got: &[u32], loose: bool) -> (Option<String>, usize) {
        let want = self.expect(input, loose);
        let out = &got[self.output_base() as usize / 4..];
        let mut compared = 0;
        for (lane, (w, g)) in want.chunks(32).zip(out.chunks(32)).enumerate() {
            compared += usize::from(w[0].1 != reference::OPEN || w[29].1 != reference::OPEN);
            for (k, (&(x, t), &y)) in w.iter().zip(g).enumerate().take(30) {
                let nan = |v: u32| v & 0x7FFF_FFFF > 0x7F80_0000 || v & 0x7FFF > 0x7C00 || v >> 16 & 0x7FFF > 0x7C00 || v & 0x7FF0_0000 == 0x7FF0_0000;
                let same = match t {
                    reference::EXACT => x == y,
                    // A NaN's payload is free (also a double's low dword).
                    reference::NAN => x == y || nan(y) || x != 0x7FF8_0000 && nan(x),
                    _ => true,
                };
                // The low dword of a NaN double.
                let low_of_nan = t == reference::NAN && w.get(k + 1).is_some_and(|&(h, ht)| ht == reference::NAN && h & 0x7FF0_0000 == 0x7FF0_0000);
                if !same && !low_of_nan {
                    let what = if k < 16 {
                        format!("v{}", k + 1)
                    } else if k < 28 {
                        format!("s{}", k - 16 + 12)
                    } else if k == 28 {
                        "vcc".into()
                    } else {
                        "scc".into()
                    };
                    let all: Vec<&str> = vec![];
                    let _ = all;
                    return (
                        Some(format!(
                            "group {} thread {}: {what} is {y:#010x}, the console's is {x:#010x}",
                            lane as u32 / self.threads,
                            lane as u32 % self.threads
                        )),
                        compared,
                    );
                }
            }
        }
        (None, compared)
    }

    fn text(&self) -> String {
        let mut out = format!(
            "seed {} wave{} threads {} groups {}\n",
            self.seed,
            if self.wave64 { 64 } else { 32 },
            self.threads,
            self.groups
        );
        fn walk(out: &mut String, nodes: &[Node], depth: usize, wave64: bool) {
            let pad = "  ".repeat(depth);
            let inst = |i: &Inst| {
                let mut words = i.words(wave64);
                let hex: Vec<String> = words.iter().map(|w| format!("{w:08X}")).collect();
                words.push(S_ENDPGM);
                let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let text = gfx10::decode(&code).ok().and_then(|l| l.first().map(|i| i.text(wave64))).unwrap_or_default();
                format!("{text}  [{}]", hex.join(" "))
            };
            for node in nodes {
                match node {
                    Node::Inst(i) => {
                        let _ = writeln!(out, "{pad}{}", inst(i));
                    }
                    Node::If { cmp, then, other, save } => {
                        let _ = writeln!(out, "{pad}if (save s{save}) {}", inst(cmp));
                        walk(out, then, depth + 1, wave64);
                        if let Some(other) = other {
                            let _ = writeln!(out, "{pad}else");
                            walk(out, other, depth + 1, wave64);
                        }
                    }
                    Node::Uniform { cmp, then, other } => {
                        let _ = writeln!(out, "{pad}uniform if {}", inst(cmp));
                        walk(out, then, depth + 1, wave64);
                        let _ = writeln!(out, "{pad}else");
                        walk(out, other, depth + 1, wave64);
                    }
                    Node::Loop { counter, times, body } => {
                        let _ = writeln!(out, "{pad}loop s{counter} {times} times");
                        walk(out, body, depth + 1, wave64);
                    }
                    Node::Lanes { counter, limit, from, body, .. } => {
                        let _ = writeln!(out, "{pad}per-lane loop v{counter} < v{limit} = v{from} & 3");
                        walk(out, body, depth + 1, wave64);
                    }
                }
            }
        }
        walk(&mut out, &self.body, 0, self.wave64);
        out
    }
}

/// The translator's options: the product's on this kind of Mac (without
/// `dxil_fast_math`, which lets the host reassociate float arithmetic), or
/// none of its clean-up passes and fast forms.
fn options(plain: bool) -> Options {
    let mut o = Options {
        host_wave32: true,
        air_direct: true,
        halves_local: true,
        halves_shared_lds: true,
        halves_exchange: true,
        halves_walk: true,
        halves_whole_wave: true,
        halves_group_skip: true,
        halves_fast_first: true,
        halves_exec_ballot: true,
        wave64_ballot_reuse: true,
        lds_rounds: true,
        lds_waits: true,
        first_active: true,
        f16_host: true,
        ..Options::default()
    };
    if !plain {
        o.shader_clean = 31;
        o.fast_math = true;
        o.fast_flush = true;
        o.fast_minmax = true;
        o.fast_legacy_mul = true;
        o.f16_lean = true;
        o.counted_loops = true;
        o.meet_together = true;
        o.first_lane = true;
        o.typed_fuse = true;
        o.no_loop_discard = true;
        o.join_reads = 1;
        o.light_descalar = true;
        o.guard_chains = true;
        o.number_chains = true;
        o.root_powers = true;
        o.last_step = true;
        o.wide_loads = true;
        o.native_atomics = true;
        o.native_f16 = true;
        o.agx_fast_valu = true;
    }
    o
}

/// The kernel's Metal library, or why there is none.
fn translate(case: &Case, plain: bool, exact16: bool) -> Result<Vec<u8>, String> {
    let native = case.native();
    let empty = container::build(&[]);
    let c = dxbc::Container::parse(&empty).map_err(|e| e.to_string())?;
    let (p, st) = range::build(&native.patched_code(), native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let res = resource::track_with(&p, &native.layout, native.stage, st.as_ref().ok(), Default::default())
        .map_err(|e| e.to_string())?;
    let io = io::raise(&p, &native).map_err(|e| e.to_string())?;
    let st = st.map_err(|e| e.to_string())?;
    let input = EmitInput { c: &c, native: &native, p: &p, st: &st, io: &io, res: &res };
    let mut o = options(plain);
    o.f16_host &= !exact16;
    let host = emit_pruned(&input, o, None).map_err(|e| e.to_string())?;
    let hair = air::extract_hair_part(&host.dxil).ok_or("the AIR lowering declined it")?;
    // "HAIR", three lengths, the entry, its JSON, the library.
    let len = |at: usize| u32::from_le_bytes(hair[at..at + 4].try_into().unwrap()) as usize;
    let at = 16 + len(4) + len(8);
    Ok(hair[at..at + len(12)].to_vec())
}

fn runner(dir: &Path) -> Option<PathBuf> {
    let source = dir.join("run.m");
    std::fs::write(&source, include_str!("../../../../tools/metal/alu-fuzz/run.m")).ok()?;
    let out = dir.join("run");
    let status = Command::new("xcrun")
        .args(["clang", "-fobjc-arc", "-O1", "-framework", "Metal", "-framework", "Foundation", "-o"])
        .arg(&out)
        .arg(&source)
        .status()
        .ok()?;
    status.success().then_some(out)
}

/// The refusal with the instruction it names.
fn at_instruction(case: &Case, e: String) -> String {
    let code: Vec<u8> = case.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    let found = e.strip_prefix("GFX10 code at 0x").and_then(|r| r.split_once(':')).and_then(|(at, why)| {
        let at = usize::from_str_radix(at, 16).ok()?;
        let i = gfx10::decode(&code).ok()?.into_iter().find(|i| i.offset == at)?;
        Some(format!("{}:{why}", i.name().unwrap_or("?")))
    });
    found.unwrap_or(e)
}

struct Fuzz {
    dir: PathBuf,
    runner: PathBuf,
    plain: bool,
    /// f16 results in integer code, not through `f16_host`.
    exact16: bool,
}

enum Outcome {
    Same(usize),
    Refused(String),
    /// A difference, a Metal error or a panic.
    Bad(String),
}

impl Fuzz {
    fn run(&self, cases: &[Case]) -> Vec<Outcome> {
        let mut out: Vec<Option<Outcome>> = cases.iter().map(|_| None).collect();
        let mut list = String::new();
        let mut inputs = BTreeMap::new();
        for (n, case) in cases.iter().enumerate() {
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| translate(case, self.plain, self.exact16)));
            match made {
                Ok(Ok(lib)) => {
                    let (l, i, o) = (self.dir.join(format!("{n}.lib")), self.dir.join(format!("{n}.in")), self.dir.join(format!("{n}.out")));
                    let input = case.input();
                    std::fs::write(&l, lib).unwrap();
                    std::fs::write(&i, input.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                    let _ = std::fs::remove_file(&o);
                    let _ = writeln!(list, "{} {} {} {} {}", l.display(), i.display(), o.display(), case.threads, case.groups);
                    inputs.insert(n, input);
                }
                Ok(Err(e)) => out[n] = Some(Outcome::Refused(at_instruction(case, e))),
                Err(p) => {
                    let text = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()));
                    out[n] = Some(Outcome::Bad(format!("the translator panicked: {}", text.unwrap_or_default())));
                }
            }
        }
        let manifest = self.dir.join("list");
        std::fs::write(&manifest, list).unwrap();
        let run = Command::new(&self.runner).arg(&manifest).output().expect("the runner");
        let log = format!("{}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
        let noisy: Vec<&str> = log
            .lines()
            .filter(|l| !l.is_empty() && !l.contains("Metal API Validation Enabled") && !l.contains("Metal GPU Validation Enabled"))
            .collect();
        for (n, input) in inputs {
            let path = self.dir.join(format!("{n}.out"));
            out[n] = Some(match std::fs::read(&path) {
                Ok(bytes) => {
                    let got: Vec<u32> = bytes.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                    match cases[n].differences(&input, &got, !self.plain) {
                        (None, compared) => Outcome::Same(compared),
                        (Some(d), _) => Outcome::Bad(d),
                    }
                }
                Err(_) => Outcome::Bad(format!("no output: {}", noisy.join("\n"))),
            });
        }
        if !noisy.is_empty() {
            eprintln!("runner: {}", noisy[..noisy.len().min(20)].join("\n"));
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    fn bad(&self, case: &Case) -> Option<String> {
        match self.run(std::slice::from_ref(case)).pop() {
            Some(Outcome::Bad(d)) => Some(d),
            _ => None,
        }
    }

    /// The smallest form of a failing case that drops can find.
    fn minimise(&self, mut case: Case) -> Case {
        let mut tries = 0;
        loop {
            let mut changed = false;
            let total = count(&case.body);
            let mut k = 0;
            while k < count(&case.body) && tries < 600 {
                for how in [Cut::Drop, Cut::Unwrap, Cut::Simplify] {
                    let mut smaller = case.clone();
                    let mut at = k;
                    if !cut(&mut smaller.body, &mut at, how) {
                        continue;
                    }
                    tries += 1;
                    if self.bad(&smaller).is_some() {
                        case = smaller;
                        changed = true;
                        break;
                    }
                }
                k += 1;
            }
            if case.groups > 1 {
                let mut smaller = case.clone();
                smaller.groups = case.groups / 2;
                if self.bad(&smaller).is_some() {
                    case = smaller;
                    changed = true;
                }
            }
            if !changed || tries >= 600 || total == 0 {
                return case;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Cut {
    Drop,
    Unwrap,
    Simplify,
}

fn count(nodes: &[Node]) -> usize {
    nodes
        .iter()
        .map(|n| {
            1 + match n {
                Node::Inst(_) => 0,
                Node::If { then, other, .. } => count(then) + other.as_deref().map_or(0, count),
                Node::Uniform { then, other, .. } => count(then) + count(other),
                Node::Loop { body, .. } | Node::Lanes { body, .. } => count(body),
            }
        })
        .sum()
}

/// Applies `how` to node `at` in walk order; whether anything changed.
fn cut(nodes: &mut Vec<Node>, at: &mut usize, how: Cut) -> bool {
    let mut k = 0;
    while k < nodes.len() {
        if *at == 0 {
            match how {
                Cut::Drop => {
                    nodes.remove(k);
                    return true;
                }
                Cut::Unwrap => {
                    let inner = match nodes[k].clone() {
                        Node::Inst(_) => return false,
                        Node::If { mut then, other, .. } => {
                            then.extend(other.unwrap_or_default());
                            then
                        }
                        Node::Uniform { mut then, other, .. } => {
                            then.extend(other);
                            then
                        }
                        Node::Loop { body, .. } | Node::Lanes { body, .. } => body,
                    };
                    nodes.splice(k..=k, inner);
                    return true;
                }
                Cut::Simplify => {
                    let Node::Inst(i) = &mut nodes[k] else { return false };
                    let had = i.neg != 0 || i.abs != 0 || i.clamp || i.omod != 0 || i.opsel != 0 || i.sdwa.is_some() || i.dpp.is_some() || i.neg_hi != 0;
                    (i.neg, i.abs, i.clamp, i.omod, i.opsel, i.neg_hi) = (0, 0, false, 0, 0, 0);
                    (i.sdwa, i.dpp) = (None, None);
                    return had;
                }
            }
        }
        *at -= 1;
        let inner = match &mut nodes[k] {
            Node::Inst(_) => false,
            Node::If { then, other, .. } => cut(then, at, how) || *at != usize::MAX && other.as_mut().is_some_and(|o| cut(o, at, how)),
            Node::Uniform { then, other, .. } => cut(then, at, how) || cut(other, at, how),
            Node::Loop { body, .. } | Node::Lanes { body, .. } => cut(body, at, how),
        };
        if inner {
            return true;
        }
        k += 1;
    }
    false
}

/// One instruction of `d` on plain registers, for asking whether the
/// translator has it.
fn sample(d: &Def, scalar: bool, wave64: bool) -> Inst {
    let mut i = Inst::new(d.name, d.enc, d.opcode);
    (i.ty, i.dty, i.n) = (d.ty, d.dty, d.n);
    i.dst = if scalar { 12 } else { 8 };
    for k in 0..d.n {
        i.src[k] = if scalar { Src::S(14 + 2 * k as u8) } else { Src::V(1 + 2 * k as u8) };
    }
    match d.name {
        "v_readfirstlane_b32" | "v_readlane_b32" => {
            i.dst = 12;
            i.src[1] = Src::Inline(129);
        }
        "v_writelane_b32" => (i.src[0], i.src[1]) = (Src::S(12), Src::Inline(129)),
        "v_fmaak_f32" | "v_fmaak_f16" => i.src[2] = Src::Lit(0x3C00),
        "v_fmamk_f32" | "v_fmamk_f16" => i.src[1] = Src::Lit(0x3C00),
        n if n.starts_with("v_pk_") => i.enc = Enc::Vop3p,
        _ => {}
    }
    i.carry_in = d.name.ends_with("_co_ci_u32") || d.name == "v_cndmask_b32";
    i.carry_out = d.name.contains("_co_") || d.name.starts_with("v_mad_u64") || d.name.starts_with("v_mad_i64");
    if i.carry_in {
        i.src[2] = Src::S(VCC_LO);
    }
    let _ = wave64;
    i
}

/// Whether the translator takes a program of this one instruction.
fn taken(i: Inst) -> Result<(), String> {
    let case = Case { seed: 0, wave64: false, threads: 32, groups: 1, body: vec![Node::Inst(i)] };
    std::panic::catch_unwind(|| translate(&case, false, false).map(|_| ()).map_err(|e| at_instruction(&case, e)))
        .unwrap_or_else(|_| Err(format!("{}: the translator panicked", case.text())))
}

struct Tables {
    /// What the translator refused one at a time.
    refused: Vec<String>,
    ops: Ops,
    scalar: Vec<Def>,
    vector: Vec<Def>,
    vcmp: Vec<&'static str>,
    scmp: Vec<&'static str>,
}

fn tables() -> Tables {
    let ops = probe();
    let mut refused = Vec::new();
    let mut have = |defs: Vec<Def>, scalar: bool| -> Vec<Def> {
        defs.into_iter()
            .filter(|d| {
                let mut i = sample(d, scalar, false);
                // Natively VOP3 or a compact form, as sampled.
                if i.carry_out && i.enc == Enc::Vop2 {
                    i.sdst = VCC_LO;
                }
                match taken(i) {
                    Ok(()) => true,
                    Err(e) => {
                        refused.push(format!("{} ({e})", d.name));
                        false
                    }
                }
            })
            .collect()
    };
    let scalar = have(defs(SCALAR, &ops), true);
    let vector = have(defs(VECTOR, &ops), false);
    let mut vcmp: Vec<&'static str> = ops.map.keys().filter(|n| n.starts_with("v_cmp")).copied().collect();
    let mut scmp: Vec<&'static str> =
        ops.map.keys().filter(|n| n.starts_with("s_cmp_") || n.starts_with("s_bitcmp")).copied().collect();
    vcmp.sort_unstable();
    scmp.sort_unstable();
    let mut compares = |names: Vec<&'static str>| -> Vec<&'static str> {
        names
            .into_iter()
            .filter(|&name| {
                let (enc, op) = ops.map[name];
                let mut i = Inst::new(name, enc, op);
                i.n = 2;
                i.src[0] = if name.starts_with('v') { Src::V(1) } else { Src::S(14) };
                i.src[1] = if name.starts_with('v') { Src::V(3) } else { Src::S(16) };
                match taken(i) {
                    Ok(()) => true,
                    Err(e) => {
                        refused.push(format!("{name} ({e})"));
                        false
                    }
                }
            })
            .collect()
    };
    let vcmp = compares(vcmp);
    let scmp = compares(scmp);
    Tables { refused, ops, scalar, vector, vcmp, scmp }
}

/// The case of `seed`; `only` keeps the instructions of a few names, so that
/// a program that the translator refuses leaves others to run.
fn case(t: &Tables, seed: u64, groups: u32, instructions: u32) -> Case {
    let mut r = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xA5A5_5A5A);
    let wave64 = r.one_in(2);
    let threads = if wave64 {
        *r.pick(&[64, 64, 64, 64, 128, 192, 32, 96, 8])
    } else {
        *r.pick(&[32, 32, 32, 64, 64, 128, 16, 48, 5])
    };
    let full = threads % if wave64 { 64 } else { 32 } == 0;
    let count = 3 + r.below(instructions);
    let mut g = Gen {
        r,
        wave64,
        full,
        scalar: &t.scalar,
        vector: &t.vector,
        ops: &t.ops,
        vcmp: &t.vcmp,
        scmp: &t.scmp,
        depth: 0,
        lanes_depth: 0,
    };
    let body = g.block(count);
    Case { seed, wave64, threads, groups: (groups * 64 / threads.max(32)).max(1), body }
}

#[test]
fn alu_fuzz() {
    let long = std::env::var("HAYT_ALU_FUZZ").ok();
    let mut parts = long.as_deref().unwrap_or("0:24").split(':');
    let first: u64 = parts.next().unwrap().parse().unwrap();
    let seeds: u64 = parts.next().map_or(100, |s| s.parse().unwrap());
    let plain = parts.next() == Some("plain");
    let dir = std::env::temp_dir().join(format!("hayt-alu-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(runner) = runner(&dir) else {
        eprintln!("no Metal runner (xcrun clang); skipped");
        return;
    };
    let fuzz = Fuzz { dir: dir.clone(), runner, plain, exact16: false };
    let t = tables();
    if long.is_some() {
        eprintln!("not translated, and left out: {}", t.refused.join(", "));
    }
    let (groups, instructions) = if long.is_some() { (64, 40) } else { (4, 16) };
    let started = std::time::Instant::now();
    let (mut same, mut lanes, mut compared) = (0u64, 0u64, 0u64);
    let mut refused: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut seen: BTreeMap<String, u32> = BTreeMap::new();
    let all: Vec<u64> = (first..first + seeds).collect();
    for batch in all.chunks(32) {
        let cases: Vec<Case> = batch.iter().map(|&s| case(&t, s, groups, instructions)).collect();
        for (case, outcome) in cases.iter().zip(fuzz.run(&cases)) {
            match outcome {
                Outcome::Same(n) => {
                    same += 1;
                    lanes += u64::from(case.groups * case.threads);
                    compared += n as u64;
                }
                Outcome::Refused(e) => {
                    let entry = refused.entry(e).or_insert((0, case.seed));
                    entry.0 += 1;
                }
                Outcome::Bad(d) => {
                    if failures.len() >= 12 {
                        failures.push((case.seed, d));
                        continue;
                    }
                    if std::env::var_os("HAYT_ALU_FUZZ_SHOW").is_some() {
                        eprintln!("seed {}, whole: {d}\n{}", case.seed, case.text());
                    }
                    let small = fuzz.minimise(case.clone());
                    let d = fuzz.bad(&small).unwrap_or(d);
                    let text = small.text();
                    // One report per shape: the names the program is left with.
                    let key: String = text.lines().skip(1).map(|l| l.split_whitespace().next().unwrap_or("")).collect();
                    let n = seen.entry(key).or_insert(0);
                    *n += 1;
                    if *n == 1 {
                        eprintln!("FAIL seed {}: {d}\n{text}", case.seed);
                    }
                    failures.push((case.seed, d));
                }
            }
        }
        if long.is_some() && std::env::var_os("HAYT_ALU_FUZZ_SECONDS").is_some_and(|s| started.elapsed().as_secs() > s.to_string_lossy().parse().unwrap_or(60)) {
            eprintln!("stopped at seed {}", batch.last().unwrap());
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "alu_fuzz{}: {same} programs agree ({lanes} lane cases, {compared} compared), {} failed, {} refused, {:.0?}",
        if plain { " plain" } else { "" },
        failures.len(),
        refused.values().map(|v| v.0).sum::<u64>(),
        started.elapsed()
    );
    for (why, (n, seed)) in &refused {
        eprintln!("  refused {n} (seed {seed}): {why}");
    }
    assert!(failures.is_empty(), "seeds that differ: {:?}", failures.iter().map(|f| f.0).collect::<Vec<_>>());
    if long.is_none() {
        assert!(same * 2 > seeds, "most programs were refused");
    }
}

/// Hand-written programs: each must give the console's values.
fn hand(tag: &str, shapes: Vec<(&str, bool, u32, Vec<Node>)>) {
    hand_as(tag, false, false, shapes);
}

/// [`hand`], translated with no clean-up passes and no fast forms if `plain`,
/// and without `f16_host` if `exact16`.
fn hand_as(tag: &str, plain: bool, exact16: bool, shapes: Vec<(&str, bool, u32, Vec<Node>)>) {
    let dir = std::env::temp_dir().join(format!("hayt-alu-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(runner) = runner(&dir) else {
        eprintln!("no Metal runner (xcrun clang); skipped");
        return;
    };
    let fuzz = Fuzz { dir: dir.clone(), runner, plain, exact16 };
    let cases: Vec<Case> = shapes
        .iter()
        .map(|(_, wave64, threads, body)| Case { seed: 7, wave64: *wave64, threads: *threads, groups: 2, body: body.clone() })
        .collect();
    let mut bad = Vec::new();
    for ((name, wave64, threads, _), outcome) in shapes.iter().zip(fuzz.run(&cases)) {
        let what = format!("{name} wave{} {threads} threads", if *wave64 { 64 } else { 32 });
        match outcome {
            Outcome::Same(_) => {}
            Outcome::Refused(e) => bad.push(format!("{what}: refused: {e}")),
            Outcome::Bad(d) => bad.push(format!("{what}: {d}")),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The instruction `name` with `sources`, typed as [`SCALAR`] writes it.
fn make(name: &str, dst: u8, sources: &[Src], types: &str) -> Node {
    Node::Inst(make_inst(name, dst, sources, types))
}

fn make_inst(name: &str, dst: u8, sources: &[Src], types: &str) -> Inst {
    static OPS: std::sync::OnceLock<Ops> = std::sync::OnceLock::new();
    let ops = OPS.get_or_init(probe);
    let (&name, &(enc, op)) = ops.map.get_key_value(name).expect("an instruction");
    let mut i = Inst::new(name, enc, op);
    let (s, d) = types.split_once('>').unwrap();
    for (k, c) in s.bytes().enumerate() {
        i.ty[k] = Ty::of(c);
        i.src[k] = sources[k];
    }
    (i.n, i.dty, i.dst) = (s.len(), Ty::of(d.as_bytes()[0]), dst);
    i
}

#[test]
fn scalar_sums_leave_their_carry_or_overflow_in_scc() {
    use Src::{Inline, Lit};
    let scc_to = |dst| make("s_cselect_b32", dst, &[Inline(129), Inline(128)], "bb>b");
    let mut shapes = Vec::new();
    let pairs = [(Lit(1), Inline(130)), (Lit(0x8000_0000), Inline(129)), (Lit(0x7FFF_FFFF), Lit(0x7FFF_FFFF)), (Lit(0xFFFF_FFFF), Inline(193))];
    for n in ["s_lshl1_add_u32", "s_lshl4_add_u32", "s_add_i32", "s_sub_i32"] {
        let mut body = Vec::new();
        for (k, (a, b)) in pairs.into_iter().enumerate() {
            body.push(make(n, 12, &[a, b], "bb>b"));
            body.push(scc_to(13 + k as u8));
        }
        shapes.push((n, false, 32, body));
    }
    let mut addk = make_inst("s_addk_i32", 13, &[], ">b");
    addk.imm = 0x7FFF;
    let body = vec![make("s_mov_b32", 13, &[Lit(0x7FFF_FFF0)], "b>b"), Node::Inst(addk), scc_to(14)];
    shapes.push(("s_addk_i32", false, 32, body));
    hand("scc", shapes);
}

/// `lg` is false for a NaN, and for a group that does not fill its last
/// wave, EXEC read as data in wave64 has its lanes.
#[test]
fn float_compares_and_partial_waves_give_the_console_masks() {
    use Src::{Inline, S, V};
    let ops = ["f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru"];
    let mut shapes = Vec::new();
    for (ty, suffix, name) in [(Ty::F16, "f16", "v_cmp f16"), (Ty::F32, "f32", "v_cmp f32")] {
        for (a, b) in [(V(3), Inline(240)), (V(1), V(2))] {
            for part in ops.chunks(6) {
                let body = part
                    .iter()
                    .enumerate()
                    .map(|(k, op)| {
                        let full = format!("v_cmp_{op}_{suffix}");
                        let mut i = make_inst(&full, 0, &[a, b], if ty == Ty::F16 { "hh>b" } else { "ff>b" });
                        // VOP3, into a scalar pair.
                        (i.enc, i.sdst) = (Enc::Vop3, 12 + 2 * k as u8);
                        Node::Inst(i)
                    })
                    .collect();
                shapes.push((name, true, 64, body));
            }
        }
    }
    for threads in [32, 96] {
        let body = vec![
            make("s_mov_b64", 12, &[S(EXEC_LO)], "q>q"),
            make("s_xnor_b32", 14, &[S(14), S(EXEC_LO)], "bb>b"),
            make("s_bcnt1_i32_b32", 15, &[S(EXEC_LO)], "b>b"),
        ];
        shapes.push(("exec of a partial wave", true, threads, body));
    }
    hand("masks", shapes);
}

#[test]
fn a_16_bit_conversion_keeps_the_high_half() {
    use Src::{S, V};
    let mut shapes = Vec::new();
    for looped in [false, true] {
        let max = make("v_max3_f32", 13, &[V(4), V(5), V(11)], "fff>f");
        let first = if looped { Node::Lanes { counter: 26, limit: 28, from: 15, save: 36, body: vec![max] } } else { max };
        let body = vec![first, make("v_cvt_f16_u16", 13, &[S(21)], "s>h")];
        shapes.push(("v_cvt_f16_u16", true, 64, body));
    }
    hand("half", shapes);
}

/// Metal's compiler narrows a sign-extended half to 16 bits in a signed
/// compare, a bit count and a leading-zero count.
#[test]
fn sign_extended_halves_keep_their_high_bits() {
    use Src::{Inline, Lit, S, V};
    let mut shapes = Vec::new();
    for (name, other) in [("v_cmp_lt_i16", Inline(194)), ("v_cmp_le_i16", Lit(0xFFFE)), ("v_cmp_gt_i16", S(20))] {
        let mut i = make_inst(name, 0, &[V(1), other], "ss>b");
        (i.enc, i.sdst) = (Enc::Vop3, 12);
        shapes.push((name, true, 64, vec![Node::Inst(i)]));
    }
    // `ashr x, 16`, then the counts.
    for (name, count) in [
        ("s_bcnt1_i32_b32", make("s_bcnt1_i32_b32", 14, &[S(22)], "b>b")),
        ("s_flbit_i32_b32", make("s_flbit_i32_b32", 14, &[S(22)], "b>b")),
        ("v_bcnt_u32_b32", make("v_bcnt_u32_b32", 3, &[S(22), Inline(128)], "bb>b")),
        ("v_ffbh_u32", make("v_ffbh_u32", 3, &[S(22)], "b>b")),
    ] {
        let extended = make("s_ashr_i32", 22, &[S(18), Inline(144)], "bb>b");
        shapes.push((name, true, 64, vec![extended, count]));
    }
    hand("halves", shapes);
}

#[test]
fn vcc_read_as_data_inside_a_per_lane_loop() {
    use Src::{S, V};
    let lanes = |from, body| vec![Node::Lanes { counter: 26, limit: 28, from, save: 36, body }];
    let max = || make("v_max_f16", 6, &[S(VCC_LO), V(11)], "hh>h");
    let cvt = || make("v_cvt_i16_f16", 15, &[S(VCC_LO)], "h>s");
    let min = || make("v_min_i32", 16, &[S(VCC_LO), V(11)], "bb>b");
    let mut shapes = vec![
        ("max", true, 128, lanes(6, vec![max()])),
        ("cvt", false, 16, lanes(3, vec![cvt()])),
        ("cvt", false, 32, lanes(3, vec![cvt()])),
        ("min", true, 96, lanes(15, vec![min()])),
        ("min", true, 64, lanes(15, vec![min()])),
    ];
    shapes.push(("min", false, 32, lanes(15, vec![min()])));
    // The loop body empty, the read after it: VCC is 0.
    for (_, _, _, body) in &mut shapes {
        let Node::Lanes { body: inner, .. } = &mut body[0] else { unreachable!() };
        let read = std::mem::take(inner);
        body.extend(read);
    }
    hand("m2", shapes);
}

#[test]
fn a_logical_op_of_exec_and_data_keeps_the_absent_lanes_bits() {
    use Src::{Inline, S};
    let mut shapes = Vec::new();
    for threads in [16, 48] {
        for op in ["s_and_b32", "s_or_b32", "s_xor_b32", "s_andn2_b32", "s_orn2_b32", "s_nand_b32", "s_nor_b32", "s_xnor_b32"] {
            for src in [[S(14), S(EXEC_LO)], [S(EXEC_LO), S(14)], [S(14), S(VCC_LO)]] {
                let scc = make("s_cmp_lg_u32", 0, &[Inline(128), Inline(128)], "bb>b");
                shapes.push((op, false, threads, vec![make(op, 12, &src, "bb>b"), scc]));
            }
        }
    }
    hand("m3", shapes);
}

#[test]
fn s_cselect_b64_with_exec_in_a_partial_group() {
    use Src::{Inline, S};
    let mut shapes = Vec::new();
    for threads in [32, 96] {
        for src in [[S(EXEC_LO), S(14)], [S(14), S(EXEC_LO)], [S(EXEC_LO), Inline(193)]] {
            for cmp in ["s_cmp_eq_u32", "s_cmp_lg_u32"] {
                let mut c = make_inst(cmp, 0, &[S(12), S(12)], "bb>b");
                c.n = 2;
                shapes.push(("cselect", true, threads, vec![Node::Inst(c), make("s_cselect_b64", 16, &src, "qq>q")]));
            }
        }
    }
    hand("m4", shapes);
}

/// A 32-bit denormal constant, literal or held in an SGPR, is read as a zero
/// of its sign; a move and `v_cmp_class_f32` see its bits.
#[test]
fn denormal_constants_are_flushed_as_register_denormals_are() {
    use Src::{Lit, S, V};
    let mut shapes = Vec::new();
    for (name, k) in [("a positive literal", 0x1E), ("a negative literal", 0x8000_001E)] {
        let mut body = vec![make("s_mov_b32", 12, &[Lit(k)], "b>b")];
        for (n, src) in [Lit(k), S(12)].into_iter().enumerate() {
            let at = 2 + 5 * n as u8;
            body.push(make("v_ceil_f32", at, &[src], "f>f"));
            body.push(make("v_floor_f32", at + 1, &[src], "f>f"));
            body.push(make("v_cvt_flr_i32_f32", at + 2, &[src], "f>b"));
            body.push(make("v_mov_b32", at + 3, &[src], "b>b"));
            let mut class = make_inst("v_cmp_class_f32", 0, &[src, S(13)], "fb>b");
            (class.enc, class.sdst) = (Enc::Vop3, 14 + 2 * n as u8);
            // Both denormal classes, 0x90.
            let mut mask = make_inst("s_movk_i32", 13, &[], ">b");
            mask.imm = 0x90;
            body.push(Node::Inst(mask));
            class.src[1] = S(13);
            body.push(Node::Inst(class));
        }
        let mut neg = make_inst("v_mov_b32", 12, &[Lit(k)], "f>f");
        (neg.enc, neg.opcode, neg.neg) = (Enc::Vop3, neg.opcode + 0x180, 1);
        body.push(Node::Inst(neg));
        // Beside an input denormal: the sum and differences that a host's
        // compiler takes for the other operand alone.
        body.push(make("v_mov_b32", 14, &[Lit(0x33)], "b>b"));
        for (n, name) in ["v_add_f32", "v_sub_f32", "v_subrev_f32"].into_iter().enumerate() {
            body.push(make(name, 15 + 2 * n as u8, &[Lit(k), V(1)], "ff>f"));
            body.push(make(name, 16 + 2 * n as u8, &[S(12), V(14)], "ff>f"));
        }
        shapes.push((name, false, 32, body));
    }
    hand("denorm-const", shapes);
}

/// An output modifier gives +0 for a -0 result (RDNA2 ISA, 6.2.2).
#[test]
fn an_output_modifier_turns_minus_zero_into_plus_zero() {
    use Src::{Inline, Lit};
    let mut shapes = Vec::new();
    for omod in 1..4 {
        let mut rndne = make_inst("v_rndne_f32", 2, &[Lit((-0.3f32).to_bits())], "f>f");
        (rndne.enc, rndne.opcode, rndne.omod) = (Enc::Vop3, rndne.opcode + 0x180, omod);
        let mut ldexp = make_inst("v_ldexp_f32", 3, &[Lit(0x8000_0000), Inline(129)], "fb>f");
        ldexp.omod = omod;
        shapes.push(("omod of -0", false, 32, vec![Node::Inst(rndne), Node::Inst(ldexp)]));
    }
    hand("omod-zero", shapes);
}

/// Without `f16_host`, a packed fused f16 result rounds once: sums whose f32
/// is the midpoint of two halves and whose exact value is not.
#[test]
fn a_packed_f16_multiply_add_rounds_once() {
    use Src::{Lit, S, V};
    // 1.5 * 4108 + 2^-14 and 1.5 * (683 / 1024) + 2^-24, and their negations.
    let mut body = Vec::new();
    for (at, k) in [(20, 0x3E00_3E00), (21, 0x3956_6C03), (22, 0x0001_0400), (23, 0xB956_EC03), (24, 0x8001_8400)] {
        body.push(make("s_mov_b32", at, &[Lit(k)], "b>b"));
        // A register in some lanes, so that the host does not fold the sum.
        body.push(make("v_mov_b32", at, &[S(at)], "b>b"));
    }
    for (at, b, c) in [(2, 21, 22), (3, 23, 24)] {
        body.push(make("v_pk_fma_f16", at, &[V(20), V(b), V(c)], "hhh>b"));
    }
    for plain in [false, true] {
        hand_as("fma16", plain, true, vec![("fma16", false, 32, body.clone())]);
    }
}

/// `s_cmp_eq/lg_u64` of EXEC or VCC and a data pair is one answer for the
/// wave, not each lane's own bit of the two.
#[test]
fn a_compare_of_a_lane_mask_and_data_is_one_answer_for_the_wave() {
    use Src::{Inline, S};
    let set = |x| vec![make("v_mov_b32", 6, &[Inline(x)], "b>b")];
    let mut shapes = Vec::new();
    for name in ["s_cmp_lg_u64", "s_cmp_eq_u64"] {
        for src in [[S(12), S(EXEC_LO)], [S(EXEC_LO), S(12)], [S(14), S(VCC_LO)], [S(EXEC_LO), Inline(133)]] {
            let cmp = make_inst(name, 0, &src, "qq>b");
            shapes.push((name, true, 64, vec![Node::Uniform { cmp, then: set(129), other: set(130) }]));
        }
        // The same numbers: equal.
        let copy = make("s_mov_b64", 12, &[S(EXEC_LO)], "q>q");
        let halves = make("s_add_u32", 12, &[S(12), Inline(128)], "bb>b");
        let cmp = make_inst(name, 0, &[S(12), S(EXEC_LO)], "qq>b");
        shapes.push((name, true, 64, vec![copy, halves, Node::Uniform { cmp, then: set(129), other: set(130) }]));
    }
    hand("m6", shapes);
}

/// `v_writelane_b32` writes its lane whatever EXEC is: also one that went
/// round the branch the write is in.
#[test]
fn a_lane_write_in_a_branch_reaches_the_lanes_outside_it() {
    use Src::{Inline, S, V};
    let write = |v, s, k: u8| make("v_writelane_b32", v, &[s, Inline(128 + k)], "bb>b");
    let mov = |v, x: u8| make("v_mov_b32", v, &[Inline(128 + x)], "b>b");
    let below = |n: u8| make_inst("v_cmp_gt_u32", 0, &[Inline(128 + n), V(0)], "bb>b");
    let when = |n, then, other: Option<Vec<Node>>| Node::If { cmp: below(n), save: 24, then, other };
    let inner = |n, then| Node::If { cmp: below(n), save: 26, then, other: None };
    let mut shapes: Vec<(&str, bool, u32, Vec<Node>)> = vec![];
    for (wave64, threads) in [(false, 32), (false, 64), (false, 16), (true, 32), (true, 64), (true, 128)] {
        let last = if threads == 16 { 15 } else { 31 };
        let far = if wave64 && threads > 32 { 45 } else { last };
        shapes.extend([
            ("outside", wave64, threads, vec![when(2, vec![write(5, S(14), last)], None)]),
            ("the other half", wave64, threads, vec![when(2, vec![write(5, S(14), far), write(6, Inline(137), far)], None)]),
            ("inside", wave64, threads, vec![when(20, vec![write(5, S(14), 3)], None)]),
            ("nobody runs it", wave64, threads, vec![when(0, vec![write(5, S(14), 3)], None)]),
            ("then over it", wave64, threads, vec![when(2, vec![write(5, S(14), last), mov(5, 9)], None)]),
            ("the else writes it", wave64, threads, vec![when(2, vec![write(5, S(14), last)], Some(vec![mov(5, 9)]))]),
            ("in the else", wave64, threads, vec![when(2, vec![mov(5, 9)], Some(vec![write(5, S(14), 1)]))]),
            ("nested", wave64, threads, vec![when(9, vec![inner(2, vec![write(5, S(14), last)])], None)]),
            ("nested, kept", wave64, threads, vec![when(9, vec![inner(2, vec![write(5, S(14), 7)]), mov(5, 9)], None)]),
            ("the later one", wave64, threads, vec![when(9, vec![write(5, S(14), last), inner(2, vec![write(5, S(15), last)])], None)]),
            ("read in a lane", wave64, threads, vec![
                when(2, vec![write(5, S(14), last)], None),
                make("v_readlane_b32", 16, &[V(5), Inline(128 + last)], "bb>b"),
            ]),
        ]);
    }
    hand("m5", shapes);
}
