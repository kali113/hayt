//! Locked instructions, string instructions, BMI and the other integer instructions of the run-time translator.

use super::*;

/// What a locked instruction does in one host instruction, or in a compare-and-swap loop.
enum Rmw {
    Amo(u32),
    Loop,
}

impl Emitter {
    /// Branches to a stop when the `size` bytes at x16 cross a 16-byte line. A split lock is legal on x86 and takes
    /// the bus; arm64 has nothing that locks two lines.
    pub(super) fn whole(&mut self, i: &Instruction, size: u32) {
        if size == 1 {
            return;
        }
        self.a.low_bits(TMP, ADDR, 4);
        self.a.cmp_imm(TMP, 16 - size);
        let site = self.a.b_cond(cc::HI);
        self.stops.push((site, exit::SPLIT_LOCK, i.ip()));
    }

    /// A read-modify-write of memory in one piece: what `lock` asks for, and `xchg` with memory always does. The
    /// host's fully ordered forms are full barriers, as x86's are.
    pub(super) fn locked(&mut self, i: &Instruction, flags: bool) -> R {
        use Mnemonic as M;
        if matches!(i.mnemonic(), M::Cmpxchg8b | M::Cmpxchg16b) {
            return self.cmpxchg_pair(i);
        }
        if i.op0_kind() != OpKind::Memory {
            return Err(No);
        }
        if matches!(i.mnemonic(), M::Bts | M::Btr | M::Btc) {
            return self.bit_test(i, flags);
        }
        let size = self.size(i, 0)?;
        self.address(i, true)?;
        self.whole(i, size);
        let m = i.mnemonic();
        // The second operand in x5, whole: some of these need it negated or inverted.
        if i.op_count() == 2 {
            let (y, _) = self.read(i, 1, 5)?;
            self.a.mov(true, 5, y);
        } else {
            self.a.imm(5, 1);
        }
        let a = &mut self.a;
        let how = match m {
            M::Add | M::Inc | M::Xadd => {
                a.mov(true, 9, 5);
                Rmw::Amo(LDADD)
            }
            M::Sub | M::Dec => {
                a.rrr(SUB, true, 9, ZR, 5);
                Rmw::Amo(LDADD)
            }
            M::And => {
                a.rrr(ORN, true, 9, ZR, 5);
                Rmw::Amo(LDCLR)
            }
            M::Or => {
                a.mov(true, 9, 5);
                Rmw::Amo(LDSET)
            }
            M::Xor => {
                a.mov(true, 9, 5);
                Rmw::Amo(LDEOR)
            }
            M::Not => {
                a.rrr(ORN, true, 9, ZR, ZR);
                Rmw::Amo(LDEOR)
            }
            M::Xchg => {
                a.mov(true, 9, 5);
                Rmw::Amo(SWP)
            }
            M::Neg | M::Adc | M::Sbb => Rmw::Loop,
            M::Cmpxchg => {
                self.extend(4, RAX, size, false);
                self.a.cas(log2(size), 4, 5, ADDR);
                return self.compared(size, flags);
            }
            _ => return Err(No),
        };
        let Rmw::Amo(op) = how else {
            self.load(4, size, false);
            let again = self.a.here();
            // The flags of the last turn count; a turn that lost must leave the carry it reads.
            self.a.mov(true, 9, FL);
            match m {
                M::Neg => self.add_sub(ZR, 4, size, false, true, true),
                _ => self.add_sub(4, 5, size, true, m == M::Sbb, true),
            }
            let a = &mut self.a;
            a.mov(true, TMP, 4);
            a.cas(log2(size), 4, 6, ADDR);
            a.rrr(SUBS, true, ZR, 4, TMP);
            let won = a.b_cond(cc::EQ);
            a.mov(true, FL, 9);
            let back = a.b();
            assert!(a.patch(back, again));
            a.land(won);
            return Ok(());
        };
        self.a.amo(op, log2(size), 9, 4, ADDR);
        match m {
            M::Xchg => return self.write_reg(i.op1_register(), 4),
            M::Xadd => {
                if flags {
                    self.add_sub(4, 5, size, false, false, true);
                }
                return self.write_reg(i.op1_register(), 4);
            }
            _ => {}
        }
        if flags {
            // The same result again, for its flags.
            match m {
                M::Add | M::Sub => self.add_sub(4, 5, size, false, m == M::Sub, true),
                M::Inc | M::Dec => self.step(4, size, m == M::Dec, true),
                M::And | M::Or | M::Xor => {
                    self.a.rrr([AND, ORR, EOR][usize::from(m != M::And) + usize::from(m == M::Xor)], true, 6, 4, 5);
                    self.flags_of(6, size);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The end of a `cmpxchg` with the old value in x4: the flags of comparing the accumulator with it, and the
    /// accumulator.
    fn compared(&mut self, size: u32, flags: bool) -> R {
        if flags {
            self.add_sub(RAX, 4, size, false, true, true);
        }
        match size {
            // When they are equal, x86 leaves all of rax alone, the upper half too.
            4 => {
                self.a.rrr(SUBS, false, ZR, RAX, 4);
                self.a.csel(true, RAX, RAX, 4, cc::EQ);
                Ok(())
            }
            8 => self.write_reg(Register::RAX, 4),
            2 => self.write_reg(Register::AX, 4),
            _ => self.write_reg(Register::AL, 4),
        }
    }

    fn cmpxchg_pair(&mut self, i: &Instruction) -> R {
        let wide = i.mnemonic() == Mnemonic::Cmpxchg16b;
        self.address(i, true)?;
        // The 16-byte form faults on x86 unless it is aligned.
        self.whole(i, if wide { 16 } else { 8 });
        let a = &mut self.a;
        for (d, s) in [(4, RAX), (5, RDX), (6, G[3]), (7, RCX), (8, RAX), (9, RDX)] {
            a.mov(wide, d, s);
        }
        a.casp(wide, 4, 6, ADDR);
        a.rrr(EOR, true, 8, 8, 4);
        a.rrr(EOR, true, 9, 9, 5);
        a.rrr(ORR, true, 8, 8, 9);
        a.rrr(SUBS, true, ZR, 8, ZR);
        a.csel(true, RAX, RAX, 4, cc::EQ);
        a.csel(true, RDX, RDX, 5, cc::EQ);
        a.cset(8, cc::EQ);
        a.bfi(true, FL, 8, 30, 1);
        Ok(())
    }

    /// `cmpxchg` and `xadd` of two registers.
    pub(super) fn exchange_add(&mut self, i: &Instruction, flags: bool) -> R {
        let size = self.size(i, 0)?;
        let (x, _) = self.read(i, 0, 4)?;
        self.extend(4, x, size, false);
        let (y, _) = self.read(i, 1, 5)?;
        self.a.mov(true, 5, y);
        if i.mnemonic() == Mnemonic::Xadd {
            self.add_sub(4, 5, size, false, false, flags);
            self.write_reg(i.op1_register(), 4)?;
            return self.write_reg(i.op0_register(), 6);
        }
        self.extend(6, RAX, size, false);
        self.extend(5, 5, size, false);
        self.a.rrr(SUBS, true, ZR, 4, 6);
        self.a.csel(true, 9, 5, 4, cc::EQ);
        // As with the accumulator: a register that is not replaced keeps its upper half.
        let d = G[i.op0_register().full_register().number()];
        self.a.csel(true, 6, 5, d, cc::EQ);
        self.a.mov(true, 5, 6);
        self.compared(size, flags)?;
        if size == 4 {
            self.a.mov(true, d, 5);
            return Ok(());
        }
        self.write_reg(i.op0_register(), 9)
    }

    // ---- string instructions; the direction flag is clear, as the Windows ABI has it ----

    pub(super) fn string(&mut self, i: &Instruction) -> R {
        use Mnemonic as M;
        const RSI: u32 = G[6];
        const RDI: u32 = G[7];
        for n in 0..i.op_count() {
            if matches!(i.op_kind(n), OpKind::MemorySegSI | OpKind::MemorySegESI | OpKind::MemoryESDI | OpKind::MemoryESEDI) {
                return Err(No);
            }
        }
        if matches!(i.memory_segment(), Register::FS | Register::GS) {
            return Err(No);
        }
        let rep = i.has_rep_prefix() || i.has_repne_prefix();
        let size = i.memory_size().size() as u32;
        let (moves, stores, loads, compares) = (
            matches!(i.mnemonic(), M::Movsb | M::Movsw | M::Movsd | M::Movsq),
            matches!(i.mnemonic(), M::Stosb | M::Stosw | M::Stosd | M::Stosq),
            matches!(i.mnemonic(), M::Lodsb | M::Lodsw | M::Lodsd | M::Lodsq),
            matches!(i.mnemonic(), M::Cmpsb | M::Cmpsw | M::Cmpsd | M::Cmpsq),
        );
        let scans = matches!(i.mnemonic(), M::Scasb | M::Scasw | M::Scasd | M::Scasq);
        if !(moves || stores || loads || compares || scans) || !matches!(size, 1 | 2 | 4 | 8) {
            return Err(No);
        }
        let lg = log2(size);
        if moves || stores {
            // One barrier on each side: the stores of a string instruction are not ordered among themselves on x86
            // either.
            let a = &mut self.a;
            a.dmb_ishst();
            if !rep {
                if moves {
                    a.ldr_post(lg, 7, RSI, size);
                }
                a.str_post(lg, if moves { 7 } else { RAX }, RDI, size);
                if moves {
                    a.dmb_ishld();
                }
                return Ok(());
            }
            // x4 bytes are left. 32 at a time, except where a copy overlaps what it has yet to read.
            a.lsl(true, 4, RCX, lg);
            let mut skip = vec![];
            if moves {
                a.rrr(SUB, true, 7, RDI, RSI);
                a.lsr(true, 7, 7, 5);
                skip.push(a.cbz(true, 7));
            } else {
                a.v_dup_gpr(lg, 0, RAX);
            }
            let top = a.here();
            a.lsr(true, 7, 4, 5);
            skip.push(a.cbz(true, 7));
            if moves {
                a.ldp_q_post(0, 1, RSI);
            }
            a.stp_q_post(0, if moves { 1 } else { 0 }, RDI);
            a.add_imm(4, 4, -32);
            let back = a.b();
            assert!(a.patch(back, top));
            for s in skip {
                a.land(s);
            }
            let top = a.here();
            let end = a.cbz(true, 4);
            if moves {
                a.ldr_post(lg, 7, RSI, size);
            }
            a.str_post(lg, if moves { 7 } else { RAX }, RDI, size);
            a.add_imm(4, 4, -(size as i32));
            let back = a.b();
            assert!(a.patch(back, top));
            a.land(end);
            a.imm(RCX, 0);
            if moves {
                a.dmb_ishld();
            }
            return Ok(());
        }
        let none = rep.then(|| self.a.cbz(true, RCX));
        let top = self.a.here();
        if loads || compares {
            self.a.mov(true, ADDR, RSI);
            self.load(4, size, true);
            self.a.add_imm(RSI, RSI, size as i32);
        } else {
            self.extend(4, RAX, size, false);
        }
        if !loads {
            self.a.mov(true, ADDR, RDI);
            self.load(5, size, true);
            self.a.add_imm(RDI, RDI, size as i32);
        }
        if rep {
            self.a.add_imm(RCX, RCX, -1);
            let done = (!loads).then(|| {
                self.a.rrr(SUBS, true, ZR, 4, 5);
                self.a.b_cond(if i.has_repne_prefix() { cc::EQ } else { cc::NE })
            });
            let back = self.a.cbnz(true, RCX);
            assert!(self.a.patch(back, top));
            if let Some(s) = done {
                self.a.land(s);
            }
        }
        if loads {
            let to = match size {
                1 => Register::AL,
                2 => Register::AX,
                4 => Register::EAX,
                _ => Register::RAX,
            };
            self.write_reg(to, 4)?;
        } else {
            self.add_sub(4, 5, size, false, true, true);
        }
        if let Some(s) = none {
            self.a.land(s);
        }
        Ok(())
    }

    // ---- BMI and the rest ----

    /// `shld` and `shrd`.
    pub(super) fn double_shift(&mut self, i: &Instruction, flags: bool) -> R {
        let size = self.size(i, 0)?;
        if size < 4 {
            return Err(No); // a count over 16 is undefined
        }
        let (sf, left) = (size == 8, i.mnemonic() == Mnemonic::Shld);
        let (x, shared) = self.read(i, 0, 4)?;
        self.a.mov(sf, 4, x);
        if !sf && i.op0_kind() == OpKind::Register {
            self.write(i, 4, false)?;
        }
        let mask = bits(size) - 1;
        let skip = if i.op2_kind() == OpKind::Register {
            self.a.ubfx(true, 5, RCX, 0, log2(size) + 3);
            Some(self.a.cbz(false, 5))
        } else {
            let n = i.immediate(2) as u32 & mask;
            if n == 0 {
                return Ok(());
            }
            self.a.imm(5, n.into());
            None
        };
        let y = G[i.op1_register().number()];
        let a = &mut self.a;
        let (near, far) = if left { (LSLV, LSRV) } else { (LSRV, LSLV) };
        a.rrr(SUB, true, 7, ZR, 5);
        a.rrr(near, sf, 6, 4, 5);
        a.rrr(far, sf, 8, y, 7);
        a.rrr(ORR, sf, 6, 6, 8);
        if flags {
            // The last bit shifted out, and whether the sign changed.
            if left {
                a.rrr(LSRV, sf, 7, 4, 7);
            } else {
                a.add_imm(7, 5, -1);
                a.rrr(LSRV, sf, 7, 4, 7);
            }
            a.rrr(EOR, sf, 8, 4, 6);
            a.lsr(sf, 8, 8, mask);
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

    /// True when it took the instruction.
    pub(super) fn bmi(&mut self, i: &Instruction, flags: bool) -> R<bool> {
        use Mnemonic as M;
        let m = i.mnemonic();
        if !matches!(
            m,
            M::Andn | M::Bextr | M::Bzhi | M::Blsi | M::Blsr | M::Blsmsk | M::Shlx | M::Shrx | M::Sarx | M::Rorx | M::Mulx | M::Pdep | M::Pext
        ) {
            return Ok(false);
        }
        let size = self.size(i, 0)?;
        let sf = size == 8;
        let n = bits(size);
        let (x, _) = self.read(i, if m == M::Mulx { 2 } else { 1 }, 4)?;
        self.extend(4, x, size, false);
        if matches!(m, M::Rorx | M::Mulx | M::Blsi | M::Blsr | M::Blsmsk) {
            let a = &mut self.a;
            match m {
                M::Rorx => {
                    a.imm(5, i.immediate(2) & u64::from(n - 1));
                    a.rrr(RORV, sf, 6, 4, 5);
                }
                M::Mulx => {
                    if sf {
                        a.mul(true, 6, 4, RDX);
                        a.rrr(UMULH, true, 7, 4, RDX);
                    } else {
                        a.mov(false, 5, RDX);
                        a.mul(true, 6, 4, 5);
                        a.lsr(true, 7, 6, 32);
                    }
                    self.write_reg(i.op1_register(), 6)?;
                    self.write_reg(i.op0_register(), 7)?;
                    return Ok(true);
                }
                M::Blsi => {
                    a.rrr(SUB, sf, 6, ZR, 4);
                    a.rrr(AND, sf, 6, 6, 4);
                }
                _ => {
                    a.add_imm(6, 4, -1);
                    a.rrr(if m == M::Blsr { AND } else { EOR }, sf, 6, 6, 4);
                }
            }
            if flags && m != M::Rorx {
                self.flags_of(6, size);
                self.a.rrr(SUBS, true, ZR, 4, ZR);
                self.a.cset(7, if m == M::Blsi { cc::NE } else { cc::EQ });
                self.set_c(7);
            }
            self.write(i, 6, false)?;
            return Ok(true);
        }
        let (y, _) = self.read(i, 2, 5)?;
        self.extend(5, y, size, false);
        let a = &mut self.a;
        match m {
            M::Andn => a.rrr(BIC, true, 6, 5, 4),
            M::Shlx => a.rrr(LSLV, sf, 6, 4, 5),
            M::Shrx => a.rrr(LSRV, sf, 6, 4, 5),
            M::Sarx => a.rrr(ASRV, sf, 6, 4, 5),
            M::Bzhi | M::Bextr => {
                // The low x7 bits of x4: all of it from 64 on.
                if m == M::Bzhi {
                    a.ubfx(true, 7, 5, 0, 8);
                } else {
                    a.ubfx(true, 8, 5, 0, 8);
                    a.ubfx(true, 7, 5, 8, 8);
                    a.rrr(LSRV, true, 4, 4, 8);
                    a.cmp_imm(8, 63);
                    a.csel(true, 4, 4, ZR, cc::LS);
                }
                a.imm(8, u64::MAX);
                a.rrr(LSLV, true, 8, 8, 7);
                a.cmp_imm(7, 63);
                a.csel(true, 8, 8, ZR, cc::LS);
                a.rrr(BIC, true, 6, 4, 8);
            }
            _ => {
                // One turn per bit of the mask x5; x7 goes through the packed bits, x8 is the mask's lowest.
                a.imm(6, 0);
                a.imm(7, 1);
                let top = a.here();
                let end = a.cbz(true, 5);
                a.rrr(SUB, true, 8, ZR, 5);
                a.rrr(AND, true, 8, 8, 5);
                let (from, to) = if m == M::Pdep { (7, 8) } else { (8, 7) };
                a.rrr(ANDS, true, ZR, 4, from);
                a.csel(true, 9, to, ZR, cc::NE);
                a.rrr(ORR, true, 6, 6, 9);
                a.rrr(EOR, true, 5, 5, 8);
                a.lsl(true, 7, 7, 1);
                let back = a.b();
                assert!(a.patch(back, top));
                a.land(end);
            }
        }
        if flags && written(i) != 0 {
            if m == M::Bzhi {
                self.a.ubfx(true, 7, 5, 0, 8);
                self.a.cmp_imm(7, n - 1);
                self.a.cset(7, cc::HI);
            }
            self.flags_of(6, size);
            if m == M::Bzhi {
                self.set_c(7);
            }
        }
        self.write(i, 6, false)?;
        Ok(true)
    }

    pub(super) fn movbe(&mut self, i: &Instruction) -> R {
        let size = self.size(i, 0)?;
        let (x, _) = self.read(i, 1, 4)?;
        self.a.rev(true, 4, x);
        self.a.lsr(true, 4, 4, 64 - bits(size));
        let shared = i.op0_kind() == OpKind::Memory && self.address(i, true)?;
        self.write(i, 4, shared)
    }

    /// CRC-32C.
    pub(super) fn crc32(&mut self, i: &Instruction) -> R {
        let size = self.size(i, 1)?;
        let (x, _) = self.read(i, 1, 4)?;
        self.a.op(0x1ac0_5000 | u32::from(size == 8) << 31 | log2(size) << 10 | x << 16 | G[i.op0_register().number()] << 5 | 6);
        self.write(i, 6, false)
    }

    /// `d` = 1 when the flag's byte has an odd number of ones (PF clear).
    pub(super) fn odd_parity(&mut self, d: u32) {
        self.a.rrr_shift(EOR, false, d, PAR, PAR, 1, 4);
        self.a.rrr_shift(EOR, false, d, d, d, 1, 2);
        self.a.rrr_shift(EOR, false, d, d, d, 1, 1);
        self.a.low_bits(d, d, 1);
    }

    /// x4 = RFLAGS (AF clear, the interrupt flag set as in any program).
    pub(super) fn pack_flags(&mut self) {
        self.odd_parity(5);
        self.a.imm(4, 0x206);
        self.a.rrr_shift(EOR, true, 4, 4, 5, 0, 2);
        for (from, to) in [(29, 0), (30, 6), (31, 7), (28, 11)] {
            self.a.ubfx(true, 5, FL, from, 1);
            self.a.bfi(true, 4, 5, to, 1);
        }
    }

    /// The flags from the RFLAGS image in x4; without OF for `sahf`.
    pub(super) fn unpack_flags(&mut self, overflow: bool) {
        for (from, to) in [(0, 29), (6, 30), (7, 31), (11, 28)] {
            if to != 28 || overflow {
                self.a.ubfx(true, 5, 4, from, 1);
                self.a.bfi(true, FL, 5, to, 1);
            }
        }
        self.a.ubfx(true, 5, 4, 2, 1);
        self.a.imm(6, 1);
        self.a.rrr(EOR, true, PAR, 5, 6);
    }
}
