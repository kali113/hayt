//! A small made-up PE32+ image with imports, delay imports, exports, TLS and
//! relocations, for the parsers' fuzz tests.

const BASE: u64 = 0x1_4000_0000;
const RVA: u32 = 0x1000;
const RAW: usize = 0x400;
const SECTION: usize = 0x1000;

fn put(b: &mut [u8], at: usize, v: &[u8]) {
    b[at..at + v.len()].copy_from_slice(v);
}
fn w16(b: &mut [u8], at: usize, v: u16) {
    put(b, at, &v.to_le_bytes());
}
fn w32(b: &mut [u8], at: usize, v: u32) {
    put(b, at, &v.to_le_bytes());
}
fn w64(b: &mut [u8], at: usize, v: u64) {
    put(b, at, &v.to_le_bytes());
}

pub fn image() -> Vec<u8> {
    let mut b = vec![0u8; RAW + SECTION];
    put(&mut b, 0, b"MZ");
    w32(&mut b, 0x3c, 0x40);
    put(&mut b, 0x40, b"PE\0\0");
    let fh = 0x44;
    w16(&mut b, fh, 0x8664);
    w16(&mut b, fh + 2, 1);
    w16(&mut b, fh + 16, 240);
    w16(&mut b, fh + 18, 0x22);
    let opt = fh + 20;
    w16(&mut b, opt, 0x20b);
    w32(&mut b, opt + 16, RVA);
    w64(&mut b, opt + 24, BASE);
    w32(&mut b, opt + 32, 0x1000);
    w32(&mut b, opt + 36, 0x200);
    w32(&mut b, opt + 56, 0x3000);
    w32(&mut b, opt + 60, RAW as u32);
    w16(&mut b, opt + 68, 3);
    w16(&mut b, opt + 70, 0x0160);
    w32(&mut b, opt + 108, 16);
    let sh = opt + 240;
    put(&mut b, sh, b".data\0\0\0");
    w32(&mut b, sh + 8, SECTION as u32);
    w32(&mut b, sh + 12, RVA);
    w32(&mut b, sh + 16, SECTION as u32);
    w32(&mut b, sh + 20, RAW as u32);
    w32(&mut b, sh + 36, 0xc000_0040);

    let dir = |b: &mut Vec<u8>, index: usize, at: usize, size: u32| {
        w32(b, opt + 112 + 8 * index, RVA + at as u32);
        w32(b, opt + 112 + 8 * index + 4, size);
    };
    // Offsets in the section.
    let s = |at: usize| RAW + at;
    let r = |at: usize| RVA + at as u32;

    // Imports: one module, a name and an ordinal.
    dir(&mut b, 1, 0x100, 40);
    w32(&mut b, s(0x100), r(0x140));
    w32(&mut b, s(0x100) + 12, r(0x1c0));
    w32(&mut b, s(0x100) + 16, r(0x160));
    for table in [0x140, 0x160] {
        w64(&mut b, s(table), u64::from(r(0x1d0)));
        w64(&mut b, s(table) + 8, 1 << 63 | 7);
    }
    put(&mut b, s(0x1c0), b"a.dll\0");
    put(&mut b, s(0x1d2), b"Name\0");
    // Delay imports.
    dir(&mut b, 13, 0x200, 64);
    w32(&mut b, s(0x200), 1);
    w32(&mut b, s(0x200) + 4, r(0x1c0));
    w32(&mut b, s(0x200) + 12, r(0x260));
    w32(&mut b, s(0x200) + 16, r(0x240));
    w64(&mut b, s(0x240), u64::from(r(0x1d0)));
    w64(&mut b, s(0x260), u64::from(r(0x1d0)));
    // Exports: two functions, two names, one a forward.
    dir(&mut b, 0, 0x300, 0x100);
    w32(&mut b, s(0x300) + 12, r(0x380));
    w32(&mut b, s(0x300) + 16, 1);
    w32(&mut b, s(0x300) + 20, 2);
    w32(&mut b, s(0x300) + 24, 2);
    w32(&mut b, s(0x300) + 28, r(0x340));
    w32(&mut b, s(0x300) + 32, r(0x350));
    w32(&mut b, s(0x300) + 36, r(0x360));
    w32(&mut b, s(0x340), r(0x10));
    w32(&mut b, s(0x340) + 4, r(0x390));
    w32(&mut b, s(0x350), r(0x3a0));
    w32(&mut b, s(0x350) + 4, r(0x3b0));
    w16(&mut b, s(0x360) + 2, 1);
    put(&mut b, s(0x380), b"b.dll\0");
    put(&mut b, s(0x390), b"c.Forward\0");
    put(&mut b, s(0x3a0), b"one\0");
    put(&mut b, s(0x3b0), b"two\0");
    // TLS with one callback.
    dir(&mut b, 9, 0x400, 40);
    w64(&mut b, s(0x400) + 24, BASE + u64::from(r(0x440)));
    w64(&mut b, s(0x440), BASE + u64::from(r(0x20)));
    // Relocations of the callback pointer and the callback.
    dir(&mut b, 5, 0x500, 16);
    w32(&mut b, s(0x500), RVA);
    w32(&mut b, s(0x500) + 4, 16);
    for (i, at) in [0x418u16, 0x440, 0, 0].into_iter().enumerate() {
        w16(
            &mut b,
            s(0x508) + 2 * i,
            if at == 0 { 0 } else { 0xa000 | at },
        );
    }
    // CodeView.
    dir(&mut b, 6, 0x600, 28);
    w32(&mut b, s(0x600) + 12, 2);
    w32(&mut b, s(0x600) + 16, 30);
    w32(&mut b, s(0x600) + 20, r(0x640));
    w32(&mut b, s(0x600) + 24, s(0x640) as u32);
    put(&mut b, s(0x640), b"RSDS");
    put(&mut b, s(0x658), b"x.pdb\0");
    b
}
