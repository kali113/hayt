use hayt_core::console::Console;
use hayt_formats::texture::{Desc, Dimension, Error, Swizzle};

// Water maps in GFX10.3 SW_64KB_R_X layout, valid only when 64 KiB aligned.
pub(super) const WATER_HEIGHT: Desc = Desc {
    dimension: Dimension::Tex2d,
    width: 256,
    height: 256,
    depth: 1,
    mips: 1,
    element_bytes: 4,
    block: 1,
    samples: 1,
    swizzle: Swizzle::SW_64KB_R_X,
};

pub(super) const WATER_FLOW: Desc = Desc { element_bytes: 1, ..WATER_HEIGHT };

#[derive(Clone, Copy)]
pub(super) enum WaterXor {
    Height,
    Flow,
}

impl WaterXor {
    pub(super) fn of(desc: Desc) -> Option<Self> {
        match desc {
            WATER_HEIGHT => Some(Self::Height),
            WATER_FLOW => Some(Self::Flow),
            _ => None,
        }
    }

    pub(super) fn accepts(self, kind: (u64, u32, u32), at: usize) -> bool {
        let format = match self {
            Self::Height => 41,
            Self::Flow => 61,
        };
        kind == (256, 256, format) && at.is_multiple_of(65536)
    }
}

pub(super) fn tile_water(map: WaterXor, console: Console, tiled: &mut [u8], linear: &[u8], pitch: usize) -> Result<(), Error> {
    const fn axis<const N: usize>(bits: &[usize]) -> [usize; N] {
        let mut offsets = [0; N];
        let mut i = 1;
        while i < N {
            offsets[i] = offsets[i & (i - 1)] ^ bits[i.trailing_zeros() as usize];
            i += 1;
        }
        offsets
    }
    static S_X: [usize; 64] = axis(&[0x40, 0x800, 0x200, 0x2400, 0x4100, 0x18000]);
    static S_Y: [usize; 256] = axis(&[0x10, 0x20, 0x80, 0x1000, 0x300, 0x400, 0x8100, 0x24000]);
    static X_X: [usize; 64] = axis(&[0x40, 0x2000, 0x200, 0x800, 0x1400, 0x18100]);
    static X_Y: [usize; 256] = axis(&[0x10, 0x20, 0x80, 0x4000, 0x300, 0x400, 0x8800, 0x20100]);
    // One 256x256 block for R8. The first four x bits select adjacent bytes.
    // The other coordinate bits contribute these masks to the byte address.
    static S_FLOW_X: [usize; 16] = axis(&[0x200, 0xc00, 0x1100, 0x4000]);
    static S_FLOW_Y: [usize; 256] = axis(&[0x10, 0x20, 0x40, 0x80, 0x300, 0x400, 0x2100, 0x8000]);
    static X_FLOW_X: [usize; 16] = axis(&[0x200, 0x800, 0x1400, 0x4100]);
    static X_FLOW_Y: [usize; 256] = axis(&[0x10, 0x20, 0x40, 0x80, 0x300, 0x400, 0x2800, 0x8100]);
    let (cols, rows): (&[usize], _) = match (map, console) {
        (WaterXor::Height, Console::SeriesS) => (&S_X, &S_Y),
        (WaterXor::Height, Console::SeriesX) => (&X_X, &X_Y),
        (WaterXor::Flow, Console::SeriesS) => (&S_FLOW_X, &S_FLOW_Y),
        (WaterXor::Flow, Console::SeriesX) => (&X_FLOW_X, &X_FLOW_Y),
    };
    let row_bytes = cols.len() * 16;
    let required = pitch.checked_mul(255).and_then(|n| n.checked_add(row_bytes));
    if pitch < row_bytes || required.is_none_or(|n| linear.len() < n) || tiled.len() < 256 * row_bytes {
        return Err(Error::TooSmall);
    }
    for (row, &y) in linear.chunks(pitch).zip(rows) {
        for (run, &x) in row.as_chunks::<16>().0.iter().zip(cols) {
            let at = x ^ y;
            tiled[at..at + 16].copy_from_slice(run);
        }
    }
    Ok(())
}
