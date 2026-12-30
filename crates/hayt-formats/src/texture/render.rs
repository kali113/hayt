//! Contains parts of HybridMac by bobaknabe,
//! https://github.com/TheHandsomeShr3k/HybridMac
//!
//! `SW_64KB_R_X`, the layout the console's GPU has for its render targets, for one mip, slice and sample of up to
//! 4 bytes a texel. The rule is addrlib's public one (`gfx10SwizzlePattern.h`, notice in the parent module).
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use super::{Dimension, Error, Layout, Swizzle};

/// How many pipes and packers share out a render target's picture: the two
/// consoles differ, and with them the addresses of `SW_64KB_R_X`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPipes {
    /// 8 pipes with 4 packers (Series S).
    Eight,
    /// 32 pipes with 8 packers (Series X).
    ThirtyTwo,
}

/// `SW_64KB_R_X` with one sample, by [`RenderPipes`] and log2 of the element
/// size (1, 2 and 4 bytes): for each of the 16 address bits of a 64 KiB block
/// the coordinate bits whose sum without carry it holds. From addrlib's
/// `GFX10_SW_64K_R_X_1xaa_RBPLUS` rows. Coordinate bits beyond the block take
/// part too, so blocks beside each other are not laid out alike.
const RENDER: [[[&str; 16]; 3]; 2] = [
    [
        ["x0", "x1", "x2", "x3", "y0", "y1", "y2", "y3", "x6y4y6", "x4y4", "x5y5", "x5", "x6", "x9y6", "x7y8", "x8y7"],
        ["", "x0", "x1", "x2", "y0", "y1", "y2", "x3", "x6y4y6", "x4y4", "x5y5", "y3", "x5", "x6y8", "x8y6", "x7y7"],
        ["", "", "x0", "x1", "y0", "y1", "x2", "y2", "x6y4y6", "x4y4", "x5y5", "x3", "y3", "x5y8", "x6y7", "x7y6"],
    ],
    [
        ["x0", "x1", "x2", "x3", "y0", "y1", "y2", "y3", "x7y4y7", "x4y4", "x6y5", "x5y6", "x6x8y8", "y6", "x7", "x8y7"],
        ["", "x0", "x1", "x2", "y0", "y1", "y2", "x3", "x7y4y7", "x4y4", "x6y5", "x5y6", "x6x8y8", "y3", "y6", "x7y7"],
        ["", "", "x0", "x1", "y0", "y1", "x2", "y2", "x7y4y7", "x4y4", "x6y5", "x5y6", "x6x8y8", "x3", "y3", "x7y6"],
    ],
];

/// Bytes whose elements follow each other in every row of [`RENDER`].
const RENDER_RUN: usize = 16;

/// What each column 0..`width` and each row 0..`height` adds (without carry)
/// to an address inside its block, by a row of [`RENDER`].
fn render_offsets(rule: &[&str; 16], width: u32, height: u32) -> [Vec<u32>; 2] {
    let mut bits = [[0u32; 10]; 2];
    for (to, from) in rule.iter().enumerate() {
        for one in from.as_bytes().chunks_exact(2) {
            bits[usize::from(one[0] - b'x')][usize::from(one[1] - b'0')] |= 1 << to;
        }
    }
    let along = |axis: usize, count: u32| {
        (0..count).map(|c| bits[axis].iter().enumerate().filter(|(i, _)| c >> i & 1 != 0).fold(0, |at, (_, &b)| at ^ b)).collect()
    };
    [along(0, width), along(1, height)]
}

impl Layout {
    /// Whether [`Layout::tile_render`] can write this layout: a picture of
    /// one mip, slice and sample in `SW_64KB_R_X`, of 1, 2 or 4 bytes a
    /// texel.
    pub fn render_tiled(&self) -> bool {
        let d = &self.desc;
        d.swizzle == Swizzle::SW_64KB_R_X
            && d.dimension == Dimension::Tex2d
            && (d.mips, d.samples, d.block, self.slices) == (1, 1, 1, 1)
            && d.element_bytes <= 4
    }

    /// Linear rows, `row_pitch` bytes apart, into the memory of a render
    /// target ([`Layout::render_tiled`]), as the GPU of a console with
    /// `pipes` lays it out. Memory at a multiple of [`Layout::alignment`],
    /// and no extra pipe or bank number: a title that asks for one places
    /// its targets elsewhere.
    pub fn tile_render(&self, pipes: RenderPipes, tiled: &mut [u8], linear: &[u8], row_pitch: usize) -> Result<(), Error> {
        if !self.render_tiled() {
            return Err(Error::Unsupported);
        }
        let (m, n) = (&self.mips[0], self.desc.element_bytes as usize);
        let (width, height) = (m.width as usize, m.height as usize);
        let need = (height - 1).checked_mul(row_pitch).and_then(|at| at.checked_add(width * n)).ok_or(Error::TooSmall)?;
        if (tiled.len() as u64) < self.size || linear.len() < need || row_pitch < width * n {
            return Err(Error::TooSmall);
        }
        let rule = &RENDER[pipes as usize][self.desc.element_bytes.trailing_zeros() as usize];
        let [columns, rows] = render_offsets(rule, m.width, m.height);
        let [bw, bh, _] = self.block.map(|b| b as usize);
        let block = self.alignment as usize;
        for (y, (row, &down)) in linear.chunks(row_pitch).zip(&rows).enumerate() {
            let blocks = y / bh * (m.pitch as usize / bw);
            for (i, run) in row[..width * n].chunks(RENDER_RUN).enumerate() {
                let x = i * RENDER_RUN / n;
                let at = (blocks + x / bw) * block + (columns[x] ^ down) as usize;
                tiled[at..at + run.len()].copy_from_slice(run);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::Desc;
    use super::*;

    fn desc(width: u32, height: u32, element_bytes: u32) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips: 1,
            element_bytes,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_R_X,
        }
    }

    /// Where the rule puts element (`x`, `y`), read from [`RENDER`] address
    /// bit by address bit.
    fn render_address(l: &Layout, pipes: RenderPipes, x: u32, y: u32) -> usize {
        let rule = &RENDER[pipes as usize][l.desc.element_bytes.trailing_zeros() as usize];
        let inside = rule.iter().enumerate().fold(0, |at, (to, from)| {
            let sum = from.as_bytes().chunks(2).fold(0, |sum, one| {
                let c = if one[0] == b'x' { x } else { y };
                sum ^ (c >> (one[1] - b'0') & 1)
            });
            at | (sum as usize) << to
        });
        let block = y / l.block[1] * (l.mips[0].pitch / l.block[0]) + x / l.block[0];
        block as usize * 65536 + inside
    }

    /// Every texel of a render target lies where the console's rule puts it,
    /// no two in one place, and the bytes no texel covers stay the title's.
    #[test]
    fn a_render_target_is_laid_out_by_its_rule() {
        for (pipes, bpe) in [RenderPipes::Eight, RenderPipes::ThirtyTwo].into_iter().flat_map(|p| [1, 2, 4].map(|n| (p, n))) {
            for (w, h) in [(256, 256), (64, 64), (300, 130), (1, 1), (515, 259)] {
                let l = Layout::new(&desc(w, h, bpe)).unwrap();
                assert!(l.render_tiled() && !l.addressable());
                let (n, pitch) = (bpe as usize, w as usize * bpe as usize + 24);
                let byte = |x: u32, y: u32, i: usize| ((y * w + x).wrapping_mul(0x9e37_79b1) >> (8 * i)) as u8 | 1;
                let mut linear = vec![0u8; (h as usize - 1) * pitch + w as usize * n];
                for (y, row) in linear.chunks_mut(pitch).enumerate() {
                    for (i, b) in row.iter_mut().take(w as usize * n).enumerate() {
                        *b = byte((i / n) as u32, y as u32, i % n);
                    }
                }
                let mut tiled = vec![0u8; l.size as usize];
                l.tile_render(pipes, &mut tiled, &linear, pitch).unwrap();
                for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                    let at = render_address(&l, pipes, x, y);
                    for (i, there) in tiled[at..at + n].iter_mut().enumerate() {
                        assert_eq!(std::mem::take(there), byte(x, y, i), "{pipes:?} {bpe} {w}x{h} ({x}, {y})");
                    }
                }
                assert!(tiled.iter().all(|&b| b == 0), "{pipes:?} {bpe} {w}x{h}: a byte no texel covers");
                // Too little of either is refused before anything is written.
                let short = &linear[..linear.len() - 1];
                assert_eq!(l.tile_render(pipes, &mut tiled, short, pitch), Err(Error::TooSmall));
                assert_eq!(l.tile_render(pipes, &mut tiled[1..], &linear, pitch), Err(Error::TooSmall));
                assert_eq!(l.tile_render(pipes, &mut tiled, &linear, w as usize * n - 1), Err(Error::TooSmall));
                assert!(tiled.iter().all(|&b| b == 0));
            }
        }
    }

    /// Some addresses worked out by hand, on both sides of a block's edges.
    #[test]
    fn a_render_targets_blocks_differ_from_each_other() {
        let l = Layout::new(&desc(256, 256, 4)).unwrap();
        for (x, y, small, large) in [
            (3, 0, 0xc, 0xc),
            (8, 0, 0x800, 0x2000),
            (0, 8, 0x1000, 0x4000),
            (16, 16, 0x100, 0x100),
            (64, 0, 0x4100, 0x1400),
            (128, 0, 0x18000, 0x18100),
            (0, 128, 0x24000, 0x20100),
            (255, 255, 0x339fc, 0x371fc),
        ] {
            let at = |pipes| {
                let mut tiled = vec![0u8; l.size as usize];
                let mut linear = vec![0u8; 256 * 1024];
                linear[(y * 1024 + x * 4) as usize] = 1;
                l.tile_render(pipes, &mut tiled, &linear, 1024).unwrap();
                tiled.iter().position(|&b| b == 1).unwrap()
            };
            assert_eq!((at(RenderPipes::Eight), at(RenderPipes::ThirtyTwo)), (small, large), "({x}, {y})");
        }
    }

    /// Mips, slices, samples, wide texels and the other layouts are not
    /// written by the rule for one picture.
    #[test]
    fn only_a_plain_render_target_is_written_by_that_rule() {
        let one = desc(64, 64, 4);
        for d in [
            Desc { mips: 2, ..one },
            Desc { depth: 2, ..one },
            Desc { samples: 2, ..one },
            Desc { element_bytes: 8, ..one },
            Desc { dimension: Dimension::Tex3d, ..one },
            Desc { swizzle: Swizzle::SW_64KB_Z_X, ..one },
            Desc { swizzle: Swizzle::SW_64KB_S, ..one },
        ] {
            let l = Layout::new(&d).unwrap();
            let mut tiled = vec![7u8; l.size as usize];
            let done = l.tile_render(RenderPipes::Eight, &mut tiled, &vec![0; 64 * 512], 512);
            assert_eq!((l.render_tiled(), done), (false, Err(Error::Unsupported)), "{d:?}");
            assert!(tiled.iter().all(|&b| b == 7));
        }
    }
}
