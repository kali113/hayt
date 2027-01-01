//! The other half of `tools/metal/convert-textures`: what the same textures
//! cost today, untiled on the processor and BCPack-unpacked. The untiling is of
//! the very textures the Mac half made; the BCPack streams are made up (there
//! is no BCPack packer for real data), of the same number of blocks.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use fast_bcpack::{decode_chunk, encode, format::Mode};
use hayt_formats::texture::{Desc, Dimension, Layout, Swizzle};

const SIZE: u32 = 4096;
const MIPS: u32 = 13;
const TEXTURES: usize = 48;
const CHUNK_BLOCKS: usize = 65_536;

// POSIX: this process's processor time, in millionths of a second.
unsafe extern "C" {
    fn clock() -> std::ffi::c_long;
}

fn cpu() -> f64 {
    // SAFETY: no arguments, no state of ours.
    unsafe { clock() as f64 / 1e6 }
}

/// `work(i)` for each `i` below `n` on every core: wall and processor seconds.
fn timed(n: usize, work: impl Fn(usize) + Sync) -> (f64, f64) {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (wall, used) = (Instant::now(), cpu());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            });
        }
    });
    (wall.elapsed().as_secs_f64(), cpu() - used)
}

fn level(mip: u32, unit: u32) -> (usize, usize) {
    let blocks = (SIZE >> mip).max(1).div_ceil(4) as usize;
    (blocks * unit as usize, blocks * blocks * unit as usize)
}

fn main() {
    let dir = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("the folder the Mac half wrote"),
    );
    let raw = std::fs::read(dir.join("textures.raw")).expect("textures.raw");
    let unit = |n: usize| if n % 2 == 1 { 8 } else { 16 };
    let layout = |unit: u32| {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: SIZE,
            height: SIZE,
            depth: 1,
            mips: MIPS,
            element_bytes: unit,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("a layout")
    };

    // The console's tiled form of each texture (not timed).
    let mut at = 0;
    let tiled: Vec<Vec<u8>> = (0..TEXTURES)
        .map(|n| {
            let layout = layout(unit(n));
            let mut tiled = vec![0; layout.size as usize];
            for mip in 0..MIPS {
                let (row, image) = level(mip, unit(n));
                layout
                    .tile(&mut tiled, mip, 0, &raw[at..at + image], row, image)
                    .expect("tile");
                at += image;
            }
            tiled
        })
        .collect();
    assert_eq!(at, raw.len(), "the two halves disagree on the textures");

    let untile = timed(TEXTURES, |n| {
        let layout = layout(unit(n));
        let mut linear = vec![0; level(0, unit(n)).1];
        for mip in 0..MIPS {
            let (row, image) = level(mip, unit(n));
            layout
                .detile(&tiled[n], mip, 0, &mut linear[..image], row, image)
                .expect("detile");
            std::hint::black_box(&linear);
        }
    });

    let tables = encode::tables(1);
    let mut unpack = (0.0, 0.0);
    for (mode, unit) in [(Mode::Bc7, 16), (Mode::Bc1, 8)] {
        let bytes: usize = (0..MIPS).map(|m| level(m, unit).1).sum::<usize>() * TEXTURES / 2;
        let chunks = bytes.div_ceil(CHUNK_BLOCKS * unit as usize);
        let stream = encode::synthetic(mode, 7, CHUNK_BLOCKS, 4096, &tables).0;
        let (wall, used) = timed(chunks, |_| {
            std::hint::black_box(
                decode_chunk(mode, &stream, CHUNK_BLOCKS, &tables).expect("decode"),
            );
        });
        unpack = (unpack.0 + wall, unpack.1 + used);
    }

    let total = (untile.0 + unpack.0, untile.1 + unpack.1);
    println!("\nThe same textures today         load   processor");
    println!(
        "  BCPack unpack (made up)   {:8.3} s {:8.3} s",
        unpack.0, unpack.1
    );
    println!("  (made-up streams are random data, which unpacks slower than the game's may)");
    println!(
        "  untile                    {:8.3} s {:8.3} s",
        untile.0, untile.1
    );
    println!(
        "  both                      {:8.3} s {:8.3} s",
        total.0, total.1
    );
    println!("\nConverted, against today (processor time):");
    let table = std::fs::read_to_string(dir.join("mtlio.tsv")).expect("mtlio.tsv");
    for line in table.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (size, used): (f64, f64) = (f[1].parse().unwrap(), f[3].parse().unwrap());
        println!(
            "  {:<11} {:5.1}x less processor, {:.0} MB on disk per 1000 MB of raw textures",
            f[0],
            total.1 / used.max(1e-4),
            1000.0 * size / raw.len() as f64
        );
    }
    println!("\nNot measured: the disk read (files this small stay in memory), and the game's own");
    println!("BCPack file sizes, which the converted sizes above would replace.");
}
