//! Made-up and damaged input for the texture layouts, the copy helpers and
//! the UI movie reader.

#[path = "fuzz_common/mod.rs"]
mod common;

use common::{Capped, Rng, run};
use hayt_formats::abc::Abc;
use hayt_formats::apple::Order;
use hayt_formats::extents::Extents;
use hayt_formats::gfx::{self, Movie, SpriteCopy};
use hayt_formats::texture::{Desc, Dimension, Layout, Swizzle, Texture, TextureDesc};

#[global_allocator]
static ALLOC: Capped = Capped;

fn desc(rng: &mut Rng) -> Desc {
    let dimension = rng.pick(&[
        Dimension::Tex1d,
        Dimension::Tex2d,
        Dimension::Tex2d,
        Dimension::Tex3d,
    ]);
    let side = |rng: &mut Rng| {
        1 + match rng.below(4) {
            0 => rng.below(20),
            1 => rng.below(300),
            2 => (1usize << rng.below(10)) + rng.below(3),
            _ => rng.below(140),
        } as u32
    };
    let width = side(rng);
    let height = if dimension == Dimension::Tex1d {
        1
    } else {
        side(rng)
    };
    let depth = 1 + if dimension == Dimension::Tex3d {
        rng.below(40)
    } else {
        rng.below(4)
    } as u32;
    let chain = 32
        - width
            .max(height)
            .max(if dimension == Dimension::Tex3d {
                depth
            } else {
                1
            })
            .leading_zeros();
    Desc {
        dimension,
        width,
        height,
        depth,
        mips: 1 + rng.below(chain as usize) as u32,
        element_bytes: rng.pick(&[1, 2, 4, 8, 16]),
        block: rng.pick(&[1, 4]),
        samples: if rng.one_in(20) {
            rng.pick(&[2, 4, 8])
        } else {
            1
        },
        swizzle: Swizzle(rng.below(32) as u32),
    }
}

/// The rows a write to some bytes of the memory is said to touch are all the
/// rows it changes, and copying just those, reading just the span named,
/// gives what copying all does.
#[test]
fn touched_rows_cover_every_change() {
    run("texture touched rows", 300, |seed, rng| {
        let d = desc(rng);
        let Ok(l) = Layout::new(&d) else { return };
        if !l.addressable() || l.size > 6 << 20 {
            return;
        }
        let tiled = rng.bytes(l.size as usize);
        for _ in 0..4 {
            let mip = rng.below(l.mips.len()) as u32;
            let m = l.mips[mip as usize];
            let slice = if d.dimension == Dimension::Tex3d {
                0
            } else {
                rng.below(l.slices as usize) as u32
            };
            let pitch = m.width as usize * d.element_bytes as usize + rng.pick(&[0, 7]);
            let depth_pitch = pitch * m.height as usize;
            let len = depth_pitch * m.depth as usize;
            let mut before = vec![0u8; len];
            l.detile(&tiled, mip, slice, &mut before, pitch, depth_pitch)
                .unwrap();
            // Writes, some of them at the mip's own place.
            let mut at = match rng.below(3) {
                0 => 0,
                1 => (u64::from(slice) * l.slice_size + m.offset) as usize,
                _ => rng.below(tiled.len()),
            }
            .min(tiled.len() - 1);
            let mut ranges = vec![];
            for _ in 0..1 + rng.below(4) {
                let size = 1 + rng.pick(&[1, 16, 300, 5000, 70_000]);
                let start = at + rng.below(size);
                if start >= tiled.len() {
                    break;
                }
                let end = (start + 1 + rng.below(size)).min(tiled.len());
                ranges.push((start, end));
                at = end + 1;
            }
            let mut written = tiled.clone();
            for &(a, b) in &ranges {
                written[a..b]
                    .iter_mut()
                    .for_each(|x| *x = x.wrapping_add(1));
            }
            let mut after = vec![0u8; len];
            l.detile(&written, mip, slice, &mut after, pitch, depth_pitch)
                .unwrap();
            let what = format!("seed {seed} {d:?} mip {mip} slice {slice} ranges {ranges:?}");
            let (rows, span) = l.touched_rows(mip, slice, &ranges).expect(&what);
            let changed = |y: usize| {
                (0..m.depth as usize).any(|z| {
                    let a = z * depth_pitch + y * pitch;
                    before[a..a + pitch] != after[a..a + pitch]
                })
            };
            for y in 0..m.height {
                assert!(
                    rows.contains(&y) || !changed(y as usize),
                    "{what}: row {y} outside {rows:?}"
                );
            }
            let mut narrow = vec![0x5au8; written.len()];
            narrow[span.clone()].copy_from_slice(&written[span]);
            let mut patched = before.clone();
            l.detile_rows(
                &narrow,
                mip,
                slice,
                &mut patched,
                pitch,
                depth_pitch,
                rows.clone(),
            )
            .unwrap();
            assert!(patched == after, "{what}: rows {rows:?} differ");
            let bands = l
                .touched_row_bands(mip, slice, &ranges, rng.below(5) as u32)
                .expect(&what);
            let mut patched = before.clone();
            for (rows, span) in bands {
                let mut narrow = vec![0x5au8; written.len()];
                narrow[span.clone()].copy_from_slice(&written[span]);
                if m.depth == 1 {
                    let band = &mut patched[rows.start as usize * pitch..rows.end as usize * pitch];
                    l.detile_rows_band(&narrow, mip, slice, band, pitch, rows)
                        .unwrap();
                } else {
                    l.detile_rows(&narrow, mip, slice, &mut patched, pitch, depth_pitch, rows)
                        .unwrap();
                }
            }
            assert!(patched == after, "{what}: bands differ");
            // The start of the memory alone is enough for a smaller mip.
            let mut short = vec![0u8; len];
            l.detile(
                &tiled[..l.bytes_from(mip) as usize],
                mip,
                slice,
                &mut short,
                pitch,
                depth_pitch,
            )
            .unwrap();
            assert!(short == before, "{what}: bytes_from");
        }
    });
}

#[test]
fn any_description_is_answered() {
    run("texture descriptions", 20_000, |seed, rng| {
        let number = |rng: &mut Rng| {
            if rng.one_in(2) {
                rng.edge(16384) as u32
            } else {
                1 + rng.below(70) as u32
            }
        };
        let d = TextureDesc {
            dimension: rng.pick(&[Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d]),
            width: number(rng),
            height: number(rng),
            depth_or_array: number(rng),
            mips: if rng.one_in(3) { 0 } else { number(rng) },
            format: rng.below(200) as u32,
            samples: if rng.one_in(2) { 1 } else { number(rng) },
            swizzle: Swizzle(if rng.one_in(10) {
                number(rng)
            } else {
                rng.below(32) as u32
            }),
        };
        let quick = Texture::validate(&d);
        // Huge ones cost their mip tables only.
        let made = Texture::new(&d);
        assert_eq!(quick.is_ok(), made.is_ok(), "seed {seed} {d:?}");
        let Ok(t) = made else { return };
        for p in &t.planes {
            let l = &p.layout;
            assert!(p.offset + l.size <= t.size, "seed {seed} {d:?}");
            for (i, _) in l.mips.iter().enumerate() {
                assert!(l.bytes_from(i as u32) <= l.size, "seed {seed} {d:?}");
                let _ = l.offset(i as u32, number(rng), number(rng), number(rng));
            }
            let mut out = [0u8; 64];
            let _ = l.detile(
                &out.clone(),
                number(rng),
                number(rng),
                &mut out,
                number(rng) as usize,
                number(rng) as usize,
            );
        }
    });
}

#[test]
fn apple_order_copies_agree_with_its_places() {
    run("apple order", 400, |seed, rng| {
        let side = |rng: &mut Rng| {
            1 + if rng.one_in(2) {
                rng.below(40)
            } else {
                rng.below(700)
            } as u32
        };
        let (width, height) = (side(rng), side(rng));
        let chain = 32 - width.max(height).leading_zeros();
        let levels = 1 + rng.below(chain as usize) as u32;
        let element = rng.pick(&[8, 16]);
        let order = Order::new(width, height, levels, element).unwrap();
        let d = Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips: levels + rng.below((chain - levels + 1) as usize) as u32,
            element_bytes: element,
            block: 4,
            samples: 1,
            swizzle: Swizzle(rng.below(30) as u32),
        };
        let Ok(l) = Layout::new(&d) else { return };
        let console = rng.bytes(l.size as usize);
        let mut own = vec![0u8; order.size as usize];
        let what = format!("seed {seed} {d:?} levels {levels}");
        if order.from_console(&l, &console, &mut own).is_err() {
            assert!(!l.addressable(), "{what}");
            return;
        }
        let mut back = console.clone();
        back.iter_mut().for_each(|b| *b = !*b);
        order.to_console(&l, &own, &mut back).unwrap();
        for (i, level) in order.levels.iter().enumerate() {
            let pitch = level.width as usize * element as usize;
            let len = pitch * level.height as usize;
            let mut want = vec![0u8; len];
            l.detile(&console, i as u32, 0, &mut want, pitch, len)
                .unwrap();
            assert!(
                order.level_rows(&own, i as u32).unwrap() == want,
                "{what} level {i}"
            );
            let mut round = vec![0u8; len];
            l.detile(&back, i as u32, 0, &mut round, pitch, len)
                .unwrap();
            assert!(round == want, "{what} level {i}: back");
        }
    });
}

#[test]
fn extents_name_what_a_walk_of_all_would() {
    run("extents", 2_000, |seed, rng| {
        let mut extents = Extents::default();
        let mut all: Vec<(usize, usize, usize)> = vec![];
        let space = 1 + rng.below(100_000);
        for _ in 0..rng.below(200) {
            if rng.one_in(30) {
                extents.clear();
                all.clear();
            } else if rng.one_in(3) {
                let from = rng.below(space);
                let to = from + rng.below(space / 4 + 2);
                let mut got: Vec<_> = extents.overlapping(from, to).collect();
                let mut want: Vec<_> = all
                    .iter()
                    .filter(|e| e.0 < to && e.1 > from && from < to)
                    .map(|e| e.2)
                    .collect();
                got.sort_unstable();
                want.sort_unstable();
                // The rest must hold none of the window's bytes.
                assert!(
                    want.iter().all(|k| got.binary_search(k).is_ok()),
                    "seed {seed}: {from}..{to}"
                );
                got.dedup();
                assert!(got.iter().all(|k| *k < all.len()), "seed {seed}");
            } else {
                for _ in 0..1 + rng.below(20) {
                    let start = rng.below(space);
                    let end = start
                        + 1
                        + if rng.one_in(20) {
                            rng.below(space)
                        } else {
                            rng.below(200)
                        };
                    extents.flushed(all.len(), start, end);
                    all.push((start, end, all.len()));
                }
            }
        }
    });
}

fn tag(code: u16, body: &[u8], out: &mut Vec<u8>) {
    if body.len() < 0x3f {
        out.extend(((code << 6) | body.len() as u16).to_le_bytes());
    } else {
        out.extend(((code << 6) | 0x3f).to_le_bytes());
        out.extend((body.len() as u32).to_le_bytes());
    }
    out.extend(body);
}

fn table(entries: &[(u16, &[u8])]) -> Vec<u8> {
    let mut out = (entries.len() as u16).to_le_bytes().to_vec();
    for (id, name) in entries {
        out.extend(id.to_le_bytes());
        out.extend(*name);
        out.push(0);
    }
    out
}

fn abc() -> Vec<u8> {
    let mut abc = Abc::new();
    abc.sprite_asset(b"a.b.Button").unwrap();
    abc.sprite_asset(b"a.b.Other").unwrap();
    abc.do_abc().unwrap()
}

/// Sprites, shapes, names, code and frames, with ids now and then shared.
fn movie(rng: &mut Rng) -> Vec<u8> {
    let mut tags = vec![];
    for id in 1..4u16 {
        // Bounds of 5-bit fields, one solid fill, no lines.
        let mut shape = id.to_le_bytes().to_vec();
        shape.extend([5 << 3 | 1, 2, 3, 4, 1, 0, 9, 8, 7, 6, 0, 0x10, 0]);
        tag(32, &shape, &mut tags);
    }
    let mut inner = vec![];
    tag(4, &[1, 0, 1, 0], &mut inner);
    tag(26, &[2, 2, 0, 2, 0], &mut inner);
    tag(26, &[3, 2, 0, 3, 0], &mut inner);
    // `PlaceObject3`, which a copy refuses.
    if rng.one_in(8) {
        tag(70, &[0, 0, 5, 0], &mut inner);
    }
    tag(28, &[1, 0], &mut inner);
    tag(5, &[1, 0, 2, 0], &mut inner);
    tag(1, &[], &mut inner);
    tag(0, &[], &mut inner);
    let mut sprite = vec![7, 0, 1, 0];
    sprite.extend(inner);
    tag(39, &sprite, &mut tags);
    tag(26, &[2, 1, 0, 7, 0], &mut tags);
    tag(76, &table(&[(7, b"a.b.Button")]), &mut tags);
    tag(56, &table(&[(7, b"Button")]), &mut tags);
    let mut import = b"x.gfx\0\x01\0".to_vec();
    import.extend(table(&[(9, b"Lib")]));
    tag(71, &import, &mut tags);
    tag(82, &abc(), &mut tags);
    tag(1, &[], &mut tags);
    tag(0, &[], &mut tags);
    let width = rng.below(32) as u8;
    let mut out = b"GFX\x0b\0\0\0\0".to_vec();
    out.push(width << 3);
    out.resize(8 + (5 + 4 * usize::from(width)).div_ceil(8) + 4, 0);
    out.extend(tags);
    fix_length(&mut out);
    out
}

fn fix_length(bytes: &mut [u8]) {
    let len = (bytes.len() as u32).to_le_bytes();
    if let Some(at) = bytes.get_mut(4..8) {
        at.copy_from_slice(&len);
    }
}

fn read_all(bytes: &[u8], donor: &Movie) {
    let Some(movie) = Movie::parse(bytes) else {
        return;
    };
    for &id in movie.shape_counts().keys().take(8) {
        let _ = movie.shape_look(id);
    }
    let _ = movie.defines_buttons();
    let _ = movie.timeline();
    let sprites = movie.sprites();
    let _ = movie.classes();
    if let Some(made) = movie.replace_shapes(&[gfx::shape(1, [9; 4], &[]).unwrap()]) {
        assert!(
            Movie::parse(&made).is_some(),
            "replaced shapes do not parse"
        );
    }
    let first = sprites.as_ref().and_then(|s| s.first()).map_or(7, |s| s.id);
    for from in [&movie, donor] {
        let copies = [SpriteCopy {
            from,
            sprite: first,
            class: b"c.d.New".to_vec(),
        }];
        if let Some(made) = movie.with_sprite_copies(&copies, b"\x01\0\0\0\0", &[b"a.b.Button"]) {
            assert!(Movie::parse(&made).is_some(), "sprite copies do not parse");
        }
    }
}

#[test]
fn the_made_up_movie_is_read_whole() {
    let bytes = movie(&mut Rng(3));
    let m = Movie::parse(&bytes).unwrap();
    assert!(m.sprites().is_some() && m.classes().is_some() && m.timeline().is_some());
    let copies = [SpriteCopy {
        from: &m,
        sprite: 7,
        class: b"c.d.New".to_vec(),
    }];
    assert!(
        m.with_sprite_copies(&copies, &abc(), &[b"a.b.Button"])
            .is_some()
    );
}

#[test]
fn damaged_movies_are_answered() {
    let donor = movie(&mut Rng(2));
    run("gfx movie", 10_000, |_, rng| {
        let mut bytes = movie(rng);
        let donor_movie = Movie::parse(&donor).unwrap();
        rng.mutate(&mut bytes);
        if !rng.one_in(10) {
            fix_length(&mut bytes);
        }
        read_all(&bytes, &donor_movie);
        let mut other = donor.clone();
        rng.mutate(&mut other);
        fix_length(&mut other);
        if let Some(other) = Movie::parse(&other) {
            read_all(&donor, &other);
        }
    });
}

#[test]
fn changed_runs_agree_with_the_byte_walk() {
    use hayt_formats::texture::{changed_runs, walk_changed};
    run("changed runs", 400, |seed, rng| {
        let most = if rng.one_in(4) { 200_000 } else { 9_000 };
        let len = rng.below(most);
        let lead = rng.below(16);
        let kept = rng.bytes(len + lead);
        let mut fresh = kept.clone();
        for _ in 0..rng.below(40) {
            if fresh.is_empty() {
                break;
            }
            let at = rng.below(fresh.len());
            let bits = rng.below(17);
            let n = (1 + rng.below(1 << bits)).min(fresh.len() - at);
            let stride = 1 + rng.below(3);
            for b in fresh[at..at + n].iter_mut().step_by(stride) {
                *b ^= 1 << rng.below(8);
            }
        }
        let at = rng.below(1 << 20);
        let (mut a, mut b) = (kept.clone(), kept.clone());
        // One run may already be there, ending where this chunk starts.
        let before = if rng.one_in(2) {
            vec![(at.saturating_sub(4), at.min(4))]
        } else {
            vec![]
        };
        let (mut runs_a, mut runs_b) = (before.clone(), before);
        changed_runs(at, &mut a[lead..], &fresh[lead..], &mut runs_a);
        walk_changed(at, &mut b[lead..], &fresh[lead..], &mut runs_b);
        assert_eq!(runs_a, runs_b, "seed {seed}");
        assert!(a == b && a[lead..] == fresh[lead..], "seed {seed}");
    });
}

/// Random frames and packets: an answer, the same twice, whatever they hold.
#[test]
fn xma_answers_any_bytes() {
    use hayt_formats::xma::{Decoder, FRAME_SAMPLES, PACKET_BYTES, read_frame};
    run("xma", 3_000, |seed, rng| {
        let channels = 1 + rng.below(2);
        let rate = rng.pick(&[24_000, 32_000, 44_100, 48_000]);
        let mut a = Decoder::new(channels, rate);
        let mut b = Decoder::new(channels, rate);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for frame in 1..=1 + rng.below(8) {
            let most = if rng.one_in(4) { 4000 } else { 400 };
            let density = rng.below(3);
            let data: Vec<u8> = (0..4 + rng.below(most))
                .map(|_| {
                    let (p, q) = (rng.next() as u8, rng.next() as u8);
                    [p & q, p | q, p][density]
                })
                .collect();
            let bits = if rng.one_in(3) {
                rng.below(data.len() * 8 + 100)
            } else {
                data.len() * 8
            };
            assert_eq!(
                a.decode(&data, bits, &mut x),
                b.decode(&data, bits, &mut y),
                "seed {seed}"
            );
            assert_eq!(x.len(), frame * FRAME_SAMPLES * channels, "seed {seed}");
            assert!(x == y, "seed {seed} frame {frame}");
        }
        let mut packets = rng.blob(3, PACKET_BYTES);
        packets.extend(rng.bytes(PACKET_BYTES));
        for packet in packets.chunks_mut(PACKET_BYTES) {
            // Headers with few or no frames and short skips.
            let frames = rng.below(4) as u32;
            let first = if rng.one_in(2) {
                rng.below(64)
            } else {
                rng.below(0x8000)
            } as u32;
            let header = frames << 26 | first << 11 | rng.below(3) as u32;
            packet[..4].copy_from_slice(&header.to_be_bytes());
            if rng.one_in(2) {
                packet[4..].iter_mut().for_each(|b| *b &= 1);
            }
        }
        let mut at = rng.below(packets.len() * 8 + 64);
        for _ in 0..200 {
            let Some(frame) = read_frame(&packets, at) else {
                break;
            };
            assert_eq!(frame.data.len(), frame.bits.div_ceil(8), "seed {seed}");
            match frame.next {
                Some(next) if next > at => at = next,
                Some(next) => panic!("seed {seed}: the frame after {at} is at {next}"),
                None => break,
            }
        }
    });
}

#[test]
fn micro_tile_copies_agree_with_the_walk() {
    use hayt_formats::texture::{set_microtiles, take_microtile_count};
    let mut taken = 0;
    run("micro tiles", 600, |seed, rng| {
        let mut d = desc(rng);
        // Mostly whole micro tiles: sides that are multiples of 16 elements.
        d.width = 16 * d.block * (1 + rng.below(24) as u32);
        d.height = 16 * d.block * (1 + rng.below(24) as u32);
        d.mips = 1 + rng.below(3) as u32;
        d.swizzle = Swizzle(rng.pick(&[1, 2, 5, 6, 9, 10]));
        let Ok(l) = Layout::new(&d) else { return };
        if !l.addressable() || l.size > 8 << 20 {
            return;
        }
        let tiled = rng.bytes(l.size as usize);
        for mip in 0..d.mips.min(l.mips.len() as u32) {
            let m = l.mips[mip as usize];
            let slice = if d.dimension == Dimension::Tex3d {
                0
            } else {
                rng.below(l.slices as usize) as u32
            };
            let pitch = m.width as usize * d.element_bytes as usize + rng.pick(&[0, 1, 256]);
            let depth_pitch = pitch * m.height as usize;
            let mut plain = vec![0x11u8; depth_pitch * m.depth as usize];
            let mut fast = plain.clone();
            set_microtiles(false);
            let a = l.detile(&tiled, mip, slice, &mut plain, pitch, depth_pitch);
            set_microtiles(true);
            let b = l.detile(&tiled, mip, slice, &mut fast, pitch, depth_pitch);
            set_microtiles(false);
            assert_eq!(a, b, "seed {seed} {d:?}");
            assert!(plain == fast, "seed {seed} {d:?} mip {mip} slice {slice}");
        }
        taken += take_microtile_count();
    });
    assert!(taken > 0, "the micro tile copy never ran");
}
