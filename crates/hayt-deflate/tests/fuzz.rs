//! libdeflate against `miniz_oxide` on made-up and damaged zlib streams, with
//! the input and the output each ending at a page that cannot be touched.

#[path = "../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;

use common::{Capped, Rng, run};
use hayt_deflate::Decompressor;
use miniz_oxide::deflate::compress_to_vec_zlib;
use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;

#[global_allocator]
static ALLOC: Capped = Capped;

const PAGE: usize = 16384;
const ROOM: usize = 16 * PAGE;

unsafe extern "C" {
    fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(at: *mut u8, len: usize, prot: i32) -> i32;
}

/// `ROOM` bytes whose end meets a page that faults.
struct Guarded(*mut u8);

impl Guarded {
    fn new() -> Self {
        // SAFETY: a fresh private mapping; its last page loses all access.
        unsafe {
            let at = mmap(std::ptr::null_mut(), ROOM + PAGE, 3, 0x1002, -1, 0);
            assert_ne!(at as isize, -1);
            assert_eq!(mprotect(at.add(ROOM), PAGE, 0), 0);
            Guarded(at)
        }
    }
    fn end(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= ROOM);
        // SAFETY: the mapping's writable part holds `len` bytes before the guard.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(ROOM - len), len) }
    }
}

fn plain(rng: &mut Rng) -> Vec<u8> {
    let n = match rng.below(4) {
        0 => rng.below(16),
        1 => rng.below(600),
        2 => rng.below(70_000),
        _ => rng.below(200_000),
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let bits = rng.below(12);
        let len = 1 + rng.below(1 << bits);
        match rng.below(4) {
            0 => out.extend(rng.bytes(len)),
            1 => out.extend(std::iter::repeat_n(rng.next() as u8, len)),
            2 if !out.is_empty() => {
                let back = 1 + rng.below(out.len().min(32768));
                for _ in 0..len {
                    out.push(out[out.len() - back]);
                }
            }
            _ => {
                let symbols = 1 + rng.below(6);
                out.extend((0..len).map(|_| rng.below(symbols) as u8));
            }
        }
    }
    out.truncate(n);
    out
}

#[test]
fn streams_inflate_as_miniz_says() {
    let mut inp = Guarded::new();
    let mut out = Guarded::new();
    let mut d = Decompressor::new().unwrap();
    run("deflate", 3_000, |seed, rng| {
        let data = plain(rng);
        let mut stream = compress_to_vec_zlib(&data, rng.below(11) as u8);
        let damaged = !rng.one_in(4);
        if damaged {
            rng.mutate(&mut stream);
        }
        stream.truncate(ROOM);
        let len = match rng.below(6) {
            0 => data.len().saturating_sub(1 + rng.below(300)),
            1 => data.len() + rng.below(300),
            2 => rng.below(300),
            _ => data.len(),
        }
        .min(ROOM);
        inp.end(stream.len()).copy_from_slice(&stream);
        out.end(len).fill(0xa5);
        let got = d.zlib(inp.end(stream.len()), out.end(len));
        let want = decompress_to_vec_zlib_with_limit(&stream, ROOM * 2);
        match (&got, &want) {
            (Ok(n), Ok(w)) => assert_eq!(&out.end(len)[..*n], &w[..], "seed {seed}"),
            (Err(e), Ok(w)) => {
                assert!(w.len() > len, "seed {seed}: {e:?}, miniz gives {}", w.len())
            }
            // Without damage the reference never fails.
            (_, Err(e)) => assert!(damaged, "seed {seed}: {e}"),
        }
        if !damaged {
            assert_eq!(got.is_ok(), len >= data.len(), "seed {seed}");
        }
    });
}

#[test]
fn random_bytes_are_answered() {
    let mut inp = Guarded::new();
    let mut out = Guarded::new();
    let mut d = Decompressor::new().unwrap();
    run("deflate noise", 20_000, |_, rng| {
        let n = rng.below(600);
        let mut stream = rng.bytes(n);
        if n > 2 && !rng.one_in(8) {
            stream[0] = 0x78;
            stream[1] = 0x9c;
        }
        let len = rng.below(5000);
        inp.end(n).copy_from_slice(&stream);
        let _ = d.zlib(inp.end(n), out.end(len));
    });
}
