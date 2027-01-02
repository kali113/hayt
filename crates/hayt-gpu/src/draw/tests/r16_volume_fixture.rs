//! The generated R16_FLOAT volume. Keep the DXC executable and
//! its DLLs together. Run this ignored test in a fresh process with
//! `HAYT_PC_DXC` set and `HAYT_GPU_TIMING` unset.

use std::path::Path;

use super::*;

const WIDTH: usize = 60;
const HEIGHT: usize = 34;
const DEPTH: usize = 512;
const SLICES: [usize; 8] = [0, 7, 8, 15, 16, 40, 255, 511];
const R16_FLOAT: u32 = 54;
const SENTINEL: u32 = 123456789;

#[derive(Clone, Copy)]
enum Layout {
    SameList,
    SplitBatch,
    SplitSeparate,
    SplitTail,
}

impl Layout {
    fn name(self) -> &'static str {
        match self {
            Self::SameList => "same-list",
            Self::SplitBatch => "split-batch",
            Self::SplitSeparate => "split-separate",
            Self::SplitTail => "split-tail",
        }
    }

    /// The number of lists in each native call, grouped by logical fence.
    /// The last list in every native call is the completion mark.
    fn native_calls(self, split: bool) -> &'static [&'static [usize]] {
        match self {
            Self::SameList => &[&[3]],
            Self::SplitBatch if split => &[&[3, 3]],
            Self::SplitBatch => &[&[5]],
            Self::SplitSeparate => &[&[3], &[3]],
            Self::SplitTail => &[&[4]],
        }
    }
}

#[derive(Default)]
struct Mismatches {
    untouched: usize,
    read_zero: usize,
    wrong_nonzero: usize,
}

impl Mismatches {
    fn count(&self) -> usize {
        self.untouched + self.read_zero + self.wrong_nonzero
    }

    fn add(&mut self, observed: u32) {
        match observed {
            SENTINEL => self.untouched += 1,
            0 => self.read_zero += 1,
            _ => self.wrong_nonzero += 1,
        }
    }
}

const PRODUCE: &str = include_str!("r16_volume_produce.hlsl");
const CONSUME: &str = include_str!("r16_volume_consume.hlsl");

fn compile(dxc: &Path, dir: &Path, name: &str, source: &str) -> Vec<u8> {
    let input = dir.join(format!("{name}.hlsl"));
    let output = dir.join(format!("{name}.dxil"));
    std::fs::write(&input, source).expect("write the generated fixture shader");
    let result = std::process::Command::new(dxc)
        .args(["-T", "cs_6_0", "-E", "main", "-Fo"])
        .arg(&output)
        .arg(&input)
        .output()
        .expect("start the PC DXC executable");
    assert!(
        result.status.success(),
        "DXC failed for {name}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let shader = std::fs::read(output).expect("read DXC's generated shader");
    assert!(
        shader.starts_with(b"DXBC")
            && shader
                .get(4..20)
                .is_some_and(|digest| digest.iter().any(|&byte| byte != 0)),
        "{name}: expected signed DXIL; keep the matching dxil.dll beside dxc.exe"
    );
    shader
}


fn expected(x: usize, y: usize, z: usize) -> u32 {
    let lane = (x % 2) + 2 * (y % 2) + 4 * (z % 16);
    let cross = (lane & 62) ^ 32;
    let value = 1 + (3 * x + 5 * y + 7 * z + cross) % 1536;
    (value as f32).to_bits()
}

