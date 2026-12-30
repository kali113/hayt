//! Private, pointer-free records of synchronous compute and graphics calls.
//! Only replay trusted local captures. Metal consumes the embedded libraries.
use crate::bridge::{ABI, APART, TRACES_RAYS, GraphicsArgs, ONLY_CACHED, VertexInput, WIRE_OVERLAY};

pub const HEADER: &[u8] = b"HAYTPS01";

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Attempt {
    pub sequence: u64,
    pub worker: u64,
    pub start_ns: u64,
    pub elapsed_ns: u64,
    pub kind: u64,
    pub ok: u64,
    pub threads: [u64; 3],
    pub convert_us: u64,
    pub build_us: u64,
}

impl Attempt {
    /// `kind` is the original value, before the bridge consumed cache and wire bits.
    pub fn encode(&self, graphics: Option<&GraphicsArgs>, programs: [&[u8]; 3]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let words = |out: &mut Vec<u8>, values: &[u64]| {
            for v in values {
                out.extend(v.to_le_bytes());
            }
        };
        words(
            &mut out,
            &[
                self.sequence,
                self.worker,
                self.start_ns,
                self.elapsed_ns,
                self.kind,
                self.ok,
            ],
        );
        words(&mut out, &self.threads);
        words(&mut out, &[self.convert_us, self.build_us]);
        if let Some(g) = graphics {
            words(&mut out, &g.colors);
            words(
                &mut out,
                &[
                    g.depth,
                    g.stencil,
                    g.samples,
                    g.alpha_to_coverage,
                    g.topology,
                ],
            );
            words(&mut out, &g.blend);
            words(&mut out, &[g.inputs]);
            for e in g.input.get(..g.inputs as usize)? {
                out.extend(e.name);
                words(
                    &mut out,
                    &[e.format, e.offset, e.slot, e.instanced, e.step_rate],
                );
            }
        }
        for bytes in programs {
            out.extend(u32::try_from(bytes.len()).ok()?.to_le_bytes());
            out.extend(bytes);
        }
        Some(out)
    }
}

pub struct Job<'a> {
    pub attempt: Attempt,
    pub programs: [&'a [u8]; 3],
    layout: &'a [u8],
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(bytes)
    }
    fn word(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn array<const N: usize>(&mut self) -> Option<[u64; N]> {
        let mut a = [0; N];
        for v in &mut a {
            *v = self.word()?;
        }
        Some(a)
    }
    fn program(&mut self) -> Option<&'a [u8]> {
        let len = u32::from_le_bytes(self.take(4)?.try_into().ok()?);
        self.take(len as usize)
    }
}

impl Job<'_> {
    /// Borrowed programs remain live for the synchronous bridge call.
    pub fn graphics(&self) -> Option<GraphicsArgs> {
        let mut r = Reader(self.layout);
        let colors = r.array()?;
        let [depth, stencil, samples, alpha_to_coverage, topology] = r.array()?;
        let blend = r.array()?;
        let inputs = r.word()?;
        let mut input = [VertexInput::default(); 16];
        for e in input.get_mut(..inputs as usize)? {
            e.name = r.take(40)?.try_into().ok()?;
            [e.format, e.offset, e.slot, e.instanced, e.step_rate] = r.array()?;
        }
        let ptr = |b: &[u8]| if b.is_empty() { 0 } else { b.as_ptr() as u64 };
        let [first, geometry, fragment] = self.programs;
        Some(GraphicsArgs {
            kind: self.attempt.kind,
            first: ptr(first),
            first_len: first.len() as u64,
            geometry: ptr(geometry),
            geometry_len: geometry.len() as u64,
            fragment: ptr(fragment),
            fragment_len: fragment.len() as u64,
            colors,
            depth,
            stencil,
            samples,
            alpha_to_coverage,
            topology,
            blend,
            inputs,
            input,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        })
    }
}

/// Validate the entire stream before passing any data to Metal. Each record
/// ends in the BLAKE3 digest of its bytes. No addresses or handles are read.
pub fn parse(data: &[u8], digest: impl Fn(&[u8]) -> [u8; 32]) -> Option<Vec<Job<'_>>> {
    let mut r = Reader(data.strip_prefix(HEADER)?);
    if r.word()? != ABI {
        return None;
    }
    let mut jobs = Vec::new();
    while !r.0.is_empty() {
        let record = r.0;
        let [sequence, worker, start_ns, elapsed_ns, kind, ok] = r.array()?;
        let attempt = Attempt {
            sequence,
            worker,
            start_ns,
            elapsed_ns,
            kind,
            ok,
            threads: r.array()?,
            convert_us: r.word()?,
            build_us: r.word()?,
        };
        let base = kind & !(ONLY_CACHED | WIRE_OVERLAY | APART | TRACES_RAYS);
        if base > 3 || ok > 2 || (kind & WIRE_OVERLAY != 0 && !matches!(base, 1 | 2)) {
            return None;
        }
        let layout = if base == 0 {
            &[][..]
        } else {
            let mut header = Reader(r.0);
            header.take(21 * 8)?;
            let count = header.word()?;
            if count > 16 {
                return None;
            }
            r.take(22 * 8 + 80 * count as usize)?
        };
        let programs = [r.program()?, r.program()?, r.program()?];
        if programs[0].is_empty()
            || (base != 3 && !programs[1].is_empty())
            || (base == 0 && !programs[2].is_empty())
        {
            return None;
        }
        if digest(&record[..record.len() - r.0.len()]) != r.take(32)? {
            return None;
        }
        jobs.push(Job {
            attempt,
            programs,
            layout,
        });
    }
    jobs.sort_unstable_by_key(|j| j.attempt.sequence);
    jobs.iter()
        .enumerate()
        .all(|(n, j)| j.attempt.sequence == n as u64)
        .then_some(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(b: &[u8]) -> [u8; 32] {
        *blake3::hash(b).as_bytes()
    }

    #[test]
    fn graphics_and_compute_roundtrip() {
        let mut data = HEADER.to_vec();
        data.extend(ABI.to_le_bytes());
        assert!(parse(&data, digest).unwrap().is_empty());
        let mut a = Attempt {
            sequence: 1,
            worker: 9,
            kind: 3 | ONLY_CACHED,
            ok: 2,
            threads: [2, 4, 8],
            ..Default::default()
        };
        // SAFETY: GraphicsArgs contains only integer and byte fields.
        let mut g: GraphicsArgs = unsafe { std::mem::zeroed() };
        g.first = 123;
        g.handle = 456;
        g.inputs = 16;
        g.input[15].name[39] = 8;
        g.input[15].step_rate = 41;
        g.blend[7] = 21;
        g.depth = 9;
        let b = a.encode(Some(&g), [b"first", b"geom", b"frag"]).unwrap();
        data.extend(&b);
        data.extend(digest(&b));
        assert!(parse(&data, digest).is_none());
        a.sequence = 0;
        a.kind = 0;
        let b = a.encode(None, [b"compute", b"", b""]).unwrap();
        data.extend(&b);
        data.extend(digest(&b));
        let jobs = parse(&data, digest).unwrap();
        assert_eq!(jobs[0].attempt, a);
        assert!(jobs[0].graphics().is_none());
        let g = jobs[1].graphics().unwrap();
        assert_eq!(g.kind, 3 | ONLY_CACHED);
        assert_eq!(g.handle, 0);
        assert_eq!(g.first, jobs[1].programs[0].as_ptr() as u64);
        assert_eq!(g.input[15].step_rate, 41);
        assert_eq!(g.input[15].name[39], 8);
        assert_eq!((g.blend[7], g.depth), (21, 9));
        for i in 0..data.len() {
            if i == HEADER.len() + 8 {
                continue;
            }
            assert!(parse(&data[..i], digest).is_none());
        }
        data[32] ^= 1;
        assert!(parse(&data, digest).is_none());
    }
}
