//! Pointer-free shader inputs and results for local record and replay.
use super::{self as emit, Culled, FusedGeom, HostShader, Options, Strips, cache};
use crate::native::{CODE_EDITS, CodeEdit};
use std::borrow::Cow;

pub const VERSION: u64 = 1;
const MAX_INPUT: usize = 64 << 20;

#[derive(Clone, Copy, Default)]
pub struct Context<'a> {
    pub strips: Strips,
    pub water: bool,
    pub bounded: bool,
    pub full: bool,
    pub denoise: bool,
    pub edits: &'a [CodeEdit],
}

#[derive(Clone, Copy)]
pub enum Kind<'a> {
    Single(Context<'a>),
    Linked { pixel: Option<&'a [u8]>, merge: u8 },
    Fused(FusedGeom),
}

#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub first: &'a [u8],
    pub options: Options,
    pub kind: Kind<'a>,
}

pub enum Output {
    Single(HostShader),
    Linked(Box<(HostShader, Option<HostShader>)>),
    Fused(Vec<u8>),
}

pub enum ResultRef<'a> {
    Single(&'a HostShader),
    Linked(&'a (HostShader, Option<HostShader>)),
    Fused(&'a [u8]),
    Refused(&'a str),
}

impl Output {
    pub fn as_ref(&self) -> ResultRef<'_> {
        match self {
            Self::Single(shader) => ResultRef::Single(shader),
            Self::Linked(pair) => ResultRef::Linked(pair),
            Self::Fused(hair) => ResultRef::Fused(hair),
        }
    }
}

impl<'a> ResultRef<'a> {
    /// Include every field of the cache result, or the whole fused library.
    pub fn payload(self) -> Cow<'a, [u8]> {
        match self {
            Self::Single(shader) => cache::encode_host(shader).into(),
            Self::Linked(pair) => cache::encode_pair(pair).into(),
            Self::Fused(hair) => hair.into(),
            Self::Refused(reason) => cache::encode_refusal(reason).into(),
        }
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(bytes)
    }
    fn byte(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn flag(&mut self) -> Option<bool> {
        match self.byte()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn optional(&mut self) -> Option<Option<u32>> {
        Some(if self.flag()? {
            Some(self.word()?)
        } else {
            None
        })
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.word()? as usize;
        self.take(len)
    }
}

fn put(out: &mut Vec<u8>, data: &[u8]) {
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
}

// Exhaustive in both directions. A new option must be assigned a wire representation.
macro_rules! options {
    ($($flag:ident),+ $(,)?) => {
        fn write_options(out: &mut Vec<u8>, opts: Options) {
            let Options { $($flag,)+ bvh_branch, join_reads, shader_clean, meet_before, frame_seconds_at, reflection_limit, pull_keep } = opts;
            out.extend([$($flag as u8,)+ bvh_branch, join_reads]);
            out.extend(shader_clean.to_le_bytes());
            out.extend(meet_before.to_le_bytes());
            for value in [frame_seconds_at, reflection_limit] {
                out.push(value.is_some() as u8);
                if let Some(n) = value { out.extend(n.to_le_bytes()); }
            }
            out.push(pull_keep.is_some() as u8);
            if let Some(keep) = pull_keep {
                out.push(keep.count);
                out.extend_from_slice(&keep.masks);
                out.push(keep.half as u8);
            }
        }
        fn read_options(r: &mut Reader<'_>) -> Option<Options> {
            Some(Options {
                $($flag: r.flag()?,)+
                bvh_branch: r.byte()?,
                join_reads: r.byte()?,
                shader_clean: r.word()?,
                meet_before: r.word()?,
                frame_seconds_at: r.optional()?,
                reflection_limit: r.optional()?,
                pull_keep: if r.flag()? {
                    let count = r.byte()?;
                    let mut masks = [0u8; 32];
                    for slot in &mut masks {
                        *slot = r.byte()?;
                    }
                    Some(emit::PullKeep {
                        count,
                        masks,
                        half: r.flag()?,
                    })
                } else {
                    None
                },
            })
        }
    }
}
options! {
    view_marks,
    atomic_locks,
    atomic_lock_rounds,
    atomic_umax,
    bias_as_gradients,
    host_wave32,
    narrow_waves,
    halves_local,
    halves_shared_lds,
    early_depth,
    atomic_lock_helpers,
    atomic_lock_keys,
    lds_order,
    halves_exchange,
    typed_gap,
    uav_size_level0,
    min_gather_samples,
    cube_arrays,
    halves_walk,
    halves_across,
    wide_loads,
    f16_host,
    native_f16_rne,
    native_f16,
    f16_lean,
    quad_swap,
    bvh_miss,
    ray_queries,
    ray_own_lanes,
    descriptor_as_data,
    lds_rounds,
    lds_waits,
    counted_loops,
    no_loop_discard,
    meet_together,
    first_lane,
    typed_fuse,
    rect_vertices,
    own_reads,
    thread_counts,
    halves_whole_wave,
    halves_whole_wave_no_lds,
    halves_group_skip,
    code_table_loads,
    cross_page_reads,
    halves_uniform_strict,
    uniform_first,
    halves_order,
    fenced_counts,
    fast_math,
    halves_fast_first,
    halves_exec_ballot,
    fast_flush,
    fast_minmax,
    fast_legacy_mul,
    dxil_fast_math,
    agx_fast_valu,
    air_direct,
    air_bounds_check,
    air_bounds_graphics_only,
    native_atomics,
    hair_order,
    dual_source,
    no_read_marks,
    no_write_marks,
    host_read_marks,
    read_marks_verify,
    guarded_texture_waterfall,
    texture_width_waterfall,
    lds_bounds_elision,
    wave64_ballot_reuse,
    light_descalar,
    guard_chains,
    number_chains,
    root_powers,
    last_step,
    mesh_pull,
    mesh_pull_clip,
    mesh_pull_once,
}

// These inputs are latched in the compiler. Reject a mismatch before translating.
fn identity() -> Vec<u8> {
    let mut out = crate::SOURCE_HASH.as_bytes().to_vec();
    out.extend(emit::loop_limit().to_le_bytes());
    out.extend([
        emit::native_metal() as u8,
        emit::ray_places() as u8,
        cfg!(feature = "diagnostics") as u8,
    ]);
    out
}

impl Request<'_> {
    fn control(self) -> Vec<u8> {
        let mut out = identity();
        write_options(&mut out, self.options);
        match self.kind {
            Kind::Single(Context {
                strips,
                water,
                bounded,
                full,
                denoise,
                edits,
            }) => {
                let Strips {
                    vignette,
                    gradient,
                    dof,
                    heat_haze,
                } = strips;
                out.push(0);
                out.extend(
                    [vignette, gradient, dof, heat_haze, water, bounded, full, denoise].map(u8::from),
                );
                for edit in edits {
                    out.extend((edit.places as u64).to_le_bytes());
                    put(&mut out, &edit.old);
                    put(&mut out, &edit.new);
                }
            }
            Kind::Linked { pixel, merge } => out.extend([1, pixel.is_some() as u8, merge]),
            Kind::Fused(FusedGeom::Rectangle) => out.push(2),
            Kind::Fused(FusedGeom::Conservative {
                culled,
                ccw,
                layers,
            }) => {
                out.extend([
                    3,
                    match culled {
                        Culled::None => 0,
                        Culled::Front => 1,
                        Culled::Back => 2,
                    },
                    ccw as u8,
                ]);
                out.extend(layers.to_le_bytes());
            }
        }
        out
    }

    /// Run the local compiler with the settings and inputs captured at the call site.
    pub fn compile(self) -> Result<Output, String> {
        let Self {
            first,
            options,
            kind,
        } = self;
        match kind {
            Kind::Single(c) => {
                struct Restore(Vec<CodeEdit>);
                impl Drop for Restore {
                    fn drop(&mut self) {
                        CODE_EDITS.set(std::mem::take(&mut self.0));
                    }
                }
                let _guard = Restore(CODE_EDITS.replace(c.edits.to_vec()));
                emit::with_postfx_strips(c.strips, || {
                    emit::with_water_fixes(c.water, || {
                        emit::with_view_ends(c.bounded, || {
                            emit::with_full_reflections(c.full, || {
                                emit::with_shadow_denoise(c.denoise, || {
                                    emit::translate_with(first, options)
                                })
                            })
                        })
                    })
                })
                .map(Output::Single)
            }
            Kind::Linked { pixel, merge } => emit::translate_linked(first, pixel, options, merge)
                .map(|pair| Output::Linked(Box::new(pair))),
            Kind::Fused(geom) => {
                emit::translate_fused_geom(first, options, geom).map(Output::Fused)
            }
        }
        .map_err(|e| e.to_string())
    }
}

fn read_request<'a>(
    control: &[u8],
    first: &'a [u8],
    second: &'a [u8],
    edits: &'a mut Vec<CodeEdit>,
) -> Option<Request<'a>> {
    let mut r = Reader(control.strip_prefix(identity().as_slice())?);
    let options = read_options(&mut r)?;
    let kind = match r.byte()? {
        0 => {
            let strips = Strips {
                vignette: r.flag()?,
                gradient: r.flag()?,
                dof: r.flag()?,
                heat_haze: r.flag()?,
            };
            let (water, bounded, full, denoise) = (r.flag()?, r.flag()?, r.flag()?, r.flag()?);
            while !r.0.is_empty() {
                let places =
                    usize::try_from(u64::from_le_bytes(r.take(8)?.try_into().ok()?)).ok()?;
                let (old, new) = (r.bytes()?, r.bytes()?);
                if places == 0
                    || old.is_empty()
                    || old.len() != new.len()
                    || old.len() % 4 != 0
                    || edits.len() >= 256
                {
                    return None;
                }
                edits.push(CodeEdit {
                    old: old.to_vec(),
                    new: new.to_vec(),
                    places,
                });
            }
            Kind::Single(Context {
                strips,
                water,
                bounded,
                full,
                denoise,
                edits,
            })
        }
        1 => {
            let pixel = r.flag()?.then_some(second);
            let merge = r.byte()?;
            if merge > 8 {
                return None;
            }
            Kind::Linked { pixel, merge }
        }
        2 => Kind::Fused(FusedGeom::Rectangle),
        3 => Kind::Fused(FusedGeom::Conservative {
            culled: match r.byte()? {
                0 => Culled::None,
                1 => Culled::Front,
                2 => Culled::Back,
                _ => return None,
            },
            ccw: r.flag()?,
            layers: r.word()?,
        }),
        _ => return None,
    };
    if !r.0.is_empty()
        || (!second.is_empty() && !matches!(kind, Kind::Linked { pixel: Some(_), .. }))
    {
        return None;
    }
    Some(Request {
        first,
        options,
        kind,
    })
}

pub const HEADER: &[u8] = b"HAYTTR01";

#[derive(Debug, Clone, Copy)]
pub struct Attempt {
    pub sequence: u64,
    pub worker: u64,
    pub start_ns: u64,
    pub elapsed_ns: u64,
    /// Reserved for the experimental native dispatch traces. Guest calls use false.
    pub native: bool,
    pub digest: [u8; 32],
}

impl Attempt {
    pub fn encode(&self, req: Request<'_>) -> Option<Vec<u8>> {
        let second = match req.kind {
            Kind::Linked { pixel, .. } => pixel.unwrap_or_default(),
            _ => &[],
        };
        let control = req.control();
        if control.len() > 1 << 20 || req.first.len() > MAX_INPUT || second.len() > MAX_INPUT {
            return None;
        }
        let mut out = Vec::new();
        for v in [self.sequence, self.worker, self.start_ns, self.elapsed_ns] {
            out.extend(v.to_le_bytes());
        }
        out.push(self.native as u8);
        out.extend(self.digest);
        for bytes in [control.as_slice(), req.first, second] {
            put(&mut out, bytes);
        }
        Some(out)
    }
}

pub struct Job<'a> {
    pub attempt: Attempt,
    control: &'a [u8],
    first: &'a [u8],
    second: &'a [u8],
}

impl Job<'_> {
    /// Uses the same compiler identity, options and variant validation as a live call.
    pub fn request<'a>(&'a self, edits: &'a mut Vec<CodeEdit>) -> Option<Request<'a>> {
        edits.clear();
        read_request(self.control, self.first, self.second, edits)
    }
}

fn number(reader: &mut Reader<'_>) -> Option<u64> {
    Some(u64::from_le_bytes(reader.take(8)?.try_into().ok()?))
}

/// Records arrive in completion order. Recover invocation order and reject
/// missing, duplicate, incompatible or partially written records.
pub fn parse(data: &[u8]) -> Option<Vec<Job<'_>>> {
    let mut r = Reader(data.strip_prefix(HEADER)?);
    if number(&mut r)? != VERSION {
        return None;
    }
    let mut jobs = Vec::new();
    let mut edits = Vec::new();
    while !r.0.is_empty() {
        let job = Job {
            attempt: Attempt {
                sequence: number(&mut r)?,
                worker: number(&mut r)?,
                start_ns: number(&mut r)?,
                elapsed_ns: number(&mut r)?,
                native: r.flag()?,
                digest: r.take(32)?.try_into().ok()?,
            },
            control: r.bytes()?,
            first: r.bytes()?,
            second: r.bytes()?,
        };
        if job.control.len() > 1 << 20
            || job.first.len() > MAX_INPUT
            || job.second.len() > MAX_INPUT
        {
            return None;
        }
        job.request(&mut edits)?;
        jobs.push(job);
    }
    jobs.sort_unstable_by_key(|j| j.attempt.sequence);
    if jobs
        .iter()
        .enumerate()
        .any(|(n, j)| j.attempt.sequence != n as u64)
    {
        return None;
    }
    Some(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reordered_attempts_round_trip_and_gaps_fail() {
        let mut data = HEADER.to_vec();
        data.extend(VERSION.to_le_bytes());
        let req = Request {
            first: b"mesh",
            options: Default::default(),
            kind: Kind::Linked {
                pixel: Some(b"pixel"),
                merge: 8,
            },
        };
        let mut a = Attempt {
            sequence: 1,
            worker: 3,
            start_ns: 42,
            elapsed_ns: 7,
            native: true,
            digest: [9; 32],
        };
        data.extend(a.encode(req).unwrap());
        assert!(parse(&data).is_none());
        a.sequence = 0;
        data.extend(a.encode(req).unwrap());
        let jobs = parse(&data).unwrap();
        assert_eq!(jobs[0].attempt.sequence, 0);
        assert_eq!(jobs[1].attempt.digest, a.digest);
        let mut edits = Vec::new();
        let restored = jobs[1].request(&mut edits).unwrap();
        assert_eq!(restored.first, req.first);
        assert!(matches!(
            restored.kind,
            Kind::Linked {
                pixel: Some(b"pixel"),
                merge: 8
            }
        ));
        assert!(parse(&data[..data.len() - 1]).is_none());
        data.extend(a.encode(req).unwrap());
        assert!(parse(&data).is_none());
    }

    #[test]
    fn replays_single_edits_and_fused_refusals_and_checks_context() {
        let edits = [CodeEdit {
            old: vec![0; 4],
            new: vec![1; 4],
            places: 1,
        }];
        let mut data = HEADER.to_vec();
        data.extend(VERSION.to_le_bytes());
        assert!(parse(&data).unwrap().is_empty());
        for (sequence, kind) in [
            Kind::Single(Context {
                edits: &edits,
                full: true,
                denoise: true,
                ..Default::default()
            }),
            Kind::Fused(FusedGeom::Conservative {
                culled: Culled::Back,
                ccw: true,
                layers: 2,
            }),
        ]
        .into_iter()
        .enumerate()
        {
            let req = Request {
                first: b"invalid input",
                options: Options {
                    ray_queries: true,
                    ..Default::default()
                },
                kind,
            };
            let attempt = Attempt {
                sequence: sequence as u64,
                worker: 0,
                start_ns: 0,
                elapsed_ns: 0,
                native: false,
                digest: [0; 32],
            };
            data.extend(attempt.encode(req).unwrap());
        }
        let jobs = parse(&data).unwrap();
        let mut restored = Vec::new();
        let single = jobs[0].request(&mut restored).unwrap();
        assert!(matches!(single.kind, Kind::Single(c) if c.full && c.edits[0].new == edits[0].new));
        assert!(single.options.ray_queries);
        assert!(single.compile().is_err());
        let fused = jobs[1].request(&mut restored).unwrap();
        assert!(matches!(
            fused.kind,
            Kind::Fused(FusedGeom::Conservative { layers: 2, .. })
        ));
        assert!(fused.compile().is_err());
        let context_offset = HEADER.len() + 8 + 4 * 8 + 1 + 32 + 4;
        data[context_offset] ^= 1;
        assert!(parse(&data).is_none());
    }
}
