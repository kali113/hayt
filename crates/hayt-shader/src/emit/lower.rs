//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Module, Term, V, pred};
use super::container::SigElement;
use super::shader::{
    Shader, VIEW_GAP_BITS, VIEW_GAP_SHIFT, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS, VIEW_STRIDES,
    flags,
};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Attribute, Barycentric, Elsewhere, Export, Input, Interp, Io, Target};
use crate::ir::{Block, EXEC, Exit, Inst, Phi, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source, USER_DATA};
use crate::structure::{Atom, Bool, LaneExit, Map, Set, Structured};

pub(super) mod barriers;
mod class_range;
mod atomics;
mod buffer;
mod bvh;
mod code_table;
mod cube;
mod cube_array;
pub use cube_array::reads_cube_array;
mod pages;
mod exchange;
mod f16_lean;
mod f64_cvt;
mod f64_sum;
mod fast_math;
mod halves;
mod host16;
mod native16;
mod known;
pub(crate) mod lds_order;
pub(crate) mod lds_rounds;
pub(crate) mod lds_waits;
mod loops;
mod mac;
mod mesh;
pub(crate) use mesh::pull_prep_program;
#[cfg(test)]
pub(crate) use mesh::{PULL_CLAIM_BYTES, pull_prep, pull_refused, pull_vertex};
pub use mesh::{
    PULL_CROWDED_AT, PULL_CURSOR_AT, PULL_DISPATCH_AT, PULL_DRAW_AT, PULL_OVERFLOWS_AT, PULL_PREP_CONSTANTS, PULL_RECORD_BYTES, PULL_RECORDS_AT,
};
mod mesh_run;
pub(crate) use mesh_run::run_sum_program;
#[cfg(test)]
pub(crate) use mesh_run::{run_draw, run_sum};
pub use mesh_run::{RUN_DIRECT, RUN_FIRST, RUN_GROUPS, RUN_GROUPS_MOST, RUN_MOST, RUN_SOURCE, RUN_SUM_CONSTANTS, RUN_USER};
mod nested_image;
mod quad_swap;
mod thread_counts;
mod together;
pub(crate) mod uav_order;
mod wide;
mod memory;
mod smem;
mod handles;
mod ds;
mod sop;
mod valu;
mod valu16;
mod image;
mod interp;
pub(crate) mod lane_slots;
mod export;
mod cfg;
#[cfg(test)]
use interp::barycentric_signature;
#[cfg(test)]
use smem::code_table_start;
pub(crate) use mesh::{KeptOutputs, idle_clip, plan_merge};
pub(crate) use halves::Local as HalvesLocal;
pub(super) use halves::reads_destination;
pub(crate) use mac::Mac;
pub(crate) use exchange::wanted as exchanges_wanted;
pub(crate) use together::group_values;
#[cfg(test)]
pub(crate) use f64_sum::count_f64_high;
#[cfg(test)]
pub(crate) use mac::early_depth as early_depth_rule;
pub(crate) use mac::take_uav_size_queries;
#[cfg(test)]
pub(crate) use quad_swap::{QuadForm, quad_form, swizzle_pattern};
pub(crate) use code_table::take_code_table_loads;
pub(crate) use together::together_blocks;
pub(crate) use uav_order::{set_halves_order, set_meeting_places, take_halves_order, take_meeting_places};
#[cfg(test)]
use barriers::split_wave_barriers;
use barriers::{in_step_with, split_wave_barriers_in, split_wave_barriers_with};
use mesh::prune_signature;

type Why = &'static str;

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

#[cfg(test)]
pub(crate) struct TypedBufferCalls {
    /// Blocks with `bufferLoad.f32` and `bufferLoad.i32` calls.
    pub loads: [Vec<usize>; 2],
    /// Blocks with `bufferStore.f32` and `bufferStore.i32` calls.
    pub stores: [Vec<usize>; 2],
}

/// What the DXIL of a program holds, counted before it is written out.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shape {
    pub blocks: usize,
    pub instructions: usize,
    pub branches: usize,
    /// The blocks of the `atomicBinOp` calls (0 is the entry).
    pub atomics: Vec<usize>,
    /// `rawBufferLoad` calls.
    pub loads: usize,
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub root_srv_bytes: Vec<(u8, u32)>,
    /// Reads title memory at computed addresses (the page table).
    pub memory: bool,
    /// Writes there (the written-pages bitmap).
    pub memory_writes: bool,
    /// Reads buffer views' addresses or texture views' sizes from
    /// descriptors (the view addresses).
    pub view_addresses: bool,
    /// Takes descriptors from the resource heap itself (root type 5, not
    /// a table), and whether as unordered access views.
    pub heap: bool,
    pub heap_writes: bool,
    /// `emit::HostShader::reach`.
    pub reach: super::Reach,
    /// Marks the pages it writes through buffer views (`emit`, "Write
    /// marks"), or reads, or takes 64-bit atomics' locks: binds the bitmap.
    pub view_marks: bool,
    /// True if lowering emitted a native 64-bit typed texture atomic
    /// (`air_direct` + `native_atomics`).
    pub used_native_tex_atomic64: bool,
    /// True if lowering emitted a TBDR raster-order-group 64-bit typed texture
    /// atomic (`air_direct` + `hair_order` + `!native_atomics`).
    pub used_hair_order: bool,
    /// Mac (prep115): the read marks left to the host
    /// (`HostShader::host_reads`).
    pub host_reads: Vec<Vec<u32>>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Heap handles written.
    #[cfg(test)]
    pub heap_handles: u32,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Whether it declares rasterizer-ordered views.
    #[cfg(all(test, windows))]
    pub rovs: bool,
    /// Whether it forces the early depth-stencil test (`mac`).
    #[cfg(test)]
    pub early_depth: bool,
    /// Written helper-lane tests, texel loads and 32-bit exchanges (`mac`,
    /// "Lock writers").
    #[cfg(test)]
    pub lock_calls: [usize; 3],
    /// Written f32-to-f16 conversions and f32 multiply-adds (`host16`).
    #[cfg(test)]
    pub f16_calls: [usize; 2],
    /// Written quad reads and quad swaps (`quad_swap`).
    #[cfg(test)]
    pub quad_calls: [usize; 2],
    /// Written `waveActiveOp.i32` and `waveReadLaneAt.i32` calls.
    #[cfg(test)]
    pub wave_reduce_calls: [usize; 2],
    /// Written block indices of `dx.op.waveActiveBallot` calls.
    #[cfg(test)]
    pub wave_ballot_blocks: Vec<usize>,
    /// Written typed-buffer calls, for structural tests of the dynamic path.
    #[cfg(test)]
    pub typed_buffer_calls: TypedBufferCalls,
    /// Written size queries (`getDimensions`) and integer subtractions: a
    /// typed size query with `Options::typed_gap` takes the view's gap off.
    #[cfg(test)]
    pub size_queries: [usize; 2],
    /// Whether cross-threadgroup device synchronization was detected.
    #[cfg(test)]
    pub device_sync: bool,
    /// Mode arguments of written `dx.op.barrier` calls.
    #[cfg(test)]
    pub barrier_modes: Vec<Option<i64>>,
    /// What the written module holds, for structural tests.
    #[cfg(test)]
    pub shape: Shape,
    /// Barriers added for narrow host waves ([`split_wave_barriers`]).
    #[cfg(test)]
    pub split_barriers: usize,
    /// Group barriers written, of every kind.
    #[cfg(test)]
    pub barriers: usize,
    /// The written barriers, buffer atomics and raw buffer loads, block by block: the block,
    /// the function's name, and its first argument where that is a constant (a barrier's
    /// mode).
    #[cfg(test)]
    pub order: Vec<(usize, String, Option<i64>)>,
    /// Exchanges across the halves (`exchange`), and those of them that
    /// hand over lane values.
    #[cfg(test)]
    pub exchanges: u32,
    #[cfg(test)]
    pub lane_exchanges: u32,
    /// Whether the Mac port's hand-over across the halves was made
    /// (`halves`, [`Lower::exchange_halves`]).
    #[cfg(test)]
    pub port_exchange: bool,
    /// The `WaveSize` the program declares.
    #[cfg(test)]
    pub wave_size: Option<u32>,
    /// Whether the module declares `dx.op.waveGetLaneIndex`.
    #[cfg(test)]
    pub uses_lane_index: bool,
    /// Whether the module contains the 32-lane half mask (`!31`).
    #[cfg(test)]
    pub has_half_wave_mask: bool,
    /// The first dword of each written raw buffer store where the
    /// translation made it from constants alone
    /// ([`Module::constant_call_args`](super::bitcode::Module)).
    #[cfg(test)]
    pub stored_constants: Vec<Option<u32>>,
    /// The operation and the value of each written 32-bit atomic, likewise.
    #[cfg(test)]
    pub atomic_constants: Vec<(Option<u32>, Option<u32>)>,
    /// Whether the module sets DXIL `ForceEarlyDepthStencil`.
    #[cfg(test)]
    pub early_depth_stencil: bool,
    /// Blocks of the written raw buffer loads, and of those that read the
    /// title-memory page table, one entry per load.
    #[cfg(test)]
    pub raw_loads: [Vec<usize>; 2],
    /// f16 widenings written in a block only one arm of a branch reaches
    /// (`Mac::bvh_branch` 2: the box16 bounds).
    #[cfg(test)]
    pub guarded_half_decodes: usize,
    /// Mac: the written raw buffer loads' offset (where a constant) and
    /// mask of the dwords each reads.
    #[cfg(test)]
    pub read_only_textures: bool,
    #[cfg(test)]
    pub raw_load_args: Vec<(Option<u32>, Option<u32>)>,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
    /// Writes through buffer views mark their pages (`emit`, "Write marks").
    pub view_marks: bool,
    /// 64-bit image atomics run under per-texel locks (`emit`, "Atomic
    /// locks").
    pub atomic_locks: bool,
    /// With `atomic_locks`, the lanes first try their locks in rounds
    /// ([`Options::atomic_lock_rounds`](super::Options)).
    pub atomic_lock_rounds: bool,
    /// With `atomic_lock_rounds`, a glc-clear 64-bit `umax` first reduces
    /// each texel's lanes of a wave to their maximum key
    /// ([`Options::atomic_umax`](super::Options)).
    pub atomic_umax: bool,
    /// Compute-stage biased samples run as gradient samples scaled by
    /// `2^bias` ([`Options::bias_as_gradients`](super::Options)).
    pub bias_as_gradients: bool,
    /// The host's waves have at most 32 lanes (`emit::Options::host_wave32`).
    pub host_wave32: bool,
    /// See [`Options::narrow_waves`](super::Options).
    pub narrow_waves: bool,
    /// What a program in halves does across them in place of a refusal
    /// ([`Options::halves_local`](super::Options)).
    pub halves_local: HalvesLocal,
    /// The Mac line's settings (`mac`).
    pub mac: Mac,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Vec<(Value, Why)>),
    Fail(ShaderError),
}

#[cfg(test)]
thread_local! {
    /// Tests: [`lower_pruned`] makes a fresh [`exchange::Kept`] for each
    /// retry, as each did before they were kept.
    pub(crate) static FRESH_KEPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test the same joins one full attempt at a time.
    pub(crate) static SINGLE_RETRY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: the retries [`lower_pruned`] made on this thread.
    pub(crate) static RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Tests (mac, the marks census): the read marks this thread's
    /// translations wrote, by what their heap index is made of
    /// ([`super::bitcode::MadeOf`], in its order), then the write marks,
    /// then the read marks left out as set already in the same block, then
    /// those left to the host (both with host read marks). Counted per
    /// lowering attempt;
    /// [`take_mark_sites`] clears them.
    pub(crate) static MARK_SITES: std::cell::Cell<[u32; 7]> = const { std::cell::Cell::new([0; 7]) };
    /// Tests (mac, the marks census with `MARKS_CENSUS_SHOW`): indices of
    /// other kinds shown so far on this thread.
    pub(crate) static MARK_SHOWN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Tests (mac): [`MARK_SITES`] since the last call, cleared.
#[cfg(test)]
pub(crate) fn take_mark_sites() -> [u32; 7] {
    MARK_SITES.with(|m| m.replace([0; 7]))
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    lower_with(parts, None, None)
}

pub(crate) fn lower_with(
    parts: &Parts,
    keep: Option<&KeptOutputs>,
    lockstep: Option<&super::lockstep::Plan>,
) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::new();
    // What every retry would work out again from the program alone.
    let kept = exchange::Kept::default();
    loop {
        // Tests: a fresh one for each retry, as before it was kept.
        #[cfg(test)]
        let fresh = FRESH_KEPT.get().then(exchange::Kept::default);
        #[cfg(test)]
        let kept = fresh.as_ref().unwrap_or(&kept);
        // Tests: the marks census counts the last attempt's marks.
        #[cfg(test)]
        MARK_SITES.set([0; 7]);
        match Lower::new(parts, &bad, keep, &kept, lockstep).run() {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(missing)) => {
                #[cfg(test)]
                RETRIES.set(RETRIES.get() + 1);
                for (v, why) in missing {
                    if bad.insert(v, why).is_some() {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "a phi that does not settle",
                        });
                    }
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

const TWO_PI: f32 = std::f32::consts::TAU;
/// `dx.types.ResourceProperties`' second dword for a four-component typed
/// handle: component type in byte 0 (`F32` = 9, `I32` = 4), component count in
/// byte 1. UINT and SINT views both use the signless `.i32` DXIL overload.
const TYPED_F32_PROPS: u32 = 9 | 4 << 8;
const TYPED_I32_PROPS: u32 = 4 | 4 << 8;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

/// A descriptor load's address given by root parameters alone: root
/// parameter and byte offset.
type EntryAddress = (usize, u32);

type HandleKey = (usize, Site, u8, bool, (u32, u32));

/// Whether `why` is a read across 32-lane halves that cannot be made.
fn halves_refusal(why: Why) -> bool {
    why.contains("32-lane") || why.contains("lane mask read as data")
}

struct Lower<'a> {
    s: Shader,
    /// Mac (`Options::mesh_pull`): this mesh thread's places in the scratch ring.
    pull: Option<mesh::Pull>,
    /// Mac (`Options::mesh_run`): this thread group's draw of a merged run, and the user data
    /// read of it.
    run: Option<mesh_run::RunDraw>,
    run_users: BTreeMap<u32, V>,
    /// A linked pair's plan (`mesh::plan_merge`), for the registers at the end.
    keep: Option<&'a KeptOutputs>,
    /// Group-lockstep lowering plan for single-wave loops (`emit::lockstep`).
    lockstep: Option<&'a super::lockstep::Plan>,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    /// Program analyses shared by attempts with the same lowering options.
    kept: &'a exchange::Kept,
    lane_fail: Map<Value, Why>,
    vals: Map<Value, Val>,
    floats: Map<Value, V>,
    /// Float constants and values from integers the lowering made
    /// ([`Mac::fast_math`]).
    known: fast_math::Known,
    /// Values (missing in `vals`) whose low 16 bits are known: a 16-bit
    /// result written over a value with no DXIL form keeps its high half.
    low16: Map<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: Map<(usize, Bool), V>,
    lane_bits: Map<Value, V>,
    /// IR phi location by value.
    phi_at: &'a Map<Value, Site>,
    mask_phis: Map<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    /// Phis that code reads. Left a std set: [`Lower::live_edges`] starts
    /// its walk in this set's iteration order, and few phis are read.
    read_phis: HashSet<Value>,
    /// Phis only read as what the lanes of a guarded write keep
    /// ([`Lower::write_placed`]).
    kept_phis: HashSet<Value>,
    /// Every phi consulted, including guarded writes whose old value
    /// does not count as a live read and previously filled phi inputs.
    observed_phis: Set<Value>,
    params: Map<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// Mac (`Options::ray_queries`): each ray query's handle, by the code
    /// offset of the instruction that stands for it (`lower::bvh`): the
    /// loads of its committed hit's fields read it.
    query_handles: Vec<(usize, V)>,
    /// Mac (prep115, with `Mac::host_read_marks`): the read marks written
    /// last, by heap index, and the block the code went on in after each
    /// ([`Lower::mark_view_read`]): a read of the same index while the code
    /// is still in that block needs none.
    read_marked: Vec<(V, usize)>,
    /// Handles of root SRVs and UAVs read as bounded views, by user-data
    /// dword, UAV flag and global-coherence flag ([`Lower::root_view`]).
    root_views: Map<(u32, bool, bool), V>,
    /// Each raw root SRV's farthest read, or unknown if it has a dynamic offset.
    root_srv_reads: BTreeMap<u8, Option<u32>>,
    samplers: Vec<[u32; 4]>,
    descriptors: Map<(Site, bool), &'a Source>,
    uav_image_loads: Set<(Site, u8)>,
    scalar: Map<Site, Address>,
    exports: Map<Site, &'a Export>,
    interps: Map<Site, &'a Interp>,
    /// The lists of `x.res.waterfall` as sets: they are tested for every
    /// VALU instruction, and a bindless shader has hundreds of compares.
    waterfall_compares: Set<Site>,
    waterfall_reads: Set<Value>,
    waterfall_loads: Set<Site>,
    /// The accesses of waterfall loops taken whose lanes are guarded
    /// (`resource::nested`).
    waterfall_guarded: Set<Site>,
    handles: Map<HandleKey, V>,
    /// Handles made in the entry block for descriptors at addresses the
    /// root parameters alone give (table and heap loads with no other
    /// term), by base value, byte offset, dword, offset register, sampler
    /// heap and properties ([`Lower::entry_address`]).
    entry_handles: Map<(EntryAddress, u8, bool, (u32, u32)), V>,
    /// Handles of descriptors chosen by control flow, made in their join
    /// block, by the choice (its `Debug` text), sampler heap and properties.
    join_handles: Map<(String, bool, (u32, u32)), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: Map<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    writes_tex_uavs: bool,
    /// The program synchronizes across threadgroups through device memory
    /// (globally coherent loads/stores, cache invalidations, or standalone
    /// `s_waitcnt_vscnt 0` with buffer/global atomics): UAV accesses use
    /// globally coherent handles and returning atomics carry device fences.
    device_sync: bool,
    /// [`Lowered::heap`], [`Lowered::heap_writes`].
    heap: [bool; 2],
    heap_domains: u8,
    /// Any UAV handle (root, table, or heap-direct) created by the program.
    uav_handle: bool,
    /// Pixel: `dx.op.discard` was emitted.
    has_discard: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n (in [`Lower::halves`], console
    /// lane n of the half the host wave holds).
    console_lanes: bool,
    /// A console wave64 program in host waves of 32 lanes (`halves`).
    halves: bool,
    /// Lanes of VGPRs that hold scalars, carried per thread (`lane_slots`).
    lane_slots: lane_slots::Slots,
    /// Why such a program cannot run in halves.
    halves_refused: Option<Why>,
    /// [`Lower::relabelled_flat`], once made.
    relabelled: Option<V>,
    /// Reads across the halves handed over through shared memory.
    exchange: exchange::State,
    /// In halves: per IR block, whether every lane of the group runs it
    /// together ([`in_step`]), where values can pass between the halves.
    step: &'a [bool],
    /// In halves: the group-shared dwords values pass between the halves
    /// through, once made ([`Lower::exchange_halves`]).
    half_words: Option<V>,
    /// The DXIL block the instruction being lowered starts in: every lane
    /// running its IR block runs it (no guard of the instruction's own).
    level: usize,
    /// In halves: VGPR values the same in every lane of the console wave
    /// ([`halves::lane_uniform`]), whose first lane either half reads.
    alike: HashSet<Value>,
    /// Pixel: an ordered section (POPS), whose UAVs the host makes
    /// rasterizer-ordered views.
    pops: bool,
    /// The program uses title memory (addresses it computes, the BVH
    /// instruction, root parameters through the user-data pointer): its root
    /// SRVs and UAVs are read there too ([`Lower::raw_view`]).
    root_memory: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: Set<usize>,
    /// Group barriers before these instructions (index = length: at the
    /// block's end), for a one-wave group split across host waves
    /// ([`split_wave_barriers`]).
    split_barriers: Set<(usize, usize)>,
    /// Those fence buffers and textures too: they order UAV accesses ([`uav_order`]).
    split_fenced: bool,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword ([`packed_half`]).
    half_outputs: HashMap<u8, bool>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: Map<Value, (V, V)>,
    /// Single-half host-wave ballots for `EXEC` masks in `self.halves` (used by
    /// intra-half cross-lane ops `dpp`, `ds_swizzle_b32`, `ds_bpermute_b32`,
    /// `v_permlanex16_b32` so ballots run in `EXEC`'s defining block, never
    /// inside a structurised branch).
    half_ballots: Map<Value, V>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: Set<Value>,
    /// Instruction definitions only. Phi definitions are in `phi_at`.
    inst_at: &'a Map<Value, Site>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: Set<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// The null pair's view in the page table ([`Lower::memory_null`]).
    memory_null: Option<V>,
    /// Reads that cross a page (`pages`).
    pages: pages::Pages,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Compute: by block, the headers of the loops its branch can leave, and whether by `taken`, for loops with an
    /// unconditional back edge. Past [`LOOP_LIMIT`] they are left there: a lane that ended would leave the rest of
    /// its group at the next group barrier for good.
    loop_exits: HashMap<usize, Vec<(usize, bool)>>,
    /// The 16/64-bit round mode (MODE bits 3:2) each block starts with, and
    /// the one in force at the instruction being lowered (see [`round16`]).
    round16: Vec<Option<u8>>,
    mode16: Option<u8>,
}

/// The 16/64-bit round mode (MODE bits 3:2: 0 nearest even, 3 toward zero)
/// after `inst`, from `mode` before it (`None`: not known).
fn round16_after(inst: &Inst, mode: Option<u8>) -> Option<u8> {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => Some((imm >> 2 & 3) as u8),
        (
            "s_setreg_imm32_b32" | "s_setreg_b32",
            Fields::Sop {
                src, imm: Some(h), ..
            },
        ) => {
            let (id, off, size) = (h & 0x3F, h >> 6 & 0x1F, (h >> 11 & 0x1F) + 1);
            if id != 1 || off >= 4 || off + size <= 2 {
                return mode;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => {
                    Some((x >> (2 - off) & 3) as u8)
                }
                _ => None,
            }
        }
        _ => mode,
    }
}

/// The 16/64-bit round mode each block starts with: nearest even at the
/// program's start, then as the MODE writes on the way set it; `None` where
/// paths that set it differently join (or a write is not a constant).
fn round16(p: &crate::ir::Program) -> Vec<Option<u8>> {
    // None: not reached yet; Some(m): the mode (m None: not known).
    let mut entry: Vec<Option<Option<u8>>> = vec![None; p.blocks.len()];
    entry[0] = Some(Some(0));
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let mut changed = false;
        for &b in &order {
            let Some(mut m) = entry[b] else { continue };
            for inst in &p.blocks[b].insts {
                m = round16_after(inst, m);
            }
            for s in p.blocks[b].exit.successors() {
                let new = match entry[s] {
                    None => Some(m),
                    Some(old) if old == m => continue,
                    Some(_) => Some(None),
                };
                if entry[s] != new {
                    entry[s] = new;
                    changed = true;
                }
            }
        }
        if !changed {
            return entry.into_iter().map(Option::flatten).collect();
        }
    }
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards). The limit is also what such a loop
/// costs: a dispatch lasts as long as its slowest lane, and one lane's 2^20
/// passes took 60 to 195 ms on an Apple M5 GPU, where 2^14 take 1 to 3 ms.
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 14;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
/// A page table lookup ([`Lower::memory`]).
struct MemoryEntry {
    handle: V,
    offset: V,
    /// Block × 4096 + page in the block.
    entry: V,
    block: V,
    /// The level-1 index: address bits 28-39.
    l1: V,
    /// No host copy holds the page.
    miss: V,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared. Only a mask's bit
    /// count is taken, over the host's wave (the console compiler's test of
    /// a value for uniformity, `WaveActiveAllEqual`): lane numbers stay the
    /// console's, so the first lane and the count below a lane are refused.
    None,
}

/// What a value holding a lane mask read as a number stops with.
const LANE_MASK: Why = "a lane mask read as data";
/// And the SCC such an operation writes ("some lane is set"): the wave's
/// one bit, which a lane that left the wave's path does not have. Branches
/// on it go by the lane's own bit and a select after the lane loop it
/// closed takes it as clear (`structure`); any other read stops with this.
const MASK_FLAG: Why = "the flag of a lane-mask operation read as data";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        // A pair may hold a number in its low word and a lane mask in its
        // high word (the low word of a compare's result overwritten), so
        // each word it reads is looked at.
        Operand::Scalar { code, dwords } if code != NULL => (0..dwords)
            .filter_map(|d| code.checked_add(d))
            .any(|r| i.read(Reg::S(r)).is_some_and(is_mask)),
        _ => false,
    })
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first element is in row `a` comes from, when the console packs
/// 16-bit values two per dword: a row and channel of `elements`, none for
/// padding. The console fills its parameters with the 16-bit elements taken
/// by first channel, then row: each takes whole dwords of the first
/// parameter with room for it (four dwords each), its channels in order.
fn packed_half(elements: &[SigElement], a: u8, h: u8) -> Option<(u8, u8)> {
    let mut halves: Vec<&SigElement> = elements
        .iter()
        .filter(|e| e.half && e.kind == 0 && e.row.is_some())
        .collect();
    halves.sort_by_key(|e| (e.col, e.row));
    // (first element's row, (row, channel) per half)
    type Param = (Option<u32>, Vec<Option<(u8, u8)>>);
    let mut params: Vec<Param> = Vec::new();
    for e in halves {
        let need = usize::from(e.cols.div_ceil(2) * 2);
        let i = match params.iter().position(|p| p.1.len() + need <= 8) {
            Some(i) => i,
            None => {
                params.push((e.row, Vec::new()));
                params.len() - 1
            }
        };
        let row = u8::try_from(e.row?).ok()?;
        let slots = &mut params[i].1;
        slots.extend((0..e.cols).map(|c| Some((row, e.col + c))));
        slots.resize(slots.len().next_multiple_of(2), None);
    }
    // Two parameters starting in one row would leave the half ambiguous.
    let mut found = params.iter().filter(|p| p.0 == Some(u32::from(a)));
    match (found.next(), found.next()) {
        (Some(p), None) => p.1.get(usize::from(h)).copied().flatten(),
        _ => None,
    }
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]),
/// by row: whether two per dword.
fn half_outputs(io: &StageIo) -> HashMap<u8, bool> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    entries
        .iter()
        .filter(|o| o.param & 0x80 == 0 && o.fp16)
        .map(|o| (o.row, o.pack2))
        .collect()
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// The scalar instruction defining an SSA value in this block and its operands.
fn scalar_def<'a, const N: usize>(
    block: &'a Block,
    value: Value,
    op: &str,
) -> Option<(&'a Inst, [Operand; N])> {
    let inst = block
        .insts
        .iter()
        .find(|i| i.writes.iter().any(|w| w.1 == value))?;
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    (inst.name() == op).then_some((inst, src.as_slice().try_into().ok()?))
}

fn sgpr_operand(inst: &Inst, operand: Operand) -> Option<Value> {
    match operand {
        Operand::Scalar {
            code: code @ 0..=101,
            dwords: 1,
        } => inst.read(Reg::S(code)),
        _ => None,
    }
}

fn scalar_constant(operand: Operand) -> Option<u32> {
    match operand {
        Operand::Const(code) => crate::resource::inline(code),
        Operand::Literal(value) => Some(value),
        _ => None,
    }
}

impl<'a> Lower<'a> {
    fn new(
        x: &'a Parts<'a>,
        bad: &'a HashMap<Value, Why>,
        keep: Option<&'a KeptOutputs>,
        kept: &'a exchange::Kept,
        lockstep: Option<&'a super::lockstep::Plan>,
    ) -> Self {
        let p = x.p;
        // Both indices describe the input SSA, including values that a
        // later attempt may have to treat as missing.
        let (phi_at, inst_at) = kept.definitions.get_or_init(|| {
            let mut phis = Map::default();
            let mut insts = Map::default();
            for (b, block) in p.blocks.iter().enumerate() {
                for (i, phi) in block.phis.iter().enumerate() {
                    phis.insert(phi.value, (b, i));
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    for &(_, v) in &inst.writes {
                        insts.insert(v, (b, i));
                    }
                }
            }
            (phis, insts)
        });
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        if x.mac.dxil_fast_math {
            // LLVM 3.7 FastMathMap: UnsafeAlgebra (0x1) | NoSignedZeros (0x8) | AllowReciprocal (0x10).
            // Leaves NoNaNs/NoInfs off so explicit NaN/Inf guards remain intact.
            s.m.fast_math_flags = 0x19;
        }
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        if let Some(keep) = keep {
            if x.native.stage == HwStage::Ps {
                prune_signature(&mut s.inputs, keep);
                mesh::merge_rows(&mut s.inputs, keep);
                mesh::soft_clip_inputs(&mut s.inputs, keep);
            } else if x.native.stage == HwStage::Ms {
                prune_signature(&mut s.outputs, keep);
                mesh::merge_rows(&mut s.outputs, keep);
            }
        }
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let mut writes_uavs = insts().any(|i| {
            matches!(
                i.fields,
                Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
            ) && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let writes_tex_uavs = Lower::has_tex_uav_writes(p);
        let device_sync = barriers::needs_device_sync(p, writes_uavs);
        let root_memory = x.res.scalar.iter().any(|s| matches!(s.1.param, MEMORY | USER_DATA))
            || insts().any(|i| i.name().starts_with("image_bvh"))
            || x.res.scalar.iter().any(|s| x.mac.root_as_memory(&x.native.layout, s.1.param));
        let mut console_lanes = false;
        let (mut halves, mut halves_refused) = (false, None);
        let mut split_barriers = Set::default();
        let mut split_fenced = false;
        let uniform = || kept.uniform.get_or_init(|| halves::lane_uniform_with(x, lockstep));
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            let wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            // Exclude pure SGPR spill/restore `v_writelane_b32` (constant lane,
            // only read by `v_readlane_b32` in `st.restored` or another spill-only
            // `v_writelane_b32`/phi) and `v_readlane_b32` in `st.restored` from
            // forcing `console_lanes` / `halves`.
            let spill_only_writelanes = {
                let mut non_spill: HashSet<Value> = HashSet::new();
                for block in &p.blocks {
                    for inst in &block.insts {
                        let is_restored_read = inst.name() == "v_readlane_b32"
                            && inst
                                .writes
                                .first()
                                .is_some_and(|w| x.st.restored.contains_key(&w.1));
                        let is_const_writelane = inst.name() == "v_writelane_b32"
                            && matches!(&inst.fields, Fields::Valu(v)
                                if v.src.get(1).and_then(|&l| crate::resource::lane_of(l)).is_some());
                        if is_restored_read || is_const_writelane {
                            continue;
                        }
                        for &(r, val) in &inst.reads {
                            if matches!(r, Reg::V(_)) {
                                non_spill.insert(val);
                            }
                        }
                    }
                }
                loop {
                    let before = non_spill.len();
                    for block in &p.blocks {
                        for phi in &block.phis {
                            if matches!(phi.reg, Reg::V(_)) && non_spill.contains(&phi.value) {
                                non_spill.extend(phi.args.iter().copied());
                            }
                        }
                        for inst in &block.insts {
                            if inst.name() == "v_writelane_b32"
                                && inst
                                    .writes
                                    .iter()
                                    .any(|&(r, w)| matches!(r, Reg::V(_)) && non_spill.contains(&w))
                            {
                                for &(r, val) in &inst.reads {
                                    if matches!(r, Reg::V(_)) {
                                        non_spill.insert(val);
                                    }
                                }
                            }
                        }
                    }
                    if non_spill.len() == before {
                        break;
                    }
                }
                let mut spill = HashSet::new();
                for block in &p.blocks {
                    for inst in &block.insts {
                        if inst.name() == "v_writelane_b32"
                            && matches!(&inst.fields, Fields::Valu(v)
                                if v.src.get(1).and_then(|&l| crate::resource::lane_of(l)).is_some())
                            && inst
                                .writes
                                .iter()
                                .filter(|&&(r, _)| matches!(r, Reg::V(_)))
                                .all(|&(_, w)| !non_spill.contains(&w))
                        {
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::V(_)) {
                                    spill.insert(w);
                                }
                            }
                        }
                    }
                }
                spill
            };
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || match n {
                        "v_readlane_b32" => !i
                            .writes
                            .first()
                            .is_some_and(|w| x.st.restored.contains_key(&w.1)),
                        "v_writelane_b32" => !i
                            .writes
                            .iter()
                            .filter(|&&(r, _)| matches!(r, Reg::V(_)))
                            .all(|&(_, w)| spill_only_writelanes.contains(&w)),
                        "v_permlanex16_b32" => true,
                        _ => false,
                    }
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || {
                // Masks held as numbers or constant lane sets: the lane
                // tests its own bit by its console lane.
                let whens = x.st.exits.iter().filter_map(|e| match *e {
                    LaneExit::Branch { when, .. } => Some(when),
                    _ => None,
                });
                let mut all: Vec<Bool> =
                    x.st.guards
                        .iter()
                        .flatten()
                        .flatten()
                        .copied()
                        .chain(whens)
                        .collect();
                all.sort_unstable();
                all.dedup();
                all.into_iter().any(|g| {
                    x.st.bools
                        .support(g)
                        .iter()
                        .any(|a| matches!(a, Atom::Opaque(_) | Atom::Constant(_)))
                })
            } || (x.native.wave64
                && group > 32
                && insts().any(|i| {
                    i.name() == "v_readfirstlane_b32"
                        && !i
                            .writes
                            .first()
                            .is_some_and(|w| x.res.waterfall.reads.contains(&w.1))
                        && matches!(
                            &i.fields,
                            Fields::Valu(v)
                                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                                    if !i.read(Reg::V(reg)).is_some_and(|val| {
                                        uniform().contains(&val)
                                    }))
                        )
                }));
            let one_wave = group <= wave;
            // The console's one wave is several host waves: LDS no longer
            // passes between its lanes without a barrier.
            let mut synced = lockstep.is_some_and(|l| l.syncs_lds);
            if !synced && x.narrow_waves && one_wave && group > 32 && s.lds_dwords > 0 {
                // shortcut: a read in divergent code of what divergent code
                // wrote gets no barrier (none could be placed there); the
                // program then runs as before.
                if let Some(b) = split_wave_barriers_with(p, x.st, lockstep) {
                    split_barriers = b;
                    synced = true;
                }
            }
            // Mac: a finer order where that gives up (`lds_order`).
            let mut unordered = None;
            if !synced {
                match lds_order::wanted(x, group, s.lds_dwords) {
                    Some(Ok(b)) => (split_barriers, synced) = (b, true),
                    Some(Err(why)) => unordered = Some(why),
                    None => {}
                }
            }
            // Mac: across loop rounds, past lanes that leave (`lds_rounds`).
            if !synced && let Some(b) = lds_rounds::wanted_with(x, group, s.lds_dwords, lockstep) {
                (split_barriers, synced, unordered) = (b, true, None);
            }
            split_barriers = lds_waits::fewer(x, lockstep, split_barriers);
            if let Some(plan) = lockstep {
                split_barriers.extend(plan.barriers.iter().copied());
            }
            // A host whose waves are narrower than WaveSize(64) does not run
            // the dispatch (D3DMetal: nothing written): ask for the console's
            // width only where wave operations need it, or LDS is not synced.
            // On a host of 32-lane waves that width is two halves, which
            // refuse LDS only where no barriers sync it.
            let fits = x.narrow_waves && (synced || group <= 32);
            let needs_wave =
                console_lanes || one_wave && s.lds_dwords > 0 && !fits || lockstep.is_some();
            halves = Self::halves_wanted(x, needs_wave);
            if halves && !synced {
                halves_refused =
                    Self::halves_lds(x, group, s.lds_dwords).map(|w| unordered.unwrap_or(w));
            }
            if needs_wave {
                s.wave_size = Some(if halves { 32 } else { wave });
            }
            // Mac: UAV accesses that lean on the console wave's lockstep
            // across 32-lane host waves (`uav_order`),
            // counted for the log, ordered with `halves_order`.
            let order = kept.order.get_or_init(|| {
                uav_order::applies(x)
                    .then(|| uav_order::analyze_with(p, x.st, x.native, x.res, &split_barriers, lockstep))
                    .flatten()
            });
            uav_order::note(order.as_ref());
            // Ordered with group barriers that fence UAVs too (title memory
            // stores do not count for `writes_uavs` above).
            if x.mac.halves_order
                && let Some(order) = order
                && !order.barriers.is_empty()
            {
                split_barriers.extend(order.barriers.iter().copied());
                writes_uavs = true;
                // (`writes_uavs` is about the title's own barriers: with a fence of group
                // memory alone the halves meet, and a load can still miss the other's store.)
                split_fenced = true;
            }
            // Mac: the halves also meet before some lanes go on alone, and every such
            // meeting fences buffers. (No halves, no meeting: a host wave runs the group
            // as the console does.)
            if x.mac.fenced_counts && !split_barriers.is_empty() {
                split_barriers.extend(barriers::before_lone_writes(p, x.st));
                split_fenced = true;
            }
            // Mac: and at a console wave's lone waits for its stores, which
            // its lowering (a fence) does not make the other half keep.
            if uav_order::applies(x) {
                let waits = uav_order::store_waits(p, x.st, x.native, x.res, &split_barriers, lockstep);
                split_fenced |= !waits.is_empty();
                split_barriers.extend(waits);
            }
            // Mac: and where a listed program's code relies on the console
            // wave having read what some of its lanes then replace.
            // (How many places got it is told: an offset that is none
            // must not go unseen.)
            if x.mac.meet_before != 0 {
                let listed = if uav_order::applies(x) {
                    barriers::at_offset(p, x.st, x.mac.meet_before as usize, &split_barriers, lockstep)
                } else {
                    Set::default()
                };
                set_meeting_places(Some(listed.len() as u32));
                split_fenced |= !listed.is_empty();
                split_barriers.extend(listed);
            }
        }
        let mut no_barrier = Set::default();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            if let Some(keep) = keep {
                prune_signature(&mut s.prims, keep);
            }
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            let mut max_vertices = ms.max_vertices;
            let mut max_primitives = ms.max_primitives;
            let declared =
                super::MeshOutputs::of(&s.outputs, &s.prims, max_vertices, max_primitives);
            if declared.bytes() > super::METAL_MESH_OUTPUT_BYTES {
                max_vertices = max_vertices.min(ms.threads);
                max_primitives = max_primitives.min(ms.threads);
            }
            s.mesh = Some(super::shader::Mesh {
                max_vertices,
                max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        Lower {
            s,
            keep,
            lockstep,
            x,
            bad,
            kept,
            lane_fail: Map::default(),
            vals: Map::default(),
            floats: Map::default(),
            known: Default::default(),
            low16: Map::default(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: Map::default(),
            lane_bits: Map::default(),
            phi_at,
            mask_phis: Map::default(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            kept_phis: HashSet::new(),
            observed_phis: Set::default(),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            read_marked: Vec::new(),
            user_reads: BTreeMap::new(),
            query_handles: Vec::new(),
            root_views: Map::default(),
            root_srv_reads: BTreeMap::new(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            uav_image_loads: barriers::uav_image_loads(p, &x.res.descriptors),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: x.io.interps.iter().map(|(s, i)| (*s, i)).collect(),
            waterfall_compares: x.res.waterfall.compares.iter().copied().collect(),
            waterfall_reads: x.res.waterfall.reads.iter().copied().collect(),
            waterfall_loads: x.res.waterfall.loads.iter().copied().collect(),
            waterfall_guarded: x.res.waterfall.guarded.iter().copied().collect(),
            handles: Map::default(),
            entry_handles: Map::default(),
            join_handles: Map::default(),
            edges: Map::default(),
            lane_slots: Default::default(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            writes_tex_uavs,
            device_sync,
            heap: [false; 2],
            heap_domains: 0,
            uav_handle: false,
            has_discard: false,
            src0: None,
            console_lanes,
            halves,
            halves_refused,
            relabelled: None,
            exchange: Default::default(),
            step: if halves {
                kept.steps.get_or_init(|| in_step_with(p, x.st, lockstep))
            } else {
                &[]
            },
            half_words: None,
            level: 0,
            alike: if halves {
                uniform().clone()
            } else if x.mac.uniform_first {
                halves::lane_uniform_with(x, None)
            } else {
                HashSet::new()
            },
            pops: matches!(x.native.io, StageIo::Ps { db_shader_control, .. }
                if db_shader_control & 1 << 16 != 0),
            root_memory,
            flat: None,
            pull: None,
            run: None,
            run_users: BTreeMap::new(),
            no_barrier,
            split_barriers,
            split_fenced,
            half_outputs: half_outputs(&x.native.io),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: Map::default(),
            half_ballots: Map::default(),
            balloting: Set::default(),
            inst_at,
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: Set::default(),
            code_table: None,
            memory_null: None,
            pages: Default::default(),
            counters: HashMap::new(),
            abort: None,
            loop_exits: HashMap::new(),
            round16: round16(p),
            mode16: Some(0),
        }
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    fn shape(&mut self, shape: super::wave::Shape) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        const ACROSS: Why = "a wave reduction over both 32-lane halves (wave64 on a 32-lane host)";
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            // Not with DXIL doubles: `lower::f64_sum`.
            Shape::ActiveF64(lo, hi, mask, high) => {
                return self.active_f64_sum(lo, hi, mask, high);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
            Shape::Half(..) if self.same_half(ACROSS).is_err() => return Err(ACROSS),
            Shape::Half(_, src, mask, ident, hi) => {
                // The high half is a console lane's: compute only.
                if self.mask_data != MaskData::Console {
                    return Err("a 16-bit wave reduction outside compute");
                }
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                let x = self.s.m.select(c, on, x, id);
                self.s.flags |= flags::WAVE_OPS;
                // shortcut: the f16 sum is taken in f32 and rounded once; the
                // console rounds each step, in its own order.
                let low = self.s.m.i32(0xFFFF);
                let h = self.s.m.bin(c, Bin::And, x, low);
                let f = self.f16_to_f32(c, h);
                let (sum, signed) = (self.s.m.i8(0), self.s.m.i8(0));
                let r = self.s.op(
                    c,
                    "waveActiveOp.f32",
                    Attr::NoUnwind,
                    self.s.t.f32,
                    119,
                    &[f, sum, signed],
                );
                let r = self.f32_to_f16(c, r);
                let r = self.s.m.bin(c, Bin::And, r, low);
                // Lane `hi` runs the section on the console even where it is
                // elsewhere on the host; there it holds the identity. In
                // halves (half-local reads) that lane of the host wave's own
                // half, in the ballot and in the read alike.
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let b = self
                    .s
                    .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
                let (word, shift, hi) = self.ballot_bit(hi);
                let word = self.s.m.extract(c, b, word);
                let (sh, one, z) = (self.s.m.i32(shift), self.s.m.i32(1), self.s.m.i32(0));
                let bit = self.s.m.bin(c, Bin::LShr, word, sh);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                let there = self.s.m.cmp(c, pred::NE, bit, z);
                let lane = self.s.m.i32(hi);
                let at = self.read_lane(x, lane);
                let top = self.s.m.select(c, there, at, id);
                let high = self.s.m.i32(0xFFFF_0000);
                let top = self.s.m.bin(c, Bin::And, top, high);
                return Ok(self.s.m.bin(c, Bin::Or, top, r));
            }
        };
        // A mesh program's lanes are numbered as the console's, its host
        // waves are not the console's: only a minimum or maximum (the loop
        // that serves each distinct value once) means the same on any wave.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        // An active reduction substitutes its identity for inactive lanes.
        // If the group fits one host wave, the absent upper half contributes
        // only identities and the host wave holds the console wave's lanes in
        // order. Otherwise the halves' results are handed over: by this
        // line's exchange where it is asked for (`exchange`, integer
        // operations), or by the Mac port's (`halves`) where that comes
        // first or nothing else answers ([`Lower::across_first`]); else the
        // reduction is refused, or with half-local reads it is the half's own.
        let exact = !self.one_host_wave() && self.exchange_halves_in(self.cur_ir);
        let across = !exact
            && self.halves
            && !self.one_host_wave()
            && self.across_first()
            && self.across_here();
        if !exact && !across && self.halves && !self.one_host_wave() {
            self.same_half(ACROSS)?;
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        };
        if exact {
            // A prefix sum also needs the lower half's total.
            let total = prefix.map(|_| {
                let (k, u) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                let t = self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                );
                if float { self.as_int(t) } else { t }
            });
            let r = if float { self.as_int(r) } else { r };
            return self
                .exchanged_reduction(op, r, total, ident)
                .ok_or("a wave reduction's operation");
        }
        let r = if across {
            // A prefix's half total: the sum of the half's lanes.
            let total = match prefix {
                None => r,
                Some(_) => {
                    let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    self.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[arg, sum, unsigned],
                    )
                }
            };
            self.reduce_across(op, r, total, prefix.is_some(), ident)?
        } else {
            r
        };
        let r = if float { self.as_int(r) } else { r };
        Ok(self.helper_reads_own_reduce(op, prefix.is_some(), x, r, on))
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        let p = self.x.p;
        self.soft_clip();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`).
        for &b in &order {
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        if self.x.native.stage == HwStage::Cs {
            self.find_loop_exits(&order);
        }
        self.cur = self.s.entry;
        self.level = self.s.entry;
        if let Some(why) = self.halves_refused {
            return Err(unsupported(0, why));
        }
        self.find_sections();
        if self.lane_slots_wanted() {
            self.lane_slots = lane_slots::plan(p, &self.x.st.restored);
        }
        self.inputs()?;
        // Mac (`Options::thread_counts`): EXEC on entry is the lanes a
        // dispatch counted in threads launches.
        if p.thread_counts {
            self.launched();
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
                self.lane_slot_phis(b, i, phi.value);
            }
            let mut i = 0;
            self.mode16 = self.round16[b];
            while i < p.blocks[b].insts.len() {
                if let Some(&lanes) = self.x.st.discards.get(&(b, i)) {
                    // A pixel's discard: the lanes stay on as helpers.
                    let at = self.cur;
                    let offset = p.blocks[b].insts[i].machine.offset;
                    let kill = self
                        .boolean(lanes, at)
                        .map_err(|w| unsupported(offset, w))?;
                    self.s
                        .op(at, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
                    self.has_discard = true;
                }
                if self.split_barriers.contains(&(b, i)) {
                    self.split_barrier();
                }
                self.level = self.cur;
                self.inst(b, i)?;
                self.mode16 = round16_after(&p.blocks[b].insts[i], self.mode16);
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.level = self.cur;
                        self.section_inst(b, j, i);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            if self.split_barriers.contains(&(b, p.blocks[b].insts.len())) {
                self.split_barrier();
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            self.tail[b] = Some(self.cur);
            self.level = self.cur;
            self.exit(b)?;
        }
        self.fill_phis()?;
        self.early_depth_flag();
        let user_data: Vec<_> = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        // With the host structures a query traces (`lower::bvh`), root SRVs to the host.
        let root_srvs = self.s.root_srvs.iter().chain(&self.s.structures).map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let root_srv_bytes = self
            .root_srv_reads
            .into_iter()
            .filter_map(|(slot, end)| end.map(|end| (slot, end)))
            .collect();
        let memory = self.s.memory.is_some();
        let memory_writes = self.s.memory_dirty.is_some();
        let view_addresses = self.s.view_addresses.is_some();
        let cmp_samplers = self.s.cmp_samplers;
        // Re-enable hardware Early-Z / TBDR HSR on opaque pixel shaders whose
        // only UAV is Hayt's own read-mark bitmap (`mark_view_read`):
        // without ForceEarlyDepthStencil, the injected UAV forces late-Z and
        // shades occluded pixels behind closer geometry.
        if self.s.pixel
            && self.s.view_writes.is_some()
            && self.s.root_uavs.is_empty()
            && self.s.memory_dirty.is_none()
            && !self.uav_handle
            && !self.pops
            && (self.s.flags & (flags::ROVS | flags::STENCIL_REF)) == 0
            && !self.has_discard
            && !self.s.outputs.iter().any(|o| matches!(o.kind, 14 | 17..=20))
        {
            self.s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        let heap_writes_tex =
            (self.heap_domains & 8) != 0 || (self.heap[1] && self.heap_domains == 0);
        self.s.m.read_only_textures = !self.writes_tex_uavs && !heap_writes_tex;
        #[cfg(test)]
        let read_only_textures = self.s.m.read_only_textures;
        #[cfg(test)]
        let raw_loads = {
            let (m, name) = (&self.s.m, "dx.op.rawBufferLoad.f32");
            let table = match self.s.memory {
                Some(h) => m.written_call_blocks_on(name, h),
                None => Vec::new(),
            };
            [m.written_call_blocks(name), table]
        };
        #[cfg(test)]
        let raw_load_args: Vec<(Option<u32>, Option<u32>)> = {
            let (m, name) = (&self.s.m, "dx.op.rawBufferLoad.f32");
            let offsets = m.constant_call_args(name, 2);
            let masks = m.int_call_args(name, 4).into_iter().map(|x| x.map(|x| x as u32));
            offsets.into_iter().zip(masks).collect()
        };
        if let Some(threads) = self.s.threads.filter(|_| self.x.mac.lds_bounds) {
            self.s.m.prove_bounds(threads);
        }
        Ok(Lowered {
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_srv_bytes,
            memory,
            memory_writes,
            view_addresses,
            heap: self.heap[0],
            heap_writes: self.heap[1],
            reach: super::Reach {
                stores: self.uav_handle || self.heap[1] || self.s.m.declares(|f| f.starts_with("atomic") || f.contains("Store")),
                textures: self.s.m.declares(|f| f.starts_with("texture") || f.starts_with("sample") || f.starts_with("calculateLOD")),
            },
            view_marks: self.s.view_writes.is_some(),
            used_native_tex_atomic64: self.s.used_native_tex_atomic64,
            used_hair_order: self.s.used_hair_order,
            host_reads: std::mem::take(&mut self.s.host_reads),
            #[cfg(test)]
            nonuniform_handles: self.s.nonuniform_handles,
            #[cfg(test)]
            heap_handles: self.s.m.written_calls("dx.op.createHandleFromHeap") as u32,
            #[cfg(test)]
            wave_ops: self.s.flags & flags::WAVE_OPS != 0,
            #[cfg(all(test, windows))]
            rovs: self.s.flags & flags::ROVS != 0,
            #[cfg(test)]
            early_depth: self.s.flags & flags::EARLY_DEPTH_STENCIL != 0,
            #[cfg(test)]
            lock_calls: [
                "dx.op.isHelperLane.i1",
                "dx.op.textureLoad.i32",
                "dx.op.atomicCompareExchange.i32",
            ]
            .map(|f| self.s.m.written_calls(f)),
            #[cfg(test)]
            f16_calls: ["dx.op.legacyF32ToF16", "dx.op.tertiary.f32"]
                .map(|f| self.s.m.written_calls(f)),
            #[cfg(test)]
            quad_calls: ["dx.op.quadReadLaneAt.i32", "dx.op.quadOp.i32"]
                .map(|f| self.s.m.written_calls(f)),
            #[cfg(test)]
            wave_reduce_calls: ["dx.op.waveActiveOp.i32", "dx.op.waveReadLaneAt.i32"]
                .map(|f| self.s.m.written_calls(f)),
            #[cfg(test)]
            wave_ballot_blocks: self.s.m.written_call_blocks("dx.op.waveActiveBallot"),
            #[cfg(test)]
            typed_buffer_calls: TypedBufferCalls {
                loads: [
                    self.s.m.written_call_blocks("dx.op.bufferLoad.f32"),
                    self.s.m.written_call_blocks("dx.op.bufferLoad.i32"),
                ],
                stores: [
                    self.s.m.written_call_blocks("dx.op.bufferStore.f32"),
                    self.s.m.written_call_blocks("dx.op.bufferStore.i32"),
                ],
            },
            #[cfg(test)]
            size_queries: [
                self.s.m.written_calls("dx.op.getDimensions"),
                self.s.m.written_bins(Bin::Sub),
            ],
            #[cfg(test)]
            device_sync: self.device_sync,
            #[cfg(test)]
            barrier_modes: self.s.m.int_call_args("dx.op.barrier", 1),
            #[cfg(test)]
            shape: {
                let (blocks, instructions, branches) = self.s.m.written_shape();
                Shape {
                    blocks,
                    instructions,
                    branches,
                    atomics: self.s.m.written_call_blocks("dx.op.atomicBinOp.i32"),
                    loads: self.s.m.written_calls("dx.op.rawBufferLoad.f32"),
                }
            },
            #[cfg(test)]
            split_barriers: self.split_barriers.len(),
            #[cfg(test)]
            barriers: self.s.m.written_calls("dx.op.barrier"),
            #[cfg(test)]
            order: self.s.m.written_order(&["dx.op.barrier", "dx.op.atomicBinOp.i32", "dx.op.rawBufferLoad.f32"], 1),
            #[cfg(test)]
            exchanges: self.exchange.made,
            #[cfg(test)]
            lane_exchanges: self.exchange.lanes,
            #[cfg(test)]
            port_exchange: self.half_words.is_some(),
            #[cfg(test)]
            wave_size: self.s.wave_size,
            #[cfg(test)]
            uses_lane_index: self.s.m.has_function("dx.op.waveGetLaneIndex"),
            #[cfg(test)]
            has_half_wave_mask: self.s.m.has_i32_const(!31),
            #[cfg(test)]
            atomic_constants: {
                let of = |arg| self.s.m.constant_call_args("dx.op.atomicBinOp.i32", arg);
                of(2).into_iter().zip(of(6)).collect()
            },
            #[cfg(test)]
            stored_constants: self
                .s
                .m
                .constant_call_args("dx.op.rawBufferStore.i32", 4),
            #[cfg(test)]
            early_depth_stencil: self.s.flags & flags::EARLY_DEPTH_STENCIL != 0,
            #[cfg(test)]
            raw_loads,
            #[cfg(test)]
            guarded_half_decodes: self.s.m.guarded_call_count("dx.op.legacyF16ToF32"),
            #[cfg(test)]
            read_only_textures,
            #[cfg(test)]
            raw_load_args,
            dxil: {
                if let Some(keep) = self.keep {
                    mesh::renumber_rows(&mut self.s.inputs, keep);
                    mesh::renumber_rows(&mut self.s.outputs, keep);
                }
                let ud_dwords = user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
                if self.pull.is_some() {
                    // Mac (`Options::mesh_pull`): the mesh program ends as a compute program, its
                    // outputs the vertex program's.
                    let outputs = std::mem::take(&mut self.s.outputs);
                    self.s.prims.clear();
                    self.s.mesh = None;
                    self.s.m.geometry_math = true;
                    let (vertex, stride) = mesh::pull_vertex_program(&outputs, self.x.mac.pull_unread, self.x.mac.air_bounds_check);
                    let compute = self.s.finish_with_air_full(ud_dwords, self.x.mac.air_direct, self.x.mac.air_bounds_check, false, None);
                    super::with_pull_part(&compute, stride, &vertex)
                } else {
                    self.s.finish_with_air_full(ud_dwords, self.x.mac.air_direct, self.x.mac.air_bounds_check, self.x.mac.dual_source, self.x.mac.fused_geom)
                }
            },
            user_data,
            samplers: self.samplers,
        })
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
            self.observed_phis.insert(v);
        }
        let found = self.vals.get(&v).copied();
        // Most values have a DXIL form, which is the answer whatever they
        // are; only one without needs to know whether it is a lane mask.
        if let Some(val @ (Val::I32(_) | Val::Bit(_))) = found {
            return Ok(val);
        }
        if self.mask_ok && (self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v)) {
            return self.mask_dword(v).map(Val::I32);
        }
        if let Some(Val::Missing(w)) = found {
            return Err(w);
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        Err("a value defined after its use")
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => Val::I32(self.user_dword(param, dword)),
            // Its address, where root views are title memory.
            RootType::Descriptor if self.root_memory => Val::I32(self.user_dword(param, dword)),
            _ => Val::Missing("a root descriptor"),
        }
    }

    /// User-data dword `dword` of root parameter `param` as the host passes
    /// it (for a root descriptor: its GPU address, low dword first).
    fn user_dword(&mut self, param: usize, dword: u32) -> V {
        let rp = self.x.native.layout[param];
        let index = u32::from(rp.user_data) + dword;
        self.user_at(UserData {
            index,
            slot: rp.slot,
            root: rp.root,
            dword,
        })
    }

    /// User-data dword `u.index`, which the host fills as `u` says, loaded
    /// in the entry block.
    fn user_at(&mut self, u: UserData) -> V {
        let index = u.index;
        self.user_reads.insert(index, u);
        self.s.user_data = self.s.user_data.max(index + 1);
        if self.mesh_run() {
            return self.run_user(index);
        }
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // Written in a loop that lanes leave one by one, and read after it:
        // not what each lane's last round wrote.
        if let Some(def) = self.def_block(lo)
            && let Some(empty) = self.left_loop(def, m)
        {
            return match empty {
                true => Ok(self.s.m.i32(0)),
                false => Err("a lane mask of a per-lane loop read after it"),
            };
        }
        if !self.x.st.active.contains(&lo) && !self.ballots.contains_key(&lo) {
            let xy = self.mask_number(lo)?;
            self.ballots.insert(lo, xy);
        }
        // A group that leaves lanes of its last wave out: a ballot has no
        // bit for them, the console's scalar operation on data does
        // (`s_xnor_b32 s0, s0, exec`), so work it out where it can be.
        if self.partial_group()
            && !self.ballots.contains_key(&lo)
            && let Ok(xy) = self.mask_number(lo)
        {
            self.ballots.insert(lo, xy);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let def = self.def_block(lo);
                let mut at = match def {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(b) if b == self.cur_ir => self.cur,
                    Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                // In halves the mask holds the other half's lanes too. A
                // group that fits one host wave has no dispatched lanes in
                // the upper half: the host ballot covers every active lane.
                // Otherwise both halves' bits are handed over, by this
                // line's exchange where it is asked for (`exchange`) or by
                // the Mac port's (`halves`) where that comes first or
                // nothing else answers ([`Lower::across_first`]); else the
                // read is refused, or with half-local reads it is the
                // half's own.
                let single_half = self.halves && self.one_host_wave();
                let exact = self.exchange_halves_in(def.unwrap_or(0));
                let across = if exact || single_half || !self.across_first() {
                    None
                } else {
                    self.across_at(def)
                };
                match across {
                    Some(there) => at = there,
                    None if !exact && !single_half => self.same_half(halves::MASK_ACROSS)?,
                    None => {}
                }
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.boolean(m, at);
                self.balloting.remove(&lo);
                let bit = bit?;
                let xy = match across {
                    Some(_) => self.ballot_across_halves(bit, at)?,
                    None if exact => self.exact_ballot(at, bit),
                    None => {
                        let i32t = self.s.t.i32;
                        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                        let r = self
                            .s
                            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                        self.s.flags |= flags::WAVE_OPS;
                        let low_word = self.s.m.extract(at, r, 0);
                        if single_half && !self.x.halves_local.reads {
                            (low_word, self.s.m.i32(0))
                        } else {
                            let high_word = self.s.m.extract(at, r, 1);
                            self.half_ballot(at, (low_word, high_word))
                        }
                    }
                };
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    /// Where mask `m` of block `def` is read outside a per-lane loop that
    /// holds `def`: whether it is empty there. It is where a lane it holds
    /// cannot leave the loop: the wave's last round then set it in none.
    fn left_loop(&self, def: usize, m: Bool) -> Option<bool> {
        let blocks = &self.x.p.blocks;
        let mut empty = None;
        for (latch, exit) in self.x.st.exits.iter().enumerate() {
            let LaneExit::Branch { when, taken, not_taken } = *exit else { continue };
            let back = |h: usize| self.block[latch].is_some() && self.rpo[h] <= self.rpo[latch];
            let (header, stays) = if back(taken) {
                (taken, true)
            } else if back(not_taken) {
                (not_taken, false)
            } else {
                continue;
            };
            let bools = &self.x.st.bools;
            if bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
                continue;
            }
            let mut inside = vec![false; blocks.len()];
            inside[header] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if !std::mem::replace(&mut inside[b], true) {
                    stack.extend(blocks[b].preds.iter().copied().filter(|&q| self.block[q].is_some()));
                }
            }
            if inside[def] && !inside[self.cur_ir] {
                let reach = self.x.st.reach[latch];
                let leaves = bools.meet(&[(m, true), (reach, true), (when, !stays)]);
                empty = Some(empty.unwrap_or(true) && !leaves);
            }
        }
        empty
    }

    /// Whether some wave of the compute group lacks lanes.
    fn partial_group(&self) -> bool {
        let StageIo::Cs(cs) = self.x.native.io else { return false };
        let wave = if self.x.native.wave64 { 64 } else { 32 };
        cs.threads.iter().product::<u32>() % wave != 0
    }

    /// Both dwords of a mask holding lanes that do not reach the block
    /// writing it (a complement, a copy made where EXEC is not known), so
    /// no ballot there gives it: with console lanes, the scalar operation
    /// that writes it applied to its operands' numbers, as the console does.
    fn mask_number(&mut self, lo: Value) -> Result<(V, V), Why> {
        const ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";
        if self.mask_data != MaskData::Console {
            return Err(ELSEWHERE);
        }
        let p = self.x.p;
        // A register the compiler reuses: a mask on one path, data on another.
        if let Some(&(b, i)) = self.phi_at.get(&lo)
            && p.blocks[b].phis[i]
                .args
                .iter()
                .any(|a| !self.x.st.masks.contains_key(a))
        {
            return Err("a register joining a lane mask and data, read as data");
        }
        let (b, _, inst) = self.def_site(lo).ok_or(ELSEWHERE)?;
        let Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            src,
            ..
        } = &inst.fields
        else {
            return Err(ELSEWHERE);
        };
        let wave64 = self.x.native.wave64;
        let width = if wave64 { "_b64" } else { "_b32" };
        let op = inst
            .name()
            .strip_prefix("s_")
            .and_then(|n| n.strip_suffix(width))
            .ok_or(ELSEWHERE)?;
        if inst.write(Reg::S(*code)) != Some(lo) || inst.write(Reg::S(EXEC)).is_some() {
            return Err(ELSEWHERE);
        }
        let at = if b == self.cur_ir {
            self.cur
        } else {
            self.tail[b].ok_or("a lane mask written after its use")?
        };
        // Dword `h` of source `k` (inline constants sign-extend).
        let word = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            let x = match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or(ELSEWHERE)?;
                    return l.i32_of(v);
                }
                Some(&Operand::Const(c)) => {
                    let x = crate::resource::inline(c).ok_or(ELSEWHERE)?;
                    match h {
                        0 => x,
                        _ if (x as i32) < 0 => u32::MAX,
                        _ => 0,
                    }
                }
                Some(&Operand::Literal(x)) if h == 0 => x,
                Some(Operand::Literal(_)) => 0,
                _ => return Err(ELSEWHERE),
            };
            Ok(l.s.m.i32(x))
        };
        let mut out = [self.s.m.i32(0); 2];
        for h in 0..1 + u8::from(wave64) {
            let a = word(self, 0, h)?;
            let ones = self.s.m.i32(u32::MAX);
            out[usize::from(h)] = match op {
                "mov" => a,
                "not" => self.s.m.bin(at, Bin::Xor, a, ones),
                "cselect" => {
                    let c = word(self, 1, h)?;
                    let scc = inst.read(Reg::Scc).ok_or(ELSEWHERE)?;
                    let cond = match self.get(scc)? {
                        Val::Bit(x) => x,
                        Val::I32(x) => {
                            let z = self.s.m.i32(0);
                            self.s.m.cmp(at, pred::NE, x, z)
                        }
                        Val::Missing(w) => return Err(w),
                    };
                    self.s.m.select(at, cond, a, c)
                }
                _ => {
                    let c = word(self, 1, h)?;
                    // (operation, complement of src1, complement of the result)
                    let (f, not_c, not_r) = match op {
                        "and" => (Bin::And, false, false),
                        "or" => (Bin::Or, false, false),
                        "xor" => (Bin::Xor, false, false),
                        "andn2" => (Bin::And, true, false),
                        "orn2" => (Bin::Or, true, false),
                        "nand" => (Bin::And, false, true),
                        "nor" => (Bin::Or, false, true),
                        "xnor" => (Bin::Xor, false, true),
                        _ => return Err(ELSEWHERE),
                    };
                    let c = if not_c {
                        self.s.m.bin(at, Bin::Xor, c, ones)
                    } else {
                        c
                    };
                    let r = self.s.m.bin(at, f, a, c);
                    if not_r {
                        self.s.m.bin(at, Bin::Xor, r, ones)
                    } else {
                        r
                    }
                }
            };
        }
        Ok((out[0], out[1]))
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            // src_scc: SCC as 0 or 1.
            Operand::Const(253) => {
                let bit = self.scc_in(inst)?;
                Ok(self.s.m.cast(self.cur, Cast::ZExt, bit, self.s.t.i32))
            }
            // `src_pops_exiting_wave_id` (see `inputs`).
            Operand::Const(239) if self.pops => Ok(self.s.m.i32(0)),
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// GFX10 puts an inline f16 constant in the low half of the operand.
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => {
                let h = [
                    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
                ][usize::from(c - 240)];
                Ok(self.s.m.i32(h))
            }
            _ => self.operand(inst, op),
        }
    }

    /// VGPR source `k` read for its low 16 bits alone, when only those are
    /// known (`low16`); the caller applies the modifiers and selects.
    fn low16_src(&self, inst: &Inst, k: usize) -> Option<V> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        match v.src.get(k) {
            Some(&Operand::Vector { reg, .. }) if v.dpp.is_none() => inst
                .read(Reg::V(reg))
                .and_then(|o| self.low16.get(&o).copied()),
            _ => None,
        }
    }

    fn as_float(&mut self, x: V) -> V {
        let f = self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32);
        self.note_float_const(x, f);
        f
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source of arithmetic, with its abs/neg modifiers. A denormal
    /// constant is read as a zero of its sign here, as the float mode reads
    /// it: the host's compiler folds with denormals kept.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        self.fsrc_as(inst, k, true)
    }

    /// [`Self::fsrc`] for a move or a class test, which see a denormal's bits.
    fn fsrc_bits(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        self.fsrc_as(inst, k, false)
    }

    fn fsrc_as(&mut self, inst: &Inst, k: usize, flush: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        let bits = self.s.m.f32_bits(f).or_else(|| self.known.consts.get(&f).copied());
        let f = match bits {
            Some(x) if flush && !self.x.mac.dxil_fast_math && x & 0x7F80_0000 == 0 && x & 0x007F_FFFF != 0 => {
                self.s.m.f32(x & 0x8000_0000)
            }
            _ => f,
        };
        Ok(self.apply_float_mods(f, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0))
    }

    /// `x`, flushed where the operand beside it is the constant `identity`.
    fn flush_beside(&mut self, beside: V, identity: u32, x: V) -> V {
        let bits = self.s.m.f32_bits(beside).or_else(|| self.known.consts.get(&beside).copied());
        if bits == Some(identity) { self.ftz(x) } else { x }
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let sel = Self::sdwa_src(inst, k);
                // A byte or word select within the low half.
                let low = matches!(sel, Some((0 | 1 | 4, _)));
                let x = match self.low16_src(inst, k).filter(|_| low) {
                    Some(x) => x,
                    None => self.operand(inst, &op)?,
                };
                Ok(match sel {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// `dx.op.atomicBinOp.i32` of the handle, operation, coordinates and
    /// value in `args`, in `block`.
    fn atomic_bin_op(&mut self, block: usize, args: &[V]) -> V {
        self.s.op(
            block,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            78,
            args,
        )
    }

    /// The f32 of the f16 in the low bits of `h` (`dx.op.legacyF16ToF32`), in
    /// `block`.
    fn f16_to_f32(&mut self, block: usize, h: V) -> V {
        if self.x.mac.dxil_fast_math && self.native16() {
            let half = self.half_of_in(block, h);
            return self.s.m.cast(block, Cast::FpExt, half, self.s.t.f32);
        }
        self.s.op(
            block,
            "legacyF16ToF32",
            Attr::ReadNone,
            self.s.t.f32,
            131,
            &[h],
        )
    }

    /// The f16 of the f32 `f`, rounded to nearest even, in the low bits
    /// (`dx.op.legacyF32ToF16`), in `block`.
    fn f32_to_f16(&mut self, block: usize, f: V) -> V {
        self.s.op(
            block,
            "legacyF32ToF16",
            Attr::ReadNone,
            self.s.t.i32,
            130,
            &[f],
        )
    }

    /// `dx.op.unaryBits.i32` of `a` as the DXIL opcode `op` says, in `block`.
    fn unary_bits(&mut self, block: usize, op: u32, a: V) -> V {
        self.s.op(
            block,
            "unaryBits.i32",
            Attr::ReadNone,
            self.s.t.i32,
            op,
            &[a],
        )
    }

    /// A 32-bit denormal as the console's float mode reads it: a zero of its
    /// sign, decided on the bits (the host's own denormal mode varies), or by
    /// a compare with zero on a host that compares denormals as zeros
    /// ([`Self::daz`]).
    fn ftz(&mut self, f: V) -> V {
        if self.x.mac.dxil_fast_math {
            return f;
        }
        if let Some(r) = self.ftz_known(f) {
            return r;
        }
        self.ftz_impl(f)
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but of the operands with denormals read as zeros and with
    /// -0 ordered below +0 (RDNA2 ISA, `v_max_f32`), where the compare and
    /// select DXIL specifies gives either zero.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        if self.x.mac.fast_minmax {
            return self.binary(if max { 35 } else { 36 }, a, b);
        }
        let r = match self.max_min_known(max, a, b) {
            Some(r) => r,
            None if self.daz(&[a, b]) => {
                // Apple GPUs compare denormals as zeros in `fmin`/`fmax` but
                // pass the chosen denormal through unchanged, so flush once.
                let r = self.max_min_flushed(max, a, b);
                self.ftz(r)
            }
            None => {
                let (a, b) = (self.ftz(a), self.ftz(b));
                self.max_min_flushed(max, a, b)
            }
        };
        self.note_flushed(r);
        r
    }

    /// [`Self::max_min`] of operands without denormals.
    fn max_min_flushed(&mut self, max: bool, a: V, b: V) -> V {
        self.max_min_flushed_impl(max, a, b)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// `f` as an f16 in the low bits, rounded as the program's MODE says at
    /// this point: toward zero where it set that for 16-bit results (the
    /// title does around its 16-bit interpolation), else to nearest even;
    /// f32 denormals read as zero; on the bits, where the host's own
    /// conversion rounds as it likes (toward zero on the RX 6700 XT and WARP).
    // shortcut: rounding toward +-infinity, or a mode not known at this
    // point (paths that set it differently join), rounds to nearest even.
    fn narrow16(&mut self, f: V) -> V {
        if self.f16_host() {
            return self.narrow16_host(f);
        }
        if !self.x.mac.native_f16_rne && self.mode16 == Some(0) && self.f16_lean() {
            return self.narrow16_rne(f);
        }
        let rtz = self.mode16 == Some(3);
        let c = self.cur;
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16, k31) = (k(self, 13), k(self, 16), k(self, 31));
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        let r = if self.x.mac.native_f16_rne && self.mode16 == Some(0) {
            // Only the magnitude changes. Keep the original sign (even for
            // zero) and the payload logic below. Do not narrow the producer.
            let half = self.s.m.half();
            let i16t = self.s.m.int(16);
            let h = self.s.m.cast(c, Cast::FpTrunc, f, half);
            let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
            let bits = self.s.m.cast(c, Cast::ZExt, bits, self.s.t.i32);
            let mask = k(self, 0x7FFF);
            self.s.m.bin(c, Bin::And, bits, mask)
        } else {
            self.half_magnitude(a, rtz, k13, k31)
        };
        let infinity = k(self, 0x7F80_0000);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let r = self.s.m.select(c, is_nan, nan, r);
        self.s.m.bin(c, Bin::Or, r, sign)
    }

    fn half_magnitude(&mut self, a: V, rtz: bool, k13: V, k31: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // Normal halves: the exponent rebased, the mantissa rounded.
        let bias = k(self, 0x3800_0000);
        let rebased = self.s.m.bin(c, Bin::Sub, a, bias);
        let normal = if rtz {
            self.s.m.bin(c, Bin::LShr, rebased, k13)
        } else {
            let one = k(self, 1);
            let lsb = self.s.m.bin(c, Bin::LShr, rebased, k13);
            let lsb = self.s.m.bin(c, Bin::And, lsb, one);
            let half = k(self, 0xFFF);
            let up = self.s.m.bin(c, Bin::Add, rebased, half);
            let up = self.s.m.bin(c, Bin::Add, up, lsb);
            self.s.m.bin(c, Bin::LShr, up, k13)
        };
        let (inf, big) = (k(self, 0x7C00), k(self, if rtz { 0x7BFF } else { 0x7C00 }));
        let over = self.s.m.cmp(c, pred::IUGE, normal, inf);
        let normal = self.s.m.select(c, over, big, normal);
        let infinity = k(self, 0x7F80_0000);
        let is_inf = self.s.m.cmp(c, pred::EQ, a, infinity);
        let normal = self.s.m.select(c, is_inf, inf, normal);
        // Denormal halves: the mantissa shifted into units of 2^-24.
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::LShr, a, k23);
        let k126 = k(self, 126);
        let s = self.s.m.bin(c, Bin::Sub, k126, e);
        let far = self.s.m.cmp(c, pred::IUGT, s, k31);
        let s = self.s.m.select(c, far, k31, s);
        let (frac, hidden, zero) = (k(self, 0x7F_FFFF), k(self, 0x80_0000), k(self, 0));
        let mant = self.s.m.bin(c, Bin::And, a, frac);
        let mant = self.s.m.bin(c, Bin::Or, mant, hidden);
        let f32_denormal = self.s.m.cmp(c, pred::EQ, e, zero);
        let mant = self.s.m.select(c, f32_denormal, zero, mant);
        let q = self.s.m.bin(c, Bin::LShr, mant, s);
        let den = if rtz {
            q
        } else {
            let one = k(self, 1);
            let s1 = self.s.m.bin(c, Bin::Sub, s, one);
            let half = self.s.m.bin(c, Bin::LShr, mant, s1);
            let half = self.s.m.bin(c, Bin::And, half, one);
            let below = self.s.m.bin(c, Bin::Shl, one, s1);
            let below = self.s.m.bin(c, Bin::Sub, below, one);
            let rest = self.s.m.bin(c, Bin::And, mant, below);
            let rest = self.s.m.cmp(c, pred::NE, rest, zero);
            let rest = self.s.m.cast(c, Cast::ZExt, rest, self.s.t.i32);
            let lsb = self.s.m.bin(c, Bin::And, q, one);
            let tie = self.s.m.bin(c, Bin::Or, rest, lsb);
            let up = self.s.m.bin(c, Bin::And, half, tie);
            self.s.m.bin(c, Bin::Add, q, up)
        };
        let min_normal = k(self, 0x3880_0000);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        self.s.m.select(c, small, den, normal)
    }

    /// Fused f16 multiply-add with one nearest-even rounding. The product
    /// of two finite f16s is exact in f32. TwoSum recovers the error of the
    /// f32 addition so a rounded sum at an f16 midpoint can be resolved.
    fn fma_f16(&mut self, a: V, b: V, addend: V, clamp: bool) -> V {
        if self.f16_lean() {
            return self.fma_f16_odd(a, b, addend, clamp);
        }
        let c = self.cur;
        let m = &mut self.s.m;
        let product = m.bin(c, Bin::Mul, a, b);
        let sum = m.bin(c, Bin::Add, product, addend);
        let addend_hi = m.bin(c, Bin::Sub, sum, product);
        let product_hi = m.bin(c, Bin::Sub, sum, addend_hi);
        let product_lo = m.bin(c, Bin::Sub, product, product_hi);
        let addend_lo = m.bin(c, Bin::Sub, addend, addend_hi);
        let error = m.bin(c, Bin::Add, product_lo, addend_lo);
        // Saturation only changes the sum to an endpoint, neither a midpoint.
        let sum = if clamp { self.unary(7, sum) } else { sum };
        let bits = self.as_int(sum);
        let error_bits = self.as_int(error);
        let m = &mut self.s.m;
        let sign_mask = m.i32(0x8000_0000);
        let sign = m.bin(c, Bin::And, bits, sign_mask);
        let magnitude = m.bin(c, Bin::Xor, bits, sign);
        let error_bits = m.bin(c, Bin::Xor, error_bits, sign);
        let error = self.as_float(error_bits);

        // Pack the f16 ourselves: the legacy conversion may round toward zero.
        let m = &mut self.s.m;
        let one = m.i32(1);
        let zero = m.i32(0);
        let k23 = m.i32(23);
        let exponent = m.bin(c, Bin::LShr, magnitude, k23);
        let min_normal = m.i32(113);
        let normal = m.cmp(c, pred::IUGE, exponent, min_normal);
        let min_midpoint = m.i32(102); // f32 exponent for 2^-25
        let tiny = m.cmp(c, pred::IULT, exponent, min_midpoint);
        let bounded = m.select(c, tiny, min_midpoint, exponent);
        let subnormal_base = m.i32(126);
        let subnormal_shift = m.bin(c, Bin::Sub, subnormal_base, bounded);
        let k13 = m.i32(13);
        let shift = m.select(c, normal, k13, subnormal_shift);
        let bias = m.i32(112 << 23);
        let normal_bits = m.bin(c, Bin::Sub, magnitude, bias);
        let fraction_mask = m.i32(0x007F_FFFF);
        let fraction = m.bin(c, Bin::And, magnitude, fraction_mask);
        let hidden_bit = m.i32(0x0080_0000);
        let subnormal_bits = m.bin(c, Bin::Or, fraction, hidden_bit);
        let significand = m.select(c, normal, normal_bits, subnormal_bits);
        let lower = m.bin(c, Bin::LShr, significand, shift);
        let unit = m.bin(c, Bin::Shl, one, shift);
        let mask = m.bin(c, Bin::Sub, unit, one);
        let remainder = m.bin(c, Bin::And, significand, mask);
        let midpoint = m.bin(c, Bin::LShr, unit, one);
        let above = m.cmp(c, pred::IUGT, remainder, midpoint);
        let at_midpoint = m.cmp(c, pred::EQ, remainder, midpoint);
        let odd = m.bin(c, Bin::And, lower, one);
        let odd = m.cmp(c, pred::NE, odd, zero);
        let fzero = m.f32(0);
        let away = m.cmp(c, pred::OGT, error, fzero);
        let exact = m.cmp(c, pred::OEQ, error, fzero);
        let even_tie = m.bin(c, Bin::And, exact, odd);
        let round_up = m.bin(c, Bin::Or, away, even_tie);
        let round_up = m.bin(c, Bin::And, at_midpoint, round_up);
        let round_up = m.bin(c, Bin::Or, above, round_up);
        let round_up = m.cast(c, Cast::ZExt, round_up, self.s.t.i32);
        let rounded = m.bin(c, Bin::Add, lower, round_up);
        let rounded = m.select(c, tiny, zero, rounded);

        let limit = m.i32(0x4780_0000); // 65536; smaller overflows round up above
        let overflow = m.cmp(c, pred::IUGE, magnitude, limit);
        let infinity = m.i32(0x7C00);
        let rounded = m.select(c, overflow, infinity, rounded);
        let k16 = m.i32(16);
        let sign = m.bin(c, Bin::LShr, sign, k16);
        let rounded = m.bin(c, Bin::Or, sign, rounded);
        let f32_infinity = m.i32(0x7F80_0000);
        let nan = m.cmp(c, pred::IUGT, magnitude, f32_infinity);
        let fallback = self.narrow16(sum);
        self.s.m.select(c, nan, fallback, rounded)
    }

    /// `f` as an f16 in the low bits, rounded toward zero: the nearest-even
    /// conversion, one step back toward zero where it rounded away (which
    /// also turns an overflow to infinity into the largest finite half).
    fn f16_toward_zero(&mut self, f: V) -> V {
        let c = self.cur;
        if self.x.mac.dxil_fast_math {
            let h = if self.native16() {
                self.s.flags |= flags::NATIVE16;
                let ht = self.s.m.half();
                let h = self.s.m.cast(c, Cast::FpTrunc, f, ht);
                self.bits_of(h)
            } else {
                self.f32_to_f16(c, f)
            };
            return self.finite_half(f, h);
        }
        let h = self.f32_to_f16(c, f);
        let back = self.f16_to_f32(c, h);
        let (fa, ba) = (self.unary(6, f), self.unary(6, back));
        // Ordered: never for NaN.
        let away = self.s.m.cmp(c, pred::OGT, ba, fa);
        let one = self.s.m.i32(1);
        let stepped = self.s.m.bin(c, Bin::Sub, h, one);
        self.s.m.select(c, away, stepped, h)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    fn med3(&mut self, a: V, b: V, third: V) -> V {
        if self.x.mac.fast_minmax {
            return self.med3_fast_minmax(a, b, third);
        }
        self.med3_impl(a, b, third)
    }

    // `fract` and `trig_turns` live in `lower/fast_math.rs`.

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `0 × anything = 0`, as in D3D9. As on RDNA2, a denormal operand counts
    /// as zero, so the test is on the exponent bits rather than a float
    /// compare (whose result would depend on the host's denormal mode).
    fn legacy_mul(&mut self, a: V, b: V) -> V {
        if self.x.mac.fast_legacy_mul {
            let m = self.s.m.bin(self.cur, Bin::Mul, a, b);
            let zero = self.s.m.f32(0);
            return self.legacy_zero(a, b, zero, m);
        }
        if let Some(r) = self.legacy_mul_known(a, b) {
            return r;
        }
        self.legacy_mul_fallback(a, b)
    }

    // ---- lane booleans ----

    fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    // Lanes 32 to 63 would test the low dword.
                    None if self.x.native.wave64 => return Err("an opaque lane mask"),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// The bit of lane `lane` in the mask `lo`, `hi`.
    fn lane_bit_of(&mut self, at: usize, lane: V, lo: V, hi: V) -> V {
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let low = self.s.m.cmp(at, pred::IULT, lane, k32);
        let word = self.s.m.select(at, low, lo, hi);
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64), by its console lane.
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.halves {
            self.console_lane()
        } else {
            self.s.op(
                at,
                "waveGetLaneIndex",
                Attr::ReadOnly,
                self.s.t.i32,
                111,
                &[],
            )
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// The value of the high dword of the wave64 register pair whose low
    /// dword holds `lo` (none in wave32, or where two uses pair it with
    /// different ones).
    fn pair_high(&self, lo: Value) -> Option<Value> {
        if !self.x.native.wave64 {
            return None;
        }
        // The pair as its uses read it: another instruction may have
        // written the high dword since.
        if self.x.st.other.contains_key(&lo) {
            return self.x.st.other_highs.get(&lo).copied();
        }
        let p = self.x.p;
        let pick = |reg: Reg| match reg {
            Reg::S(c) => Some(Reg::S(c + 1)),
            _ => None,
        };
        if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
            let h = pick(reg)?;
            return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
        }
        if let Some(&(b, i)) = self.phi_at.get(&lo) {
            let h = pick(p.blocks[b].phis[i].reg)?;
            return p.blocks[b]
                .phis
                .iter()
                .find(|q| q.reg == h)
                .map(|q| q.value);
        }
        let inst = self.def_inst(lo)?;
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
        inst.write(pick(reg)?)
    }

    /// Whether this lane is in EXEC at `inst`, of the block being lowered,
    /// which runs whatever EXEC holds; `None` where every lane that gets there
    /// is, or where that cannot be told.
    fn exec_here(&mut self, inst: &Inst) -> Option<V> {
        let b = self.cur_ir;
        let i = self.x.p.blocks[b].insts.iter().position(|y| std::ptr::eq(y, inst))?;
        self.guard(b, i).ok().flatten()
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        match self.x.st.guards[b][i] {
            None => Ok(None),
            Some(g) => Ok(Some(self.boolean(g, self.cur)?)),
        }
    }

    /// Whether every lane outside the guard of the export at (b, i) runs
    /// the `done` export later in block b without its own guard holding,
    /// i.e. is discarded there.
    fn discarded_at_done(&self, b: usize, i: usize) -> bool {
        let guards = &self.x.st.guards[b];
        let g = guards[i].unwrap_or(Bool::TRUE);
        self.exports.iter().any(|(&(eb, ei), e)| {
            e.done && eb == b && ei > i && {
                let done = guards[ei].unwrap_or(Bool::TRUE);
                !self.x.st.bools.meet(&[(done, true), (g, false)])
            }
        })
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let o = inst.read(reg);
                let read = o.is_some_and(|o| self.read_phis.contains(&o));
                let old = match o.map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    // Not what a refused read across the halves left: the
                    // lanes keeping it would have 0 for the console's value.
                    Some(Err(why)) if self.halves && halves_refusal(why) => {
                        self.vals.insert(new, Val::Missing(why));
                        return;
                    }
                    // The validator refuses reads of undef.
                    _ => self.s.m.i32(0),
                };
                // What lanes keep is zero where it has no DXIL form (as
                // above), so keeping a phi does not make it live.
                if let Some(o) = o.filter(|_| !read) {
                    if self.read_phis.remove(&o) && self.halves {
                        self.kept_phis.insert(o);
                    }
                }
                self.s.m.select(self.cur, g, x, old)
            }
            _ => x,
        };
        self.vals.insert(new, Val::I32(x));
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = self.apply_omod_and_flush(f, v.omod);
        if v.clamp {
            f = self.saturate_known(f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        if self.write_f_guarded(inst, reg, f, guard) {
            return Ok(());
        }
        let x = self.as_int(f);
        self.write(inst, Reg::V(reg), x, guard);
        if guard.is_none()
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.floats.insert(new, f);
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.) In
    /// [`Lower::halves`] the runs are 32 long: two host waves per console
    /// wave, in order.
    fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, z] = self.s.threads.expect("compute");
        let e = self.s.entry;
        let f = self.relabelled_flat();
        Val::I32(match c {
            0 if y == 1 && z == 1 => f,
            0 => {
                let xk = self.s.m.i32(x);
                self.s.m.bin(e, Bin::URem, f, xk)
            }
            1 if y == 1 => self.s.m.i32(0),
            1 if z == 1 => {
                let xk = self.s.m.i32(x);
                self.s.m.bin(e, Bin::UDiv, f, xk)
            }
            1 => {
                let (xk, yk) = (self.s.m.i32(x), self.s.m.i32(y));
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ if z == 1 => self.s.m.i32(0),
            _ => {
                let xy = self.s.m.i32(x * y);
                self.s.m.bin(e, Bin::UDiv, f, xy)
            }
        })
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    /// The lane a scalar names for `v_readlane_b32` or `v_writelane_b32`:
    /// its low six bits, or five in a wave32 program.
    fn named_lane(&mut self, lane: V) -> V {
        let m = self.s.m.i32(self.wave() - 1);
        self.s.m.bin(self.cur, Bin::And, lane, m)
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant; `pattern`, where the permutation is a
    /// constant one, for its quad form (`quad_swap`).
    fn quad_pick(&mut self, x: V, src: V, pattern: Option<u8>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        if let Some(r) = self.quad_swap_pick(x, pattern) {
            return r;
        }
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// Whether a quad-local read must reach helper lanes: in a pixel program
    /// every quad a triangle edge crosses has some (the console's whole-quad
    /// mode runs them; discarded pixels stay helpers too), and only quad
    /// reads see them on the host (wave reads give 0 from them on AMD: wrong
    /// derivatives of computed values along every triangle edge).
    fn helpers_read(&self, quad: bool) -> bool {
        quad && self.s.pixel
    }

    fn read_lane(&mut self, x: V, lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x, lane],
        )
    }

    /// `inst`'s `EXEC` as both dwords of a ballot taken in the block that
    /// writes it (see [`MaskData`]), where every lane of the wave still runs.
    /// A ballot inside a structurised branch is not exact under D3DMetal: it
    /// counts lanes that never entered the branch, even of a condition that
    /// only they fail (the compiler folds the branch condition to `true`
    /// inside it).
    fn exec_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = self.mask_dword(inst.read(Reg::S(EXEC))?).ok()?;
        let hi = match inst.read(Reg::S(EXEC + 1)) {
            Some(h) => self.mask_dword(h).ok()?,
            None => self.s.m.i32(0),
        };
        Some((lo, hi))
    }

    /// `inst`'s `EXEC` as the current 32-lane host wave's ballot taken in the
    /// block that writes it (for `self.halves`, where `dpp`, `ds_swizzle_b32`,
    /// `ds_bpermute_b32`, and `v_permlanex16_b32` only ever index host lanes
    /// `0..31` within the same half and need no cross-half exchange). Avoids
    /// Apple Metal IR conversion folding in-branch `waveActiveBallot` to `true`
    /// on wave64 compute shaders split into 32-lane halves.
    fn exec_half_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = inst.read(Reg::S(EXEC))?;
        if let Some(&word) = self.half_ballots.get(&lo) {
            return Some((word, self.s.m.i32(0)));
        }
        let &m = self.x.st.masks.get(&lo)?;
        let word = if !self.x.st.active.contains(&lo) {
            let (x, y) = self.mask_number(lo).ok()?;
            let lane = self.console_lane();
            let half = self.s.m.i32(32);
            let upper = self.s.m.cmp(self.cur, pred::IUGE, lane, half);
            self.s.m.select(self.cur, upper, y, x)
        } else {
            let def = self.def_block(lo);
            let at = match def {
                None => self.s.entry,
                Some(b) if b == self.cur_ir => self.cur,
                Some(b) => self.tail[b]?,
            };
            if !self.balloting.insert(lo) {
                return None;
            }
            let bit = self.boolean(m, at);
            self.balloting.remove(&lo);
            let bit = bit.ok()?;
            let i32t = self.s.t.i32;
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let r = self
                .s
                .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
            self.s.flags |= flags::WAVE_OPS;
            let word = self.s.m.extract(at, r, 0);
            self.half_ballots.insert(lo, word);
            word
        };
        Some((word, self.s.m.i32(0)))
    }

    /// Whether `src` is active under `inst`'s `EXEC` mask: the bit of the
    /// mask's ballot where it is written, else (`guard` for straight-line
    /// narrowing, plus the host wave's live lanes for branch-structurised
    /// control flow) a ballot here. Returns `None` for unguarded pixel quad
    /// ops so WQM helper lanes remain active (`waveActiveBallot` excludes
    /// helper lanes in DXIL).
    fn src_lane_active(
        &mut self,
        inst: &Inst,
        src: V,
        guard: Option<V>,
        mesh_quad: bool,
        pattern: Option<u8>,
    ) -> Option<V> {
        let c = self.cur;
        if self.s.pixel {
            let g = guard?;
            let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
            let active_i32 = self.s.m.select(c, g, one, zero);
            let picked = self.quad_pick(active_i32, src, pattern);
            return Some(self.s.m.cmp(c, pred::NE, picked, zero));
        }
        if !mesh_quad && self.console_lanes {
            let exec = if !self.halves {
                self.exec_ballot(inst)
            } else if self.x.mac.exec_half_ballot {
                self.exec_half_ballot(inst)
            } else {
                None
            };
            if let Some((lo, hi)) = exec {
                return Some(self.lane_bit_of(c, src, lo, hi));
            }
        }
        let bit = guard.unwrap_or_else(|| self.s.m.bool(true));
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let (lo, hi) = (
            self.s.m.extract(c, ballot, 0),
            self.s.m.extract(c, ballot, 1),
        );
        let ballot_lane = if mesh_quad {
            let host_lane = self
                .s
                .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let base = self.s.m.bin(c, Bin::And, host_lane, not3);
            let q = self.s.m.bin(c, Bin::And, src, three);
            self.s.m.bin(c, Bin::Or, base, q)
        } else {
            src
        };
        Some(self.lane_bit_of(c, ballot_lane, lo, hi))
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            MaskData::None => name == "s_bcnt1_i32_b64",
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || matches!(name, "s_barrier" | "s_waitcnt_vscnt")
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        let r = match &inst.fields {
            Fields::Sop { .. } if name == "s_waitcnt_vscnt" => {
                if self.writes_uavs {
                    self.barrier_with(self.cur, 2);
                }
                Ok(())
            }
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                self.group_barrier();
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(reg, v) in &inst.writes {
                    // What a lane-mask operation leaves in SCC is no mask.
                    let flag = reg == Reg::Scc && why == LANE_MASK;
                    let why = if flag { MASK_FLAG } else { why };
                    self.vals.insert(v, Val::Missing(why));
                }
                Ok(())
            }
        }
    }

}

#[cfg(test)]
mod tests;
