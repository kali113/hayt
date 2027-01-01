//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

// Items only the Windows build's call sites reach read as dead in a host
// check; the host lets dead_code pass, and the shipping (Windows) target
// keeps the full lint.
#![cfg_attr(not(windows), allow(dead_code))]

/// A test that checks nothing here says so past the harness's capture, which shows a passing test's
/// `println!` to nobody: it is skipped, not checked.
#[cfg(test)]
macro_rules! skipped {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), "{} (not checked)", format_args!($($arg)*));
    }};
}
#[cfg(test)]
pub(crate) use skipped;

/// The running test's name.
#[cfg(test)]
pub(crate) fn test_name() -> String {
    std::thread::current().name().unwrap_or("a test").to_owned()
}

// mac: `HAYT_AB`, one switch flipped while the game runs; plain std,
// so its tests run everywhere.
mod ab;
// mac: always-on anti-lag; plain std, so its tests run everywhere.
pub mod anti_lag;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod ambient_estimate;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_estimate_set;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_set;
#[cfg(windows)]
mod alias;
// mac: `HAYT_ALPHA_LIGHT=0|<scale>`, off by default.
#[cfg(windows)]
mod alpha_light;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alpha_light_set;
// mac: stage 2's GPU side (`HAYT_ALIAS_PHYSICAL=gpu`).
#[cfg(windows)]
mod alias_physical;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alias_plan;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod batch;
#[cfg(windows)]
mod bindless;
// mac (`HAYT_METAL_RT`): the title's calls into its ray-tracing structure builder, observed.
#[cfg(windows)]
pub mod bvh;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(any(windows, test))]
mod caption;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod character_graph;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod idle_memory;
#[cfg(any(windows, test))]
mod census_fast;
#[cfg(any(windows, test))]
mod census_maps;
#[cfg(windows)]
mod composite;
#[cfg(windows)]
mod compute;
// mac: `HAYT_COPY_BACK_RACE_COUNT=1`, a count only; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod copy_back_race;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// mac: `HAYT_DEPTH_TOUCH_LOG=1`, log only.
mod depth_touch;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
// mac: `HAYT_MASK_COUNT=1`, log only.
mod mask_count;
// mac: `HAYT_RENDER_SIZE_LOG=1`, log only; plain std, so its tests run
// everywhere.
mod render_size;
/// Full-screen 16:9 films on wider outputs.
#[cfg_attr(not(windows), allow(dead_code))]
mod video_aspect;
// mac (`HAYT_METAL_RT`): the title's descriptions of its ray-tracing structures, read at its calls.
#[cfg(windows)]
mod rt;
// mac: `HAYT_EXPOSURE_REALTIME`; plain std, so its tests run everywhere.
mod exposure_rate;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod fence_sleep;
// mac: how long giving title memory back waits for the GPU; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod gpu_wait;
// mac: plain std, so its tests run everywhere.
#[cfg(windows)]
mod heap_worker;
#[cfg(any(windows, test))]
mod flights;
// mac: `HAYT_FLICKER_WATCH`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod flicker;
// mac: `HAYT_PLACED_AT_ONCE=read`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod placed_read;
pub mod frame;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod hair_rows;
/// mac: the title's mask of the sun's shadow, kept for the made frames.
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod sun_mask;
pub mod pause;
// mac: the lamps with new shadows follow the GPU's time (`HAYT_LAMP_SHADOWS`); plain std, so its tests run everywhere.
pub mod lamps;
// mac: frames begin later to reduce controller delay (`HAYT_FRAME_LEAD`).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod lead;
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
pub mod list;
#[cfg(all(windows, test))]
mod list_bench;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod native_metal;
// mac: the recorder's `format reads` reason, worked out per bind
// (`HAYT_METAL_TYPED`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod native_format_reads;
// mac: where the recorder's value writes go and what became of the buffer
// over it; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod native_write_dests;
// mac: things let go on a thread of their own; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod aside;
// `HAYT_METAL_MERGE_DRAWS`: neighbouring mesh draws as one (Apple GPU families 7 and 8); what is
// decided and laid out, plain, so its tests run everywhere.
#[cfg(any(windows, target_os = "macos", test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod mesh_run;
// `HAYT_METAL_MESH_PULL`: how the passes of pulled mesh draws share the scratch ring, and which
// run beside the drawing before them (Apple GPU families 7 and 8); plain, as above.
#[cfg(any(windows, target_os = "macos", test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod pull_ring;
// mac: buffer view entries kept until their own wrap goes; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod kept_by_wrap;
#[cfg(any(windows, target_os = "macos", test))]
mod depth_bounds;
// mac: heap slots put off while the slot builders' lock is busy; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod put_off;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod metal;
#[cfg(any(windows, test))]
#[path = "metal/queue/completion.rs"]
mod metal_completion;
#[cfg(any(windows, target_os = "macos"))]
pub use metal::has_archive_files as metal_has_archive_files;
#[cfg(any(windows, target_os = "macos"))]
pub use metal::macos_os_build;
#[cfg(any(windows, target_os = "macos"))]
pub use metal::use_cache as use_metal_cache;
#[cfg(any(windows, test))]
mod metal_pass_samples;
// Native non-macOS builds still exercise mip handles and their layouts, without the bridge.
#[cfg(not(any(windows, target_os = "macos")))]
mod metal {
    // Plain std: the format table's tests run everywhere.
    #[allow(dead_code)]
    pub(crate) mod format;
    pub(crate) mod mipcard;
    #[cfg(test)]
    mod once;
}
// mac: a quick hasher for hot tables with pairs, addresses and whole descriptions as keys; plain std.
#[cfg(any(windows, test))]
mod mix_hash;
// mac: which textures `HAYT_METAL_TEX_MIP_DROP` takes levels from; plain std.
#[cfg(any(windows, test))]
mod mip_rule;
// Streamed mip levels on the card only, under handles (`HAYT_MIPS_ON_CARD`).
pub mod mips;

#[cfg_attr(not(windows), allow(unused_imports))]
pub(crate) use hayt_core::{
    console, cpu_profile as profile, frame_budget, heapprof, photo, read_file, switch,
    title_defaults, window_title,
};
#[cfg_attr(not(windows), allow(unused_imports))]
pub(crate) use hayt_metal_bridge::{advisor, hdr, live, overlay};

/// Registers `hayt-gpu`'s runtime callbacks into `hayt-core` (`heapprof`, `cpu_profile`)
/// and `hayt-metal-bridge` (`hdr`, `live`, `advisor`). Call once at process startup.
pub fn register_runtime_hooks() {
    #[cfg(windows)]
    {
        hayt_core::heapprof::register_report_hook(crate::descriptor::log_views);
        hayt_core::cpu_profile::register_presented_hook(crate::queue::presented);
        hayt_metal_bridge::hdr::register_display_probe(crate::metal::hdr_display);
        hayt_metal_bridge::live::register_hooks(
            crate::metal::texture::frame_reset_begins,
            crate::metal::governor::reset_refusal,
        );
        hayt_metal_bridge::advisor::register_memory_hook(|| {
            crate::metal::governor::figures().map_or_default(|f| {
                hayt_metal_bridge::advisor::MemorySnapshot {
                    used: f.used,
                    target: f.target(),
                    budget: f.budget,
                }
            })
        });
    }
}

/// mac, diagnostics (`HAYT_METAL_HITCH_STACKS`): has `dump` called while
/// a frame is overdue on the native Metal backend (`metal::watch_hitches`).
#[cfg(windows)]
pub fn watch_hitches(dump: fn()) {
    metal::watch_hitches(dump);
}
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod physical_runs;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, target_os = "macos", test))]
mod ray_skip;
#[cfg(any(windows, test))]
mod recent;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod release_copies;
// The capture format and replay engine live in `hayt-replay`.
pub use hayt_replay as replay;
#[cfg(all(windows, feature = "replay-testing"))]
#[doc(hidden)]
pub mod replay_testing;

/// Registers `hayt-gpu` callbacks used by `hayt-replay` during playback and retranslation.
pub fn register_replay_hooks() {
    #[cfg(windows)]
    hayt_replay::register_play_hooks(hayt_replay::PlayHooks {
        replay_listed: pipeline::no_depth_write::replay_listed,
        zero_write_mask: pipeline::no_depth_write::zero_write_mask,
        retranslate_stages: pipeline::host::retranslated,
    });
}
pub mod resource;
pub mod root;
/// mac: the title's write-combined heap committed as it is used.
#[cfg(windows)]
pub mod wcdemand;
/// mac: ranges the title declared final (`HAYT_FINAL_RANGES`),
/// and the streamed chunks that are (`HAYT_STREAM_CENSUS` counts them).
#[cfg(windows)]
pub mod finals;
#[cfg(windows)]
pub mod streamed;
/// Whether cuts of the title's streaming budget free anything (`pager`).
#[cfg(any(windows, test))]
mod cut_judge;
/// mac: the layer's allocator in the title's pager's place
/// (`HAYT_PAGER_ARENA`).
#[cfg(windows)]
pub mod pager;
#[cfg(windows)]
mod sampler;
#[cfg(any(windows, target_os = "macos"))]
pub mod shader_cache;

/// Translation settings shared by a launch and its offline shader pass.
#[cfg(any(windows, target_os = "macos"))]
pub fn shader_warmup_key() -> &'static [u8; 32] {
    shader_cache::translation_build(shader_cache::runtime_options())
}

/// mac: replacement shaders in place of a named program's
/// translation (`HAYT_SHADER_REPLACE`).
#[cfg(any(windows, target_os = "macos", test))]
mod shader_replace;
/// Screen effects left out at the switches' request (the screen-effect rows).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod postfx;
pub mod full_reflections;
pub mod pro_look;
#[cfg(windows)]
mod shadow;
#[cfg(any(windows, test))]
mod copy_back_spans;
#[cfg(any(windows, test))]
mod snapshot_spans;
pub mod signature;
// mac: the serial path's clocks, log only;
// plain std, so its tests run everywhere.
mod serial_clocks;
// mac: the lists' slot steps, counted, and `HAYT_SLOT_STEPS`.
#[cfg(any(windows, test))]
mod slot_steps;
// The copies into host copies, counted, and
// `HAYT_NMT_COPIES`; plain std, so its tests
// run everywhere.
#[cfg(any(windows, test))]
mod nmt_copies;
// The texture refreshes and the eviction pass, split and
// paced (`HAYT_NMT_TEX`, `notes/prep-nmt-tex.md`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_tex;
// Fewer guarded pages, and the title's write faults
// counted by what holds the page (`HAYT_NMT_PAGES`,
// `notes/prep-nmt-pages.md`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_pages;
// mac: three cuts of the preparing at the cell (`HAYT_PREP_FLUSH`,
// `HAYT_PREP_NULLS`, `HAYT_PREP_GATHER`, `notes/prep-cut.md`), and
// their line; plain std, so its tests run everywhere.
mod prep_cut;
mod mac_switches;
// mac (prep115): the read and write marks' switches (`HAYT_READ_MARKS`,
// `HAYT_WRITE_MARKS`) and the read marks the host sets; plain std, so
// its tests run everywhere.
#[cfg(any(windows, target_os = "macos", test))]
mod marks;
mod memory_kinds;
mod sync_census;
#[cfg(windows)]
mod tdr;
mod wait_probe;
mod whole_changed;
mod hot_pages;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod texback;
#[cfg(windows)]
mod texture;
// mac: stage 2's tile plan (`HAYT_ALIAS_PHYSICAL`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod tile_plan;
#[cfg(windows)]
mod twin;
// mac: stage 2's verify mode (`HAYT_ALIAS_PHYSICAL=verify`): the compare
// over the tile plan in plain std, so its tests run everywhere; the hooks on
// Windows.
#[cfg(any(windows, test))]
mod verify_plan;
// mac: title ranges carved out of aliasing for withheld writes
// (`HAYT_WITHHELD_COPIES`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod carve_set;
// mac: stage 2's one-range rule (one GPU range per physical page while views
// reach it); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod one_range;
#[cfg(windows)]
mod alias_verify;
#[cfg(windows)]
mod watch;
// mac: exceptions by kind and by the instruction that took them (`HAYT_METAL_EXCEPTIONS`).
mod exception_sites;
#[cfg(windows)]
mod widened;
// Whether the host opens heaps over process memory (ignored by default).
#[cfg(all(windows, test))]
mod inplace_probe;
// mac: whether a reserved buffer tiled from CPU-visible memory is that
// memory, and the nearest alternatives (ignored by default).
#[cfg(all(windows, test))]
mod tile_probe;

/// mac: the title's descriptor stores report the slots they write
/// (`HAYT_HEAP_REPORTS`, `descriptor::reports`): what the launcher and
/// the import resolver need of it.
#[cfg(windows)]
pub mod heap_reports {
    pub use crate::descriptor::reports::{
        CHUNKS_PRE_BYTES, MARKS_LEN, Mode, hooked, import, marks_address, mode, set_marks_mirror, wanted,
    };
}

#[cfg(all(windows, feature = "diagnostics"))]
pub use copystat::CountingAlloc;
#[cfg(windows)]
pub use alias::{
    alias_region, committed as alias_committed, enabled as alias_buffers, unalias_region,
    uncommitted as alias_uncommitted,
};
// mac: in every build (`HAYT_ALIAS_PHYSICAL=cpu`).
#[cfg(windows)]
pub use alias::{MetalPhysicalHeap, PhysicalHeap, metal_detach_view, metal_physical_heaps, physical_heap};

/// Registers a direct-mapped Metal physical-page reservation `[base, base + len)`
/// with the write watch so vetting needs no `VirtualQuery` syscalls.
#[cfg(windows)]
pub fn metal_physical_reserved(base: usize, len: usize) {
    watch::metal_physical_reserved(base, len);
}

/// Removes the direct-mapped Metal physical-page reservation starting at `base`.
#[cfg(windows)]
pub fn metal_physical_released(base: usize) {
    watch::metal_physical_released(base);
}
#[cfg(windows)]
pub use host::{MeshSupport, host_mesh_support, on_failure};
#[cfg(windows)]
pub use physical_runs::{
    mapped as physical_mapped, mapped_metal as physical_mapped_metal, unmapped as physical_unmapped,
};

/// Wraps committed title memory `[at, at + len)` for Metal (`HAYT_GPU=metal`).
#[cfg(windows)]
pub fn title_memory_committed(at: usize, len: usize) {
    if metal::on() && at != 0 {
        metal::memory::wrap(at, len);
    }
}

/// Unwraps title memory `[at, at + len)` before it is freed or unmapped under Metal.
/// Returns `true` if all overlapping CPU completion writes drained cleanly, or
/// `false` if a wait timed out and stale writes were cancelled instead.
#[cfg(windows)]
pub fn metal_memory_unmapping(at: usize, len: usize) -> bool {
    if metal::on() && at != 0 {
        metal::memory::unwrap(at, len) == metal::queue::DrainOutcome::Drained
    } else {
        true
    }
}

/// Defers the GPU wait when unmapping an XMem view backed by a `MetalPhysicalHeap`.
/// Returns `(wait_serial, drained)` where `drained == false` indicates a CPU-write
/// wait timed out and overlapping stale writes were cancelled.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical(at: usize, len: usize) -> (Option<u64>, bool) {
    if metal::on() && at != 0 {
        let (serial, outcome) = metal::memory::unwrap_deferred(at, len);
        (serial, outcome == metal::queue::DrainOutcome::Drained)
    } else {
        (None, true)
    }
}

/// `HAYT_WATCH_STRIPES`: whether XMem gives the
/// remap and alias notices of a range it maps over a direct Metal
/// reservation once for the range, not once a view.
#[cfg(windows)]
pub fn remaps_together() -> bool {
    watch::tracks_together()
}

/// Whether the views of one unmap are released
/// together (`HAYT_METAL_UNMAP_BATCH`, [`metal_memory_unmapping_physical_batch`]).
#[cfg(windows)]
pub fn metal_unmap_batch() -> bool {
    metal::on() && metal::memory::unmap_batch()
}

/// [`metal_memory_unmapping_physical`] of every view `(start, length)` of one
/// unmap in one hold of the wraps' locks: `(wait_serial, drained)`.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical_batch(ranges: &[(usize, usize)]) -> (Option<u64>, bool) {
    if metal::on() && !ranges.is_empty() {
        let (serial, outcome) = metal::memory::unwrap_deferred_batch(ranges);
        (serial, outcome == metal::queue::DrainOutcome::Drained)
    } else {
        (None, true)
    }
}

/// Drains any pending or held Metal CPU completion writes targeting `[at, at + len)`.
/// Returns `true` if drained cleanly, or `false` if timed out and stale writes were cancelled.
#[cfg(windows)]
pub fn metal_memory_drain_cpu_writes(at: usize, len: usize) -> bool {
    if metal::on() && at != 0 && len != 0 {
        metal::memory::drain_cpu_writes(at, len) == metal::queue::DrainOutcome::Drained
    } else {
        true
    }
}

/// Waits until the Metal GPU has finished `serial` (no-op when Metal is off).
#[cfg(windows)]
pub fn metal_wait_serial(serial: u64) {
    if metal::on() && serial != 0 {
        metal::memory::wait_for_serial(serial);
    }
}
// mac: stage 2's counts (`notes/alias-physical-design.md`, I0).
#[cfg(windows)]
pub use physical_runs::{
    counting as physical_counts, mapped_in as physical_mapped_in,
    pages_changed as physical_pages_changed, reserved as physical_reserved,
    section as physical_section, shown_changed as physical_shown_changed,
    shown_delta as physical_shown_delta, tally_call as physical_tally_call,
    view_remap_retried as physical_view_remap_retried,
};
// mac: stage 2's GPU side (`notes/alias-physical-design.md`, I3b).
#[cfg(windows)]
pub use alias_physical::{
    flush_now as alias_physical_flush_now, mapped as alias_physical_mapped,
    reserved as alias_physical_reserved, tile_at as alias_physical_tile_at,
    unmapped as alias_physical_unmapped,
};
#[cfg(windows)]
pub use physical_runs::gpu_mode as physical_gpu_mode;
// mac: the alias pool's reservation and pages (`metal::poolheap`).
#[cfg(windows)]
pub use metal::poolheap::{
    LAZY_PAGES as ALIAS_POOL_LAZY_PAGES, MappedPages as AliasPoolPages, lazy_section as alias_pool_lazy_section,
    mapped_pages_from as alias_pool_pages_from, reservation as alias_pool_reservation,
};
// mac: `HAYT_MEMORY_KINDS`.
pub use memory_kinds::{on as memory_kinds, region as memory_kind_region};
#[cfg(windows)]
pub use native_metal::{
    on as native_metal_on, private_committed as native_private_committed, private_released as native_private_released,
    section_dropped as native_section_dropped, section_made as native_section_made,
};
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, stores_need_patching, title_memory_aliased,
    title_memory_aliased_many, title_memory_remapped, title_memory_written_pages,
    writing as kernel_will_write,
};

#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    hayt_core::under_wine()
}

#[cfg(target_os = "macos")]
pub(crate) fn under_wine() -> bool {
    shader_cache::under_wine()
}

#[cfg(any(windows, target_os = "macos"))]
pub use hayt_pipeline::make_dir;
