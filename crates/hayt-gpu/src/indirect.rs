//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So every record is clamped on the GPU,
//! just before its execution, by a compute shader of ours (HLSL compiled by
//! the system's compiler; a 5.1 shader with its root signature inside).
//!
//! Each list also has a budget (2^27 vertex instances or threads, groups
//! counted as 64 threads, mesh groups as 128): records past it run empty,
//! so a list of thousands of garbage records cannot run for seconds
//! either.
//!
//! With a count buffer ExecuteIndirect runs only the first min(max, count)
//! records, so the clamp reads the count word and stops there: the maximum
//! can be far above the count, and the records between never run.
//!
//! With `HAYT_BATCH_CLAMPS=1` the clamps of a run of indirect draws go
//! to the host list before the one that draws ([`bound_before`]): each
//! clamp before its draw puts a dispatch of ours and three barriers between
//! every two draws, which ends and restarts the host's render pass each
//! time. With `1` a
//! run's clamps are then one dispatch ([`Pending`]): one thread walks a table of them in the order of the draws,
//! with the results and the budget of one dispatch each.
//!
//! With `HAYT_DISPATCH_CLAMPS=1` as well, the clamps of indirect
//! dispatches go there too ([`hoisting_dispatches`]). A run of them does
//! not end at the title's dispatches but at its next barrier, pipeline
//! sync, copy, clear or immediate write: by D3D12's rules arguments a
//! dispatch writes are read as such only after a barrier. The title's
//! compute lists write a table of records, put a barrier, and run hundreds
//! of indirect dispatches from it (a frame at the prison: 961 in 104 such
//! runs by the barriers a frame capture holds, each clamp a dispatch of
//! ours and three barriers before).
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension except in x where [`widest`] allows more, 2^20
//! per dispatch, one-dimensional mesh dispatches, the budget) cut
//! legitimate work beyond them; raise them if the title needs more.

use windows::Win32::Graphics::Direct3D12::*;




/// mac: `HAYT_DISPATCH_BATCH`, the clamps of a run of indirect
/// dispatches batched in the title's own host list.
pub(crate) mod dispatch_batch;

/// The most groups in x the clamp lets a dispatch run (2^20 groups in all
/// still bound it). The title's tile passes are dispatches of one group per
/// 8x4 tile of the picture, 67,440 and 47,760 for its two tile classes in a
/// frame at 2560x1440 (measured on Windows);
/// cut to 65,535, the last tiles, the lowest of the picture, never run.
/// The console runs what it is asked, and so does D3DMetal: an M5 Pro ran
/// every group of indirect dispatches up to 2^20 wide. D3D12's own limit,
/// 65,535, stays for other hosts. `HAYT_INDIRECT_WIDE=0` or `1`
/// overrides.
pub(crate) fn widest() -> u32 {
    static WIDEST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *WIDEST.get_or_init(|| {
        let wide = match std::env::var("HAYT_INDIRECT_WIDE").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => crate::shader_cache::under_wine(),
        };
        if wide { 1 << 20 } else { 65_535 }
    })
}





/// The clamp compiled by DXC at build time. D3DMetal finds a shader by the
/// `HASH` part of its container, and DXC leaves that and the container
/// digest as zeros when it cannot find `dxil.dll` to sign with, which would
/// make this shader share a cache entry with every other unsigned one. So both are checked here and set when they are zero.
#[cfg(hayt_dxc_clamp)]
fn precompiled() -> windows::core::Result<Clamp> {
    let mut bytes = include_bytes!(concat!(env!("OUT_DIR"), "/indirect-clamp.dxil")).to_vec();
    match hayt_shader::emit::sign_container(&mut bytes) {
        Ok(true) => tracing::info!("argument clamp: the compiled shader was unsigned, its digests are set"),
        Ok(false) => {}
        Err(e) => tracing::warn!(error = %e, "argument clamp: could not check the compiled shader's digests"),
    }
    from_bytes(&bytes)
}


const _: () = assert!(crate::batch::ENTRY == 10 && crate::batch::SOURCES == 4);














/// Hoisted clamps batched since the last [`flush`], recorded in a list
/// ([`HostList::clamp_batch`]) as one dispatch where their run ends: all
/// into one buffer of the drawing list's and charging one budget, reading
/// at most [`crate::batch::SOURCES`] buffers.
pub(crate) struct Pending {
    table: crate::batch::Table,
    dest: ID3D12Resource,
    budget: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pending {}










#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering;

    /// Every word the clamp `c` writes for `records` records of `kind` made
    /// from `seed` by a small generator, in one list with no count buffer.
    /// `None` without a host GPU.
    #[cfg(hayt_dxc_clamp)]
    fn clamp_all(c: &super::Clamp, kind: u32, seed: u32, records: u32) -> Option<Vec<u32>> {
        let host = super::host()?;
        let per = match kind {
            0 => 4,
            1 => 5,
            _ => 3,
        };
        let all = per * records as usize;
        let (buffer, data) = host.shared_buffer(all as u64 * 4 + 16).unwrap();
        let data = data.cast::<u32>();
        let list = host.new_list().unwrap();
        let mut state = seed;
        // SAFETY: our mapped buffer, written before the list runs and read
        // after it has; a live buffer.
        unsafe {
            for at in 0..all {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Mostly small values, now and then a wild one.
                let word = if state >> 28 == 0 { state } else { (state >> 8) % 9000 };
                data.add(at).write_volatile(word);
            }
            let spec = (kind, per as u32 * 4, records);
            let out = super::bound_with(c, &list, buffer.GetGPUVirtualAddress(), spec, None).unwrap();
            super::done(&list, &out);
            list.close();
            host.execute(&[&list]);
            let mut out_data = std::ptr::null_mut();
            out.Map(0, None, Some(&mut out_data)).unwrap();
            Some((0..all).map(|i| out_data.cast::<u32>().add(i).read_volatile()).collect())
        }
    }

    /// The precompiled clamp is the one in use when it builds, and it writes
    /// what the clamp compiled at run time writes for the same records of
    /// every kind.
    #[cfg(hayt_dxc_clamp)]
    #[test]
    #[ignore = "requires a hardware D3D12 queue and the build-time DXC shader"]
    fn hardware_uses_precompiled_clamp() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        let precompiled = super::precompiled().expect("create pipeline from the compiled clamp");
        assert!(!precompiled.words);
        assert!(!super::clamp().expect("argument clamp").words);
        let reference = super::make_fxc().or_else(|_| super::make_words()).expect("the existing clamp");
        for (kind, seed, records) in [(0, 1, 200), (1, 2, 200), (2, 3, 130), (10, 4, 70), (0, 5, 3)] {
            let new = clamp_all(&precompiled, kind, seed, records).unwrap();
            let old = clamp_all(&reference, kind, seed, records).unwrap();
            assert_eq!(new, old, "kind {kind}, {records} records");
        }
    }

















}
