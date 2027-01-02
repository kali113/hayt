//! mac (title writes under a flight's heap views, 30 November): a flight's
//! plan takes what a heap's unordered views reach (`Host::relay_plan`,
//! `crate::bindless::written_reach`) only where a pipeline of its lists may
//! write through that heap: `HostShader::heap_writes`, a view for unordered
//! access made from the heap itself (`crate::draw` calls
//! `HostList::defer_heap`). A heap its pipelines only read through
//! (`HostList::defer_heap_reads`) adds nothing: those shaders write only
//! through table and root views, which their lists declare. Until this
//! change every heap-indexing pipeline put the census in the plan, and title
//! copies, declarations on copies that are not aliased, and the shared
//! marks' looks waited for flights that could not write there.
//!
//! `HAYT_RELAY_HEAPS_ALL=1` takes the census for every heap again.
//! `verify2`: the census left out is kept with the plan
//! ([`super::Plan::heaps_left`]); a page the landing found written outside
//! the plan inside it is counted ([`verify_outside`], must be 0).
//!
//! Its own file and log parts ([`line_part`], [`verify_part`]) so the
//! relay's long format strings and counter arrays stay as other changes left
//! them.








/// Tests: [`verify_outside`]'s pages over the run.
#[cfg(test)]
pub(crate) fn verify_inside() -> u64 {
    V_INSIDE_ALL.load(Relaxed)
}


