//! Depth textures the title also writes through unordered access (decision
//! 0007, "One host texture per texture memory"). The console allows both
//! uses of one texture (the title's shadow-map copies and its
//! material depth, written by compute and then tested as depth); the host
//! does not: a depth-stencil resource takes no unordered access, in any
//! format. Such a texture gets a writable twin, a colour texture per plane
//! (depth, stencil) that its unordered access views write, and the newer
//! contents move between the two by copies where the use changes: within
//! a list where it records the change (`HostList::transition`), and at
//! submission for each list's first use, from the side the lists before it
//! left newer. A 16-bit depth plane in the host's 32-bit float one (the
//! console's 16-bit depth with stencil) is converted on the way, so a
//! value written as 16-bit depth compares equal to the same depth
//! rasterised.
//!
//! shortcut: uses the lists do not name (shaders indexing the heap
//! themselves) move nothing; a whole twin is copied for any use of either
//! plane, also when the next pass overwrites all of it; console 24-bit
//! depth gets no twin; a copy a list owes only because it cannot know which
//! side the lists before it left newer is the submission's with
//! `HAYT_DEPTH_NO_TWIN`. Upgrade when a
//! frame trace shows such a use, or the copies (counted on the frame-rate
//! line) cost. The twin itself cannot go: the host makes no unordered view
//! of a depth-stencil resource, in any format, so the two uses cannot share
//! one texture.

use std::sync::Arc;
use std::sync::atomic::AtomicU8;

use windows::Win32::Graphics::Direct3D12::*;

use crate::resource::HostTexture;




pub(crate) struct Twin {
    /// The colour texture of each plane the depth texture has (depth, then
    /// stencil), shader-writable.
    pub(crate) planes: Vec<Arc<HostTexture>>,
    /// Which side is newer as of the lists submitted so far.
    pub(crate) newer: AtomicU8,
    /// Per plane and subresource: how its bytes go through `scratch`.
    routes: Vec<Route>,
    /// A shader-writable buffer the copies go through, in the common state
    /// between them.
    scratch: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded; the rest is atomics and data.
unsafe impl Send for Twin {}
// SAFETY: as above.
unsafe impl Sync for Twin {}

/// One subresource of one plane.
struct Route {
    plane: usize,
    /// Its index in the twin's plane texture and in the depth texture.
    twin_sub: u32,
    depth_sub: u32,
    /// Its place in the scratch buffer as the twin's texture has it.
    twin: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// As the depth texture has it, where that differs: a 16-bit depth
    /// plane the host keeps as 32-bit floats, converted.
    depth: Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
}

/// A depth texture's use in one list: the side its first use needs (made
/// newer at submission, `at_submission`), the side a later use needed while
/// the list had written nothing yet (the prelude's to make newer too, with
/// [`no_twin`]), and the side the list left newer (`None`: unchanged from
/// where it started).
pub(crate) struct Use {
    first: u8,
    late: Option<u8>,
    last: Option<u8>,
    depth: Arc<HostTexture>,
}
























#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
    use super::*;




}
