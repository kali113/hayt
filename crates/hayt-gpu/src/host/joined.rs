//! mac: `HAYT_COALESCE_PIECES=1`:
//! the host's side of pieces joined across queues (`crate::hold::joined`).
//! What a list's bottom-of-pipe writes leave where a wait reads, what it
//! does on the CPU, the barrier lists put before a segment that joined
//! through the piece's writes or Signals, and the frame line's part.


use super::*;

/// A closed list holding one global UAV barrier, put before a segment that
/// joined its piece through another segment's bottom-of-pipe write or
/// Signal: the shaders before it have written what it reads. Reused: one
/// submission is on the host GPU at a time.
pub(super) struct BarrierList {
    list: ID3D12GraphicsCommandList,
    _allocator: ID3D12CommandAllocator,
}









#[cfg(test)]
mod tests {
    use crate::hold::ValueWait;
    use crate::queue::Written;


}
