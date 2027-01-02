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
    use crate::hold::joined::JoinFlags;
    use crate::queue::Written;

    /// A list's writes and batch flags reflect its deferred steps,
    /// for `leaves` (the last write that reaches the wait decides) and our
    /// steps; then the two lists run as one piece with a barrier between.
    #[test]
    fn leaves_and_join_flags_follow_the_lists_steps() {
        let Some(host) = super::host() else { return };
        let (Ok(producer), Ok(consumer)) = (host.new_list(), host.new_list()) else { return };
        let mut word = 0u64;
        let addr = (&raw mut word) as u64;
        let ge = |reference| ValueWait { address: addr, bytes: 8, comparison: 7, reference, mask: u64::MAX };
        assert_eq!(producer.leaves(&ge(5)), None, "no write");
        producer.defer_write(addr as *mut u8, Written::Value(7), 8);
        assert_eq!(producer.leaves(&ge(5)), Some(Some(true)));
        assert_eq!(producer.leaves(&ge(9)), Some(Some(false)));
        let low = ValueWait { bytes: 4, mask: 0xffff_ffff, ..ge(7) };
        assert_eq!(producer.leaves(&low), Some(Some(true)), "a 64-bit write over a 32-bit wait");
        producer.defer_write(addr as *mut u8, Written::GpuTimestamp, 8);
        assert_eq!(producer.leaves(&ge(5)), Some(None), "a timestamp is not known now");
        producer.defer_write((addr + 4) as *mut u8, Written::Value(1), 4);
        assert_eq!(producer.leaves(&ge(5)), Some(None), "part of the bytes");
        producer.defer_write(addr as *mut u8, Written::Value(9), 8);
        assert_eq!(producer.leaves(&ge(9)), Some(Some(true)));
        assert_eq!(producer.leaves(&ValueWait { address: addr + 8, ..ge(1) }), None, "the next word");

        assert_eq!(producer.join_flags(), JoinFlags::default());
        let src = [0x22u8; 16];
        let mut dst = [0u8; 16];
        producer.defer_copy(dst.as_mut_ptr(), src.as_ptr(), 16);
        let p = producer.join_flags();
        assert!(p.title_copy && p.cpu_read && !p.gpu_write && !p.after && !p.uploads && !p.lands);
        consumer.defer_after(|| {});
        let c = consumer.join_flags();
        assert!(c.after);
        assert!(crate::hold::joined::may_join(p, c));
        assert!(!crate::hold::joined::may_join(c, p));

        producer.close();
        consumer.close();
        host.run(&[&producer, &consumer], None, &[false, true]);
        assert_eq!(word, 9);
        assert_eq!(dst, src);
        assert!(!host.joined_barriers(1).is_empty(), "the barrier list was made");
    }

    #[test]
    fn a_joined_piece_keeps_its_barriers_by_part() {
        let Some(host) = super::host() else { return };
        let lists: Vec<_> = (0..3).filter_map(|_| host.new_list().ok()).map(std::sync::Arc::new).collect();
        if lists.len() < 3 {
            return;
        }
        let parts = super::copy_order_parts(lists.iter().cloned().zip([true, true, false]).collect());
        // Without `HAYT_COPY_ORDER=split` in the test, one part: its first
        // list has no barrier before it.
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].1, [false, true, false]);
        for l in &lists {
            l.close();
        }
    }
}
