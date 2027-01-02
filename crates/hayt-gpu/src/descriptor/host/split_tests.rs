//! mac: tests of a host heap whose slots have locks of their own
//! (`HAYT_HEAP_LOCKS=1`, `crate::descriptor::slots`), on the host GPU.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// What a slot shows of itself: whether it is made and holds a host
/// resource, the record `mirror` finds without the lock, its view-stride
/// entry, and the range the census has for it.
pub(super) fn shown(heap: &HostHeap, index: u32) -> (bool, bool, u64, u32, Option<crate::bindless::Range>) {
    let stride = heap.strides.as_ref().map_or(0, |(_, data)| {
        // SAFETY: a dword of the mapped table, one per slot.
        unsafe { (*data as *const u32).add(index as usize).read_volatile() }
    });
    let ready = heap.ready[index as usize].load(Ordering::Acquire);
    (heap.made(index), heap.kept(index), ready, stride, heap.viewed.range_at(index))
}

/// A title heap's records for tests: `slots` of 32 bytes, zeroed, and
/// records of distinct shader views of a buffer to copy into them as the
/// title does (as bytes).
pub(super) struct Title {
    pub(super) resource: crate::object::This,
    records: Box<[[u32; 8]]>,
    pub(super) views: Vec<[u32; 8]>,
}

// SAFETY: the resource is a title object, used from any thread as the
// title's are; the records are written and read as the title's heap is.
unsafe impl Sync for Title {}

impl Title {
    pub(super) fn new(slots: u32, views: u32) -> Title {
        const BYTES: u32 = 4096;
        let resource = crate::resource::test_buffer(u64::from(BYTES));
        let mut scratch = [0u32; 8];
        let views = (0..views)
            .map(|v| {
                // R8_UINT (format, buffer dimension, mapping, padding, first
                // element in two words, count, stride, flags, padding): 16
                // elements from another place each.
                let first = v * 8 % (BYTES - 16);
                let desc = [62, 1, 0x1688, 0, first, 0, 16, 0, 0, 0];
                crate::descriptor::create_srv(std::ptr::null(), resource, &desc, scratch.as_mut_ptr() as u64);
                scratch
            })
            .collect();
        Title { resource, records: vec![[0u32; 8]; slots as usize].into(), views }
    }

    pub(super) fn start(&self) -> u64 {
        self.records.as_ptr() as u64
    }

    pub(super) fn at(&self, index: u32) -> u64 {
        self.start() + 32 * u64::from(index)
    }

    /// Writes `record` (none: zeros) into slot `index`, its first 16 bytes
    /// (the tag, the view and its generation) in one store, as the title's
    /// 32-byte stores land them.
    pub(super) fn write(&self, index: u32, record: Option<&[u32; 8]>) {
        let zeros = [0u32; 8];
        let src = record.unwrap_or(&zeros);
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};
            let from = src.as_ptr().cast::<__m128i>();
            let to = self.at(index) as *mut __m128i;
            // SAFETY: 32 bytes of a record of ours and of a slot of `records`;
            // other threads read the slot as they read the title's heap.
            unsafe {
                _mm_storeu_si128(to.add(1), _mm_loadu_si128(from.add(1)));
                _mm_storeu_si128(to, _mm_loadu_si128(from));
            }
        }
        #[cfg(target_arch = "arm64ec")]
        {
            use std::arch::aarch64::{vld1q_u32, vst1q_u32};
            let from = src.as_ptr();
            let to = self.at(index) as *mut u32;
            // SAFETY: 32 bytes of a record of ours and of a slot of `records`;
            // upper 16B written before lower 16B (tag + view + generation).
            unsafe {
                vst1q_u32(to.add(4), vld1q_u32(from.add(4)));
                vst1q_u32(to, vld1q_u32(from));
            }
        }
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(self.resource, 0x10)(self.resource);
    }
}

/// A small generator of a thread's own.
pub(super) fn random(seed: u64) -> impl FnMut() -> u64 {
    let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed + 1);
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}



