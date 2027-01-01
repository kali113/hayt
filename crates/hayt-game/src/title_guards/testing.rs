//! Memory laid out as the title's image, for the guards' tests: only the
//! pages that are written exist.

use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
};

use super::{Site, Title};

/// Past every offset the guards name.
const SIZE: usize = 0xB00_0000;
/// Each image has addresses of its own, this far from the next: the guards
/// allocate their stubs within 1 GiB of the code, and with the images of many
/// tests side by side there is no free page within that reach.
const APART: usize = 0x8000_0000;

/// `SIZE` addresses with nothing of another test's near them.
fn reserve() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x20_0000_0000);
    for _ in 0..1000 {
        let at = NEXT.fetch_add(APART, Ordering::Relaxed);
        // SAFETY: addresses kept for one test alone, or none.
        let base = unsafe { VirtualAlloc(at as *const _, SIZE, MEM_RESERVE, PAGE_NOACCESS) };
        if !base.is_null() {
            return base as usize;
        }
    }
    panic!("no addresses for an image");
}

/// Never freed: hooks that a test placed keep its addresses.
pub(crate) struct Image {
    pub(crate) base: usize,
}

impl Image {
    pub(crate) fn new(sites: &[&Site]) -> Self {
        let image = Self { base: reserve() };
        for site in sites {
            image.write(site.at, site.bytes);
        }
        image
    }

    pub(crate) fn title(&self) -> Title {
        Title { base: self.base, size: SIZE }
    }

    pub(crate) fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= SIZE);
        // SAFETY: inside the addresses kept above; the pages of these bytes
        // are made first (again changes nothing).
        unsafe {
            let made = VirtualAlloc((self.base + at) as *const _, bytes.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            assert!(!made.is_null());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + at) as *mut u8, bytes.len());
        }
    }

    /// Bytes that were written before.
    fn read(&self, at: usize, len: usize) -> Vec<u8> {
        // SAFETY: made in `write`.
        unsafe { std::slice::from_raw_parts((self.base + at) as *const u8, len) }.to_vec()
    }

    /// With any one byte of `sites` changed, `place` refuses and changes
    /// nothing at any of them.
    pub(super) fn refuses_other_code(&self, sites: &[&Site], place: unsafe fn(Title) -> Result<(), String>) {
        let all = || sites.iter().map(|s| self.read(s.at, s.bytes.len())).collect::<Vec<_>>();
        for site in sites {
            for at in site.at..site.at + site.bytes.len() {
                let was = self.read(at, 1)[0];
                self.write(at, &[was ^ 1]);
                let before = all();
                // SAFETY: the code of the test's own image, which nothing runs now.
                let why = unsafe { place(self.title()) }.expect_err("another build's code");
                assert!(why.contains("not the code"), "+{at:#x}: {why}");
                assert_eq!(all(), before, "+{at:#x}");
                self.write(at, &[was]);
            }
        }
    }
}
