//! Memory laid out as the title's image, for the guards' tests: only the
//! pages that are written exist.

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
};

use super::{Site, Title};

/// Past every offset the guards name.
const SIZE: usize = 0xB00_0000;

/// Never freed: hooks that a test placed keep its addresses.
pub(super) struct Image {
    pub(super) base: usize,
}

impl Image {
    pub(super) fn new(sites: &[&Site]) -> Self {
        // SAFETY: addresses kept for this test alone.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let image = Self { base };
        for site in sites {
            image.write(site.at, site.bytes);
        }
        image
    }

    pub(super) fn title(&self) -> Title {
        Title { base: self.base, size: SIZE }
    }

    pub(super) fn write(&self, at: usize, bytes: &[u8]) {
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
