//! Memory laid out as the title's image, for the guards' tests: only the
//! pages that are written exist.

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
};

use super::{Site, Title};

/// Past every offset the guards name.
const SIZE: usize = 0xB00_0000;
/// Left free behind an image, for the stubs the guards allocate near it: with
/// the images of many tests side by side there is no such page within reach.
const GAP: usize = 0x100_0000;

/// `SIZE` addresses with [`GAP`] free behind them.
fn reserve() -> usize {
    loop {
        // SAFETY: addresses that are reserved, given back and reserved again.
        unsafe {
            let all = VirtualAlloc(std::ptr::null(), SIZE + GAP, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!all.is_null());
            assert_ne!(VirtualFree(all, 0, MEM_RELEASE), 0);
            // Another test's thread may have taken them in between.
            if !VirtualAlloc(all, SIZE, MEM_RESERVE, PAGE_NOACCESS).is_null() {
                return all as usize;
            }
        }
    }
}

/// Never freed: hooks that a test placed keep its addresses.
pub(super) struct Image {
    pub(super) base: usize,
}

impl Image {
    pub(super) fn new(sites: &[&Site]) -> Self {
        let image = Self { base: reserve() };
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
