use super::*;

const INITIAL: u8 = 0x19;

#[derive(Debug)]
enum Layout {
    Adjacent,
    Overlap,
    Mirrored,
    SharesPage,
}

struct GuestMemory {
    base: usize,
    mirror: Option<usize>,
}

impl GuestMemory {
    fn pool() -> Self {
        Self {
            base: crate::watch::tests::pool(5),
            mirror: None,
        }
    }

}


fn fill_title(at: usize, len: usize, byte: u8) {
    let _writing = crate::watch::writing(at, len);
    // SAFETY: a writable range of this fixture's guest memory.
    unsafe { (at as *mut u8).write_bytes(byte, len) };
}




