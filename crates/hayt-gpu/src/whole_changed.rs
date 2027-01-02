//! mac: `HAYT_WHOLE_CHANGED=1` (off by default): of the title memory
//! our copies take whole at each refresh because it is not tracked (views
//! of physical pages above all, `crate::shadow`), how much changed since
//! the copy last took it, in 4 KiB and 64 KiB blocks. Logged with the
//! frame line. Nothing acts on it: it says whether tracking that memory's
//! writes would save copying. Each such copy reads the title's bytes twice
//! with it on.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::RefCell;



thread_local! {
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}




#[cfg(test)]
mod tests {
    use super::*;

}
