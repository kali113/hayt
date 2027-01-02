//! Texture refreshes and the eviction pass made cheaper (`HAYT_NMT_TEX`, off by
//! default), and a line beside the `serial path`
//! one that splits their time.
//!
//! `HAYT_NMT_TEX`, a comma list of these words (any of them counts too):
//!
//! - unset, `0` or `off`: as before, no line.
//! - `count`: as before, and the line every five seconds: the texture
//!   refreshes' thread time split into reading title memory, hashing,
//!   comparing with kept bytes and detiling; the upload list's gathering and
//!   recording on the submitting thread; the eviction pass's parts. The
//!   baseline to compare the others with.
//! - `compare`: a tracked texture's subresource
//!   that shares its pages with other data is told changed by comparing its
//!   bytes with the bytes kept from its last detile, not by hashing them
//!   (BLAKE3 under Rosetta: about 0.45 GB/s; a compare runs at memory
//!   speed). At most [`KEPT_BUDGET`] kept in all, [`KEPT_MOST`] per
//!   subresource; past that, hashed as before.
//! - `micro`: whole
//!   256-byte micro tiles are detiled one at a time
//!   (`hayt_formats::texture::set_microtiles`).
//! - `evict` (a sweep once a second): the eviction pass gives up textures and copies at most
//!   every [`evict_ms`] (`HAYT_NMT_EVICT_MS`, default 1000), and every
//!   frame while the last full pass found the card or the computer short of
//!   memory. The use stamps it takes from the heaps' read marks are still
//!   taken every frame (the upload list brings up only textures read
//!   lately), from a table of the host textures kept since the last full
//!   pass; a read texture not in it walks the title textures as before.
//! - `1` or `all`: all of them.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{ AtomicUsize, Ordering::Relaxed};



















static KEPT_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The bytes of a subresource as last detiled, inside [`KEPT_BUDGET`].
pub(crate) struct Kept(Box<[u8]>);


impl Drop for Kept {
    fn drop(&mut self) {
        KEPT_BYTES.fetch_sub(self.0.len(), Relaxed);
    }
}





#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }







}
