//! GPU refreshes of widened three-channel buffer views after UAV writes.
//!
//! D3DMetal reads `R32G32B32` SRVs as `R32G32`. Their host views therefore use
//! a separate 16-byte-element copy. A raw or typed UAV still writes the normal
//! 12-byte shadow, so a buffer barrier also widens the overlapping elements
//! before a later SRV in the same submission reads them.
























#[cfg(test)]
mod line_tests {
}

#[cfg(test)]
pub(crate) mod tests {
    thread_local! {
        /// A test's choice of [`super::copy_source`] on its own thread
        /// (`None`: the environment's).
        pub(crate) static COPY_SOURCE: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }
}
