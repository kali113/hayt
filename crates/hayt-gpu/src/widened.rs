//! GPU refreshes of widened three-channel buffer views after UAV writes.
//!
//! D3DMetal reads `R32G32B32` SRVs as `R32G32`. Their host views therefore use
//! a separate 16-byte-element copy. A raw or typed UAV still writes the normal
//! 12-byte shadow, so a buffer barrier also widens the overlapping elements
//! before a later SRV in the same submission reads them.
























#[cfg(test)]
mod line_tests {
    #[test]
    fn the_history_line_names_both_counts() {
        assert_eq!(
            super::line(3, true, [0.0, 0.0, 55.0, 99.5]),
            "widened RGB32 views: 3 live; barrier history copies 0.0/frame (0.00 MB), \
             skipped 55.0/frame (99.50 MB saved) (HAYT_WIDENED_IN_PLACE=1)"
        );
    }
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
