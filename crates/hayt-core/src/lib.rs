//! Shared plumbing for every Hayt crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`profile`]: the user's title profile, the offsets the hooks need.
//! * [`console`], [`platform`], [`switch`], [`title_defaults`], [`heapprof`],
//!   [`cpu_profile`], [`frame_budget`], [`photo`]: host/runtime infrastructure.

pub mod config;
pub mod console;
pub mod cpu_profile;
pub mod diagnose;
pub mod frame_budget;
pub mod heapprof;
pub mod hle;
pub mod logging;
pub mod pad;
pub mod photo;
pub mod platform;
pub mod policy;
pub mod profile;
pub mod run_config;
pub mod switch;
pub mod title_defaults;

pub use config::{Config, normalize_host_path};
#[cfg(windows)]
pub use platform::{crossarch, native_arm64_wine, rosetta, under_mast, under_wine, wine_darwin};
pub use platform::{read_file, window_title};
pub use policy::{PolicyError, ensure_outside_repo};

/// Makes folder `dir` and its parents unless it is there. Avoids
/// `create_dir_all`'s metadata probe on an existing directory (which hits
/// Wine's mount manager on hot cache/save paths).
pub fn make_dir(dir: &std::path::Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(dir),
        made => made,
    }
}
