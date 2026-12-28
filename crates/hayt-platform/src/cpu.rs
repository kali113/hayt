//! Host and process CPU accounting on macOS, used to tell external CPU contention apart from
//! hayt's own threads (`hayt_gpu::native::cpu_watch`).

#[path = "macos/cpu.rs"]
mod imp;

pub use imp::*;
