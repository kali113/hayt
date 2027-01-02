#![cfg(windows)]

use std::fs::self;
use std::path::PathBuf;

struct ScratchDir(PathBuf);

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

