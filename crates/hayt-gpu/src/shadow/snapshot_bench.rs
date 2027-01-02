//! Capture time for repeated
//! declarations on one 64 MiB shadow, with segments (the default) and with
//! spans (`HAYT_SNAPSHOT_SPANS`). Run this test alone, in release, under
//! Wine, with `--ignored --nocapture --test-threads=1`.

use super::{find, register, unregister};
use crate::watch::{PAGE, tests};
use std::time::Instant;

