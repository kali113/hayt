//! Time of the widened-write bookkeeping at barriers in the world's shape,
//! copied and in place (`HAYT_WIDENED_IN_PLACE`): lists whose heap-writing draws name a heap of many UAV ranges, so
//! each list's history grows to ~90,000 writes over its barriers. Run this
//! test alone, in release, under Wine, with
//! `--ignored --nocapture --test-threads=1`.

use super::*;

