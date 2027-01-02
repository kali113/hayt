//! Windows' timeout detection and recovery (TDR) for the host GPU, read once
//! when the host device is made.
//!
//! With `TdrLevel` 0 a GPU that stops answering is never reset: a slow or
//! hung world frame freezes the whole desktop, and the runtime never sees a
//! device removal it could report. With 1 the timeout is a blue screen. Both
//! are set by hand (often to keep slow frames from being reset), so the log
//! names them; raising `TdrDelay` is what gives slow frames room.









#[cfg(test)]
mod tests {
    use super::*;






}
