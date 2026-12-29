//! Offline shader and Metal pipeline replay. See docs/shader-replay.md.
#[cfg(any(windows, target_os = "macos"))]
#[path = "shader_probe/replay.rs"]
mod replay;

#[cfg(any(windows, target_os = "macos"))]
fn main() -> std::process::ExitCode {
    use std::{ffi::OsStr, path::Path, process::ExitCode};

    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args == [OsStr::new("--identity")] {
        println!("{}", hayt_shader::SOURCE_HASH);
        return ExitCode::SUCCESS;
    }
    if let [schedule, path, rest @ ..] = args.as_slice()
        && rest.len() <= 1
        && let Some(schedule) = schedule.to_str()
    {
        return match replay::run(schedule, Path::new(path), rest.first().map(Path::new)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("shader_probe: {error}");
                ExitCode::FAILURE
            }
        };
    }
    eprintln!("usage: shader_probe <workers|timed> <shader trace> [pipeline trace]");
    ExitCode::FAILURE
}

#[cfg(not(any(windows, target_os = "macos")))]
fn main() {
    eprintln!("Requires macOS or a Windows guest");
}
