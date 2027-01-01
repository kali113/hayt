//! Builds the x86-64 test programs beside this file and runs each under `hayt-native`.
//!
//! No test harness: a case that cannot run here prints `NOT RUN` and why, which a captured test would hide.
//! Needs an Apple Silicon Mac; the C programs need mingw-w64, the C++ ones llvm and lld, the video one ffmpeg.
//! The Microsoft C++ runtime cases also need `HAYT_MSVC_RUNTIME_DIR`, a folder outside the repository that
//! holds `vcruntime140.dll` and `vcruntime140_1.dll` (never committed).
//! `cargo test -p hayt-native --test pe_programs -- <name part>` runs the matching cases only.

use std::path::{Path, PathBuf};
use std::process::Command;

const MINGW: &str = "x86_64-w64-mingw32-gcc";
const DLLTOOL: &str = "x86_64-w64-mingw32-dlltool";

#[derive(Clone, Copy)]
enum Kind {
    /// A C program built by mingw-w64 against the import libraries named.
    C(&'static [&'static str]),
    /// An MSVC-ABI source (C, C++ or assembly) linked by lld against the Microsoft runtime's exports, run with
    /// the runtime DLLs.
    Msvc,
    /// The same, but run without them: the host provides the imports.
    MsvcHost,
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    source: &'static str,
    kind: Kind,
}

const fn c(name: &'static str, source: &'static str, libs: &'static [&'static str]) -> Case {
    Case { name, source, kind: Kind::C(libs) }
}

const CASES: &[Case] = &[
    c("crt", "crt_test.c", &["crt_test", "msvcrt"]),
    c("crt_batch_b", "crt_batch_b_test.c", &["crt_batch_b_test", "msvcrt"]),
    c("final_real", "final_real_test.c", &["final_real_test", "msvcrt"]),
    c("group6_audio_misc", "group6_audio_misc_test.c", &["group6_audio_misc_test", "msvcrt"]),
    c("group6_base", "group6_base_test.c", &["group6_base_test", "msvcrt"]),
    c("groups_345", "groups_345_test.c", &["groups_345_test", "msvcrt"]),
    c("libhttpclient", "libhttpclient_test.c", &["libhttpclient_test", "msvcrt"]),
    c("msvcp_base", "msvcp_base_test.c", &["msvcp_base_test", "msvcrt"]),
    c("vcruntime", "vcruntime_test.c", &["vcruntime_test", "msvcrt"]),
    c("win32_core", "win32_core_test.c", &["win32_core_test", "msvcrt"]),
    c("win32_sync_ext", "win32_sync_ext_test.c", &["win32_sync_ext_test", "msvcrt"]),
    c("ws2_32", "ws2_32_test.c", &["ws2_32_test", "msvcrt"]),
    c("waits", "waits_test.c", &["msvcrt"]),
    c("onexit", "onexit_test.c", &["onexit_test"]),
    c("loopback_only", "net_test.c", &["ws2_32_test", "msvcrt"]),
    c("mf_video", "mf_video_test.c", &["mfplat", "mfreadwrite"]),
    c("d3d12_triangle", "d3d12_triangle.c", &["d3d12_xs", "user32"]),
    c("tiny_dll", "tiny_dll_caller.c", &["tiny_dll"]),
    Case { name: "cxx_eh_fh3", source: "msvc_cxx_eh_test.cpp", kind: Kind::Msvc },
    Case { name: "cxx_eh_fh3_hard", source: "msvc_cxx_eh_hard_test.cpp", kind: Kind::Msvc },
    Case { name: "seh_host", source: "msvc_seh_test.c", kind: Kind::MsvcHost },
    Case { name: "seh_runtime_dll", source: "msvc_seh_test.c", kind: Kind::Msvc },
    Case { name: "faults", source: "msvc_fault_test.c", kind: Kind::MsvcHost },
    Case { name: "cxx_eh_fh4", source: "msvc_fh4_test.S", kind: Kind::Msvc },
];

enum Outcome {
    Passed,
    NotRun(String),
    Failed(String),
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        for case in CASES {
            println!("{}: test", case.name);
        }
        return;
    }
    let filter = args.iter().find(|a| !a.starts_with('-'));
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pe_programs");
    std::fs::create_dir_all(&dir).expect("creating the build folder");
    let (mut passed, mut not_run, mut failed) = (0, 0, 0);
    for case in CASES {
        if filter.is_some_and(|f| !case.name.contains(f.as_str())) {
            continue;
        }
        match run_case(case, &dir.join(case.name)) {
            Outcome::Passed => {
                passed += 1;
                println!("test {} ... ok", case.name);
            }
            Outcome::NotRun(why) => {
                not_run += 1;
                println!("test {} ... NOT RUN: {why}", case.name);
            }
            Outcome::Failed(why) => {
                failed += 1;
                println!("test {} ... FAILED\n{why}", case.name);
            }
        }
    }
    println!("\npe_programs: {passed} passed, {failed} failed, {not_run} NOT RUN");
    if failed != 0 {
        std::process::exit(1);
    }
}

fn run_case(case: &Case, dir: &Path) -> Outcome {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Outcome::NotRun("hayt-native runs on Apple Silicon Macs only".into());
    }
    std::fs::create_dir_all(dir).expect("creating the case folder");
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let exe = dir.join(format!("{}.exe", case.name));
    let host = env!("CARGO_BIN_EXE_hayt-native");
    let mut run = if case.name == "loopback_only" {
        // The system refuses anything else too, so a hole in the host's rule sends no packet.
        let mut sandboxed = Command::new("sandbox-exec");
        sandboxed.arg("-p").arg(
            "(version 1)(allow default)(deny network-outbound (remote ip))\
             (allow network-outbound (remote ip \"localhost:*\"))",
        );
        sandboxed.arg(host);
        sandboxed
    } else {
        Command::new(host)
    };
    run.arg("run").arg(&exe).current_dir(dir);
    let built = match case.kind {
        Kind::C(libs) => build_c(case, libs, &sources, dir, &exe, &mut run),
        Kind::Msvc | Kind::MsvcHost => build_msvc(case, &sources, dir, &exe, &mut run),
    };
    if let Err(outcome) = built {
        return outcome;
    }
    match run.output() {
        Err(e) => Outcome::Failed(format!("starting hayt-native: {e}")),
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            // A program that ends in `ExitProcess` reports by its exit code alone.
            let result_ok = stdout.lines().filter_map(|l| l.strip_prefix("result=")).all(|r| r.starts_with("0 "));
            if out.status.success() && result_ok {
                Outcome::Passed
            } else {
                let stderr = String::from_utf8_lossy(&out.stderr);
                let tail: Vec<&str> = stderr.lines().filter(|l| !l.starts_with("rt: unresolved")).collect();
                Outcome::Failed(format!(
                    "{}\n{stdout}{}",
                    out.status,
                    tail[tail.len().saturating_sub(15)..].join("\n")
                ))
            }
        }
    }
}

/// `Ok` if the tool ran and succeeded; a missing tool is `NotRun`.
fn tool(mut command: Command) -> Result<(), Outcome> {
    let program = command.get_program().to_string_lossy().into_owned();
    match command.output() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(Outcome::NotRun(format!("{program} is not installed"))),
        Err(e) => Err(Outcome::Failed(format!("starting {program}: {e}"))),
        Ok(out) if !out.status.success() => {
            Err(Outcome::Failed(format!("{program}: {}", String::from_utf8_lossy(&out.stderr))))
        }
        Ok(_) => Ok(()),
    }
}

fn import_library(def: &Path, out: &Path) -> Result<(), Outcome> {
    let mut command = Command::new(DLLTOOL);
    command.arg("-d").arg(def).arg("-l").arg(out);
    tool(command)
}

fn mingw() -> Command {
    let mut command = Command::new(MINGW);
    command.args(["-O2", "-nostdlib", "-ffreestanding", "-fno-builtin", "-fno-tree-loop-distribute-patterns"]);
    command
}

fn build_c(
    case: &Case,
    libs: &[&str],
    sources: &Path,
    dir: &Path,
    exe: &Path,
    run: &mut Command,
) -> Result<(), Outcome> {
    for lib in libs {
        let def = sources.join(format!("{lib}.def"));
        if def.exists() {
            import_library(&def, &dir.join(format!("lib{lib}.a")))?;
        }
    }
    match case.name {
        "tiny_dll" => {
            let dlls = dir.join("dlls");
            std::fs::create_dir_all(&dlls).expect("creating the DLL folder");
            let mut command = mingw();
            command.args(["-shared", "-e", "0"]).arg(sources.join("tiny_dll.c")).arg("-o").arg(dlls.join("tiny_dll.dll"));
            command.arg(format!("-Wl,--out-implib,{}", dir.join("libtiny_dll.a").display()));
            tool(command)?;
            run.arg("--dll-dir").arg(dlls);
        }
        "d3d12_triangle" => {
            // The script writes its header beside itself.
            let script = dir.join("gen_rdna2_shaders.py");
            std::fs::copy(sources.join("gen_rdna2_shaders.py"), &script).expect("copying the shader generator");
            let mut python = Command::new("python3");
            python.arg("-I").arg(&script);
            tool(python)?;
            let metal = dir.join("metal");
            let mut bridge = Command::new("sh");
            bridge.arg(sources.join("../../../tools/macos/build-metal-bridge.sh")).arg(&metal).arg("none");
            bridge.current_dir(sources.join("../../.."));
            tool(bridge)?;
            run.env("HAYT_METAL_DYLIB", metal.join("arm64-unix/hayt_metal.dylib"));
        }
        "mf_video" => {
            let mut ffmpeg = Command::new("ffmpeg");
            ffmpeg.args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x00ff00:s=64x64:r=10:d=0.5"]);
            ffmpeg.args(["-f", "lavfi", "-i", "sine=f=440:d=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p"]);
            ffmpeg.args(["-c:a", "aac", "-shortest"]).arg(dir.join("hayt_test_video.mp4"));
            tool(ffmpeg)?;
        }
        _ => {}
    }
    let mut command = mingw();
    command.arg("-I").arg(dir).args(["-Wl,--subsystem,console", "-e", "_start"]);
    if case.name == "mf_video" {
        command.arg("-Dmain=_start");
    }
    command.arg(sources.join(case.source)).arg("-L").arg(dir);
    command.args(libs.iter().map(|l| format!("-l{l}"))).args(["-lkernel32", "-o"]).arg(exe);
    tool(command)
}

fn build_msvc(case: &Case, sources: &Path, dir: &Path, exe: &Path, run: &mut Command) -> Result<(), Outcome> {
    let runtime = match case.kind {
        Kind::MsvcHost => None,
        _ => match std::env::var_os("HAYT_MSVC_RUNTIME_DIR") {
            Some(dir) => Some(PathBuf::from(dir)),
            None => {
                return Err(Outcome::NotRun("set HAYT_MSVC_RUNTIME_DIR to the Microsoft runtime DLLs' folder".into()));
            }
        },
    };
    let llvm = |name: &str| {
        let homebrew = Path::new("/opt/homebrew/opt/llvm/bin").join(name);
        if homebrew.exists() { homebrew } else { PathBuf::from(name) }
    };
    let mut libs = Vec::new();
    for (dll, exports) in [
        ("vcruntime140", "_CxxThrowException\n__CxxFrameHandler3\n__C_specific_handler\n"),
        (
            "kernel32",
            "RaiseException\nExitProcess\nAddVectoredExceptionHandler\nRemoveVectoredExceptionHandler\n\
             VirtualAlloc\nVirtualProtect\n",
        ),
        ("vcruntime140_1", "__CxxFrameHandler4\n"),
    ] {
        let def = dir.join(format!("{dll}.def"));
        std::fs::write(&def, format!("LIBRARY {dll}\nEXPORTS\n{exports}")).expect("writing a .def");
        let lib = dir.join(format!("{dll}.lib"));
        let mut command = Command::new(llvm("llvm-dlltool"));
        command.args(["-m", "i386:x86-64", "-d"]).arg(&def).arg("-l").arg(&lib);
        tool(command)?;
        libs.push(lib);
    }
    let object = dir.join("test.obj");
    let cpp = case.source.ends_with(".cpp");
    let mut compile = Command::new(llvm(if cpp { "clang++" } else { "clang" }));
    compile.args(["-target", "x86_64-pc-windows-msvc", "-c"]);
    if cpp {
        compile.args(["-O1", "-fno-builtin", "-ffreestanding", "-fexceptions", "-fcxx-exceptions"]);
    } else if case.source.ends_with(".c") {
        compile.args(["-O1", "-fno-builtin", "-ffreestanding", "-fms-extensions", "-fms-compatibility", "-fasync-exceptions"]);
    }
    compile.arg(sources.join(case.source)).arg("-o").arg(&object);
    tool(compile)?;
    let lld = Path::new("/opt/homebrew/opt/lld/bin/lld-link");
    let mut link = Command::new(if lld.exists() { lld } else { Path::new("lld-link") });
    link.args(["/entry:_start", "/subsystem:console", "/nodefaultlib"]).arg(&object).args(libs);
    link.arg(format!("/out:{}", exe.display()));
    tool(link)?;
    if let Some(runtime) = runtime {
        run.arg("--dll-dir").arg(runtime);
    }
    Ok(())
}
