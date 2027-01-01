//! Lifted title code on an arm64 host calling the real `hayt-hle`: build `hleprobe.c` into a Windows DLL
//! whose import table names `kernel32.dll` and `xgameruntime.dll`, lift it, load it into this (arm64) test
//! process and bind every import. The console runtime is `hayt-hle`'s own (`QueryApiImpl`, then a method
//! through the object's method table). `hayt-hle` has no `kernel32` of its own for these on macOS (on Windows
//! they pass through to the host), so this test stands in for them, over the platform layer's events and the
//! loader's TEB: what they check is the arguments and results across the runtime's thunks.
//!
//! One test: the runtime keeps its state in the dylib, so one host per process.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use common::{host, root, run};
use hayt_hle::modules::xgameruntime::{QueryApiImpl, XGameRuntimeInitialize};
use hayt_native_loader::{call_win64, teb};
use hayt_platform::sync::Event;
use hayt_recomp::{image::Image, lift_image};
use hayt_rt::{Binding, Cpu, Host, Import, reg};

extern "C" fn get_tick_count64() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

extern "C" fn create_event_w(_attributes: usize, manual: i32, initial: i32, _name: usize) -> u64 {
    Box::into_raw(Box::new(Event::new(manual != 0, initial != 0).unwrap())) as u64
}

extern "C" fn set_event(event: *const Event) -> i32 {
    // SAFETY: a handle `create_event_w` made and `close_handle` has not freed.
    unsafe { (*event).set() };
    1
}

extern "C" fn wait_for_single_object(event: *const Event, milliseconds: u32) -> u32 {
    // SAFETY: as above.
    let signalled = unsafe { (*event).wait(Some(Duration::from_millis(u64::from(milliseconds)))) };
    if signalled { 0 } else { 0x102 }
}

extern "C" fn close_handle(event: *mut Event) -> i32 {
    // SAFETY: as above, closed once.
    drop(unsafe { Box::from_raw(event) });
    1
}

extern "C" fn set_last_error(code: u32) {
    // SAFETY: this thread's TEB.
    unsafe { teb::last_error_slot().write(code) };
}

extern "C" fn get_last_error() -> u32 {
    // SAFETY: as above.
    unsafe { teb::last_error_slot().read() }
}

extern "C" fn is_processor_feature_present(feature: u32) -> i32 {
    i32::from(matches!(feature, 39 | 40))
}

extern "C" fn query_performance_frequency(out: *mut i64) -> i32 {
    // SAFETY: the guest's out pointer.
    unsafe { out.write_unaligned(1_000_000_000) };
    1
}

extern "C" fn current_thread_id() -> u32 {
    hayt_platform::thread::current_id()
}

/// A call through a method table: the target is a function of the host, not one the runtime knows.
unsafe extern "C" fn method(c: *mut Cpu, target: u64) {
    type Method = extern "C" fn(u64, u64, u64, u64) -> u64;
    // SAFETY: the Cpu of the call, and a `hayt-hle` method of at most four integer arguments.
    unsafe {
        let c = &mut *c;
        let f = std::mem::transmute::<usize, Method>(target as usize);
        c.r[reg::RAX] = f(c.r[reg::RCX], c.r[reg::RDX], c.r[reg::R8], c.r[reg::R9]);
        c.r[reg::RSP] += 8;
    }
}

/// Builds `hleprobe.c` and its import libraries, lifts it, and builds lifted code and runtime into a
/// dylib. Returns the PE and the dylib's path.
fn build() -> (Vec<u8>, PathBuf) {
    let root = root();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fixtures = root.join("crates/hayt-recomp/tests/fixtures");
    for lib in ["kernel32", "xgameruntime"] {
        run(Command::new("/opt/homebrew/opt/llvm/bin/llvm-dlltool")
            .args(["-m", "i386:x86-64", "-d"])
            .arg(fixtures.join(format!("{lib}.def")))
            .arg("-l")
            .arg(dir.join(format!("lib{lib}.a"))));
    }
    run(Command::new(root.join("tools/macos/gnullvm-cc.sh"))
        .args([
            "-O1",
            "-funwind-tables",
            "-fno-vectorize",
            "-fno-slp-vectorize",
            "-fno-builtin",
            "-ffreestanding",
            "-nostdlib",
            "-shared",
            "-Wl,--entry=DllMain",
            "-o",
        ])
        .arg(dir.join("hleprobe.dll"))
        .arg(fixtures.join("hleprobe.c"))
        .arg(format!("-L{}", dir.display()))
        .args(["-lkernel32", "-lxgameruntime"]));
    let pe = std::fs::read(dir.join("hleprobe.dll")).unwrap();

    let unit = lift_image(&Image::parse(&pe).unwrap()).unwrap();
    assert!(unit.failed.is_empty(), "unlifted: {:?}", unit.failed);
    std::fs::write(dir.join("unit.c"), &unit.c).unwrap();
    std::fs::write(dir.join("rt.h"), hayt_recomp::lift::RT_HEADER).unwrap();
    std::fs::write(dir.join("rt_host.c"), hayt_recomp::RT_HOST_C).unwrap();
    run(Command::new("clang")
        .args([
            "-arch",
            "arm64",
            "-O2",
            "-ffp-contract=off",
            "-Wno-unused",
            "-dynamiclib",
            "-I",
        ])
        .arg(&dir)
        .arg(dir.join("unit.c"))
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(dir.join("libtitle.dylib")));
    (pe, dir.join("libtitle.dylib"))
}

#[test]
fn lifted_code_calls_the_real_hle_on_arm64() {
    let (pe, dylib) = build();

    let typed = |name, f: *const (), sig| Import { name, binding: Binding::Typed(f as *const c_void, sig) };
    let imports = [
        typed("GetTickCount64", get_tick_count64 as *const (), ">i"),
        typed("GetCurrentThreadId", current_thread_id as *const (), ">w"),
        typed("CreateEventW", create_event_w as *const (), "iiii>i"),
        typed("SetEvent", set_event as *const (), "i>w"),
        typed("WaitForSingleObject", wait_for_single_object as *const (), "ii>w"),
        typed("CloseHandle", close_handle as *const (), "i>w"),
        typed("SetLastError", set_last_error as *const (), "i>v"),
        typed("GetLastError", get_last_error as *const (), ">w"),
        typed("IsProcessorFeaturePresent", is_processor_feature_present as *const (), "i>w"),
        typed("QueryPerformanceFrequency", query_performance_frequency as *const (), "i>w"),
        Import {
            name: "XGameRuntimeInitialize",
            binding: Binding::Typed(XGameRuntimeInitialize as *const () as *const c_void, ">w"),
        },
        Import { name: "QueryApiImpl", binding: Binding::Typed(QueryApiImpl as *const () as *const c_void, "iii>w") },
    ];

    // `load` refuses an image with an import that is not listed.
    let host = Host::load(&dylib, &pe, &imports).expect("load");
    host.set_fallback(method);
    // The loader's TEB (static TLS, last error) is the one `gs:` reads, from here on.
    host::install();
    host::attach_thread();
    let call = |name: &str, args: &[u64]| host.call(name, args).unwrap();
    assert_eq!(call("guest_teb_self", &[]), teb::current() as u64);

    // kernel32: GetTickCount64 returns a u64 in x0, and the clock does not go back.
    let mut ticks = [0u64; 2];
    assert_eq!(
        call("guest_ticks", &[ticks.as_mut_ptr() as u64, ticks[1..].as_mut_ptr() as u64]),
        1
    );
    assert!(ticks[0] <= ticks[1]);

    // CreateEventW / WaitForSingleObject / SetEvent: handles, 32-bit results and a timeout.
    let packed = call("guest_event", &[]);
    assert_eq!((packed >> 32, packed as u32), (0x102, 0), "{packed:#x}");

    // SetLastError / GetLastError: the TEB the HLE writes is the TEB the lifted code reads.
    let last = call("guest_last_error", &[0x4d2]);
    assert_eq!((last >> 32, last as u32), (0x4d2, 0x4d2), "{last:#x}");
    // QueryPerformanceFrequency writes through a pointer on the guest stack.
    assert_eq!(call("guest_qpf", &[]), 1_000_000_000);
    // AVX and AVX2 are present (feature codes 39 and 40).
    assert_eq!(call("guest_has_avx", &[]), 3);

    // xgameruntime: an object from QueryApiImpl, then a method through its method table (a thunk per slot).
    let mut id = 0u32;
    assert_eq!(call("guest_title_id", &[&raw mut id as u64]), 0);
    assert_eq!(id, hayt_hle::runtime::title().id);

    // Another thread: its own TEB, its own last error, its own id, through the loader's thread start.
    let main_thread = call("guest_thread_id", &[]);
    let export = |name| host.export(name).unwrap() as usize;
    let (last_error, teb_self, thread_id) =
        (export("guest_last_error"), export("guest_teb_self"), export("guest_thread_id"));
    let (other_thread, other_last) = std::thread::spawn(move || {
        // SAFETY (for each): an export of the lifted image taking these integer arguments.
        let last = unsafe { call_win64(last_error, &[99]) };
        assert_eq!(unsafe { call_win64(teb_self, &[]) }, teb::current() as u64);
        (unsafe { call_win64(thread_id, &[]) }, last)
    })
    .join()
    .unwrap();
    assert_ne!(main_thread, other_thread);
    assert_eq!((other_last >> 32, other_last as u32), (99, 99));
    // ... and the first thread's error is still its own.
    assert_eq!(call("guest_last_error", &[0x4d2]) >> 32, 0x4d2);
}
