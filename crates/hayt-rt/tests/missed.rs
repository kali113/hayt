//! Title code the lifter has no function for, reached through the dispatcher: the fallback translates it at run time.
//! A Windows DLL built from the two fixtures is lifted, every export is then taken out of the dispatch table, and the
//! exports still have to give the right results: among themselves, into lifted code, through imports and callbacks.
//!
//! One test: the runtime keeps its state in the dylib, so one host per process.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use hayt_recomp::{image::Image, lift_image};
use hayt_rt::{Binding, Cpu, Host, Import, call_guest};

fn run(cmd: &mut Command) {
    let out = cmd.output().unwrap_or_else(|e| panic!("spawn {cmd:?}: {e}"));
    assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

extern "C" fn host_add3(a: u64, b: u64, c: u64) -> u64 {
    a + b + c
}
extern "C" fn host_mix(a: u64, b: f64, c: u64, d: f32, e: u64, f: f64) -> f64 {
    (a + c + e) as f64 + b * 2.0 + d as f64 + f * 0.5
}
extern "C" fn host_sum8(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64) -> u64 {
    a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h
}
extern "C" fn host_callback(cb: u64, x: u64) -> u64 {
    call_guest(cb, &[x, 2.5f64.to_bits()], 0b10).0
}
extern "C" fn host_puts(_: u64) -> i32 {
    1
}

/// The bits of this thread's FPCR the runtime switches: FIZ, AH, the rounding mode and FZ.
fn float_mode() -> u64 {
    let v: u64;
    // SAFETY: reads the calling thread's floating-point control register.
    unsafe { std::arch::asm!("mrs {}, fpcr", out(reg) v) };
    v & (3 | 3 << 22 | 1 << 24)
}

static MISSED: AtomicU64 = AtomicU64::new(0);
unsafe extern "C" fn fallback(c: *mut Cpu, target: u64) {
    MISSED.fetch_add(1, Ordering::Relaxed);
    assert_eq!(float_mode(), 0, "the fallback is host code");
    // SAFETY: forwarded from the runtime.
    unsafe { hayt_rt::run_missed(c, target) }
        .expect("an address outside the title's code")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(float_mode(), 0, "back from the title's code");
}

/// Sets the title's MXCSR.
const MODE_C: &str = "__declspec(dllexport) void t_mode(unsigned v) { __asm__ volatile(\"ldmxcsr %0\" : : \"m\"(v)); }\n";

/// Builds the two fixtures and [`MODE_C`] into one DLL.
fn build_dll(root: &Path, dir: &Path) {
    let fixtures = root.join("crates/hayt-recomp/tests/fixtures");
    run(Command::new("/opt/homebrew/opt/llvm/bin/llvm-dlltool")
        .args(["-m", "i386:x86-64", "-d"])
        .arg(fixtures.join("host.def"))
        .arg("-l")
        .arg(dir.join("libhost.a")));
    let cc = |args: &[&str], from: &Path, to: &str| {
        let common = ["-O1", "-funwind-tables", "-fno-vectorize", "-fno-slp-vectorize", "-fno-builtin", "-fno-math-errno", "-ffreestanding"];
        run(Command::new(root.join("tools/macos/gnullvm-cc.sh")).args(common).args(args).arg("-o").arg(dir.join(to)).arg(from));
    };
    cc(&["-c", "-DDllMain=other_main"], &fixtures.join("testpe.c"), "testpe.o");
    cc(&["-c"], &fixtures.join("hostprobe.c"), "hostprobe.o");
    std::fs::write(dir.join("mode.c"), MODE_C).unwrap();
    cc(&["-c"], &dir.join("mode.c"), "mode.o");
    run(Command::new(root.join("tools/macos/gnullvm-cc.sh"))
        .args(["-nostdlib", "-shared", "-Wl,--entry=DllMain", "-o"])
        .arg(dir.join("missed.dll"))
        .args([dir.join("testpe.o"), dir.join("hostprobe.o"), dir.join("mode.o")])
        .arg(format!("-L{}", dir.display()))
        .arg("-lhost"));
}

fn build_dylib(dir: &Path) {
    run(Command::new("clang")
        .args(hayt_recomp::native_cflags())
        .args(["-Wno-unused", "-dynamiclib", "-I"])
        .arg(dir)
        .args([dir.join("unit.c"), dir.join("rt_host.c")])
        .arg("-o")
        .arg(dir.join("libtitle.dylib")));
}

#[test]
fn missed_functions_run_translated_beside_the_lifted_ones() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("missed");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    build_dll(&root, &dir);
    let pe = std::fs::read(dir.join("missed.dll")).unwrap();
    let image = Image::parse(&pe).unwrap();
    let unit = lift_image(&image).unwrap();
    // The table's lines are `  { 0x<rva>, <function>, <pad> },`.
    let exports: Vec<String> =
        image.info.exports.iter().filter(|e| e.name.as_deref() != Some("DllMain")).filter_map(|e| Some(format!("  {{ {:#x}, ", e.rva?))).collect();
    let (code, table) = unit.c.split_at(unit.c.find("const RtEntry rt_table[] = {").unwrap());
    let kept: Vec<&str> = table.lines().filter(|l| !exports.iter().any(|e| l.starts_with(e.as_str()))).collect();
    let entries = kept.iter().filter(|l| l.starts_with("  { 0x")).count();
    assert!(kept.len() + exports.len() >= table.lines().count() && entries > 0);
    let table = kept.join("\n");
    let count = table.find("rt_table_n = ").unwrap() + 13;
    let table = format!("{}{entries};\n{}", &table[..count], table[count..].split_once(";\n").map_or("", |r| r.1));
    std::fs::write(dir.join("unit.c"), format!("{code}{table}\n")).unwrap();
    std::fs::write(dir.join("rt.h"), hayt_recomp::lift::RT_HEADER).unwrap();
    std::fs::write(dir.join("rt_host.c"), hayt_recomp::RT_HOST_C).unwrap();
    build_dylib(&dir);

    let typed = |name, f: *const std::ffi::c_void, sig| Import { name, binding: Binding::Typed(f, sig) };
    let imports = [
        typed("host_add3", host_add3 as *const _, "iii>i"),
        typed("host_mix", host_mix as *const _, "idifid>d"),
        typed("host_sum8", host_sum8 as *const _, "iiiiiiii>i"),
        typed("host_callback", host_callback as *const _, "ii>i"),
        typed("host_puts", host_puts as *const _, "i>w"),
    ];
    let host = Host::load(&dir.join("libtitle.dylib"), &pe, &imports).expect("load");
    host.set_fallback(fallback);
    let call = |name: &str, args: &[u64]| host.call(name, args).unwrap();

    // Imports, an import's callback into another missed function, stack arguments, floating point.
    let n = 5u64;
    let want = (3 * n + 3) + ((3.0 * n as f64 + 21.25) * 1000.0) as u64 + (140 + 8 * n) + (n * n + 2);
    assert_eq!(call("guest_run", &[n]), want);
    assert_eq!(MISSED.load(Ordering::Relaxed), 2, "guest_run and its callback");
    assert_eq!(call("guest_teb_self", &[]), host.teb as u64);
    assert_eq!(call("guest_indirect", &[host.export("t_fact").unwrap(), 9]), 362_880 + 1);

    let helper = |x: u64| x.wrapping_mul(3).wrapping_add(x >> 2);
    for (a, b) in [(0u64, 1u64), (7, 3), (1 << 40, 12345), (u64::MAX - 5, 99), (0x1234_5678_9abc, 1 << 33)] {
        assert_eq!(call("t_add3", &[a, b, 5]), a.wrapping_add(b).wrapping_add(5));
        let x = (a ^ a >> 13).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(7);
        assert_eq!(call("t_mix", &[a, b]), x.wrapping_add(b.wrapping_mul(31)).wrapping_sub(x & b));
        assert_eq!(call("t_calls", &[a, b]), helper(a).wrapping_add(helper(b).wrapping_mul(5)), "a call of lifted code");
        let (mut p, mut q) = (a, b);
        while q != 0 {
            (p, q) = (q, p % q);
        }
        assert_eq!(call("t_gcd", &[a, b]), p);
        assert_eq!(call("t_sdiv", &[a, b]) as i64, a as i64 / b as i64 + a as i64 % b as i64);
        assert_eq!(call("t_min", &[a, b]) as i64, (a as i64).min(b as i64));
        assert_eq!(host.call_ex("t_itof", &[a], 0).unwrap().1, (a as i64 as f64).to_bits());
    }
    assert_eq!(call("t_fact", &[20]), 2_432_902_008_176_640_000);
    assert_eq!(call("t_fib", &[80]), 23_416_728_348_467_685);
    let switch = [11, 107, 2 ^ 0x55, helper(3), 4444, 5 << 9, !6, 77, 16];
    for (x, want) in switch.into_iter().enumerate() {
        assert_eq!(call("t_switch", &[x as u64]), want, "t_switch({x})");
    }
    let bytes: Vec<u8> = (0..200).map(|i| (i * 7) as u8).collect();
    let sum: u64 = bytes.iter().zip(1..).map(|(&b, i): (_, u64)| u64::from(b) * i).sum();
    assert_eq!(call("t_sum_bytes", &[bytes.as_ptr() as u64, 200]), sum);
    let mut words = [0u32; 50];
    call("t_fill", &[words.as_mut_ptr() as u64, 50, 1000]);
    assert!(words.iter().zip(0..).all(|(&w, i)| w == 1000 + i * 3));
    let (a, b) = ([1.5, -2.25, 1e300, 0.1], [4.0, 8.5, 1e-300, 0.3]);
    let dot = a.iter().zip(&b).fold(0.0, |s, (x, y)| s + x * y);
    assert_eq!(host.call_ex("t_dot", &[a.as_ptr() as u64, b.as_ptr() as u64, 4], 0).unwrap().1, f64::to_bits(dot));
    let lerp = 1.25f32 + (9.7f32 - 1.25) * 0.3;
    let args = [1.25f64, 9.7, 0.3].map(f64::to_bits);
    assert_eq!(host.call_ex("t_lerp", &args, 0b111).unwrap().1, f64::from(lerp).to_bits());
    let args = [3.1f64, 4.2].map(f64::to_bits);
    assert_eq!(host.call_ex("t_hyp", &args, 0b11).unwrap().1, (3.1f64 * 3.1 + 4.2 * 4.2).sqrt().to_bits());

    // A mode one missed function sets is there when the next one runs, and never in the host.
    let args = [1.0f64, 2.0, 0.1].map(f64::to_bits);
    let lerp = || f64::from_bits(host.call_ex("t_lerp", &args, 0b111).unwrap().1);
    assert_eq!(lerp(), f64::from(1.1f32));
    call("t_mode", &[0x1f80 | 3 << 13]);
    assert_eq!(float_mode(), 0);
    assert_eq!(lerp(), f64::from(1.1f32.next_down()), "rounds toward zero");
    call("t_mode", &[0x1f80]);
    assert_eq!(lerp(), f64::from(1.1f32));
}
