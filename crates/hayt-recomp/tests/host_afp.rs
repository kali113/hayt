//! On a Mac with FEAT_AFP `hayt-native` compiles only the `_afp` paths of the translated code, the ones it takes there
//! at run time. This checks that a function the lifter clones (floating point in a loop) then gives what x86 gives,
//! built with exactly the product's flags, and that the other clone is not in the object.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::*;
use iced_x86::code_asm::*;

#[test]
fn only_the_paths_the_chip_takes_are_compiled_and_they_match_x86() {
    if !have_tools() || !hayt_recomp::native_cflags().contains(&"-DRT_HOST_AFP") {
        eprintln!("skipped: needs Rosetta 2, clang and FEAT_AFP");
        return;
    }
    let cases = vec![case("host_afp", "float_loop", Kind::Fl, |a, _| {
        let mut top = a.create_label();
        a.movq(xmm0, rcx)?;
        a.movq(xmm1, rdx)?;
        a.movdqa(xmm2, xmm0)?;
        a.mov(eax, 4u32)?;
        a.set_label(&mut top)?;
        a.mulps(xmm0, xmm1)?;
        a.addps(xmm0, xmm2)?;
        a.minps(xmm2, xmm0)?;
        a.maxps(xmm1, xmm2)?;
        a.divps(xmm0, xmm1)?;
        a.vsqrtps(xmm2, xmm2)?;
        a.dec(eax)?;
        a.jne(top)?;
        a.movups(xmmword_ptr(r8 + 16), xmm0)?;
        a.movups(xmmword_ptr(r8 + 32), xmm1)?;
        a.movups(xmmword_ptr(r8 + 48), xmm2)?;
        a.ret()
    })];
    let (dir, _) = prepare("host_afp", &cases, 0);
    write_runtime(&dir);
    let unit = std::fs::read_to_string(dir.join("unit.c")).unwrap();
    assert!(unit.contains("_afp(Cpu *c)") && unit.contains("_sw(Cpu *c)"), "the lifter did not clone:\n{unit}");
    let flags = hayt_recomp::native_cflags();
    let asm = run(Command::new("clang").args(&flags).args(["-S", "-o", "-", "-I"]).arg(&dir).arg(dir.join("unit.c")));
    assert!(!asm.lines().any(|l| l.starts_with('_') && l.contains("_sw:")), "the other clone was compiled:\n{asm}");
    run(Command::new("clang")
        .args(["-arch", "x86_64", "-O1", "-I"])
        .arg(&dir)
        .arg(dir.join("driver.c"))
        .arg("-o")
        .arg(dir.join("drv_x86")));
    run(Command::new("clang")
        .args(&flags)
        .args(["-DLIFTED", "-I"])
        .arg(&dir)
        .arg(dir.join("driver.c"))
        .arg(dir.join("unit.c"))
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(dir.join("drv_arm")));
    let run_in = |bin: &str| run(Command::new(dir.join(bin)).arg("image.bin").current_dir(&dir));
    assert_eq!(run_in("drv_x86"), run_in("drv_arm"));
}

/// What was built for a chip with FEAT_AFP must not start on one without. The chip's answer is faked here, and both the
/// runtime and an image built as a dylib of its own must stop before anything runs.
#[test]
fn code_built_for_feat_afp_stops_on_a_chip_without_it() {
    if !have_tools() || !hayt_recomp::native_cflags().contains(&"-DRT_HOST_AFP") {
        eprintln!("skipped: needs clang and FEAT_AFP");
        return;
    }
    let dir = workdir("host_afp_refused");
    write_runtime(&dir);
    std::fs::write(dir.join("rt_unit.c"), hayt_recomp::RT_UNIT_C).unwrap();
    // Answers "no such feature" in place of the chip; `sysctlbyname` is renamed to it in the file under test only.
    std::fs::write(
        dir.join("fake.c"),
        "#include <stddef.h>\n\
         int no_afp(const char *n, void *o, size_t *l, void *i, size_t s) { *(int *)o = 0; return 0; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.c"),
        "#include <stdio.h>\n#include \"rt.h\"\n\
         #ifdef UNIT\nconst RtEntry rt_table[1]; const unsigned rt_table_n = 0;\n\
         #endif\n\
         int main(void) { puts(\"ran\"); return 0; }\n",
    )
    .unwrap();
    let flags = hayt_recomp::native_cflags();
    for (under_test, unit) in [("rt_host.c", false), ("rt_unit.c", true)] {
        let build = |fake: bool| {
            let object = dir.join("under_test.o");
            let mut cmd = Command::new("clang");
            cmd.args(&flags).args(["-c", "-I"]).arg(&dir).arg(dir.join(under_test)).arg("-o").arg(&object);
            // The runtime alone, without an image of its own.
            if !unit {
                cmd.arg("-DRT_MULTI");
            }
            if fake {
                cmd.arg("-Dsysctlbyname=no_afp");
            }
            run(&mut cmd);
            let exe = dir.join("program");
            let mut cmd = Command::new("clang");
            cmd.args(&flags).arg("-I").arg(&dir).arg(dir.join("main.c")).arg(dir.join("fake.c")).arg(&object);
            if unit {
                cmd.arg("-DUNIT");
            }
            run(cmd.arg("-o").arg(&exe));
            Command::new(&exe).output().unwrap()
        };
        let here = build(false);
        assert!(here.status.success(), "{under_test} on this chip: {here:?}");
        let there = build(true);
        let said = String::from_utf8_lossy(&there.stderr);
        assert!(!there.status.success() && there.stdout.is_empty(), "{under_test} ran: {there:?}");
        assert!(said.contains("FEAT_AFP"), "{under_test}: {said}");
    }
}
