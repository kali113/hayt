//! Instruction-form differential test. Every x86-64 form (an iced `Code`: mnemonic, operand kinds, prefixes) that the
//! lifter supports is encoded synthetically with register, immediate and memory operands (no bytes of any title),
//! wrapped in a snippet that loads the whole register file, the flags and a memory block from pseudo-random inputs,
//! runs the instruction, and dumps all of it. The x86-64 original runs under Rosetta 2 and the lifted C on arm64, and
//! every difference in a GPR, a defined flag, a ymm register or the memory block is reported with its encoding.
//!
//! `VICTORY_FORMS` picks forms by mnemonic substring (comma separated, e.g. `vpermps,shl`), `VICTORY_FORMS_BATCH`
//! sets the snippets per build (default 400), `VICTORY_FORMS_LIST=<file>` restricts to the forms named in a file of
//! `Code` names (as `hayt-recomp forms <pe>` prints them). The report goes to stderr and to
//! `<target tmp>/diff_forms/report.txt`.
#![cfg(target_os = "macos")]
#![allow(unused_variables)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use common::forms::*;
use common::*;
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, InstructionInfoFactory, IntelFormatter};

/// Differences with the x86 oracle (Rosetta 2), not with the manuals: prefix and reason.
const WAIVERS: &[(&str, &str)] = &[
    ("Shld_rm16", "count above 16 is undefined for 16-bit operands; Rosetta, Intel and AMD differ"),
    ("Shrd_rm16", "count above 16 is undefined for 16-bit operands; Rosetta, Intel and AMD differ"),
    ("Movsxd_r32_rm32", "Rosetta sign-extends the 32-bit-destination form into 64 bits; the manual says a plain 32-bit move"),
    ("Movsxd_r16_rm16", "Rosetta sign-extends the 16-bit-destination form; the manual says a plain 16-bit move"),
    ("Lea_", "the result is a host address, which differs between the two processes"),
    ("VEX_Vpsllvq", "Rosetta truncates the per-lane count to 32 bits"),
    ("VEX_Vpsrlvq", "Rosetta truncates the per-lane count to 32 bits"),
    ("VEX_Vcvtps2ph", "Rosetta reads the reserved bits of the immediate"),
];

/// Forms Rosetta 2 cannot run at all.
const ROSETTA_LACKS: &[&str] = &["Adcx_", "Adox_", "VEX_Vaes", "VEX_Vpclmulqdq_ymm"];

struct Mismatch {
    form: String,
    bytes: String,
    asm: String,
    inputs: (u64, u64),
    diffs: Vec<String>,
    count: usize,
}

fn slot_name(k: usize) -> String {
    const G: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    match k {
        0..=15 => G[k].to_string(),
        16 => "flags".to_string(),
        32..=95 => format!("ymm{}.q{}", (k - 32) / 4, (k - 32) % 4),
        104..=119 => format!("mem+{:#x}", (k - 104) * 8),
        _ => format!("out[{k}]"),
    }
}

fn parse(l: &str) -> Option<(String, u64, u64, Vec<u64>)> {
    let t: Vec<&str> = l.split_whitespace().collect();
    if t.len() < 3 + 128 {
        return None;
    }
    let h = |s: &str| u64::from_str_radix(s, 16).unwrap_or(0);
    Some((t[2].to_string(), h(t[0]), h(t[1]), t[3..131].iter().map(|x| h(x)).collect()))
}

/// Runs one batch; `Err` has the names of snippets that crashed one of the two builds.
fn run_batch(label: &str, forms: &[Form]) -> (Vec<Mismatch>, Vec<String>) {
    let cases: Vec<Case> = forms
        .iter()
        .map(|f| case("form", f.name.clone(), f.kind, snippet(f.bytes.clone(), f.flag_mask)))
        .collect();
    let (dir, _) = prepare(label, &cases, 0);
    write_runtime(&dir);
    let cc = |args: &[&str], out: &str, srcs: &[&str]| {
        let mut c = Command::new("clang");
        c.args(args).arg("-I").arg(&dir);
        for s in srcs {
            c.arg(dir.join(s));
        }
        run(c.arg("-o").arg(dir.join(out)));
    };
    cc(&["-arch", "x86_64", "-O1"], "drv_x86", &["driver.c"]);
    let mut flags = hayt_recomp::native_cflags();
    flags.extend(["-Wno-unused", "-DLIFTED"]);
    cc(
        &flags,
        "drv_arm",
        &["driver.c", "unit.c", "rt_host.c"],
    );
    let exec = |bin: &str, sel: Option<usize>| -> Option<String> {
        let mut c = Command::new(dir.join(bin));
        c.arg("image.bin").current_dir(&dir);
        if let Some(s) = sel {
            c.arg(s.to_string());
        }
        let o = c.output().ok()?;
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
    };
    let mut crashed = vec![];
    let (x86, arm) = match (exec("drv_x86", None), exec("drv_arm", None)) {
        (Some(x), Some(a)) => (x, a),
        _ => {
            // One snippet crashes a build: find which, run the others one by one.
            let (mut x, mut a) = (String::new(), String::new());
            for (n, f) in forms.iter().enumerate() {
                match (exec("drv_x86", Some(n)), exec("drv_arm", Some(n))) {
                    (Some(lx), Some(la)) => {
                        x.push_str(&lx);
                        a.push_str(&la);
                    }
                    (lx, la) => crashed.push(format!("{} (x86 {}, arm64 {})", f.name, if lx.is_some() { "ok" } else { "crash" }, if la.is_some() { "ok" } else { "crash" })),
                }
            }
            (x, a)
        }
    };
    let by_name: BTreeMap<&str, &Form> = forms.iter().map(|f| (f.name.as_str(), f)).collect();
    let mut bad: BTreeMap<String, Mismatch> = BTreeMap::new();
    let mut fmt = IntelFormatter::new();
    for (l, r) in x86.lines().zip(arm.lines()) {
        if l == r {
            continue;
        }
        let (Some((name, a, b, mut xw)), Some((_, _, _, mut aw))) = (parse(l), parse(r)) else { continue };
        // Signalling NaNs are ordered differently by x86 and ARM (documented, not fixed): where both sides produced a NaN
        // of the same sign in a float lane, the payload is not compared.
        let kind = by_name[name.as_str()].kind;
        if matches!(kind, Kind::WideFl | Kind::WideDb) {
            for k in (32..96).chain(104..120) {
                let (w, nan): (u32, &dyn Fn(u64) -> bool) = if kind == Kind::WideFl { (32, &|h| (h >> 23) & 0xff == 0xff && h & 0x7f_ffff != 0) } else { (64, &|h| (h >> 52) & 0x7ff == 0x7ff && h & 0xf_ffff_ffff_ffff != 0) };
                for half in 0..(64 / w) {
                    let sh = half * w;
                    let mask = if w == 32 { 0xffff_ffffu64 } else { u64::MAX };
                    let (hx, ha) = ((xw[k] >> sh) & mask, (aw[k] >> sh) & mask);
                    let sign = 1u64 << (w - 1);
                    let qnan = if w == 32 { 0x7fc0_0000u64 } else { 0x7ff8_0000_0000_0000u64 };
                    if nan(hx) && nan(ha) && (hx & sign) == (ha & sign) {
                        xw[k] = (xw[k] & !(mask << sh)) | ((hx & sign) | qnan) << sh;
                        aw[k] = (aw[k] & !(mask << sh)) | ((ha & sign) | qnan) << sh;
                    }
                }
            }
            if xw == aw {
                continue;
            }
        }
        let e = bad.entry(name.clone()).or_insert_with(|| {
            let f = by_name[name.as_str()];
            let mut dec = Decoder::with_ip(64, &f.bytes, 0, DecoderOptions::NONE);
            let mut text = String::new();
            fmt.format(&dec.decode(), &mut text);
            let diffs = (0..128)
                .filter(|&k| xw[k] != aw[k])
                .map(|k| format!("{}: x86 {:#x} arm64 {:#x}", slot_name(k), xw[k], aw[k]))
                .collect();
            Mismatch {
                form: name,
                bytes: f.bytes.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" "),
                asm: text,
                inputs: (a, b),
                diffs,
                count: 0,
            }
        });
        e.count += 1;
    }
    (bad.into_values().collect(), crashed)
}

#[test]
fn every_supported_instruction_form_matches_x86() {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    let pick: Vec<String> = std::env::var("VICTORY_FORMS")
        .map(|s| s.split(',').map(|x| x.trim().to_lowercase()).collect())
        .unwrap_or_default();
    let list: Option<BTreeSet<String>> = std::env::var("VICTORY_FORMS_LIST")
        .ok()
        .map(|p| std::fs::read_to_string(p).unwrap().split_whitespace().map(str::to_owned).collect());
    let batch: usize = std::env::var("VICTORY_FORMS_BATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(400);

    // Enumerate, encode, and keep what the lifter takes.
    let mut forms: Vec<Form> = vec![];
    let mut unsupported: BTreeMap<String, usize> = BTreeMap::new();
    let mut tried_codes = 0usize;
    let info = InstructionInfoFactory::new();
    let ctx_funcs = |bytes: &[u8]| -> Result<(), String> {
        // Lift the snippet alone: `lift_function` says whether the form is supported.
        let sn = snippet(bytes.to_vec(), 0);
        let (blob, spans) = assemble(&[case("form", "x", Kind::Wide, sn)]);
        let (b, e) = spans[0];
        let ins: Vec<_> = Decoder::with_ip(64, &blob[b as usize..e as usize], BASE + b as u64, DecoderOptions::NONE).iter().collect();
        let f = hayt_recomp::lift::FuncIn {
            begin_va: BASE + b as u64,
            end_va: BASE + e as u64,
            ins: &ins,
            tables: Default::default(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        };
        let starts: std::collections::HashSet<u64> = [BASE + b as u64].into();
        let is_func = |va: u64| starts.contains(&va);
        hayt_recomp::lift::lift_function(&hayt_recomp::lift::Ctx { image_base: BASE, is_func: &is_func, is_ro_data: None, summaries: None }, &f).map(|_| ())
    };
    for code in Code::values() {
        let mnemonic = format!("{:?}", code.mnemonic()).to_lowercase();
        if !pick.is_empty() && !pick.iter().any(|p| mnemonic.contains(p.as_str())) {
            continue;
        }
        if let Some(l) = &list {
            if !l.contains(&format!("{code:?}")) {
                continue;
            }
        }
        for (v, imm, ins) in forms_of(code) {
            tried_codes += 1;
            let Some(bytes) = encode(&ins) else { continue };
            let mut mask = defined_flags(&ins);
            // Rosetta clears OF/SF/PF differently after ptest and flags cmpxchg as dest-minus-accumulator: compare what
            // the manuals say is defined.
            if mnemonic.contains("ptest") || mnemonic.starts_with("vtestp") {
                mask &= 0x41;
            }
            if mnemonic.starts_with("cmpxchg") {
                mask = 0;
            }
            let name = format!("{code:?}_{}", forms.len());
            if let Err(e) = ctx_funcs(&bytes) {
                *unsupported.entry(format!("{code:?}: {e}")).or_default() += 1;
                continue;
            }
            forms.push(Form { name, code, bytes, flag_mask: mask, kind: kind_of(&mnemonic) });
        }
    }
    eprintln!(
        "{} variants of {} forms to run, {} variants the lifter does not support ({} forms)",
        forms.len(),
        forms.iter().map(|f| f.code).collect::<BTreeSet<_>>().len(),
        unsupported.values().sum::<usize>(),
        unsupported.len()
    );
    let mut report = String::new();
    if let Some(l) = &list {
        // What the title uses and this test did not run (an operand kind it does not build, or a form the lifter lacks).
        let ran: BTreeSet<String> = forms.iter().map(|f| format!("{:?}", f.code)).collect();
        let missing: Vec<&String> = l.iter().filter(|n| !ran.contains(*n)).collect();
        eprintln!("{} of {} listed forms were not run", missing.len(), l.len());
        report.push_str(&format!("listed forms not run ({}): {}\n", missing.len(), missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ")));
    }
    let mut mismatches = vec![];
    let mut crashes = vec![];
    let chunks: Vec<(usize, &[Form])> = forms.chunks(batch).enumerate().collect();
    let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1).min(chunks.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(usize, usize, Vec<Mismatch>, Vec<String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|_| {
                let chunks = &chunks;
                let next = &next;
                s.spawn(move || {
                    let mut local = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= chunks.len() {
                            break;
                        }
                        let (n, chunk) = chunks[i];
                        let (m, c) = run_batch(&format!("diff_forms_{n}"), chunk);
                        eprintln!("batch {n}: {} snippets, {} mismatching, {} crashing", chunk.len(), m.len(), c.len());
                        local.push((n, chunk.len(), m, c));
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    results.sort_by_key(|(n, _, _, _)| *n);
    for (_, _, m, c) in results {
        mismatches.extend(m);
        crashes.extend(c);
    }
    let waived: Vec<String> = mismatches
        .iter()
        .filter_map(|m| WAIVERS.iter().find(|(p, _)| m.form.starts_with(p)).map(|(_, why)| format!("{} ({why})", m.form)))
        .collect();
    mismatches.retain(|m| !WAIVERS.iter().any(|(p, _)| m.form.starts_with(p)));
    // Rosetta 2 raises SIGILL on these (the KAT tests run them on arm64 only).
    crashes.retain(|c| !(c.contains("x86 crash, arm64 ok") && ROSETTA_LACKS.iter().any(|p| c.starts_with(p))));
    use std::fmt::Write as _;
    let _ = writeln!(report, "forms run: {} variants; unsupported by the lifter: {} forms", forms.len(), unsupported.len());
    for (k, v) in &unsupported {
        let _ = writeln!(report, "  unsupported x{v}: {k}");
    }
    for w in &waived {
        let _ = writeln!(report, "waived {w}");
    }
    for c in &crashes {
        let _ = writeln!(report, "CRASH {c}");
    }
    for m in &mismatches {
        let _ = writeln!(
            report,
            "MISMATCH {} ({} of 300 inputs)\n  asm: {}\n  bytes: {}\n  inputs a={:#x} b={:#x}\n  {}",
            m.form,
            m.count,
            m.asm,
            m.bytes,
            m.inputs.0,
            m.inputs.1,
            m.diffs.iter().take(8).cloned().collect::<Vec<_>>().join("\n  ")
        );
    }
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("diff_forms");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("report.txt"), &report).unwrap();
    eprintln!("{report}");
    assert!(crashes.is_empty(), "snippets crashed: {crashes:?}");
    assert!(mismatches.is_empty(), "{} instruction forms differ from x86 (see the report)", mismatches.len());
}
