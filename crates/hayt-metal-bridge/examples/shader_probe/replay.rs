//! Saturated or timestamp-paced playback of live compiler attempts.
use hayt_metal_bridge::{
    bridge::{self, Bridge, Call, ONLY_CACHED, PipelineArgs, ReleaseArgs, TRACES_RAYS, text},
    pipeline_trace,
};
use hayt_shader::emit::trace::{self, Kind, Output, ResultRef};
use std::sync::{
    Barrier, OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
};
use std::time::{Duration, Instant};
use std::{collections::BTreeMap, path::Path};

fn pipeline(
    b: Bridge,
    job: &pipeline_trace::Job<'_>,
    worker: usize,
    epoch: Instant,
) -> (String, bool) {
    let a = job.attempt;
    let start = epoch.elapsed().as_nanos();
    let (ok, handle, threads, convert, build, err) = if a.kind & !(ONLY_CACHED | TRACES_RAYS) == 0 {
        // SAFETY: all fields are integer types or byte arrays.
        let mut p: PipelineArgs = unsafe { std::mem::zeroed() };
        p.kind = a.kind;
        p.dxil = job.programs[0].as_ptr() as u64;
        p.len = job.programs[0].len() as u64;
        // SAFETY: The validated program slice lives through this synchronous call.
        unsafe { b.call(Call::Pipeline, &mut p) };
        (p.ok, p.handle, p.threads, p.convert_us, p.build_us, p.err)
    } else {
        let mut p = job.graphics().expect("validated graphics descriptor");
        // SAFETY: All programs point into the live input buffer and inputs are bounded.
        unsafe { b.call(Call::Graphics, &mut p) };
        (p.ok, p.handle, p.threads, p.convert_us, p.build_us, p.err)
    };
    let ns = epoch.elapsed().as_nanos() - start;
    if ok == 1 {
        assert_ne!(handle, 0);
        // SAFETY: Release exactly the one owned reference returned on success.
        unsafe { b.call(Call::Release, &mut ReleaseArgs { handle }) };
    }
    let matched = ok == a.ok && (ok != 1 || threads == a.threads);
    if !matched {
        eprintln!(
            "PSO {} status {} -> {}, threads {:?} -> {:?} {}",
            a.sequence,
            a.ok,
            ok,
            a.threads,
            threads,
            text(&err)
        );
    }
    (
        format!(
            "PIPE {} {} {} {} {} {worker} {start} {ns} {} {} {} {ok} {convert} {build} {matched}",
            a.sequence, a.worker, a.start_ns, a.elapsed_ns, a.kind, a.ok, a.convert_us, a.build_us
        ),
        matched,
    )
}

fn init() -> Result<Bridge, String> {
    static COUNTERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let bridge = Bridge::load()?;
    let mut config = hayt_metal_proto::config::BridgeConfig::from_env_map(
        &hayt_core::run_config::resolve_from_process(None).env_map(),
    );
    // SAFETY: InitArgs consists of integer fields and arrays. The counters
    // remain live until exit. No archive directory is requested by default.
    let mut init: bridge::InitArgs = unsafe { std::mem::zeroed() };
    init.abi = bridge::ABI;
    init.completion = COUNTERS[0].as_ptr() as u64;
    init.errors = COUNTERS[1].as_ptr() as u64;
    init.gpu_ns = COUNTERS[2].as_ptr() as u64;
    // SAFETY: Each dispatch receives its matching repr(C) argument.
    unsafe { bridge.call(Call::Configure, &mut config) };
    if config.ok == 0 {
        return Err("Metal bridge rejected configuration".into());
    }
    // SAFETY: The configured bridge consumes InitArgs synchronously.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(format!("Metal initialization failed: {}", text(&init.err)));
    }
    Ok(bridge)
}

#[cfg(windows)]
fn thread_cpu_ns() -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(h: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
    // SAFETY: The pseudo handle and four FILETIME buffers are valid for this call.
    let ok = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    (ok != 0).then_some((kernel + user) * 100)
}

#[cfg(target_os = "macos")]
fn thread_cpu_ns() -> Option<u64> {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(id: u32) -> u64;
    }
    // SAFETY: CLOCK_THREAD_CPUTIME_ID has no pointer arguments.
    Some(unsafe { clock_gettime_nsec_np(16) })
}

pub(super) fn run(schedule: &str, path: &Path, sidecar: Option<&Path>) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let jobs = trace::parse(&data)
        .ok_or("incomplete shader trace or incompatible compiler, version or Metal context")?;
    let pso_data = sidecar
        .map(|path| std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display())))
        .transpose()?;
    let psos = pso_data
        .as_deref()
        .map(|data| {
            pipeline_trace::parse(data, |bytes| *blake3::hash(bytes).as_bytes())
                .ok_or("invalid pipeline trace or incompatible Metal ABI")
        })
        .transpose()?
        .unwrap_or_default();
    // Keep both original sequence numbers stable, independent of interleaving.
    let mut events: Vec<_> = jobs
        .iter()
        .enumerate()
        .map(|(i, j)| (j.attempt.start_ns, j.attempt.worker, false, i))
        .collect();
    if !psos.is_empty() {
        events.extend(
            psos.iter()
                .enumerate()
                .map(|(i, j)| (j.attempt.start_ns, j.attempt.worker, true, i)),
        );
    }
    if events.is_empty() {
        return Err("trace contains no replayable attempts".into());
    }
    events.sort_by_key(|e| e.0);
    let timed = schedule == "timed";
    let mut lanes = BTreeMap::<u64, Vec<usize>>::new();
    let workers = if timed {
        for (i, &(offset, worker, _, _)) in events.iter().enumerate() {
            if offset > 86_400_000_000_000 {
                return Err("timed trace exceeds one day".into());
            }
            lanes.entry(worker).or_default().push(i);
        }
        lanes.len()
    } else {
        schedule
            .parse()
            .map_err(|_| "expected a worker count or timed")?
    };
    if !(1..=256).contains(&workers) {
        return Err("worker count must be between 1 and 256".into());
    }
    let metal = (!psos.is_empty()).then(init).transpose()?;
    let lanes: Vec<_> = lanes.into_values().collect();
    let next = AtomicUsize::new(0);
    let ready = Barrier::new(workers);
    let epoch = OnceLock::new();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let (jobs, next, ready, epoch, tx) = (&jobs, &next, &ready, &epoch, tx.clone());
            let (psos, events) = (&psos, &events);
            let mut lane = lanes.get(worker).into_iter().flatten();
            scope.spawn(move || {
                let mut edits = Vec::new();
                ready.wait();
                let epoch = *epoch.get_or_init(Instant::now);
                loop {
                    let index = if timed {
                        let Some(i) = lane.next() else { break };
                        *i
                    } else {
                        next.fetch_add(1, Relaxed)
                    };
                    let Some(&(offset, _, is_pipeline, index)) = events.get(index) else {
                        break;
                    };
                    if timed {
                        let delay = Duration::from_nanos(offset).saturating_sub(epoch.elapsed());
                        if !delay.is_zero() {
                            std::thread::sleep(delay);
                        }
                    }
                    if is_pipeline {
                        tx.send(pipeline(metal.unwrap(), &psos[index], worker, epoch))
                            .unwrap();
                        continue;
                    }
                    let job = &jobs[index];
                    let a = job.attempt;
                    let req = job.request(&mut edits).expect("validated request");
                    let start = epoch.elapsed().as_nanos();
                    let before = thread_cpu_ns();
                    let result = req.compile();
                    let cpu = thread_cpu_ns()
                        .zip(before)
                        .map(|(end, start)| end.saturating_sub(start));
                    let ns = epoch.elapsed().as_nanos() - start;
                    let cpu = cpu.map_or_else(|| "-".to_owned(), |ns| ns.to_string());
                    let kind = match req.kind {
                        Kind::Single(_) => "single",
                        Kind::Linked { .. } => "linked",
                        Kind::Fused(_) => "fused",
                    };
                    let status = match &result {
                        Ok(Output::Single(s)) => format!("{:?}", s.stage),
                        Ok(_) => "ok".into(),
                        Err(_) => "refused".into(),
                    };
                    let hash = blake3::hash(req.first).to_hex();
                    let payload = match &result {
                        Ok(output) => output.as_ref(),
                        Err(reason) => ResultRef::Refused(reason),
                    };
                    let digest = blake3::hash(&payload.payload());
                    let ok = *digest.as_bytes() == a.digest;
                    let line = format!(
                        "REPLAY {index} {} {} {} {} {worker} {start} {ns} {cpu} \
                         {kind} {status} {} {digest} {ok}",
                        a.worker,
                        a.start_ns,
                        a.elapsed_ns,
                        a.native,
                        &hash[..16]
                    );
                    tx.send((line, ok)).unwrap();
                }
            });
        }
    });
    let seconds = epoch.get().unwrap().elapsed().as_secs_f64();
    drop(tx);
    let (mut checked, mut mismatches, mut pipelines) = (0, 0, 0);
    for (line, ok) in rx {
        println!("{line}");
        if line.starts_with("PIPE ") {
            pipelines += 1;
        } else {
            checked += 1;
        }
        if !ok {
            mismatches += 1;
        }
    }
    println!(
        "END {seconds} {checked} {} mismatches={mismatches} workers={workers} pipelines={pipelines}",
        hayt_shader::SOURCE_HASH
    );
    assert_eq!(checked, jobs.len());
    assert_eq!(pipelines, psos.len());
    if mismatches == 0 {
        Ok(())
    } else {
        Err(format!("{mismatches} replayed results differ from capture"))
    }
}
