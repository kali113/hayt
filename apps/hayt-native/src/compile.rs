//! Compiles translated C files with clang: more jobs than cores while memory
//! pressure is normal, and each object is kept under a hash of everything that goes into it, so
//! a stopped or repeated run only compiles what changed.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, anyhow, bail};

/// Objects not used for this long are removed.
const KEEP: Duration = Duration::from_secs(14 * 24 * 60 * 60);

const GIB: u64 = 1 << 30;

/// What a clang job is taken to need until a few have been measured.
const FIRST_BASE: u64 = 150 << 20;
const FIRST_PER_BYTE: u64 = 300;

/// Failed files after which the rest are not tried.
const MAX_FAILURES: usize = 10;

/// The machine's memory, as far as it can be read.
#[derive(Clone, Copy, Debug, Default)]
struct Memory {
    total: u64,
    available: u64,
    swap_used: u64,
    pressured: bool,
}

pub struct Build<'a> {
    pub clang: &'a Path,
    /// Flags for compiling each file (without `-c`, `-o` or `-I`).
    pub cflags: &'a [&'a str],
    /// Flags for linking the objects.
    pub ldflags: &'a [&'a str],
    /// Holds the headers the sources include.
    pub include_dir: &'a Path,
    pub cache_dir: &'a Path,
    /// The most jobs at once; memory may hold it lower.
    pub jobs: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
pub struct Built {
    pub compiled: usize,
    pub reused: usize,
}

/// Where objects are kept between runs.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn default_cache_dir() -> PathBuf {
    match std::env::var_os("HOME") {
        Some(home) => Path::new(&home).join("Library/Caches/hayt-native/obj"),
        None => std::env::temp_dir().join("hayt-native-obj"),
    }
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// A third more jobs than cores, so that no core waits while a job reads or writes its files.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn default_jobs() -> usize {
    cores() + cores() / 3
}

fn read_memory() -> Option<Memory> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let out = Command::new("/usr/sbin/sysctl")
        .args([
            "-n",
            "hw.memsize",
            "kern.memorystatus_level",
            "kern.memorystatus_vm_pressure_level",
            "vm.swapusage",
        ])
        .output()
        .ok()?;
    parse_memory(std::str::from_utf8(&out.stdout).ok()?)
}

/// Parses the four values `read_memory` asks for: size in bytes, percent available,
/// pressure level (1 is normal) and `total = 1.00M  used = 0.50M  free = ...`.
fn parse_memory(text: &str) -> Option<Memory> {
    let mut lines = text.lines();
    let total: u64 = lines.next()?.trim().parse().ok()?;
    let percent: u64 = lines.next()?.trim().parse().ok()?;
    let level: u32 = lines.next()?.trim().parse().ok()?;
    let used = lines
        .next()?
        .split_whitespace()
        .skip_while(|w| *w != "used")
        .nth(2)?;
    let (number, unit) = used.split_at(used.len().checked_sub(1)?);
    let unit = match unit {
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        "G" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some(Memory {
        total,
        available: total / 100 * percent.min(100),
        swap_used: (number.parse::<f64>().ok()? * unit) as u64,
        pressured: level > 1,
    })
}

/// What clang used for one file.
#[derive(Clone, Copy, Default)]
struct Usage {
    peak: u64,
    cpu: Duration,
}

/// Runs `cmd` and reports whether it succeeded and what it used.
fn run(cmd: &mut Command) -> std::io::Result<(bool, Usage)> {
    /// `struct rusage` on 64-bit macOS and Linux: two `timeval`s, then `ru_maxrss` and 13 more longs.
    #[repr(C)]
    #[derive(Default)]
    struct Rusage {
        user: [i64; 2],
        system: [i64; 2],
        max_rss: i64,
        rest: [i64; 13],
    }
    unsafe extern "C" {
        fn wait4(pid: i32, status: *mut i32, options: i32, usage: *mut Rusage) -> i32;
    }
    let child = cmd.spawn()?;
    let (mut status, mut usage) = (0i32, Rusage::default());
    loop {
        // SAFETY: both pointers are to live locals of the layout `wait4` writes, and this
        // is the only wait for this child (`Child` does not wait when dropped).
        if unsafe { wait4(child.id() as i32, &mut status, 0, &mut usage) } >= 0 {
            break;
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
    // The microseconds are 32 bits wide on macOS; the rest of that word is padding.
    let time = |t: [i64; 2]| {
        Duration::from_secs(t[0] as u64) + Duration::from_micros(u64::from(t[1] as u32))
    };
    // macOS counts `ru_maxrss` in bytes, Linux in KiB.
    let scale = if cfg!(target_os = "macos") { 1 } else { 1024 };
    Ok((
        status == 0,
        Usage {
            peak: usage.max_rss as u64 * scale,
            cpu: time(usage.user) + time(usage.system),
        },
    ))
}

/// Decides which file to compile next.
struct Queue {
    /// `(source bytes, index)`, largest first.
    waiting: Vec<(u64, usize)>,
    running: usize,
    /// Estimates of the jobs started since the last memory reading, which it does not show yet.
    unseen: u64,
    /// How long all jobs ran, added up, and how long memory kept a job from starting.
    busy: Duration,
    held: Duration,
    /// The most jobs at once, lowered while the system reports memory pressure.
    limit: usize,
    max: usize,
    /// Largest memory per source byte measured so far.
    per_byte: u64,
    measured: usize,
    memory: Option<Memory>,
    /// Free memory that the large files are kept out of.
    reserve: u64,
    swap_start: u64,
    limit_changed: Instant,
    lowest_available: u64,
    cpu: Duration,
    peak_job: u64,
    most_running: usize,
}

impl Queue {
    fn new(waiting: Vec<(u64, usize)>, max: usize, memory: Option<Memory>) -> Self {
        let m = memory.unwrap_or_default();
        let reserve = (m.total / 16).max(GIB).min(m.total / 4);
        Queue {
            waiting,
            running: 0,
            unseen: 0,
            busy: Duration::ZERO,
            held: Duration::ZERO,
            limit: max,
            max,
            per_byte: 0,
            measured: 0,
            memory,
            reserve,
            swap_start: m.swap_used,
            limit_changed: Instant::now(),
            lowest_available: m.available,
            cpu: Duration::ZERO,
            peak_job: 0,
            most_running: 0,
        }
    }

    fn estimate(&self, bytes: u64) -> u64 {
        // The first guess holds until enough files have been measured.
        let per_byte = if self.measured < 8 {
            self.per_byte.max(FIRST_PER_BYTE)
        } else {
            self.per_byte
        };
        FIRST_BASE + bytes * per_byte
    }

    /// The next file to start as `(bytes, index, estimate)`. Every core gets a job while the system
    /// reports no memory pressure. The estimates only choose which: the largest file that fits the memory
    /// free right now, or else the smallest one. One job always runs.
    fn start(&mut self) -> Option<(u64, usize, u64)> {
        if self.waiting.is_empty() {
            return None;
        }
        let at = match self.memory {
            _ if self.running == 0 => 0,
            _ if self.running >= self.limit => return None,
            None => 0,
            Some(m) if m.pressured => return None,
            Some(m) => {
                let room = m
                    .available
                    .saturating_sub(self.reserve)
                    .saturating_sub(self.unseen);
                // Sorted by size, so estimates only fall along the list.
                let fits = self
                    .waiting
                    .partition_point(|&(b, _)| self.estimate(b) > room);
                fits.min(self.waiting.len() - 1)
            }
        };
        let (bytes, index) = self.waiting.remove(at);
        let estimate = self.estimate(bytes);
        self.running += 1;
        self.most_running = self.most_running.max(self.running);
        self.unseen += estimate;
        Some((bytes, index, estimate))
    }

    fn finished(&mut self, bytes: u64, usage: Option<Usage>) {
        self.running -= 1;
        if let Some(u) = usage {
            self.cpu += u.cpu;
            self.peak_job = self.peak_job.max(u.peak);
            // Tiny files say nothing about the large ones.
            if bytes >= 64 << 10 {
                self.per_byte = self.per_byte.max(u.peak.saturating_sub(FIRST_BASE) / bytes);
                self.measured += 1;
            }
        }
    }

    /// Takes a new memory reading: fewer jobs under memory pressure, soon all of them again after it.
    /// Swap alone does not count: macOS also moves idle apps' memory out while there is no pressure.
    fn observe(&mut self, m: Memory, now: Instant) {
        self.memory = Some(m);
        self.unseen = 0;
        self.lowest_available = self.lowest_available.min(m.available);
        let since = now.duration_since(self.limit_changed);
        if m.pressured && since >= Duration::from_secs(3) {
            self.limit = (self.running * 3 / 4).clamp(1, self.limit);
            self.limit_changed = now;
        } else if !m.pressured && self.limit < self.max && since >= Duration::from_secs(2) {
            self.limit = (self.limit + 2).min(self.max);
            self.limit_changed = now;
        }
    }

    /// Whether a core is left idle only because of memory.
    fn holds_back(&self) -> bool {
        !self.waiting.is_empty()
            && self.running < self.max
            && self
                .memory
                .is_some_and(|m| m.pressured || self.running >= self.limit)
    }

    /// One line on what the run took, to tune the next one by.
    fn report(&self, wall: Duration, cores: usize) -> String {
        let gib = |b: u64| b as f64 / GIB as f64;
        let cpu = 100.0 * self.cpu.as_secs_f64() / (wall.as_secs_f64().max(0.001) * cores as f64);
        let mut line = format!(
            "hayt-native: {:.0} s, up to {} jobs, largest job took {:.2} GB, CPU {cpu:.0}% of {cores} cores",
            wall.as_secs_f64(),
            self.most_running,
            gib(self.peak_job),
        );
        line += &format!(
            ", {:.1} at once on average, memory held jobs back for {:.0} s",
            self.busy.as_secs_f64() / wall.as_secs_f64().max(0.001),
            self.held.as_secs_f64(),
        );
        if let Some(m) = self.memory {
            line += &format!(
                ", peak memory {:.1} of {:.0} GB, swap {:.1} GB before and {:.1} GB after",
                gib(m.total.saturating_sub(self.lowest_available)),
                gib(m.total),
                gib(self.swap_start),
                gib(m.swap_used),
            );
        }
        line
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Build<'_> {
    /// Compiles `sources` and links them into `out`.
    pub fn dylib(&self, sources: &[PathBuf], out: &Path) -> Result<Built> {
        std::fs::create_dir_all(self.cache_dir)
            .with_context(|| format!("creating {}", self.cache_dir.display()))?;
        prune(self.cache_dir, SystemTime::now());
        let base = self.base_hash()?;
        let pch = self.precompile();

        // Largest first, so the last jobs to finish are short ones.
        let mut order: Vec<(u64, usize)> = sources
            .iter()
            .enumerate()
            .map(|(i, p)| (std::fs::metadata(p).map_or(0, |m| m.len()), i))
            .collect();
        order.sort_by(|a, b| b.cmp(a));

        let total = sources.len();
        let step = (total / 100).max(1);
        let (done, reused) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let objects: Mutex<Vec<PathBuf>> = Mutex::new(vec![PathBuf::new(); total]);
        let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let times: Mutex<Vec<(Duration, usize)>> = Mutex::new(Vec::new());
        let jobs = self.jobs.clamp(1, total.max(1));
        let queue = Mutex::new(Queue::new(order, jobs, read_memory()));
        let changed = Condvar::new();
        let began = Instant::now();
        eprintln!("hayt-native: compiling {total} file(s), up to {jobs} at a time");
        // Whether no further job will start.
        let closed = |q: &Queue| q.waiting.is_empty() || lock(&failures).len() >= MAX_FAILURES;

        std::thread::scope(|sc| {
            for _ in 0..jobs {
                sc.spawn(|| {
                    loop {
                        let mut q = lock(&queue);
                        if closed(&q) {
                            return;
                        }
                        let Some((bytes, i, _)) = q.start() else {
                            // Woken when a job ends or memory is read again.
                            drop(
                                changed
                                    .wait_timeout(q, Duration::from_secs(1))
                                    .unwrap_or_else(|e| e.into_inner()),
                            );
                            continue;
                        };
                        drop(q);
                        let mut usage = None;
                        let from = Instant::now();
                        let object = self.object(&base, pch.as_deref(), &sources[i]);
                        lock(&queue).busy += from.elapsed();
                        match object {
                            Ok((obj, used)) => {
                                usage = used;
                                if used.is_some() {
                                    lock(&times).push((from.elapsed(), i));
                                }
                                lock(&objects)[i] = obj;
                                if used.is_none() {
                                    reused.fetch_add(1, Relaxed);
                                }
                                let n = done.fetch_add(1, Relaxed) + 1;
                                if total > 20 && n % step == 0 {
                                    eprintln!("hayt-native: {n}/{total} files ready");
                                }
                            }
                            Err(e) => lock(&failures).push(format!("{e:#}")),
                        }
                        lock(&queue).finished(bytes, usage);
                        changed.notify_all();
                    }
                });
            }
            // Reads memory while the jobs run.
            sc.spawn(|| {
                let mut read = Instant::now();
                loop {
                    let q = lock(&queue);
                    if q.running == 0 && closed(&q) {
                        return;
                    }
                    drop(
                        changed
                            .wait_timeout(q, Duration::from_millis(500))
                            .unwrap_or_else(|e| e.into_inner()),
                    );
                    if read.elapsed() >= Duration::from_millis(500) {
                        if let Some(m) = read_memory() {
                            let mut q = lock(&queue);
                            if q.holds_back() {
                                q.held += read.elapsed();
                            }
                            q.observe(m, Instant::now());
                            drop(q);
                            changed.notify_all();
                        }
                        read = Instant::now();
                    }
                }
            });
        });
        eprintln!("{}", lock(&queue).report(began.elapsed(), cores()));
        let mut times = times.into_inner().unwrap_or_else(|e| e.into_inner());
        times.sort_by(|a, b| b.cmp(a));
        for (took, i) in times.iter().take(5) {
            eprintln!(
                "hayt-native: slowest: {:.1} s {}",
                took.as_secs_f64(),
                sources[*i]
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            );
        }
        let failures = failures.into_inner().unwrap_or_else(|e| e.into_inner());
        if !failures.is_empty() {
            // Every failed file is named, so that one run shows all there is to fix.
            bail!(
                "{} file(s) did not compile:\n{}",
                failures.len(),
                failures.join("\n")
            );
        }

        let objects = objects.into_inner().unwrap_or_else(|e| e.into_inner());
        // Thousands of object paths do not fit on a command line, so clang reads them
        // from a file.
        let list = out.with_extension("objects");
        std::fs::write(&list, response_file(&objects)?)
            .with_context(|| format!("writing {}", list.display()))?;
        let mut at = std::ffi::OsString::from("@");
        at.push(&list);
        let status = Command::new(self.clang)
            .args(self.ldflags)
            .arg("-o")
            .arg(out)
            .arg(at)
            .status()
            .with_context(|| format!("running {} to link", self.clang.display()))?;
        if !status.success() {
            bail!("clang failed linking {}: {status}", out.display());
        }
        let reused = reused.into_inner();
        eprintln!(
            "hayt-native: {} compiled, {reused} kept from before",
            total - reused
        );
        Ok(Built {
            compiled: total - reused,
            reused,
        })
    }

    /// Parses `rt.h` once for all the translated files that start by including it: they are thousands, and parsing
    /// it (and the system headers it includes) is a good part of compiling a small one. The objects are the same as
    /// without; if this fails, the files are compiled without.
    fn precompile(&self) -> Option<PathBuf> {
        let header = self.include_dir.join("rt.h");
        // Only a header with a guard can be included again by a file that already has it precompiled.
        if !std::fs::read_to_string(&header).is_ok_and(|t| t.contains("#define HAYT_RT_H")) {
            return None;
        }
        let pch = self.include_dir.join("rt.h.pch");
        let ok = Command::new(self.clang)
            .args(self.cflags)
            .arg("-I")
            .arg(self.include_dir)
            .args(["-x", "c-header"])
            .arg(&header)
            .arg("-o")
            .arg(&pch)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            eprintln!("hayt-native: rt.h could not be precompiled; compiling without");
        }
        ok.then_some(pch)
    }

    /// Hash of the compiler, the flags and the headers.
    fn base_hash(&self) -> Result<blake3::Hasher> {
        let version = Command::new(self.clang)
            .arg("--version")
            .output()
            .with_context(|| format!("running {} --version", self.clang.display()))?;
        let mut h = blake3::Hasher::new();
        add(&mut h, &version.stdout);
        for flag in self.cflags {
            add(&mut h, flag.as_bytes());
        }
        let mut headers = Vec::new();
        for entry in std::fs::read_dir(self.include_dir)? {
            let p = entry?.path();
            if p.extension().is_some_and(|e| e == "h") {
                headers.push(p);
            }
        }
        headers.sort();
        for p in headers {
            add(
                &mut h,
                p.file_name().map_or(&[][..], |n| n.as_encoded_bytes()),
            );
            add(&mut h, &std::fs::read(&p)?);
        }
        Ok(h)
    }

    /// The object for `source`, and what compiling it took (nothing if it was kept).
    fn object(
        &self,
        base: &blake3::Hasher,
        pch: Option<&Path>,
        source: &Path,
    ) -> Result<(PathBuf, Option<Usage>)> {
        let mut h = base.clone();
        let text = std::fs::read(source).with_context(|| format!("reading {}", source.display()))?;
        add(&mut h, &text);
        let key = h.finalize().to_hex();
        let obj = self.cache_dir.join(format!("{key}.o"));
        if let Ok(f) = std::fs::File::options().append(true).open(&obj) {
            // Marks it as used; a failure only means it may be rebuilt later.
            let _ = f.set_modified(SystemTime::now());
            return Ok((obj, None));
        }
        // A name of its own until it is complete, so a stopped run leaves no partial object.
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let tmp = self.cache_dir.join(format!(
            "{key}.{}.{}.tmp",
            std::process::id(),
            SERIAL.fetch_add(1, Relaxed)
        ));
        let mut cmd = Command::new(self.clang);
        cmd.args(self.cflags);
        // Not for a file that defines something else before the header, as it may change what the header says.
        if let Some(pch) = pch.filter(|_| starts_with_the_runtime_header(&text)) {
            cmd.arg("-include-pch").arg(pch);
        }
        cmd.arg("-I")
            .arg(self.include_dir)
            .arg("-c")
            .arg(source)
            .arg("-o")
            .arg(&tmp);
        let (ok, usage) =
            run(&mut cmd).with_context(|| format!("running {}", self.clang.display()))?;
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            return Err(anyhow!("clang failed compiling {}", source.display()));
        }
        std::fs::rename(&tmp, &obj).with_context(|| format!("saving {}", obj.display()))?;
        Ok((obj, Some(usage)))
    }
}

/// What a finished translation was made from and left in its output folder: a hash of `inputs`, then the name,
/// size and time of every file with one of the `extensions`. While it reads the same, there is nothing to do.
pub fn stamp(inputs: &[&[u8]], dir: &Path, extensions: &[&str]) -> Result<String> {
    let mut h = blake3::Hasher::new();
    for input in inputs {
        add(&mut h, input);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|e| extensions.iter().any(|x| e == *x)) {
            let meta = entry.metadata()?;
            let at = meta
                .modified()?
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default();
            files.push(format!(
                "{} {} {}\n",
                entry.file_name().to_string_lossy(),
                meta.len(),
                at.as_nanos()
            ));
        }
    }
    files.sort();
    Ok(format!("{}\n{}", h.finalize().to_hex(), files.concat()))
}

/// Whether `text` is a translated file as the lifter starts one: the image base, then `rt.h`.
fn starts_with_the_runtime_header(text: &[u8]) -> bool {
    let mut lines = text.split(|&b| b == b'\n');
    lines.next().is_some_and(|l| l.starts_with(b"#define IMAGE_BASE "))
        && lines.next() == Some(b"#include \"rt.h\"")
}

/// One quoted path per line, as clang reads an `@file` argument.
fn response_file(paths: &[PathBuf]) -> Result<String> {
    let mut text = String::new();
    for p in paths {
        let p = p
            .to_str()
            .with_context(|| format!("{} is not UTF-8", p.display()))?;
        text.push('"');
        for c in p.chars() {
            if c == '"' || c == '\\' {
                text.push('\\');
            }
            text.push(c);
        }
        text.push_str("\"\n");
    }
    Ok(text)
}

/// Adds one length-prefixed item, so that items cannot run into each other.
fn add(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn prune(dir: &Path, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.extension().is_some_and(|e| e == "o" || e == "tmp") {
            continue;
        }
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| now.duration_since(t).is_ok_and(|age| age > KEEP));
        if old {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clang() -> Option<PathBuf> {
        ["/usr/bin/clang", "/usr/local/bin/clang"]
            .iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
    }

    fn queue(sizes: &[u64], max: usize, available: u64) -> Queue {
        let waiting = sizes.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let memory = Memory {
            total: 24 * GIB,
            available,
            ..Memory::default()
        };
        Queue::new(waiting, max, Some(memory))
    }

    #[test]
    fn starts_a_job_per_core_while_they_fit() {
        let mut q = queue(&[1 << 20; 40], 15, 20 * GIB);
        assert_eq!(std::iter::from_fn(|| q.start()).count(), 15);
    }

    #[test]
    fn when_the_room_is_used_up_the_smallest_files_still_fill_every_core() {
        // 3.5 GiB free above the reserve: two files of about 1.6 GiB, then the smallest first.
        let mut q = queue(&[5 << 20, 5 << 20, 2 << 20, 1 << 20], 8, 5 * GIB);
        let started: Vec<usize> = std::iter::from_fn(|| q.start()).map(|j| j.1).collect();
        assert_eq!(started, [0, 1, 3, 2]);
    }

    #[test]
    fn swap_growing_without_pressure_keeps_every_job() {
        let mut q = queue(&[1 << 20; 40], 12, 2 * GIB);
        while q.start().is_some() {}
        let mut m = q.memory.unwrap();
        m.swap_used += 4 * GIB;
        q.observe(m, Instant::now() + Duration::from_secs(5));
        assert_eq!((q.running, q.limit), (12, 12));
    }

    #[test]
    fn pressure_lowers_the_job_count_and_calm_raises_it() {
        let mut q = queue(&[1 << 20; 40], 12, 20 * GIB);
        while q.start().is_some() {}
        let now = Instant::now();
        let mut m = q.memory.unwrap();
        m.pressured = true;
        q.observe(m, now + Duration::from_secs(4));
        assert_eq!(q.limit, 9);
        // A core freed now stays empty.
        q.finished(1 << 20, None);
        assert!(q.holds_back() && q.start().is_none());
        m.pressured = false;
        q.observe(m, now + Duration::from_secs(7));
        assert_eq!(q.limit, 11);
    }

    #[test]
    fn reads_the_memory_values() {
        let m = parse_memory(
            "25769803776\n38\n1\ntotal = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)\n",
        )
        .unwrap();
        assert_eq!(m.available, 25769803776 / 100 * 38);
        assert_eq!(m.swap_used, 537_395_200);
        assert!(!m.pressured);
    }

    #[test]
    fn keeps_objects_and_rebuilds_only_what_changed() {
        let Some(clang) = clang() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        // A space in the path, as a home folder may have.
        let (src, cache) = (dir.path().join("src"), dir.path().join("the cache"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("v.h"), "#define V 1\n").unwrap();
        std::fs::write(
            src.join("a.c"),
            "#include \"v.h\"\nint a(void) { return V; }\n",
        )
        .unwrap();
        std::fs::write(src.join("b.c"), "int b(void) { return 2; }\n").unwrap();
        let sources = [src.join("a.c"), src.join("b.c")];
        let build = Build {
            clang: &clang,
            cflags: &["-O2", "-fPIC"],
            ldflags: &["-shared"],
            include_dir: &src,
            cache_dir: &cache,
            jobs: 2,
        };
        let out = dir.path().join("lib.so");
        let counts = |b: Built| (b.compiled, b.reused);
        assert_eq!(counts(build.dylib(&sources, &out).unwrap()), (2, 0));
        assert_eq!(counts(build.dylib(&sources, &out).unwrap()), (0, 2));
        std::fs::write(src.join("b.c"), "int b(void) { return 3; }\n").unwrap();
        assert_eq!(counts(build.dylib(&sources, &out).unwrap()), (1, 1));
        std::fs::write(src.join("v.h"), "#define V 4\n").unwrap();
        assert_eq!(counts(build.dylib(&sources, &out).unwrap()), (2, 0));
        // Every file that fails is named, not only the first.
        std::fs::write(src.join("a.c"), "int a(void) { return }\n").unwrap();
        std::fs::write(src.join("b.c"), "int b(void) { return }\n").unwrap();
        let e = format!("{:#}", build.dylib(&sources, &out).err().unwrap());
        assert!(e.contains("a.c") && e.contains("b.c"), "{e}");
    }

    #[test]
    fn a_precompiled_header_gives_the_same_object() {
        let Some(clang) = clang() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("rt.h"), hayt_recomp::lift::RT_HEADER).unwrap();
        let unit = src.join("tu.c");
        std::fs::write(
            &unit,
            "#define IMAGE_BASE 0x140000000ull\n#include \"rt.h\"\nu64 f(u8 *p) { return sld64(p) + H(0x140001000ull)[0]; }\n",
        )
        .unwrap();
        let mut cflags = hayt_recomp::native_cflags();
        cflags.retain(|f| *f != "-arch" && *f != "arm64");
        let cache = dir.path().join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let build = Build {
            clang: &clang,
            cflags: &cflags,
            ldflags: &["-shared"],
            include_dir: &src,
            cache_dir: &cache,
            jobs: 1,
        };
        let base = build.base_hash().unwrap();
        let object = |pch: Option<&Path>| {
            let obj = build.object(&base, pch, &unit).unwrap().0;
            let bytes = std::fs::read(&obj).unwrap();
            std::fs::remove_file(obj).unwrap();
            bytes
        };
        let pch = build.precompile().expect("rt.h precompiles");
        assert_eq!(object(None), object(Some(&pch)));
    }

    #[test]
    fn a_stamp_changes_with_the_inputs_and_the_outputs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.c"), "int a;").unwrap();
        std::fs::write(dir.path().join("guest.dylib"), "x").unwrap();
        let of = |inputs: &[&[u8]]| stamp(inputs, dir.path(), &["c", "dylib"]).unwrap();
        let first = of(&[b"title", b"translator"]);
        assert_eq!(first, of(&[b"title", b"translator"]));
        assert_ne!(first, of(&[b"title", b"another translator"]));
        // Not a file that the translation leaves, so not part of it.
        std::fs::write(dir.path().join("rt.h.pch"), "y").unwrap();
        assert_eq!(first, of(&[b"title", b"translator"]));
        std::fs::write(dir.path().join("a.c"), "int b = 1;").unwrap();
        assert_ne!(first, of(&[b"title", b"translator"]));
        std::fs::remove_file(dir.path().join("guest.dylib")).unwrap();
        assert!(!of(&[b"title", b"translator"]).contains("guest.dylib"));
    }

    /// Slow, so it is run by hand or in CI: `cargo test -p hayt-native -- --ignored`.
    #[test]
    #[ignore = "compiles thousands of files"]
    fn links_more_objects_than_a_command_line_holds() {
        let Some(clang) = clang() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("a".repeat(200)).join("b".repeat(200));
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        // 7000 paths of over 450 bytes are more than any command line takes.
        let sources: Vec<PathBuf> = (0..7000)
            .map(|i| {
                let p = src.join(format!("f{i}.c"));
                std::fs::write(&p, format!("int f{i}(void) {{ return {i}; }}\n")).unwrap();
                p
            })
            .collect();
        let build = Build {
            clang: &clang,
            cflags: &["-fPIC"],
            ldflags: &["-shared"],
            include_dir: &src,
            cache_dir: &cache,
            jobs: default_jobs(),
        };
        let out = dir.path().join("lib.so");
        assert_eq!(build.dylib(&sources, &out).unwrap().compiled, 7000);
    }
}
