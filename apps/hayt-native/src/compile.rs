//! Compiles translated C files with clang: one job per core as far as memory
//! allows, and each object is kept under a hash of everything that goes into it, so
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

/// Swap growth that means the jobs no longer fit.
const SWAP_STEP: u64 = 512 << 20;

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

/// One job per core.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn default_jobs() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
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
    /// The sum of the running jobs' estimates.
    reserved: u64,
    /// Estimates of the jobs started since the last memory reading, which it does not show yet.
    unseen: u64,
    /// How long all jobs ran, added up, and how long memory kept a job from starting.
    busy: Duration,
    held: Duration,
    /// The most jobs at once, lowered while swap grows.
    limit: usize,
    max: usize,
    /// Largest memory per source byte measured so far.
    per_byte: u64,
    measured: usize,
    memory: Option<Memory>,
    /// Memory the jobs may use between them, and what is left alone.
    budget: u64,
    reserve: u64,
    swap_start: u64,
    swap_mark: u64,
    swap_calm_since: Instant,
    lowest_available: u64,
    cpu: Duration,
    peak_job: u64,
    most_running: usize,
}

impl Queue {
    fn new(waiting: Vec<(u64, usize)>, max: usize, memory: Option<Memory>) -> Self {
        let m = memory.unwrap_or_default();
        let reserve = (m.total / 12).max(2 * GIB).min(m.total / 4);
        Queue {
            waiting,
            running: 0,
            reserved: 0,
            unseen: 0,
            busy: Duration::ZERO,
            held: Duration::ZERO,
            limit: max,
            max,
            per_byte: 0,
            measured: 0,
            memory,
            budget: m.available.saturating_sub(reserve),
            reserve,
            swap_start: m.swap_used,
            swap_mark: m.swap_used,
            swap_calm_since: Instant::now(),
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

    /// The next file to start as `(bytes, index, estimate)`: the largest that fits beside
    /// the running ones, so large and small files run together. One job always runs.
    fn start(&mut self) -> Option<(u64, usize, u64)> {
        let at = if self.running == 0 {
            0
        } else if self.running >= self.limit {
            return None;
        } else {
            match self.memory {
                None => 0,
                Some(m) if m.pressured || m.available < self.reserve => return None,
                Some(m) => {
                    // The estimates assume the worst file seen, and others may have freed memory since the start:
                    // half of what is free right now may be used too.
                    let free = m.available.saturating_sub(self.reserve);
                    let room = self
                        .budget
                        .saturating_sub(self.reserved)
                        .max(free.saturating_sub(self.unseen) / 2);
                    // Sorted by size, so estimates only fall along the list.
                    self.waiting
                        .partition_point(|&(b, _)| self.estimate(b) > room)
                }
            }
        };
        if at >= self.waiting.len() {
            return None;
        }
        let (bytes, index) = self.waiting.remove(at);
        let estimate = self.estimate(bytes);
        self.running += 1;
        self.most_running = self.most_running.max(self.running);
        self.reserved += estimate;
        self.unseen += estimate;
        Some((bytes, index, estimate))
    }

    fn finished(&mut self, bytes: u64, estimate: u64, usage: Option<Usage>) {
        self.running -= 1;
        self.reserved -= estimate;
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

    /// Takes a new memory reading: fewer jobs while swap grows, more again once it is still.
    fn observe(&mut self, m: Memory, now: Instant) {
        self.memory = Some(m);
        self.unseen = 0;
        self.lowest_available = self.lowest_available.min(m.available);
        if m.swap_used > self.swap_mark + SWAP_STEP {
            self.limit = (self.running * 3 / 4).clamp(1, self.limit);
            self.swap_mark = m.swap_used;
            self.swap_calm_since = now;
        } else if self.limit < self.max
            && !m.pressured
            && now.duration_since(self.swap_calm_since) >= Duration::from_secs(10)
        {
            self.limit += 1;
            self.swap_calm_since = now;
        }
    }

    /// Whether a core is left idle only because of memory.
    fn holds_back(&self) -> bool {
        if self.waiting.is_empty() || self.running >= self.max {
            return false;
        }
        match self.memory {
            None => false,
            Some(m) => {
                let free = m.available.saturating_sub(self.reserve);
                let room = self
                    .budget
                    .saturating_sub(self.reserved)
                    .max(free.saturating_sub(self.unseen) / 2);
                let smallest = self.waiting.last().map_or(0, |&(b, _)| b);
                self.running >= self.limit
                    || m.pressured
                    || free == 0
                    || self.estimate(smallest) > room
            }
        }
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
                        let Some((bytes, i, estimate)) = q.start() else {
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
                        let object = self.object(&base, &sources[i]);
                        lock(&queue).busy += from.elapsed();
                        match object {
                            Ok((obj, used)) => {
                                usage = used;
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
                        lock(&queue).finished(bytes, estimate, usage);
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
        eprintln!("{}", lock(&queue).report(began.elapsed(), default_jobs()));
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
        let status = Command::new(self.clang)
            .args(self.ldflags)
            .arg("-o")
            .arg(out)
            .args(&objects)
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
    fn object(&self, base: &blake3::Hasher, source: &Path) -> Result<(PathBuf, Option<Usage>)> {
        let mut h = base.clone();
        add(
            &mut h,
            &std::fs::read(source).with_context(|| format!("reading {}", source.display()))?,
        );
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
        cmd.args(self.cflags)
            .arg("-I")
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
    fn small_files_fill_the_room_large_ones_leave() {
        // 3 GiB to share: one 5 MiB file (about 1.6 GiB), then only what still fits.
        let mut q = queue(&[5 << 20, 5 << 20, 1 << 20, 1 << 20], 8, 5 * GIB);
        let started: Vec<usize> = std::iter::from_fn(|| q.start()).map(|j| j.1).collect();
        assert_eq!(started, [0, 2, 3]);
    }

    #[test]
    fn one_job_runs_however_short_memory_is() {
        let mut q = queue(&[5 << 20, 1 << 20], 8, GIB);
        assert!(q.start().is_some());
        assert!(q.start().is_none());
    }

    #[test]
    fn memory_freed_since_the_start_is_used() {
        let mut q = queue(&[5 << 20; 8], 8, 5 * GIB);
        assert_eq!(std::iter::from_fn(|| q.start()).count(), 1);
        assert!(q.holds_back());
        let mut m = q.memory.unwrap();
        m.available = 20 * GIB;
        q.observe(m, Instant::now());
        // 18 GiB are free above the reserve: every other core gets its file of about 1.6 GiB.
        assert_eq!(std::iter::from_fn(|| q.start()).count(), 7);
    }

    #[test]
    fn growing_swap_lowers_the_job_count_and_calm_raises_it() {
        let mut q = queue(&[1 << 20; 40], 12, 20 * GIB);
        while q.start().is_some() {}
        let now = Instant::now();
        let mut m = q.memory.unwrap();
        m.swap_used += GIB;
        q.observe(m, now);
        assert_eq!(q.limit, 9);
        q.observe(m, now + Duration::from_secs(11));
        assert_eq!(q.limit, 10);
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
        let (src, cache) = (dir.path().join("src"), dir.path().join("cache"));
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
}
