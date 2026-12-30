//! Compiles translated C files with clang: several at once, and each object is kept
//! under a hash of everything that goes into it, so a stopped or repeated run only
//! compiles what changed.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, anyhow, bail};

/// Objects not used for this long are removed.
const KEEP: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// Memory left for each clang job; a large translated file needs a lot at `-O2`.
const RAM_PER_JOB: u64 = 2 << 30;

pub struct Build<'a> {
    pub clang: &'a Path,
    /// Flags for compiling each file (without `-c`, `-o` or `-I`).
    pub cflags: &'a [&'a str],
    /// Flags for linking the objects.
    pub ldflags: &'a [&'a str],
    /// Holds the headers the sources include.
    pub include_dir: &'a Path,
    pub cache_dir: &'a Path,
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

/// One job per core, fewer when memory is short.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn default_jobs() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    match physical_memory() {
        Some(ram) => jobs_for(cores, ram),
        None => cores,
    }
}

fn jobs_for(cores: usize, ram: u64) -> usize {
    cores.min((ram / RAM_PER_JOB).max(1) as usize)
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn physical_memory() -> Option<u64> {
    let out = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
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
        let step = (total / 20).max(1);
        let (next, done, reused) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        );
        let failed = AtomicBool::new(false);
        let objects: Mutex<Vec<PathBuf>> = Mutex::new(vec![PathBuf::new(); total]);
        let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let jobs = self.jobs.clamp(1, total.max(1));
        eprintln!("hayt-native: compiling {total} file(s), {jobs} at a time");

        std::thread::scope(|sc| {
            for _ in 0..jobs {
                sc.spawn(|| {
                    while !failed.load(Relaxed) {
                        let Some(&(_, i)) = order.get(next.fetch_add(1, Relaxed)) else {
                            return;
                        };
                        match self.object(&base, &sources[i]) {
                            Ok((obj, hit)) => {
                                objects.lock().unwrap_or_else(|e| e.into_inner())[i] = obj;
                                if hit {
                                    reused.fetch_add(1, Relaxed);
                                }
                                let n = done.fetch_add(1, Relaxed) + 1;
                                if total > 20 && n % step == 0 {
                                    eprintln!("hayt-native: {n}/{total} files ready");
                                }
                            }
                            Err(e) => {
                                failed.store(true, Relaxed);
                                first_error
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .get_or_insert(e);
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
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

    /// The object for `source`, and whether it was already there.
    fn object(&self, base: &blake3::Hasher, source: &Path) -> Result<(PathBuf, bool)> {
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
            return Ok((obj, true));
        }
        // A name of its own until it is complete, so a stopped run leaves no partial object.
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let tmp = self.cache_dir.join(format!(
            "{key}.{}.{}.tmp",
            std::process::id(),
            SERIAL.fetch_add(1, Relaxed)
        ));
        let status = Command::new(self.clang)
            .args(self.cflags)
            .arg("-I")
            .arg(self.include_dir)
            .arg("-c")
            .arg(source)
            .arg("-o")
            .arg(&tmp)
            .status()
            .with_context(|| format!("running {}", self.clang.display()))?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(anyhow!(
                "clang failed compiling {}: {status}",
                source.display()
            ));
        }
        std::fs::rename(&tmp, &obj).with_context(|| format!("saving {}", obj.display()))?;
        Ok((obj, false))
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

    #[test]
    fn fewer_jobs_when_memory_is_short() {
        assert_eq!(jobs_for(10, 8 << 30), 4);
        assert_eq!(jobs_for(10, 64 << 30), 10);
        assert_eq!(jobs_for(8, 1 << 30), 1);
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
        std::fs::write(src.join("b.c"), "int b(void) { return }\n").unwrap();
        assert!(build.dylib(&sources, &out).is_err());
    }
}
