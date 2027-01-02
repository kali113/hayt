//! A title whose GPU work stopped for good while it starts is started again.
//!
//! On some Macs a start now and then hangs the GPU as the world appears, and it hangs again in every frame. The
//! Metal bridge replaces its command queue then, which often is enough. Where it is not, the bridge gives up, says so
//! in the log and sends nothing any more: the picture stands still until the user ends the title and starts it again.
//! Here that is done for them, under ARM64 Wine, on every Apple family. The cause of those hangs is not known, so this
//! is a way round them and no fix. Seen by its authors on one Mac (Apple family 7, M1 Pro); never seen on Hayt in play.
//!
//! What is never ended: a title that still draws, one whose queue was replaced after the bridge gave up, one that only
//! stands still without the bridge's word for it (a paused title or a sleeping Mac look like that), and any title later
//! than [`BootRestart::watch`] after its start. After [`MOST`] more starts the last one is left as it is.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// How often a title is started again, at most.
pub(crate) const MOST: u32 = 2;
const LOOK: Duration = Duration::from_millis(250);

/// How a hung start is found and ended.
pub(crate) struct BootRestart {
    /// Wine's own way to end what runs in a prefix.
    pub(crate) wineserver: PathBuf,
    pub(crate) prefix: PathBuf,
    /// How long after its start a title is watched.
    pub(crate) watch: Duration,
    /// How long the GPU work must have been stopped: a save the title is writing gets done, and a queue the bridge
    /// replaces after all takes the word back.
    pub(crate) grace: Duration,
    /// How long the title has to be gone once it was ended.
    pub(crate) end: Duration,
}

impl BootRestart {
    /// None if Wine's server is not beside `wine`.
    pub(crate) fn new(wine: &Path, prefix: &Path) -> Option<BootRestart> {
        let wineserver = wine.with_file_name("wineserver");
        wineserver.is_file().then(|| BootRestart {
            wineserver,
            prefix: prefix.to_owned(),
            watch: Duration::from_secs(300),
            grace: Duration::from_secs(10),
            end: Duration::from_secs(15),
        })
    }

    /// Waits for the title to end. None: its GPU work had stopped for good while it started, and it was ended for that.
    pub(crate) fn wait(&self, child: &mut Child, log: &Path) -> std::io::Result<Option<ExitStatus>> {
        let started = Instant::now();
        let mut halts = Halts::default();
        let mut since = None;
        // A title that gave up at the very end of the watch still gets its grace.
        while since.is_some() || started.elapsed() < self.watch {
            if let Some(status) = child.try_wait()? {
                return Ok(Some(status));
            }
            since = halts.look(log).then(|| since.unwrap_or_else(Instant::now));
            if since.is_some_and(|at| at.elapsed() >= self.grace) {
                eprintln!("hayt: the GPU stopped for good while the title was starting; ending it");
                if self.stop(child)? {
                    return Ok(None);
                }
                eprintln!("hayt: the title could not be ended; quit it yourself, then start it again");
                break;
            }
            std::thread::sleep(LOOK);
        }
        child.wait().map(Some)
    }

    /// Ends the title and Wine's server. False if one of them is still there.
    fn stop(&self, child: &mut Child) -> std::io::Result<bool> {
        let mut server = Command::new(&self.wineserver)
            .arg("-k")
            .env("WINEPREFIX", &self.prefix)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let server_gone = gone(&mut server, self.end)?;
        if !server_gone {
            let _ = server.kill();
            let _ = server.wait();
        }
        if !gone(child, self.end)? {
            let _ = child.kill();
        }
        Ok(gone(child, self.end)? && server_gone)
    }
}

/// Whether `child` ends within `time`.
fn gone(child: &mut Child, time: Duration) -> std::io::Result<bool> {
    let started = Instant::now();
    loop {
        if child.try_wait()?.is_some() {
            return Ok(true);
        }
        if started.elapsed() >= time {
            return Ok(false);
        }
        std::thread::sleep(LOOK.min(time));
    }
}

/// Where the log of a start that was ended is kept, the `n`th of this launch.
pub(crate) fn hung_log(log: &Path, n: u32) -> PathBuf {
    let mut name = log.file_stem().unwrap_or_default().to_owned();
    name.push(format!(".hung-{n}"));
    if let Some(extension) = log.extension() {
        name.push(".");
        name.push(extension);
    }
    log.with_file_name(name)
}

/// The bridge's word in a log that grows: whether it has given up, by the last line that says so or takes it back.
#[derive(Default)]
struct Halts {
    read: u64,
    /// The start of a line whose end is not written yet.
    open: Vec<u8>,
    halted: bool,
}

impl Halts {
    fn look(&mut self, log: &Path) -> bool {
        let mut new = Vec::new();
        let read = File::open(log).and_then(|mut file| {
            file.seek(SeekFrom::Start(self.read))?;
            file.read_to_end(&mut new)
        });
        self.read += read.map_or(0, |n| n as u64);
        self.take(&new);
        self.halted
    }

    fn take(&mut self, new: &[u8]) {
        for part in new.split_inclusive(|&b| b == b'\n') {
            self.open.extend_from_slice(part);
            if part.ends_with(b"\n") {
                let line = String::from_utf8_lossy(&self.open);
                if line.contains("hayt_metal: mtl4 ") {
                    if line.contains("halting submissions") || line.contains("halting further submissions") {
                        self.halted = true;
                    } else if line.contains("mtl4 replaced command queue") {
                        self.halted = false;
                    }
                }
                self.open.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALT: &str = "hayt_metal: mtl4 semaphore timeout (10s) in submit (last_serial=9 ev=8 xev=7); halting submissions";

    #[test]
    fn a_line_is_taken_whole_and_a_replaced_queue_takes_the_word_back() {
        let mut halts = Halts::default();
        for (new, halted) in [
            ("INFO title: halting submissions\n", false),
            ("hayt_metal: mtl4 halting further ", false),
            ("submissions after fatal GPU fault (code=1 iogpu=4)", false),
            ("\nhayt_metal: mtl4 replaced display queue #1 (reason=timeout-recovery)\n", true),
            ("hayt_metal: mtl4 replaced command queue #2 (reason=timeout-hung)\n", false),
            ("x\nhayt_metal: mtl4 queue recovery limit (32) reached (?); halting submissions\n", true),
        ] {
            halts.take(new.as_bytes());
            assert_eq!(halts.halted, halted, "after {new:?}");
        }
    }

    /// Every place where the bridge gives up says it in words this file knows.
    #[test]
    fn the_bridge_says_it_wherever_it_gives_up() {
        let mut places = 0;
        for source in [
            include_str!("../../../bridge/metal/mtl4-cmd-state.h"),
            include_str!("../../../bridge/metal/mtl4-queue-recovery.h"),
        ] {
            for (at, _) in source.match_indices("atomic_exchange(&mtl4_gpu_halted, 1)") {
                let said = source[at..].split_once("fprintf(stderr,").unwrap().1.split_once(");\n").unwrap().0;
                let mut halts = Halts::default();
                halts.take(said.replace(['\n', '"'], " ").as_bytes());
                halts.take(b"\n");
                assert!(halts.halted, "{said}");
                places += 1;
            }
        }
        assert_eq!(places, 4);
        assert!(include_str!("../../../bridge/metal/mtl4-queue-recovery.h").contains("hayt_metal: mtl4 replaced command queue #"));
    }

    #[test]
    fn a_hung_log_is_kept_beside_the_log() {
        assert_eq!(hung_log(Path::new("/a/last-session.log"), 2), Path::new("/a/last-session.hung-2.log"));
        assert_eq!(hung_log(Path::new("/a/run"), 1), Path::new("/a/run.hung-1"));
    }

    #[cfg(unix)]
    mod starts {
        use super::*;

        /// A title that is a shell script and counts its starts, and a Wine server that ends it.
        struct Fake {
            dir: tempfile::TempDir,
            restart: BootRestart,
        }

        impl Fake {
            fn new(server: &str, watch: Duration) -> Fake {
                use std::os::unix::fs::PermissionsExt;
                let dir = tempfile::tempdir().unwrap();
                let wineserver = dir.path().join("wineserver");
                std::fs::write(&wineserver, format!("#!/bin/sh\n{server}\n")).unwrap();
                std::fs::set_permissions(&wineserver, std::fs::Permissions::from_mode(0o755)).unwrap();
                let mut restart = BootRestart::new(&dir.path().join("wine"), dir.path()).unwrap();
                (restart.watch, restart.grace, restart.end) =
                    (watch, Duration::from_millis(600), Duration::from_secs(5));
                Fake { dir, restart }
            }

            /// `title` runs with `$n`, the number of this start. Gives how it ended, and its starts.
            fn run(&self, title: &str) -> (ExitStatus, u32) {
                let count = self.dir.path().join("starts");
                let mut cmd = Command::new("/bin/sh");
                cmd.arg("-c")
                    .arg(format!("echo $$ > pid; echo >> starts; n=$(($(wc -l < starts))); {title}"))
                    .current_dir(self.dir.path());
                let log = self.log();
                let (status, _) =
                    crate::run_child_with_session_log(&mut cmd, "hayt-run: test", &[], Some(&log), false, Some(&self.restart), "test")
                        .unwrap();
                (status, std::fs::read_to_string(count).unwrap().lines().count() as u32)
            }

            fn log(&self) -> PathBuf {
                self.dir.path().join("session.log")
            }
        }

        const KILL: &str = r#"[ "$1" = -k ] && kill -9 "$(cat "$WINEPREFIX/pid")""#;
        const LONG: Duration = Duration::from_secs(60);

        #[test]
        fn a_hung_start_is_made_again_and_its_log_kept() {
            let fake = Fake::new(KILL, LONG);
            let (status, starts) =
                fake.run(&format!("if [ $n = 1 ]; then echo '{HALT}' >&2; exec sleep 60; fi; echo fine; exit 7"));
            assert_eq!((status.code(), starts), (Some(7), 2));
            let kept = std::fs::read_to_string(fake.dir.path().join("session.hung-1.log")).unwrap();
            assert!(kept.contains(HALT));
            let log = std::fs::read_to_string(fake.log()).unwrap();
            assert!(log.starts_with("hayt-run: test\n") && log.contains("fine") && !log.contains("halting"));
        }

        #[test]
        fn a_start_that_always_hangs_is_left_alone_in_the_end() {
            let fake = Fake::new(KILL, LONG);
            let last = MOST + 1;
            let (status, starts) =
                fake.run(&format!("echo '{HALT}' >&2; if [ $n = {last} ]; then sleep 2; exit 3; fi; exec sleep 60"));
            assert_eq!((status.code(), starts), (Some(3), last));
        }

        #[test]
        fn a_title_that_ends_by_itself_or_goes_on_is_not_started_again() {
            let fake = Fake::new("touch \"$WINEPREFIX/ended\"", LONG);
            let replaced = "hayt_metal: mtl4 replaced command queue #1 (reason=timeout-hung)";
            for title in [
                format!("echo '{HALT}' >&2; exit 5"),
                format!("echo '{HALT}' >&2; echo '{replaced}' >&2; sleep 2; exit 5"),
                "echo 'hayt_metal: mtl4 submit serial 4 failed' >&2; sleep 2; exit 5".to_owned(),
            ] {
                let _ = std::fs::remove_file(fake.dir.path().join("starts"));
                let (status, starts) = fake.run(&title);
                assert_eq!((status.code(), starts), (Some(5), 1), "{title}");
            }
            assert!(!fake.dir.path().join("ended").exists());
        }

        #[test]
        fn a_title_past_its_start_is_never_ended() {
            let fake = Fake::new("touch \"$WINEPREFIX/ended\"", Duration::from_millis(500));
            let (status, starts) = fake.run(&format!("sleep 1.5; echo '{HALT}' >&2; sleep 1.5; exit 6"));
            assert_eq!((status.code(), starts), (Some(6), 1));
            assert!(!fake.dir.path().join("ended").exists());
        }

        #[test]
        fn a_server_that_ends_nothing_leaves_it_to_a_kill() {
            let fake = Fake::new("exit 0", LONG);
            let mut restart = BootRestart::new(&fake.dir.path().join("wine"), fake.dir.path()).unwrap();
            // The server needs time to start and end on a busy Mac; the title never ends by itself.
            (restart.grace, restart.end) = (Duration::ZERO, Duration::from_secs(5));
            std::fs::write(fake.log(), format!("{HALT}\n")).unwrap();
            let mut child = Command::new("sleep").arg("60").spawn().unwrap();
            assert!(restart.wait(&mut child, &fake.log()).unwrap().is_none());
        }
    }
}
