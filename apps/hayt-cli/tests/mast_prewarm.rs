#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hayt_core::policy::ensure_outside_repo;

const GUEST_CACHE: &str = r"C:\hayt\cache-namespaces\example";

struct Fixture {
    temp: tempfile::TempDir,
    repo: PathBuf,
    container: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let repo = root.join("repo");
        let container = root.join("mast-container");
        fs::create_dir_all(&container).unwrap();
        write_file(&repo.join(".hayt-root"), "");
        write_file(&repo.join("profiles/default.toml"), "name = 'default'\n");
        write_file(
            &repo.join("target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe"),
            "",
        );
        write_file(&repo.join("title.exe"), "");
        write_file(
            &temp
                .path()
                .join("bridge/mast-bridges/hayt-metal/bridge.conf"),
            "",
        );
        write_script(
            &repo.join("target/release/hayt-rt"),
            r#"#!/bin/sh
set -eu
[ "$1" = translate ] && [ "$2" = --cache ] || exit 1
printf 'native cache=%s\n' "${HAYT_CACHE_DIR-}"
printf 'native metal cache=%s\n' "${HAYT_METAL_CACHE-}"
printf 'native earlier caches=%s\n' "${HAYT_EARLIER_CACHES-}"
printf 'native shared cache=%s\n' "${HAYT_SHARED_CACHE-}"
printf 'native action=%s\n' "$3"
"#,
        );
        write_script(
            &repo.join("target/mast/mast.framework/Versions/Current/Helpers/mast"),
            r#"#!/bin/sh
set -eu
case "$1" in
    inspect)
        [ "$2" = "$PWD/target/x86_64-pc-windows-gnullvm/release/hayt-rt.exe" ] || exit 1
        [ "${FAKE_MAST_INSPECT_FAIL-}" != 1 ] || exit 1
        if [ "${FAKE_MAST_UNINITIALIZED-}" = 1 ]; then
            printf 'container created on first run\n'
        else
            printf 'container 1234567890123456\n'
        fi
        ;;
    containers)
        if [ "$#" = 1 ]; then
            printf '0987654321098765 hayt-rt.exe\n'
        else
            [ "$2" = path ] && [ "$3" = 1234567890123456 ] || exit 1
            printf '%s\n' "$FAKE_MAST_CONTAINER"
        fi
        ;;
    run)
        if [ "$3" = --help ]; then
            : > "$FAKE_MAST_CONTAINER/bootstrapped"
        else
            printf '%s\n' "$@"
        fi
        ;;
    *) exit 1 ;;
esac
"#,
        );
        Self {
            temp,
            repo,
            container,
        }
    }

    fn command(&self) -> Command {
        let mut cli = Command::new(env!("CARGO_BIN_EXE_hayt"));
        cli.current_dir(&self.repo)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", self.temp.path().join("home"))
            .env("XDG_CACHE_HOME", self.temp.path().join("cache"))
            .env("BRIDGE_DIR", self.temp.path().join("bridge"))
            .env("FAKE_MAST_CONTAINER", &self.container);
        cli
    }

    fn prewarm(&self, runtime: &str, cache: Option<&str>, check: bool) -> Command {
        let mut cli = self.command();
        cli.args([
            "prewarm",
            "--runtime",
            runtime,
            "--no-build",
            "--mode",
            "auto",
        ]);
        if let Some(cache) = cache {
            cli.env("HAYT_CACHE_DIR", cache);
        }
        if check {
            cli.arg("--check");
        }
        cli.arg(self.repo.join("title.exe"));
        cli
    }

    fn assert_native_cache(&self, output: Output, expected: &Path, check: bool) -> String {
        let stdout = success(output);
        let cache = stdout
            .lines()
            .find_map(|line| line.strip_prefix("native cache="))
            .expect("native prewarm child did not report a cache");
        // Resolve a relative value from the same cwd as translate before applying
        // Hayt's policy to the shader subdirectory the child would use.
        let shaders = self.repo.join(cache).join("shaders");
        if let Err(err) = ensure_outside_repo(&shaders) {
            panic!("native prewarm got HAYT_CACHE_DIR={cache}; {err}");
        }
        assert_eq!(Path::new(cache), expected);
        let action = if check {
            "--check"
        } else {
            self.repo.to_str().unwrap()
        };
        assert!(
            stdout
                .lines()
                .any(|line| line == format!("native action={action}")),
            "{stdout}"
        );
        stdout
    }
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn write_script(path: &Path, contents: &str) {
    write_file(path, contents);
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn success(output: Output) -> String {
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        output.status.success(),
        "{}\n{stdout}\n{stderr}",
        output.status
    );
    stdout
}

#[test]
fn mast_native_prewarm_uses_named_guest_cache() {
    let fixture = Fixture::new();
    let stdout = fixture.assert_native_cache(
        fixture
            .prewarm("mast", Some(GUEST_CACHE), false)
            .output()
            .unwrap(),
        &fixture.container.join("hayt/cache-namespaces/example"),
        false,
    );
    assert!(stdout.contains(&format!(
        "native metal cache={}\n",
        fixture.temp.path().join("cache/hayt/cache").display()
    )));
}

#[test]
fn mast_native_prewarm_check_uses_named_guest_cache() {
    let fixture = Fixture::new();
    fixture.assert_native_cache(
        fixture
            .prewarm("mast", Some(GUEST_CACHE), true)
            .output()
            .unwrap(),
        &fixture.container.join("hayt/cache-namespaces/example"),
        true,
    );
    assert!(!fixture.container.join("hayt").exists());
    assert!(!fixture.temp.path().join("cache").exists());
}

#[test]
fn mast_native_prewarm_check_does_not_bootstrap_a_container() {
    let fixture = Fixture::new();
    let output = fixture
        .prewarm("mast", Some(GUEST_CACHE), true)
        .env("FAKE_MAST_UNINITIALIZED", "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim_end(),
        r#"{"warm":false,"mode":"auto","reason":"mast-cache-not-initialized","has_early_pipelines":false}"#
    );
    assert!(!fixture.container.join("bootstrapped").exists());
    assert!(!fixture.temp.path().join("cache").exists());
}

#[test]
fn mast_native_prewarm_does_not_use_unrelated_container_when_inspect_fails() {
    let fixture = Fixture::new();
    let unrelated = fixture
        .temp
        .path()
        .join("home/Library/Application Support/Mast/Containers/0987654321098765");
    fs::create_dir_all(&unrelated).unwrap();
    let run = |check| {
        fixture
            .prewarm("mast", Some(GUEST_CACHE), check)
            .env("FAKE_MAST_INSPECT_FAIL", "1")
            .output()
            .unwrap()
    };
    let prewarm = run(false);
    let check = run(true);
    let prewarm_stdout = String::from_utf8(prewarm.stdout).unwrap();
    let check_stdout = String::from_utf8(check.stdout).unwrap();
    assert_eq!(
        (prewarm.status.code(), check.status.code()),
        (Some(1), Some(3)),
        "prewarm output: {prewarm_stdout}\ncheck output: {check_stdout}"
    );
    assert!(!prewarm_stdout.contains("native cache="));
    assert!(check_stdout.contains("\"reason\":\"mast-cache-not-initialized\""));

    fixture.assert_native_cache(
        fixture
            .prewarm("mast", None, true)
            .env("FAKE_MAST_INSPECT_FAIL", "1")
            .output()
            .unwrap(),
        &unrelated.join("hayt/cache"),
        true,
    );
}

/// Every build has a container of its own: a new one is told where the earlier ones' caches are, and only a real
/// pass, not a check, where to write what all share.
#[test]
fn mast_native_prewarm_is_told_of_earlier_builds_caches() {
    let fixture = Fixture::new();
    let earlier = fixture.container.with_file_name("earlier-build").join("hayt/cache");
    write_file(&earlier.join("pipelines/early-pipelines.txt"), "key");
    let shared = fixture.temp.path().join("cache/hayt/cache/used");
    for check in [true, false] {
        let stdout = success(fixture.prewarm("mast", None, check).output().unwrap());
        let caches = format!("native earlier caches={}:{}\n", shared.display(), earlier.display());
        assert!(stdout.contains(&caches), "{stdout}");
        let told = if check { String::new() } else { shared.display().to_string() };
        assert!(stdout.contains(&format!("native shared cache={told}\n")), "{stdout}");
    }
    assert_eq!(fs::read_to_string(earlier.join("pipelines/early-pipelines.txt")).unwrap(), "key");
    // A cache the user named is used as it is.
    let stdout = success(fixture.prewarm("mast", fixture.temp.path().join("own").to_str(), false).output().unwrap());
    assert!(stdout.contains("native earlier caches=\n"), "{stdout}");
}

#[test]
fn mast_native_prewarm_uses_default_or_explicit_host_cache() {
    let fixture = Fixture::new();
    let host_cache = fixture.temp.path().join("explicit-cache");
    for check in [true, false] {
        fixture.assert_native_cache(
            fixture.prewarm("mast", None, check).output().unwrap(),
            &fixture.container.join("hayt/cache"),
            check,
        );
        for runtime in ["mast", "crossarch"] {
            fixture.assert_native_cache(
                fixture
                    .prewarm(runtime, host_cache.to_str(), check)
                    .output()
                    .unwrap(),
                &host_cache,
                check,
            );
        }
    }
}

#[test]
fn mast_native_prewarm_preserves_explicit_host_archive_cache() {
    let fixture = Fixture::new();
    let archive = fixture.temp.path().join("explicit-archive");
    for (check, value) in [(true, "0"), (false, archive.to_str().unwrap())] {
        let stdout = fixture.assert_native_cache(
            fixture
                .prewarm("mast", Some(r"c:/../hayt/cache-namespaces\example"), check)
                .env("HAYT_METAL_CACHE", value)
                .env("WINEPREFIX", fixture.temp.path().join("wine-prefix"))
                .output()
                .unwrap(),
            &fixture.container.join("hayt/cache-namespaces/example"),
            check,
        );
        assert!(stdout.contains(&format!("native metal cache={value}\n")));
    }
}

#[test]
fn mast_native_prewarm_rejects_archive_fallback_inside_checkout() {
    let fixture = Fixture::new();
    let output = fixture
        .prewarm("mast", Some(GUEST_CACHE), false)
        .env("XDG_CACHE_HOME", "relative-cache")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("it is inside the Hayt source tree"),
        "{stderr}"
    );
    assert!(!fixture.repo.join("relative-cache").exists());
}

#[test]
fn mast_run_preserves_guest_cache_path_with_or_without_prewarm() {
    let fixture = Fixture::new();
    for skip in [false, true] {
        let mut cli = fixture.command();
        cli.args(["run", "--runtime", "mast", "--no-build", "--no-report"])
            .env("HAYT_CACHE_DIR", GUEST_CACHE)
            .env("HAYT_PREWARM", "auto");
        if skip {
            cli.arg("--no-prewarm");
        }
        let stdout = success(cli.arg(fixture.repo.join("title.exe")).output().unwrap());
        assert!(stdout.contains(&format!("--env\nHAYT_CACHE_DIR={GUEST_CACHE}\n")));
        assert_eq!(
            stdout.contains(&format!(
                "native cache={}\n",
                fixture
                    .container
                    .join("hayt/cache-namespaces/example")
                    .display()
            )),
            !skip,
        );
        if skip {
            assert!(!stdout.contains("native cache="));
        }
    }
}
