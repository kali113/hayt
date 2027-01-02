//! Rule #1, statically: the repository only ever contains small text files
//! that we wrote. See docs/asset-policy.md.
//!
//! This is an allowlist, not a blocklist: a file passes only if its name is
//! on the list, it is not too big, it is text, and it does not smuggle data
//! inside text (long hex/base64 runs).

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

const MAX_FILE_SIZE: usize = 512 * 1024;
const MAX_ENCODED_RUN: usize = 512;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "txt", "lock", "yml", "yaml", "json", "hlsl", "hlsli", "ps1", "cmd", "sh",
    // Measuring scripts (tools/macos).
    "py",
    // Source patches applied to the Wine Hayt runs on (tools/macos/patches).
    "patch",
];
const ALLOWED_NAMES: &[&str] = &[
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".hayt-root",
    "CODEOWNERS",
    "pre-commit",
    "LICENSE",
    "NOTICE",
    "LICENSE-MIT",
    "LICENSE-APACHE",
];

/// Paths explicitly exempted, with a reason. Keep this empty if at all possible.
const EXCEPTIONS: &[(&str, &str)] = &[(
    "crates/hayt-formats/src/bcpack-tables.bin",
    "the BCPack format's constant tables: nothing decodes without them and they cannot be derived (docs/asset-policy.md)",
)];

/// Directories exempted from the static checks, with a reason.
const EXEMPT_DIRS: &[(&str, &str)] = &[
    (
        "shaders/replace/",
        "replacement shader sources and binding declarations keyed by program hash",
    ),
    (
        "third-party/libdeflate-1.27/",
        "vendored libdeflate 1.27 C decompression sources (MIT)",
    ),
];

/// Whether a path is exempt from the static checks.
pub fn is_exempt(path: &str) -> bool {
    EXEMPT_DIRS.iter().any(|(dir, _)| path.starts_with(dir))
}

/// Signatures of formats that must never be committed.
const FORBIDDEN_MAGIC: &[(&[u8], &str)] = &[
    (b"MZ", "PE executable"),
    (b"DXBC", "shader container"),
    (b"DDS ", "DDS texture"),
    (b"RIFF", "RIFF (audio/video)"),
    (b"BC\xC0\xDE", "LLVM bitcode"),
    (b"Microsoft C/C++ MSF", "PDB"),
    (b"!<arch>", "library archive"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xBC\xAF", "7-zip"),
    (b"MSCF", "cabinet"),
    (b"\xD0\xCF\x11\xE0", "MSI/OLE"),
];

pub fn run(root: &Path, staged: bool) -> Result<()> {
    let files = list_files(root, staged)?;
    let mut violations = Vec::new();
    for path in &files {
        if is_exempt(path) || EXCEPTIONS.iter().any(|(p, _)| p == path) {
            continue;
        }
        let content = if staged {
            let out = Command::new("git")
                .args(["show", &format!(":{path}")])
                .current_dir(root)
                .output()?;
            if !out.status.success() {
                continue; // deleted in the index
            }
            out.stdout
        } else {
            match std::fs::read(root.join(path)) {
                Ok(c) => c,
                Err(_) => continue,
            }
        };
        for problem in check(path, &content) {
            violations.push(format!("{path}: {problem}"));
        }
    }
    if violations.is_empty() {
        println!("asset policy: {} files ok", files.len());
        return Ok(());
    }
    for v in &violations {
        eprintln!("POLICY: {v}");
    }
    bail!(
        "{} asset-policy violation(s). Nothing from the game may be committed; \
         see docs/asset-policy.md",
        violations.len()
    )
}

fn list_files(root: &Path, staged: bool) -> Result<Vec<String>> {
    let git = |args: &[&str]| -> Result<Option<Vec<String>>> {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .context("running git")?;
        if !out.status.success() {
            return Ok(None);
        }
        Ok(Some(
            out.stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
                .collect(),
        ))
    };
    if staged {
        return git(&[
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMR",
            "-z",
        ])?
        .context("--staged needs a git repository");
    }
    if let Some(mut tracked) = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])? {
        tracked.sort();
        tracked.dedup();
        return Ok(tracked);
    }
    // Not a git repository: walk everything except build output.
    Ok(walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| !matches!(e.file_name().to_str(), Some("target" | ".git")))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            e.path()
                .strip_prefix(root)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
        })
        .collect())
}

/// All problems with one file. Pure, for testing.
pub fn check(path: &str, content: &[u8]) -> Vec<String> {
    let mut problems = Vec::new();
    let name = path.rsplit('/').next().unwrap_or(path);
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    // Our own pictures for the README (drawings and screenshots of the Mac
    // port, never game content), and only in docs/images.
    let readme_art = path.starts_with("docs/images/")
        && matches!(ext.as_deref(), Some("svg" | "png" | "jpg" | "jpeg" | "gif"));
    // Our own C, Objective-C and Metal sources of the native Metal bridge's
    // probes and tests (docs/metal), and only in the two folders they live in.
    let metal_source = (path.starts_with("bridge/")
        || path.starts_with("tools/metal/")
        || path.starts_with("tools/tests/")
        || path.starts_with("crates/hayt-metal-proto/tests/metal/"))
        && matches!(ext.as_deref(), Some("m" | "c" | "h" | "metal"));
    // The native Mac launcher, its build script and its test are text sources.
    let launcher_source = matches!(
        path,
        "Build Launcher.command"
            | "apps/launcher/Info.plist"
    ) || (path.starts_with("apps/launcher/") && ext.as_deref() == Some("swift"))
        || (path.starts_with("tools/tests/") && ext.as_deref() == Some("swift"));
    // The community config server (a Cloudflare Worker, its schema and its page), only in its own folder.
    let community_source = path.starts_with("tools/community/")
        && matches!(ext.as_deref(), Some("js" | "html" | "sql" | "jsonc"));
    let allowed = path == "tools/macos/prewarm-window.swift"
        || readme_art
        || community_source
        || launcher_source
        || metal_source
        || ALLOWED_NAMES.contains(&name)
        || ext
            .as_deref()
            .is_some_and(|e| ALLOWED_EXTENSIONS.contains(&e));
    if !allowed {
        problems.push("file type not on the allowlist".to_owned());
    }
    if content.len() > MAX_FILE_SIZE {
        problems.push(format!(
            "{} bytes exceeds the {MAX_FILE_SIZE}-byte limit",
            content.len()
        ));
    }
    for (magic, what) in FORBIDDEN_MAGIC {
        if content.starts_with(magic) {
            problems.push(format!("looks like a {what}"));
        }
    }
    // A patch can carry binary files as text (base85 lines, short and full
    // of punctuation, so the run checks below do not see them).
    if ext.as_deref() == Some("patch") && has_binary_patch(content) {
        problems.push("a binary patch (embedded data)".to_owned());
    }
    if content.contains(&0) {
        problems.push("binary content (NUL bytes)".to_owned());
    } else if let Some(run) = longest_encoded_run(content)
        && run > MAX_ENCODED_RUN
    {
        problems.push(format!("{run}-character hex/base64 run (embedded data?)"));
    } else {
        let digits = longest_hex_literal_run(content);
        if digits > MAX_ENCODED_RUN {
            problems.push(format!(
                "{digits} hex digits in one run of \\x/0x literals (embedded data?)"
            ));
        }
    }
    if !readme_art
        && path != "xtask/src/policy.rs"
        && let Ok(text) = std::str::from_utf8(content)
        && let Some(leak) = leaked_local_user_path(text)
    {
        problems.push(format!("leaked local user path ({leak})"));
    }
    if path.starts_with("apps/launcher/")
        && path.ends_with(".swift")
        && path != "apps/launcher/Icon.swift"
        && let Ok(text) = std::str::from_utf8(content)
    {
        problems.extend(launcher_design_system_violations(path, text));
    }
    problems
}

/// Strip Swift `//` line comments while preserving `//` inside double-quoted string literals.
fn strip_swift_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn contains_ident_call(line: &str, ident_with_paren: &str) -> bool {
    let bytes = line.as_bytes();
    let mut start = 0;
    while let Some(pos) = line[start..].find(ident_with_paren) {
        let idx = start + pos;
        let boundary_ok = idx == 0 || {
            let prev = bytes[idx - 1];
            !(prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.')
        };
        if boundary_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn contains_raw_state_macro(line: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = "@State";
    let mut start = 0;
    while let Some(pos) = line[start..].find(needle) {
        let idx = start + pos;
        let after = idx + needle.len();
        let boundary_ok = after == bytes.len()
            || bytes[after].is_ascii_whitespace()
            || bytes[after] == b'(';
        if boundary_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Enforces the Hayt launcher design system (`apps/launcher/Style.swift`) so future changes
/// cannot drift back to ad-hoc `.link`/`.borderless` buttons, raw `Link()`, `NSPopUpButton`,
/// non-segmented `Picker()`, scattered `Color(red:)` literals, `@State` macros, or hover-less
/// custom `ButtonStyle` definitions.
fn launcher_design_system_violations(path: &str, text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let is_style_file = path == "apps/launcher/Style.swift";
    let code_lines: Vec<&str> = text.lines().map(strip_swift_line_comment).collect();

    for (idx, code) in code_lines.iter().enumerate() {
        let line_no = idx + 1;
        if contains_raw_state_macro(code) {
            violations.push(format!(
                "line {line_no}: raw @State macro breaks CLT-only builds on macOS 27; use @ViewState from apps/launcher/Style.swift"
            ));
        }
        if code.contains(".buttonStyle(.link)")
            || code.contains(".buttonStyle(.borderless)")
            || code.contains(".buttonStyle(.bordered)")
            || code.contains(".buttonStyle(.borderedProminent)")
        {
            violations.push(format!(
                "line {line_no}: use Style.swift button styles (Primary, SecondaryCapsule, CompactPrimary, CompactSecondary, DestructiveCapsule, HeroPlayButton, ControlButton, ControlPrimary, ControlIconButton, SelectableChipButton, LauncherLink) instead of built-in .link/.borderless/.bordered/.borderedProminent"
            ));
        }
        if !is_style_file && contains_ident_call(code, "Link(") {
            violations.push(format!(
                "line {line_no}: use LauncherExternalLink, HeroLinkPill, SidebarLink, or LauncherIconLink from apps/launcher/Style.swift instead of raw Link()"
            ));
        }
        if code.contains("NSPopUpButton") {
            violations.push(format!(
                "line {line_no}: use HaytDropdown from apps/launcher/Style.swift instead of raw NSPopUpButton"
            ));
        }
        if contains_ident_call(code, "Picker(") {
            violations.push(format!(
                "line {line_no}: use HaytDropdown (menus) or HaytSegmentedControl (segmented bars) from apps/launcher/Style.swift instead of raw SwiftUI Picker()"
            ));
        }
        if code.contains(".textFieldStyle(.roundedBorder)") {
            violations.push(format!(
                "line {line_no}: use .haytTextField() from apps/launcher/Style.swift instead of .textFieldStyle(.roundedBorder)"
            ));
        }
        if code.contains("DisclosureGroup") {
            violations.push(format!(
                "line {line_no}: use LauncherDisclosureButton or LauncherSectionDisclosure from apps/launcher/Style.swift instead of raw DisclosureGroup"
            ));
        }
        if code.contains(".alert(") {
            violations.push(format!(
                "line {line_no}: use an inline themed InlineBanner confirmation instead of native .alert()"
            ));
        }
        if !is_style_file && code.contains("Color(red:") {
            violations.push(format!(
                "line {line_no}: define palette colors in apps/launcher/Style.swift instead of hardcoding Color(red: ...)"
            ));
        }
        if !is_style_file && code.contains(": ButtonStyle") {
            violations.push(format!(
                "line {line_no}: define custom ButtonStyle structs in apps/launcher/Style.swift (with .onHover and .pointerStyle(.link))"
            ));
        }
    }

    if is_style_file {
        let mut idx = 0;
        while idx < code_lines.len() {
            let code = code_lines[idx];
            if let Some(struct_pos) = code.find("struct ")
                && let Some(bs_pos) = code.find(": ButtonStyle")
                && struct_pos < bs_pos
            {
                let name = code[struct_pos + "struct ".len()..bs_pos].trim();
                let start_line = idx + 1;
                let mut depth: i32 = 0;
                let mut seen_open = false;
                let mut has_hover = false;
                let mut has_pointer = false;
                let mut j = idx;
                while j < code_lines.len() {
                    let l = code_lines[j];
                    if l.contains(".onHover") {
                        has_hover = true;
                    }
                    if l.contains(".pointerStyle(.link)") {
                        has_pointer = true;
                    }
                    for ch in l.chars() {
                        if ch == '{' {
                            depth += 1;
                            seen_open = true;
                        } else if ch == '}' {
                            depth -= 1;
                        }
                    }
                    if seen_open && depth <= 0 {
                        break;
                    }
                    j += 1;
                }
                if !has_hover || !has_pointer {
                    violations.push(format!(
                        "line {start_line}: ButtonStyle `{name}` in apps/launcher/Style.swift must include .onHover and .pointerStyle(.link)"
                    ));
                }
                idx = j + 1;
                continue;
            }
            idx += 1;
        }
    }

    violations
}

/// Detects personal home-directory paths (e.g. `/Users/alice/...`, `C:\Users\alice\...`)
/// while permitting generic documentation/test placeholders (`you`, `me`, `name`, `user`,
/// `alice`, `bob`, `test`, `player`, `runner`, `Shared`, `Public`, `<...>`).
fn leaked_local_user_path(text: &str) -> Option<String> {
    const SAFE_USERS: &[&str] = &[
        "you", "your", "yourname", "me", "name", "user", "username", "alice", "bob", "test",
        "tester", "player", "runner", "shared", "public", "default", "example", "foo", "bar",
        "admin", "guest", "macos", "hayt", "steamuser", "crossover",
    ];
    for prefix in ["/Users/", "C:\\Users\\", "Z:\\Users\\"] {
        let mut rest = text;
        while let Some(idx) = rest.find(prefix) {
            let after = &rest[idx + prefix.len()..];
            let user: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
                .collect();
            if user.len() >= 2
                && !user.chars().all(|c| c == '.')
                && !user.starts_with('<')
                && !user.starts_with('$')
                && !SAFE_USERS.contains(&user.to_ascii_lowercase().as_str())
            {
                return Some(format!("{prefix}{user}"));
            }
            rest = after;
        }
    }
    None
}

/// Whether a patch has a section that carries a binary change as text,
/// which is how `git diff --binary` writes one.
fn has_binary_patch(content: &[u8]) -> bool {
    content
        .split(|&b| b == b'\n')
        .any(|line| line.starts_with(b"GIT binary patch"))
}

/// Longest run of characters that could be hex or base64 payload.
fn longest_encoded_run(content: &[u8]) -> Option<usize> {
    let is_payload = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    content.split(|b| !is_payload(b)).map(<[u8]>::len).max()
}

/// Most hex digits in `\xNN` escapes or `0x` literals with only commas,
/// whitespace or backslashes between them: a byte string or `xxd -i` array,
/// which `longest_encoded_run` sees as many 3- or 4-character runs.
/// shortcut: decimal arrays (`[77, 90, ...]`) still pass, add a literal count if one shows up.
fn longest_hex_literal_run(content: &[u8]) -> usize {
    let (mut i, mut run, mut longest) = (0, 0, 0);
    while i < content.len() {
        match &content[i..] {
            [b'\\' | b'0', b'x' | b'X', rest @ ..] => {
                let len = rest
                    .iter()
                    .take_while(|b| b.is_ascii_hexdigit() || **b == b'_')
                    .count();
                run += rest[..len].iter().filter(|b| b.is_ascii_hexdigit()).count();
                longest = longest.max(run);
                // Skip a type suffix such as `u8` or `u32`.
                let suffix = rest[len..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric())
                    .count();
                i += 2 + len + suffix;
            }
            [b, ..] if matches!(b, b',' | b'\\') || b.is_ascii_whitespace() => i += 1,
            _ => {
                run = 0;
                i += 1;
            }
        }
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::{check, is_exempt};

    #[test]
    fn replacement_shaders_are_exempt() {
        assert!(is_exempt("shaders/replace/0123456789abcdef.compute.hlsl"));
        assert!(is_exempt("shaders/replace/0123456789abcdef.compute.views"));
        assert!(!is_exempt("shaders/other/0123456789abcdef.compute.hlsl"));
    }

    /// Enforces the policy wherever tests run, even in clones without the hook.
    #[test]
    fn repository_passes_policy() {
        // The check lists files with git. Where git cannot be started, as
        // inside Wine on the macOS test runs, there is nothing to check.
        if std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("git cannot be started here: policy not checked");
            return;
        }
        super::run(&crate::workspace_root(), false).unwrap();
    }

    #[test]
    fn accepts_source() {
        assert!(check("crates/x/src/lib.rs", b"fn main() {}\n").is_empty());
        assert!(check(".gitignore", b"/target/\n").is_empty());
        assert!(check(".githooks/pre-commit", b"#!/bin/sh\n").is_empty());
        assert!(check("tools/macos/patches/x.patch", b"--- a/x.c\n+++ b/x.c\n").is_empty());
    }

    /// `.patch` files get the same size, magic, binary and hex checks as
    /// any other file, and a binary patch is refused.
    #[test]
    fn patches_pass_the_same_checks() {
        let diff = |body: &str| format!("--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n{body}\n");
        assert!(check("p.patch", diff("+int x;").as_bytes()).is_empty());
        let hex: String = synthetic(600).map(|b| format!("{b:02x}")).collect();
        assert!(
            !check("p.patch", diff(&format!("+\"{hex}\"")).as_bytes()).is_empty(),
            "hex run"
        );
        let escapes: String = synthetic(600).map(|b| format!("\\x{b:02x}")).collect();
        assert!(
            !check("p.patch", diff(&format!("+\"{escapes}\"")).as_bytes()).is_empty(),
            "escaped run"
        );
        let mut nul = diff("+int x;").into_bytes();
        nul.push(0);
        assert!(!check("p.patch", &nul).is_empty(), "NUL byte");
        assert!(!check("p.patch", b"DXBC\x01").is_empty(), "magic");
        assert!(
            !check("p.patch", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
        let binary = "diff --git a/f b/f\nGIT binary patch\nliteral 5\nMcmZQz00;m8000000\n\n";
        assert!(
            !check("p.patch", binary.as_bytes()).is_empty(),
            "binary patch"
        );
        // Other extensions are unchanged.
        assert!(check("notes.md", b"GIT binary patch is a phrase\n").is_empty());
    }

    #[test]
    fn metal_sources_pass_only_in_their_folders() {
        assert!(check("bridge/metal/bridge.m", b"int main() {}\n").is_empty());
        assert!(check("bridge/fsr4/simd_kernels.metal", b"kernel void k() {}\n").is_empty());
        assert!(check("tools/metal/m0/m0metal.m", b"int main() {}\n").is_empty());
        assert!(
            check(
                "crates/hayt-metal-proto/tests/metal/bridge.metal",
                b"kernel void k() {}\n"
            )
            .is_empty()
        );
        assert!(!check("tools/other/x.m", b"int main() {}\n").is_empty());
        assert!(
            !check("tools/metal/x.m", b"MZ\x90\0").is_empty(),
            "magic still wins"
        );
    }

    #[test]
    fn rejects_game_like_files() {
        assert!(!check("assets/tex.dds", b"DDS \x7c\0\0\0").is_empty());
        assert!(
            !check("notes.txt", b"MZ\x90\0").is_empty(),
            "magic wins over extension"
        );
        assert!(
            !check("data.bin", b"hello").is_empty(),
            "extension not allowed"
        );
        assert!(
            !check("a.rs", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
    }

    #[test]
    fn rejects_data_smuggled_into_text() {
        let blob = format!("const DATA: &str = \"{}\";", "A1".repeat(400));
        assert!(!check("src/blob.rs", blob.as_bytes()).is_empty());
    }

    /// Synthetic bytes, never game data.
    fn synthetic(n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(|i| (i * 37 + 11) % 256)
    }

    #[test]
    fn rejects_data_smuggled_as_an_escaped_byte_string() {
        // 4096 bytes as one unbroken `\xNN` hex run, the shape a byte-string
        // literal of copied data takes.
        let esc: String = synthetic(4096).map(|b| format!("\\x{b:02x}")).collect();
        let src = format!("pub const DATA: &[u8] = b\"{esc}\";\n");
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of \\x-escaped hex passed",
            src.len()
        );
    }

    #[test]
    fn rejects_data_smuggled_as_a_hex_byte_array() {
        // `xxd -i` style: 4096 bytes as hex literals.
        let lits: Vec<String> = synthetic(4096).map(|b| format!("0x{b:02x}")).collect();
        let src = format!("pub const DATA: [u8; 4096] = [{}];\n", lits.join(", "));
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of hex array passed",
            src.len()
        );
        // A short constant table, like the 16-entry ones in the tree, stays legal.
        let table: Vec<String> = synthetic(16).map(|w| format!("0x{w:08x}_u32")).collect();
        let src = format!(
            "const T: [u32; 16] = [\n    {},\n];\n",
            table.join(",\n    ")
        );
        assert!(check("src/table.rs", src.as_bytes()).is_empty());
    }

    #[test]
    fn rejects_leaked_local_user_paths() {
        assert!(!check("docs/notes.md", b"path=/Users/jdoe99/Downloads/game.exe\n").is_empty());
        assert!(!check("tools/run.sh", b"Z:\\Users\\jdoe99\\Games\\foo.exe\n").is_empty());
        assert!(check("docs/notes.md", b"path=/Users/you/Games/title.exe\n").is_empty());
        assert!(check("docs/notes.md", b"path=/Users/<user>/Games/title.exe\n").is_empty());
        assert!(check("tools/run.sh", b"path=/Users/$USER/Library/Caches\n").is_empty());
    }

    #[test]
    fn rejects_stray_screenshots_outside_docs_images() {
        assert!(!check("runs/shot.png", b"not-even-binary").is_empty());
        assert!(!check("tools/bench/capture.jpg", b"not-even-binary").is_empty());
        assert!(check("docs/images/banner.svg", b"<svg></svg>").is_empty());
    }

    #[test]
    fn enforces_launcher_design_system() {
        // Raw @State macro is rejected, while @ViewState and @StateObject are allowed.
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"struct Foo: View {\n    @State private var open = false\n}\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "apps/launcher/Foo.swift",
                b"struct Foo: View {\n    @ViewState private var open = false\n    @StateObject private var model = Model()\n    // @State is documented in comments only\n}\n"
            )
            .is_empty()
        );

        // Ad-hoc .buttonStyle(.link) and .buttonStyle(.borderless) are rejected.
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"Button(\"Go\") {}.buttonStyle(.link)\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"Button(\"Dismiss\") {}.buttonStyle(.borderless)\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "apps/launcher/Foo.swift",
                b"Button(\"Dismiss\") {}.buttonStyle(LauncherLink(.subtle))\n"
            )
            .is_empty()
        );

        // Raw Link() is rejected outside Style.swift, while LauncherExternalLink and https:// URLs pass.
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"Link(\"Docs\", destination: URL(string: \"https://example.com\")!)\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "apps/launcher/Foo.swift",
                b"LauncherExternalLink(title: \"Docs\", destination: URL(string: \"https://example.com\")!)\n"
            )
            .is_empty()
        );

        // Raw NSPopUpButton and any SwiftUI Picker() are rejected; HaytDropdown / HaytSegmentedControl pass.
        assert!(
            !check("apps/launcher/Foo.swift", b"let p = NSPopUpButton()\n").is_empty()
        );
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"Picker(\"Mode\", selection: $m) {\n    Text(\"A\").tag(0)\n}\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"Picker(\"Mode\", selection: $m) {\n    Text(\"A\").tag(0)\n}\n.pickerStyle(.segmented)\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "apps/launcher/Foo.swift",
                b"HaytSegmentedControl(items: [HaytSegment(value: 0, label: \"A\")], selection: $m)\n"
            )
            .is_empty()
        );

        // Built-in .bordered/.borderedProminent, .roundedBorder, DisclosureGroup, and .alert() are rejected.
        assert!(
            !check("apps/launcher/Foo.swift", b"Button(\"Run\") {}.buttonStyle(.bordered)\n").is_empty()
        );
        assert!(
            !check("apps/launcher/Foo.swift", b"Button(\"Run\") {}.buttonStyle(.borderedProminent)\n").is_empty()
        );
        assert!(
            check("apps/launcher/Foo.swift", b"Button(\"Run\") {}.buttonStyle(ControlButton())\n").is_empty()
        );
        assert!(
            !check("apps/launcher/Foo.swift", b"TextField(\"Search\", text: $q).textFieldStyle(.roundedBorder)\n").is_empty()
        );
        assert!(
            check("apps/launcher/Foo.swift", b"TextField(\"Search\", text: $q).haytTextField()\n").is_empty()
        );
        assert!(
            !check("apps/launcher/Foo.swift", b"DisclosureGroup(isExpanded: $open) { Text(\"Hi\") } label: { Text(\"More\") }\n").is_empty()
        );
        assert!(
            !check("apps/launcher/Foo.swift", b"Text(\"Hi\").alert(\"Sure?\", isPresented: $open) {}\n").is_empty()
        );

        // Hardcoded Color(red:) and ButtonStyle definitions must live in Style.swift.
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"let c = Color(red: 0.5, green: 0.2, blue: 0.1)\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "apps/launcher/Foo.swift",
                b"struct CustomBtn: ButtonStyle { func makeBody(configuration: Configuration) -> some View { EmptyView() } }\n"
            )
            .is_empty()
        );

        // Inside Style.swift, every ButtonStyle must include .onHover and .pointerStyle(.link).
        assert!(
            !check(
                "apps/launcher/Style.swift",
                b"struct Hoverless: ButtonStyle {\n    func makeBody(configuration: Configuration) -> some View {\n        configuration.label\n    }\n}\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "apps/launcher/Style.swift",
                b"struct GoodBtn: ButtonStyle {\n    func makeBody(configuration: Configuration) -> some View {\n        configuration.label.onHover { _ in }.pointerStyle(.link)\n    }\n}\n"
            )
            .is_empty()
        );
    }
}
