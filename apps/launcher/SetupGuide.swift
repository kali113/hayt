import SwiftUI

private struct Prerequisites: Sendable {
    let tools: Bool
    let brew: Bool
    let metal: Bool
    let xcodeApp: URL?
    let activeDevDir: String?
    let freeGB: Int?
    let autoLoader: URL?
    let signingMatch: String?
    let udid: String?
    let autoGptk: URL?

    static func inspect() -> Self {
        func succeeds(_ command: String, _ arguments: [String], environment: [String: String]? = nil) -> Bool {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: command)
            process.arguments = arguments
            if let environment { process.environment = environment }
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            do { try process.run() } catch { return false }
            process.waitUntilExit()
            return process.terminationStatus == 0
        }
        func output(_ command: String, _ arguments: [String]) -> String? {
            let process = Process()
            let pipe = Pipe()
            process.executableURL = URL(fileURLWithPath: command)
            process.arguments = arguments
            process.standardOutput = pipe
            process.standardError = FileHandle.nullDevice
            do { try process.run() } catch { return nil }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { return nil }
            return String(decoding: data, as: UTF8.self)
        }
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let downloads = home.appendingPathComponent("Downloads")
        let dlFiles: [URL] = ((try? FileManager.default.contentsOfDirectory(
            at: downloads, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles])) ?? [])
            .sorted {
                let d0 = (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                let d1 = (try? $1.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                return d0 > d1
            }
        let cfgLoader = home.appendingPathComponent(".config/hayt-macos/wine.app")
        var isDir: ObjCBool = false
        let autoLoader: URL? = (FileManager.default.fileExists(atPath: cfgLoader.path, isDirectory: &isDir) && isDir.boolValue)
            ? cfgLoader
            : dlFiles.first { url in
                let n = url.lastPathComponent.lowercased()
                return n.hasPrefix("wine-arm64-loader") && n.hasSuffix(".zip")
            } ?? Settings.crossOverPreviewLoaders.first { url in
                var dir: ObjCBool = false
                return FileManager.default.fileExists(atPath: url.path, isDirectory: &dir) && dir.boolValue
            }
        let autoGptk = dlFiles.first { url in
            let n = url.lastPathComponent
            return n.hasPrefix("Game_Porting_Toolkit") && n.hasSuffix(".dmg")
        }
        var udid: String? = nil
        var signingMatch: String? = nil
        if Settings.arm64Supported {
            if let hw = output("/usr/sbin/system_profiler", ["SPHardwareDataType"]) {
                for line in hw.split(separator: "\n") where line.contains("Provisioning UDID:") {
                    udid = line.split(separator: ":").last.map { $0.trimmingCharacters(in: .whitespaces) }
                    break
                }
            }
            let py = """
            import datetime, glob, hashlib, os, plistlib, re, subprocess, sys
            udid = sys.argv[1].strip()
            try:
                id_out = subprocess.check_output(["security", "find-identity", "-v", "-p", "codesigning"], stderr=subprocess.DEVNULL, text=True)
            except Exception:
                sys.exit(0)
            ids = []
            for line in id_out.splitlines():
                m = re.match(r'^\\s*\\d+\\)\\s+([0-9A-Fa-f]{40})\\s+"([^"]+)"', line)
                if m and (m.group(2).startswith("Apple Development:") or m.group(2).startswith("Developer ID Application:")):
                    ids.append((m.group(1).upper(), m.group(2)))
            if not ids:
                sys.exit(0)
            cands = []
            for pat in (
                os.path.expanduser("~/.config/hayt-macos/*.provisionprofile"),
                os.path.expanduser("~/Downloads/*.provisionprofile"),
                os.path.expanduser("~/Library/MobileDevice/Provisioning Profiles/*.provisionprofile"),
                os.path.expanduser("~/Library/Developer/Xcode/UserData/Provisioning Profiles/*.provisionprofile"),
            ):
                cands.extend(sorted(glob.glob(pat), key=os.path.getmtime, reverse=True))
            now = datetime.datetime.now(datetime.timezone.utc)
            for path in cands:
                try:
                    pl = plistlib.loads(subprocess.check_output(["security", "cms", "-D", "-i", path], stderr=subprocess.DEVNULL))
                except Exception:
                    continue
                ent = pl.get("Entitlements", {})
                if not ent.get("com.apple.developer.cross-architecture-support"):
                    continue
                exp = pl.get("ExpirationDate")
                if exp is not None:
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=datetime.timezone.utc)
                    if exp < now:
                        continue
                app_id = ent.get("com.apple.application-identifier", "")
                bundle = app_id.split(".", 1)[1] if "." in app_id else app_id
                if not bundle or "*" in bundle:
                    continue
                devs = pl.get("ProvisionedDevices", [])
                if udid and devs and udid not in devs:
                    continue
                sha1s = {hashlib.sha1(c).hexdigest().upper() for c in pl.get("DeveloperCertificates", [])}
                hit = next((name for s, name in ids if s in sha1s), None)
                if hit:
                    print(f"{os.path.basename(path)} ({hit})")
                    sys.exit(0)
            try:
                if subprocess.run(["xcodebuild", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                    xprefs = plistlib.loads(subprocess.check_output(["defaults", "export", "com.apple.dt.Xcode", "-"], stderr=subprocess.DEVNULL))
                    paid = []
                    for acct in xprefs.get("IDEProvisioningTeamByIdentifier", {}).values():
                        for t in acct:
                            tid = t.get("teamID")
                            if not t.get("isFreeProvisioningTeam") and tid and tid not in paid:
                                paid.append(tid)
                    if paid:
                        valid = {s for s, _ in ids}
                        certs = subprocess.run(["security", "find-certificate", "-a", "-Z", "-c", "Apple Development", "-p"], capture_output=True, text=True).stdout
                        cert_teams = set()
                        for sha1, pem in re.findall(r"SHA-1 hash:\\s*([0-9A-Fa-f]{40})\\n(-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----)", certs, re.S):
                            if sha1.upper() not in valid:
                                continue
                            subj = subprocess.run(["openssl", "x509", "-noout", "-subject", "-nameopt", "RFC2253"], input=pem, capture_output=True, text=True).stdout
                            m = re.search(r"(?:^|[,=\\s])OU=([A-Z0-9]{10})\\b", subj)
                            if m:
                                cert_teams.add(m.group(1))
                        for t in paid:
                            if t in cert_teams:
                                print(f"Xcode auto-provisioning (team {t})")
                                sys.exit(0)
            except Exception:
                pass
            """
            if let match = output("/usr/bin/python3", ["-c", py, udid ?? ""])?.trimmingCharacters(in: .whitespacesAndNewlines),
               !match.isEmpty {
                signingMatch = match
            }
        }
        let bytes = try? root.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        let activeDevDir = output("/usr/bin/xcode-select", ["-p"])?.trimmingCharacters(in: .whitespacesAndNewlines)
        var xcodeApp: URL? = nil
        let defaultXcode = URL(fileURLWithPath: "/Applications/Xcode.app/Contents/Developer")
        var xcodeDirFlag: ObjCBool = false
        if FileManager.default.fileExists(atPath: defaultXcode.path, isDirectory: &xcodeDirFlag), xcodeDirFlag.boolValue {
            xcodeApp = defaultXcode
        } else if let apps = try? FileManager.default.contentsOfDirectory(
            at: URL(fileURLWithPath: "/Applications"),
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) {
            xcodeApp = apps
                .filter { $0.lastPathComponent.hasPrefix("Xcode") && $0.pathExtension == "app" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
                .map { $0.appendingPathComponent("Contents/Developer") }
                .first { url in
                    var isDir: ObjCBool = false
                    return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
                }
        }
        var metal = succeeds("/usr/bin/xcrun", ["-f", "metal"])
        if !metal, let xcodeApp {
            var env = ProcessInfo.processInfo.environment
            env["DEVELOPER_DIR"] = xcodeApp.path
            metal = succeeds("/usr/bin/xcrun", ["-f", "metal"], environment: env)
        }
        return Self(tools: activeDevDir != nil,
                    brew: Settings.baseEnvironment["PATH"]!.split(separator: ":").contains {
                        fm.isExecutableFile(atPath: String($0) + "/brew")
                    }, metal: metal, xcodeApp: xcodeApp, activeDevDir: activeDevDir, freeGB: bytes.map { $0 >> 30 },
                    autoLoader: autoLoader,
                    signingMatch: signingMatch, udid: udid, autoGptk: autoGptk)
    }
}

/// The extracted Hayt folder when macOS runs a translocated copy of the app, quoted for the shell.
private let originalFolder: String? = {
    typealias Original = @convention(c) (CFURL, UnsafeMutablePointer<Unmanaged<CFError>?>?) -> Unmanaged<CFURL>?
    guard let lib = dlopen("/System/Library/Frameworks/Security.framework/Security", RTLD_LAZY),
          let sym = dlsym(lib, "SecTranslocateCreateOriginalPathForURL"),
          let url = unsafeBitCast(sym, to: Original.self)(Bundle.main.bundleURL as CFURL, nil)?.takeRetainedValue()
    else { return nil }
    let folder = (url as URL).deletingLastPathComponent().path
    return "'" + folder.replacingOccurrences(of: "'", with: "'\\''") + "'"
}()

private struct LoaderCheck: Equatable, Sendable {
    let url: URL
    let problem: String?
}

struct SetupGuide: View {
    @ObservedObject var s: Session
    let showSession: () -> Void
    @ViewState private var prerequisites: Prerequisites?
    @ViewState private var revision = 0
    @ViewState private var confirm = false
    @ViewState private var expand = false
    @ViewState private var confirmFSR = false
    @ViewState private var confirmMast = false
    @ViewState private var confirmARM64 = false
    @ViewState private var loaderCheck: LoaderCheck?
    // The optional FSR 4 step was put off. It stays on this page as one line and can be installed any time.
    @AppStorage("fsrSkipped") private var fsrSkipped = false
    @AppStorage("arm64Skipped") private var arm64Skipped = false

    private var hasSource: Bool {
        fm.isReadableFile(atPath: root.appendingPathComponent("setup.sh").path)
            && fm.fileExists(atPath: root.appendingPathComponent("Cargo.toml").path)
    }

    var body: some View {
        Group {
            setup
            if !s.needsSetup && !root.path.contains("/AppTranslocation/") { fsr }
            if hasSource && !root.path.contains("/AppTranslocation/") { mast }
            if hasSource && !root.path.contains("/AppTranslocation/") { arm64 }
        }
    }

    /// Recommended Mast Framework runtime: auto-installed signed upstream Mast + native Hayt bridges.
    @ViewBuilder var mast: some View {
        let ready = s.mastReady
        let needsUpgrade = s.mastInstalled && !s.mastExternalBridgesOK && prerequisites?.signingMatch == nil
        Panel {
            HStack {
                Text("Mast Framework").font(.title3.bold())
                Text("Recommended").font(.callout).foregroundStyle(.secondary)
                Spacer()
                if ready {
                    Button("Reinstall") { confirmMast = true }.disabled(s.running)
                } else {
                    Button(needsUpgrade ? "Upgrade Mast" : "Install Mast") { confirmMast = true }
                        .buttonStyle(.borderedProminent)
                        .disabled(s.running || (prerequisites?.tools == false) || (prerequisites?.brew == false))
                }
            }
            if s.settingUp {
                Button("View progress") { showSession() }.buttonStyle(.link)
            } else {
                row("Official signed Mast Framework (TeamID TQK8H7V7RP)", s.mastInstalled)
                row("External bridge support (disable-library-validation or local signed host)", s.mastExternalBridgesOK)
                row("Hayt Metal & native ARM64 Mast bridges", s.mastBridgesInstalled)
                if needsUpgrade {
                    Text("Installed Mast.app is an older release without external bridge support (disable-library-validation). Upgrade to Mast 1.0.3+ for zero-signing bridge loading.")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("Auto-downloads official signed Mast Framework 1.0.3+ via Homebrew (or verified GitHub release DMG) and builds Hayt’s Mast bridges and runtime. No Apple Developer account or signing required. First setup takes about 2 minutes and 4 GB free.")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .alert(ready ? "Reinstall Mast Framework?" : "Install Mast Framework?", isPresented: $confirmMast) {
            Button("Cancel", role: .cancel) {}
            Button(ready ? "Run installer" : "Install") { s.installMast(); showSession() }
        } message: {
            Text("This runs tools/macos/install-mast.sh from \(root.path). It verifies and installs official signed Mast.app, installs minimal Homebrew build tools (rustup, llvm, lld, mingw-w64), builds Hayt’s Mast bridges and x86_64 runtime, and compiles the hayt CLI. Keep Hayt open.")
        }
    }

    /// Native ARM64 Wine runtime: optional Wine 12 + ARM64EC runtime on Apple Silicon (macOS 27+).
    @ViewBuilder var arm64: some View {
        let installed = s.arm64Installed
        let crossArch = s.arm64CrossArch
        let supported = Settings.arm64Supported
        let activeGptk = s.arm64Dmg ?? s.dmg ?? prerequisites?.autoGptk
        let activeLoader = s.arm64Loader ?? prerequisites?.autoLoader
        let loaderTaskID = (installed || !supported) ? "" : "\(revision):\(activeLoader?.path ?? "")"
        Panel {
            HStack {
                Text("Native ARM64 Wine").font(.title3.bold())
                Text("Optional · macOS 27+").font(.callout).foregroundStyle(.secondary)
                Spacer()
                if installed {
                    Button("Reinstall") { confirmARM64 = true }.disabled(s.running)
                } else if arm64Skipped && supported {
                    Button("Install") { arm64Skipped = false }.disabled(s.running)
                }
            }
            if !supported {
                Text("Hayt requires macOS 27 or newer for Native ARM64 Wine (Apple’s cross-architecture-support entitlement).")
                    .foregroundStyle(.secondary)
            } else if s.settingUp {
                Button("View progress") { showSession() }.buttonStyle(.link)
            } else if installed {
                if crossArch {
                    row("Installed with Apple CrossArchitecture.framework. Choose Native ARM64 (CrossArch) under Performance → Wine runtime.", true)
                } else {
                    row("Installed with FEX-darwin. Choose Native ARM64 (FEX) under Performance → Wine runtime.", true)
                    Text("Optional: add Apple Game Porting Toolkit 4.0 beta 4+ .dmg to upgrade from FEX to Apple CrossArchitecture.framework.")
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Link("Download GPTK 4 from Apple ↗", destination: URL(string: "https://developer.apple.com/download/all/?q=game%20porting%20toolkit")!)
                        Button("Choose .dmg…") { s.choose("arm64dmg") }
                        if let activeGptk {
                            Text(activeGptk.lastPathComponent).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                            Button("Upgrade to CrossArchitecture") { confirmARM64 = true }
                                .buttonStyle(.borderedProminent)
                                .disabled(s.running)
                        }
                    }
                }
            } else if arm64Skipped {
                Text("Setup postponed. Install Native ARM64 Wine to launch titles with Hayt.").foregroundStyle(.secondary)
            } else {
                Text("Runs Hayt’s Wine host, GPU translation and Metal bridge natively on Apple Silicon. First setup takes about 20 minutes and 20 GB free.")
                    .fixedSize(horizontal: false, vertical: true)
                if let info = prerequisites {
                    let space = (info.freeGB ?? 20) >= 20 || installed
                    let loader = s.arm64Loader ?? info.autoLoader
                    let loaderValid = loader != nil && loaderCheck?.url == loader && loaderCheck?.problem == nil
                    // With no loader or profile of the user's own, setup fetches a signed loader (fetch-arm64-loader.sh).
                    let hasSigning = loader != nil ? loaderValid : true
                    row("Xcode Command Line Tools", info.tools)
                    if !info.tools { command("xcode-select --install") }
                    row("Homebrew", info.brew)
                    if !info.brew { Link("Install Homebrew, then check again ↗", destination: URL(string: "https://brew.sh/")!) }
                    if let gb = info.freeGB { row("\(gb) GB available on this disk (20 GB needed)", space) }
                    Divider()
                    row("Shaders: Direct-AIR 2.7 (built-in, no Metal Shader Converter needed)", true)
                    Divider()
                    if let loader {
                        if loaderCheck?.url != loader {
                            HStack(spacing: 6) {
                                ProgressView().controlSize(.small)
                                Text("Checking wine.app loader: \(loader.lastPathComponent)…")
                                    .foregroundStyle(.secondary)
                            }
                        } else if let problem = loaderCheck?.problem {
                            row("Incompatible wine.app loader: \(loader.lastPathComponent)", false)
                            Text(problem)
                                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        } else {
                            row("Pre-signed wine.app loader: \(loader.lastPathComponent)", true)
                        }
                    } else if let prof = s.arm64Profile {
                        row("Provisioning profile selected: \(prof.lastPathComponent)", true)
                    } else {
                        row("Signed ARM64 Wine loader: downloaded during setup (about 4 MB)", true)
                        Text("Nothing to sign. To use a loader of your own instead, choose a notarized wine.app or a .provisionprofile from a paid Apple Developer team.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    HStack {
                        Button("Choose wine.app / .zip…") { s.choose("loader") }
                        if s.arm64Loader != nil { Button("Clear") { s.arm64Loader = nil } }
                        Button("Choose .provisionprofile…") { s.choose("provisionprofile") }
                        if s.arm64Profile != nil { Button("Clear") { s.arm64Profile = nil } }
                    }
                    Divider()
                    if let activeGptk {
                        row("Apple CrossArchitecture disk image: \(activeGptk.lastPathComponent)", true)
                        HStack {
                            Button("Choose different .dmg…") { s.choose("arm64dmg") }
                            if s.arm64Dmg != nil { Button("Clear") { s.arm64Dmg = nil } }
                        }
                    } else {
                        Text("Optional: Apple Game Porting Toolkit 4.0 beta 4+ .dmg enables Apple CrossArchitecture.framework (faster than FEX). Without it, setup installs FEX-darwin and you can upgrade anytime.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        HStack {
                            Link("Download GPTK 4 from Apple ↗", destination: URL(string: "https://developer.apple.com/download/all/?q=game%20porting%20toolkit")!)
                            Button("Choose .dmg…") { s.choose("arm64dmg") }
                        }
                    }
                    HStack {
                        Button("Install Native ARM64 Wine") { confirmARM64 = true }
                            .buttonStyle(.borderedProminent)
                            .disabled(s.running || !info.tools || !info.brew || !space || !hasSigning)
                        Button("Skip for now") { arm64Skipped = true }
                    }
                } else {
                    ProgressView("Checking ARM64 prerequisites…")
                }
            }
        }
        .task(id: loaderTaskID) {
            guard !installed, supported, let loader = s.arm64Loader ?? prerequisites?.autoLoader else {
                loaderCheck = nil
                return
            }
            loaderCheck = nil
            let problem = await Task.detached { Settings.arm64LoaderProblem(root: root, loader: loader) }.value
            if !Task.isCancelled { loaderCheck = LoaderCheck(url: loader, problem: problem) }
        }
        .alert(installed ? "Update Native ARM64 Wine?" : "Install Native ARM64 Wine?", isPresented: $confirmARM64) {
            Button("Cancel", role: .cancel) {}
            Button(installed ? "Run setup" : "Install and build") { arm64Skipped = false; s.installARM64(); showSession() }
        } message: {
            Text("This runs ./setup.sh --wine from \(root.path). It installs Homebrew build tools, downloads llvm-mingw and the ARM64EC SDK, builds native ARM64 Wine 12 + FEX/CrossArchitecture and the ARM64 Metal bridge, and compiles the hayt CLI. Allow about 20 minutes and 20 GB on the first run. If self-signing, allow the macOS Keychain prompt. Keep Hayt open.")
        }
    }

    /// The optional FSR 4 upscaler: offered once Hayt itself is set up, and skippable.
    @ViewBuilder var fsr: some View {
        let installed = s.fsrInstalled
        let recent = ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 26, minorVersion: 0, patchVersion: 0))
        Panel {
            HStack {
                Text("FSR 4 upscaler").font(.title3.bold())
                Text("Optional").font(.callout).foregroundStyle(.secondary)
                Spacer()
                if installed { Button("Reinstall") { confirmFSR = true }.disabled(s.running) }
                else if fsrSkipped { Button("Install") { confirmFSR = true }.disabled(s.running || !recent || prerequisites?.metal != true) }
            }
            if installed {
                row("Installed. Graphics → Upscaler uses FSR 4 Lite unless you choose another."
                    + (Settings.fsrNative ? "" : " It costs more GPU time on M1 to M4 than on M5; MetalFX temporal is on the same menu."), true)
                if !s.fsrReducedGrid {
                    Text("This is the port’s v3.2 release and it keeps working as it is. Reinstall downloads v4.7 (31 MB), which adds the two reduced-grid choices on Graphics → Upscaler.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            } else if !recent {
                Text("FSR 4 needs macOS 26 or newer. MetalFX temporal upscales on this Mac.").foregroundStyle(.secondary)
            } else if s.settingUp {
                Button("View progress") { showSession() }.buttonStyle(.link)
            } else {
                if fsrSkipped {
                    Text("Skipped. MetalFX temporal upscales until you install it.").foregroundStyle(.secondary)
                } else {
                    Text("AMD’s FSR 4 keeps thin details such as overhead wires steady while the camera moves. Installing takes about a minute and downloads 31 MB from a community Metal port’s release; about 120 MB is kept in your Library folder. Without it, MetalFX temporal upscales as before."
                         + (Settings.fsrNative ? "" : " On M1 to M4 it costs more GPU time than on M5; once installed it is the default, and MetalFX temporal stays a choice on Graphics → Upscaler."))
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let info = prerequisites, !info.metal {
                    if let xcode = info.xcodeApp {
                        row("Xcode Metal toolchain", false)
                        if info.activeDevDir == xcode.path {
                            command("xcodebuild -downloadComponent MetalToolchain")
                        } else {
                            command("DEVELOPER_DIR=\(xcode.path) xcodebuild -downloadComponent MetalToolchain")
                        }
                    } else {
                        row("Xcode + Metal toolchain (required for optional FSR 4)", false)
                        Text("FSR 4 compiles AMD’s neural graphs with Apple’s Metal toolchain, which requires full Xcode.app (Command Line Tools alone do not include it). Base Hayt with MetalFX temporal does not need Xcode. Install Xcode from the App Store, then run:")
                            .font(.callout).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        command("xcodebuild -downloadComponent MetalToolchain")
                    }
                }
                if !fsrSkipped {
                    HStack {
                        Button("Install FSR 4") { confirmFSR = true }
                            .buttonStyle(.borderedProminent)
                            .disabled(s.running || prerequisites?.metal != true)
                        Button("Skip for now") { fsrSkipped = true }
                    }
                }
            }
        }
        .alert(installed ? "Reinstall FSR 4?" : "Install FSR 4?", isPresented: $confirmFSR) {
            Button("Cancel", role: .cancel) {}
            Button("Download and install") { fsrSkipped = false; s.installFSR(); showSession() }
        } message: {
            Text("This runs bridge/fsr4/install.sh from \(root.path). It downloads the FSR 4 Metal port’s v4.7 release from GitHub, which includes AMD’s model data, into \(Settings.fsrDownload.path), compiles it for this Mac and builds a second Metal bridge. Quit the game first. Keep Hayt open.")
        }
    }

    @ViewBuilder var setup: some View {
        let files = s.checks
        let missing = files.contains { !$0.1 }
        let source = fm.isReadableFile(atPath: root.appendingPathComponent("setup.sh").path)
            && fm.fileExists(atPath: root.appendingPathComponent("Cargo.toml").path)
        Panel {
            HStack {
                Text(missing ? "Set up Hayt" : "Installed components").font(.title3.bold())
                Spacer()
                Button("Check again") { revision += 1 }
            }
            if root.path.contains("/AppTranslocation/") {
                Text("macOS is running a temporary copy of Hayt because the downloaded folder is still quarantined, so Hayt can’t see setup.sh. Quit Hayt, run this in Terminal (adjust the path if you extracted the folder elsewhere), then open Hayt.app again:")
                command("xattr -dr com.apple.quarantine \(originalFolder ?? "~/Downloads/Hayt")")
            } else if !source {
                Text("Hayt can’t find its source files. Extract the entire Hayt folder to a writable location. Keep Hayt.app beside setup.sh. If you only have the app, download the complete project.")
                Link("Get Hayt on GitHub ↗", destination: URL(string: "https://github.com/dartersfloss/hayt")!)
            } else {
                ForEach(files, id: \.0) { name, ok in
                    row(name, ok)
                }
                HStack {
                    Button("Show Hayt folder") { NSWorkspace.shared.open(root) }
                    Button("Read setup guide") { NSWorkspace.shared.open(root.appendingPathComponent("README.md")) }
                    if !missing { Button(expand ? "Hide setup" : "Review setup") { expand.toggle() } }
                }
                if s.settingUp {
                    Button("View setup progress") { showSession() }.buttonStyle(.link)
                } else if missing || expand {
                    let isMast = s.activeTranslator == "mast"
                    let needGB = isMast ? 4 : 20
                    Divider()
                    Text(isMast
                         ? "First Mast setup takes about 2 minutes and needs internet, 4 GB of free space and an Apple Silicon Mac with at least 16 GB of memory."
                         : "First ARM64 Wine setup takes about 20 minutes and needs internet, 20 GB of free space and an Apple Silicon Mac with at least 16 GB of memory.")
                    if let info = prerequisites {
                        row("Xcode Command Line Tools", info.tools)
                        if !info.tools { command("xcode-select --install") }
                        row("Homebrew", info.brew)
                        if !info.brew { Link("Install Homebrew, then check again ↗", destination: URL(string: "https://brew.sh/")!) }
                        let alreadyBuilt = isMast ? s.mastReady : fm.isExecutableFile(atPath: root.appendingPathComponent("target/wine-arm64/bin/wine").path)
                        let space = (info.freeGB ?? needGB) >= needGB || alreadyBuilt
                        if let gb = info.freeGB { row("\(gb) GB available on this disk", space) }
                        Button(isMast ? "Install Hayt (Mast)" : "Run ARM64 setup") { confirm = true }
                            .buttonStyle(.borderedProminent)
                            .disabled(s.running || !info.tools || !info.brew || !space)
                    } else {
                        ProgressView("Checking this Mac…")
                    }
                }
            }
        }
        .task(id: revision) {
            prerequisites = nil
            let result = await Task.detached { Prerequisites.inspect() }.value
            if !Task.isCancelled { prerequisites = result }
        }
        .alert("Run setup on this Mac?", isPresented: $confirm) {
            Button("Cancel", role: .cancel) {}
            Button("Install and build") { s.setup(); showSession() }
        } message: {
            Text(s.activeTranslator == "mast"
                 ? "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. It installs official signed Mast Framework (zero signing required), builds Hayt’s Mast bridges, x86_64 runtime, and hayt CLI. Allow about 2 minutes and 4 GB. Keep Hayt open."
                 : "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. Setup installs missing Homebrew packages and Rust tools, builds Native ARM64 Wine 12 + ARM64EC and the ARM64 Metal bridge, and compiles the hayt CLI. Allow about 20 minutes and 20 GB for the first build. Keep Hayt open.")
        }
    }

    func row(_ label: String, _ ready: Bool) -> some View {
        Label(label, systemImage: ready ? "checkmark.circle.fill" : "exclamationmark.triangle")
            .foregroundStyle(ready ? ibad : .orange)
    }

    func command(_ text: String) -> some View {
        HStack {
            Text("Run in Terminal").foregroundStyle(.secondary)
            Text(text).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            Button("Copy") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            }
        }
    }
}
