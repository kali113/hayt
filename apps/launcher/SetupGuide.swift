import SwiftUI

private func runProcess(
    _ command: String,
    _ arguments: [String],
    environment: [String: String]? = nil,
    timeout: TimeInterval = 5.0
) -> (status: Int32, stdout: String)? {
    let process = Process()
    let pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: command)
    process.arguments = arguments
    if let environment { process.environment = environment }
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice

    let done = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in done.signal() }
    do {
        try process.run()
    } catch {
        return nil
    }

    var collected = Data()
    let readerDone = DispatchSemaphore(value: 0)
    DispatchQueue.global(qos: .utility).async {
        collected = pipe.fileHandleForReading.readDataToEndOfFile()
        readerDone.signal()
    }

    if done.wait(timeout: .now() + timeout) == .timedOut {
        process.terminate()
        _ = done.wait(timeout: .now() + 0.5)
        if process.isRunning {
            kill(process.processIdentifier, SIGKILL)
        }
        return nil
    }
    _ = readerDone.wait(timeout: .now() + 0.5)
    return (process.terminationStatus, String(decoding: collected, as: UTF8.self))
}

private struct CheckProgress: Equatable, Sendable {
    let completed: Int
    let total: Int
    let label: String

    var fraction: Double {
        guard total > 0 else { return 0 }
        return min(1.0, max(0.0, Double(completed) / Double(total)))
    }
}

private struct CorePrerequisites: Equatable, Sendable {
    let tools: Bool
    let brew: Bool
    let activeDevDir: String?
    let freeGB: Int?

    static func inspect(onStep: @escaping @Sendable (CheckProgress) -> Void) -> Self {
        onStep(CheckProgress(completed: 0, total: 3, label: "Checking Xcode Command Line Tools…"))
        let devRes = runProcess("/usr/bin/xcode-select", ["-p"], timeout: 3.0)
        let activeDevDir: String? = (devRes?.status == 0)
            ? devRes?.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            : nil

        onStep(CheckProgress(completed: 1, total: 3, label: "Checking Homebrew…"))
        let brew = Settings.baseEnvironment["PATH"]!.split(separator: ":").contains {
            fm.isExecutableFile(atPath: String($0) + "/brew")
        }

        onStep(CheckProgress(completed: 2, total: 3, label: "Checking free disk space…"))
        let bytes = try? root.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity

        onStep(CheckProgress(completed: 3, total: 3, label: "Core checks complete"))
        return Self(
            tools: activeDevDir != nil,
            brew: brew,
            activeDevDir: activeDevDir,
            freeGB: bytes.map { $0 >> 30 }
        )
    }
}

private struct Arm64Prerequisites: Equatable, Sendable {
    let autoLoader: URL?
    let autoGptk: URL?
    let signingMatch: String?

    private static func listDownloadsBounded(timeout: TimeInterval = 2.0) -> [URL] {
        let done = DispatchSemaphore(value: 0)
        var results: [URL] = []
        DispatchQueue.global(qos: .utility).async {
            let downloads = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Downloads")
            let files = ((try? FileManager.default.contentsOfDirectory(
                at: downloads,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            )) ?? [])
                .sorted {
                    let d0 = (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    let d1 = (try? $1.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    return d0 > d1
                }
            results = files
            done.signal()
        }
        if done.wait(timeout: .now() + timeout) == .timedOut {
            return []
        }
        return results
    }

    static func inspect(onStep: @escaping @Sendable (CheckProgress) -> Void) -> Self {
        onStep(CheckProgress(completed: 0, total: 3, label: "Scanning local loaders and GPTK images…"))
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let dlFiles = listDownloadsBounded(timeout: 2.0)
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

        onStep(CheckProgress(completed: 1, total: 3, label: "Checking code-signing identities…"))
        var signingMatch: String? = nil
        if Settings.arm64Supported {
            // Query system_profiler lazily inside Python only when a matching .provisionprofile
            // actually restricts ProvisionedDevices, keeping the common path under ~50 ms.
            let py = """
            import datetime, glob, hashlib, os, plistlib, re, subprocess, sys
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
            udid = None
            udid_probed = False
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
                if devs:
                    if not udid_probed:
                        udid_probed = True
                        try:
                            hw = subprocess.check_output(["/usr/sbin/system_profiler", "SPHardwareDataType"], stderr=subprocess.DEVNULL, text=True, timeout=6)
                            for line in hw.splitlines():
                                if "Provisioning UDID:" in line:
                                    udid = line.split(":", 1)[1].strip()
                                    break
                        except Exception:
                            udid = None
                    if udid and udid not in devs:
                        continue
                sha1s = {hashlib.sha1(c).hexdigest().upper() for c in pl.get("DeveloperCertificates", [])}
                hit = next((name for s, name in ids if s in sha1s), None)
                if hit:
                    print(f"{os.path.basename(path)} ({hit})")
                    sys.exit(0)
            try:
                if subprocess.run(["xcodebuild", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3).returncode == 0:
                    xprefs = plistlib.loads(subprocess.check_output(["defaults", "export", "com.apple.dt.Xcode", "-"], stderr=subprocess.DEVNULL, timeout=3))
                    paid = []
                    for acct in xprefs.get("IDEProvisioningTeamByIdentifier", {}).values():
                        for t in acct:
                            tid = t.get("teamID")
                            if not t.get("isFreeProvisioningTeam") and tid and tid not in paid:
                                paid.append(tid)
                    if paid:
                        valid = {s for s, _ in ids}
                        certs = subprocess.run(["security", "find-certificate", "-a", "-Z", "-c", "Apple Development", "-p"], capture_output=True, text=True, timeout=4).stdout
                        cert_teams = set()
                        for sha1, pem in re.findall(r"SHA-1 hash:\\s*([0-9A-Fa-f]{40})\\n(-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----)", certs, re.S):
                            if sha1.upper() not in valid:
                                continue
                            subj = subprocess.run(["openssl", "x509", "-noout", "-subject", "-nameopt", "RFC2253"], input=pem, capture_output=True, text=True, timeout=3).stdout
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
            if let res = runProcess("/usr/bin/python3", ["-c", py], timeout: 6.0),
               res.status == 0 {
                let trimmed = res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { signingMatch = trimmed }
            }
        }
        onStep(CheckProgress(completed: 3, total: 3, label: "ARM64 checks complete"))
        return Self(autoLoader: autoLoader, autoGptk: autoGptk, signingMatch: signingMatch)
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

private struct CheckProgressBar: View {
    let progress: CheckProgress

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            ProgressView(value: progress.fraction)
                .progressViewStyle(.linear)
                .tint(spice)
            Text("\(min(progress.completed + 1, progress.total)) of \(progress.total) — \(progress.label)")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

struct SetupProgressPanel: View {
    let progress: SetupProgress
    let showSession: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                ProgressView(value: progress.fraction)
                    .progressViewStyle(.linear)
                    .tint(spice)
                Text(progress.stepIndex > 0 ? "Step \(progress.stepIndex) of \(progress.totalSteps)" : "Starting…")
                    .font(.caption.monospacedDigit().weight(.semibold))
                    .foregroundStyle(spiceGlow)
                    .fixedSize()
            }
            Text(progress.stageLabel)
                .font(.callout.weight(.medium))
                .foregroundStyle(.white.opacity(0.92))
            if !progress.detailLine.isEmpty && progress.detailLine != "==> " + progress.stageLabel {
                Text(progress.detailLine)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            HStack {
                Text("Keep Hayt open while setup finishes.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Show full log") { showSession() }
                    .buttonStyle(LauncherLink(.accent))
            }
        }
        .padding(.top, 2)
    }
}

/// Slim dismissible confirmation banner shown on Play right after setup finishes.
struct SetupCompleteBanner: View {
    @ObservedObject var s: Session

    var body: some View {
        Panel {
            HStack(spacing: 10) {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(ibad)
                Text("Hayt is set up and ready to play.")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.white)
                Spacer()
                if s.settings.exe.isEmpty {
                    Button("Choose .exe…") { s.choose("exe") }
                        .buttonStyle(CompactPrimary(accent: .spice))
                }
                Button("Dismiss") { s.setupJustCompleted = false }
                    .buttonStyle(LauncherLink(.subtle))
            }
        }
    }
}

/// Themed in-app confirmation panel replacing native macOS `.alert` popups during setup actions.
struct InlineSetupConfirmation: View {
    let title: String
    let message: String
    let confirmLabel: String
    let onCancel: () -> Void
    let onConfirm: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(title, systemImage: "arrow.down.circle.fill")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(spiceGlow)
            Text(message)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.84))
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 10) {
                Button(confirmLabel, action: onConfirm)
                    .buttonStyle(Primary())
                Button("Cancel", action: onCancel)
                    .buttonStyle(SecondaryCapsule())
            }
            .padding(.top, 2)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(obsidian.opacity(0.75), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(spice.opacity(0.40), lineWidth: 1))
    }
}

/// Unified hero onboarding card that replaces the Play launch hero while setup is needed or running.
struct PlaySetupCard<Header: View>: View {
    @ObservedObject var s: Session
    @Binding var confirmSetup: Bool
    let showSession: () -> Void
    @ViewBuilder let header: () -> Header

    @ViewState private var core: CorePrerequisites?
    @ViewState private var coreProgress = CheckProgress(completed: 0, total: 3, label: "Checking this Mac…")
    @ViewState private var revision = 0

    private var hasSource: Bool {
        fm.isReadableFile(atPath: root.appendingPathComponent("setup.sh").path)
            && fm.fileExists(atPath: root.appendingPathComponent("Cargo.toml").path)
    }

    private var isTranslocated: Bool { root.path.contains("/AppTranslocation/") }

    var body: some View {
        let isMast = s.activeTranslator == "mast"
        let needGB = isMast ? 4 : 20
        VStack(alignment: .leading, spacing: 12) {
            header()

            if s.settingUp {
                Text("Setting up \(s.setupKind?.displayName ?? "Hayt")")
                    .font(.system(size: 26, weight: .bold))
                    .foregroundStyle(.white)
                SetupProgressPanel(
                    progress: s.setupProgress ?? SetupProgress.parse(kind: s.setupKind ?? .mast, output: s.output),
                    showSession: showSession
                )
            } else {
                HStack(spacing: 10) {
                    Text("Set up Hayt")
                        .font(.system(size: 26, weight: .bold))
                        .foregroundStyle(.white)
                    Text(isMast ? "~2 min" : "~20 min")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(spiceGlow)
                        .padding(.horizontal, 9).padding(.vertical, 3)
                        .background(obsidian.opacity(0.65), in: Capsule())
                        .overlay(Capsule().stroke(spice.opacity(0.35), lineWidth: 1))
                    Spacer()
                    Button("Check again") {
                        s.setupPrerequisitesReady = false
                        s.refreshInstallState(invalidateCache: true)
                        s.refreshMemorySnapshot()
                        revision += 1
                    }
                    .buttonStyle(SecondaryCapsule())
                }

                if isTranslocated {
                    Text("macOS is running a quarantined temporary copy of Hayt, so it can’t see setup.sh. Quit Hayt, run this in Terminal, then open Hayt.app again:")
                        .font(.callout).foregroundStyle(.secondary)
                    commandRow("xattr -dr com.apple.quarantine \(originalFolder ?? "~/Downloads/Hayt")")
                } else if !hasSource {
                    Text("Hayt can’t find its source files. Choose the extracted Hayt folder containing setup.sh, or keep Hayt.app beside setup.sh.")
                        .font(.callout).foregroundStyle(.secondary)
                    HStack(spacing: 10) {
                        Button("Choose Hayt folder…") { s.locateHaytFolder() }
                            .buttonStyle(CompactPrimary(accent: .spice))
                        LauncherExternalLink(title: "Get Hayt on GitHub ↗", destination: URL(string: "https://github.com/dartersfloss/hayt")!)
                    }
                } else {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(s.checks, id: \.0) { name, ok in
                            checkRow(name, ok)
                        }
                        if let core {
                            let alreadyBuilt = isMast ? s.mastReady : fm.isExecutableFile(atPath: root.appendingPathComponent("target/wine-arm64/bin/wine").path)
                            let spaceOK = (core.freeGB ?? needGB) >= needGB || alreadyBuilt
                            checkRow("Xcode Command Line Tools", core.tools)
                            if !core.tools { commandRow("xcode-select --install") }
                            checkRow("Homebrew", core.brew)
                            if !core.brew { LauncherExternalLink(title: "Install Homebrew, then check again ↗", destination: URL(string: "https://brew.sh/")!) }
                            if let gb = core.freeGB {
                                checkRow("\(gb) GB available on this disk (\(needGB) GB needed)", spaceOK)
                            }
                            if confirmSetup {
                                InlineSetupConfirmation(
                                    title: "Run setup on this Mac?",
                                    message: playSetupAlertMessage,
                                    confirmLabel: s.setupActionTitle,
                                    onCancel: { confirmSetup = false },
                                    onConfirm: {
                                        confirmSetup = false
                                        s.setup()
                                    }
                                )
                                .padding(.top, 6)
                            } else {
                                HStack(spacing: 12) {
                                    Button {
                                        confirmSetup = true
                                    } label: {
                                        Label(s.setupActionTitle, systemImage: "arrow.down.circle.fill")
                                    }
                                    .buttonStyle(Primary())
                                    .disabled(s.running || !core.tools || !core.brew || !spaceOK)
                                }
                                .padding(.top, 6)
                            }
                        } else {
                            CheckProgressBar(progress: coreProgress)
                        }
                    }

                    Divider().overlay(Color.white.opacity(0.08))
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Game executable").font(.callout.weight(.semibold)).foregroundStyle(.white.opacity(0.92))
                            Text(s.settings.exe.isEmpty
                                 ? "Choose your game’s .exe so you’re ready to play once setup finishes."
                                 : URL(fileURLWithPath: s.settings.exe).lastPathComponent)
                                .font(s.settings.exe.isEmpty ? .caption : .caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        Spacer()
                        Button(s.settings.exe.isEmpty ? "Choose .exe…" : "Change…") { s.choose("exe") }
                            .buttonStyle(SecondaryCapsule())
                    }
                }
            }
        }
        .padding(24)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DunesHorizon())
        .clipShape(RoundedRectangle(cornerRadius: 18))
        .overlay(RoundedRectangle(cornerRadius: 18).stroke(spice.opacity(0.24), lineWidth: 1))
        .shadow(color: .black.opacity(0.32), radius: 14, x: 0, y: 6)
        .task(id: revision) {
            core = nil
            s.setupPrerequisitesReady = false
            coreProgress = CheckProgress(completed: 0, total: 3, label: "Checking Xcode Command Line Tools…")
            let result = await Task.detached(priority: .userInitiated) {
                CorePrerequisites.inspect { progress in
                    Task { @MainActor in coreProgress = progress }
                }
            }.value
            if !Task.isCancelled {
                core = result
                let isMastNow = s.activeTranslator == "mast"
                let reqGB = isMastNow ? 4 : 20
                let built = isMastNow ? s.mastReady : fm.isExecutableFile(atPath: root.appendingPathComponent("target/wine-arm64/bin/wine").path)
                let diskOK = (result.freeGB ?? reqGB) >= reqGB || built
                s.setupPrerequisitesReady = !isTranslocated && hasSource && result.tools && result.brew && diskOK
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirmSetup)
    }

    private var playSetupAlertMessage: String {
        guard s.activeTranslator == "mast" else {
            return "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. Setup installs missing Homebrew packages and Rust tools, builds Native ARM64 Wine 12 + ARM64EC and Hayt’s graphics support, and compiles the hayt CLI. Allow about 20 minutes and 20 GB for the first build. Keep Hayt open."
        }
        if !s.mastInstalled {
            return "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. It installs Mast Framework and builds Hayt’s local runtime and graphics support. Allow about 2 minutes and 4 GB. Keep Hayt open."
        }
        if !s.mastExternalBridgesOK {
            return "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. It upgrades Mast Framework to \(Settings.recommendedMastVersion)+ and builds Hayt’s local runtime and graphics support. Allow about 2 minutes and 4 GB. Keep Hayt open."
        }
        return "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. Mast is already installed; this finishes building Hayt’s local runtime and Metal graphics support. Allow about 1–2 minutes. Keep Hayt open."
    }

    private func checkRow(_ label: String, _ ready: Bool) -> some View {
        Label(label, systemImage: ready ? "checkmark.circle.fill" : "exclamationmark.triangle")
            .foregroundStyle(ready ? ibad : .orange)
            .font(.callout)
    }

    private func commandRow(_ text: String) -> some View {
        HStack {
            Text("Run in Terminal").foregroundStyle(.secondary)
            Text(text).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            Button("Copy") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            }
            .buttonStyle(ControlButton())
        }
    }
}

struct SetupGuide: View {
    @ObservedObject var s: Session
    let showSession: () -> Void
    @ViewState private var core: CorePrerequisites?
    @ViewState private var coreProgress = CheckProgress(completed: 0, total: 3, label: "Checking Xcode Command Line Tools…")
    @ViewState private var arm64Info: Arm64Prerequisites?
    @ViewState private var arm64Progress = CheckProgress(completed: 0, total: 3, label: "Scanning local loaders and GPTK images…")
    @ViewState private var revision = 0
    @ViewState private var confirm = false
    @ViewState private var expand = false
    @ViewState private var confirmFSR = false
    @ViewState private var confirmRedstone = false
    @ViewState private var confirmMast = false
    @ViewState private var confirmARM64 = false
    @ViewState private var showArm64Setup = false
    @ViewState private var loaderCheck: LoaderCheck?
    // Optional components that were put off stay on this page as one line and can be installed any time.
    @AppStorage("fsrSkipped") private var fsrSkipped = false
    @AppStorage("redstoneSkipped") private var redstoneSkipped = false
    @AppStorage("arm64Skipped") private var arm64Skipped = false

    private var hasSource: Bool {
        fm.isReadableFile(atPath: root.appendingPathComponent("setup.sh").path)
            && fm.fileExists(atPath: root.appendingPathComponent("Cargo.toml").path)
    }

    private var arm64CheckTaskID: String {
        guard hasSource, !root.path.contains("/AppTranslocation/"), Settings.arm64Supported, !s.arm64Installed, !arm64Skipped else { return "" }
        return "arm64:\(revision)"
    }

    var body: some View {
        Group {
            setup
            if !s.needsSetup && !root.path.contains("/AppTranslocation/") { fsr }
            if !s.needsSetup && !root.path.contains("/AppTranslocation/") { redstone }
            if hasSource && !root.path.contains("/AppTranslocation/") { mast }
            if hasSource && !root.path.contains("/AppTranslocation/") { arm64 }
        }
        .task(id: revision) {
            core = nil
            s.setupPrerequisitesReady = false
            coreProgress = CheckProgress(completed: 0, total: 3, label: "Checking Xcode Command Line Tools…")
            let result = await Task.detached(priority: .userInitiated) {
                CorePrerequisites.inspect { progress in
                    Task { @MainActor in coreProgress = progress }
                }
            }.value
            if !Task.isCancelled {
                core = result
                let isMastNow = s.activeTranslator == "mast"
                let reqGB = isMastNow ? 4 : 20
                let built = isMastNow ? s.mastReady : fm.isExecutableFile(atPath: root.appendingPathComponent("target/wine-arm64/bin/wine").path)
                let diskOK = (result.freeGB ?? reqGB) >= reqGB || built
                s.setupPrerequisitesReady = !root.path.contains("/AppTranslocation/") && hasSource && result.tools && result.brew && diskOK
            }
        }
        .task(id: arm64CheckTaskID) {
            guard !arm64CheckTaskID.isEmpty else { return }
            arm64Info = nil
            arm64Progress = CheckProgress(completed: 0, total: 3, label: "Scanning local loaders and GPTK images…")
            let result = await Task.detached(priority: .utility) {
                Arm64Prerequisites.inspect { progress in
                    Task { @MainActor in arm64Progress = progress }
                }
            }.value
            if !Task.isCancelled { arm64Info = result }
        }
    }

    /// Recommended Mast Framework runtime: auto-installed signed upstream Mast + native Hayt bridges.
    @ViewBuilder var mast: some View {
        let ready = s.mastReady
        let fastUpgradeOnly = s.mastInstalled && s.mastExternalBridgesOK && s.mastBridgesInstalled && s.mastNeedsUpgrade
        let needsUpgrade = s.mastInstalled && ((!s.mastExternalBridgesOK && arm64Info?.signingMatch == nil) || s.mastNeedsUpgrade)
        Panel {
            HStack {
                Text("Mast Framework").font(.title3.bold())
                Text("Recommended").font(.callout).foregroundStyle(.secondary)
                Spacer()
                if ready {
                    Button("Reinstall") { confirmMast = true }
                        .buttonStyle(ControlButton())
                        .disabled(s.running || confirmMast)
                } else {
                    let mastLabel = !s.mastInstalled ? "Install Mast" : (needsUpgrade ? "Upgrade Mast" : "Finish setup")
                    Button(mastLabel) { confirmMast = true }
                        .buttonStyle(CompactPrimary(accent: .spice))
                        .disabled(s.running || confirmMast || (!fastUpgradeOnly && ((core?.tools == false) || (core?.brew == false))))
                }
            }
            if s.settingUp {
                SetupProgressPanel(
                    progress: s.setupProgress ?? SetupProgress.parse(kind: s.setupKind ?? .mast, output: s.output),
                    showSession: showSession
                )
            } else {
                row("Mast Framework installed", s.mastInstalled)
                if s.mastNeedsUpgrade {
                    row("Mast \(s.mastInstalledVersion ?? "older") installed (upgrade to \(Settings.recommendedMastVersion)+)", false)
                } else {
                    row("Compatible Mast version (\(Settings.recommendedMastVersion)+)", s.mastExternalBridgesOK)
                }
                row("Hayt Metal & native ARM64 Mast bridges", s.mastBridgesInstalled)
                if needsUpgrade {
                    Text("Installed Mast.app is an older version. Upgrade to Mast \(Settings.recommendedMastVersion)+ for the latest compatibility and performance improvements.")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("Downloads Mast Framework \(Settings.recommendedMastVersion)+ and builds Hayt’s runtime and Metal bridges. First setup takes about 2 minutes and 4 GB free.")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if confirmMast {
                    InlineSetupConfirmation(
                        title: ready ? "Reinstall Mast Framework?" : (fastUpgradeOnly ? "Upgrade Mast to \(Settings.recommendedMastVersion)?" : "Install Mast Framework?"),
                        message: fastUpgradeOnly
                            ? "This runs tools/macos/install-mast.sh --upgrade-mast-only from \(root.path). It downloads and verifies official signed Mast.app \(Settings.recommendedMastVersion) (about 5 seconds, no Homebrew or Xcode required) without touching your saves or shader cache. Keep Hayt open."
                            : "This runs tools/macos/install-mast.sh from \(root.path). It verifies and installs official signed Mast.app \(Settings.recommendedMastVersion)+, installs minimal Homebrew build tools (rustup, llvm, lld, mingw-w64), builds Hayt’s Mast bridges and x86_64 runtime, and compiles the hayt CLI. Keep Hayt open.",
                        confirmLabel: ready ? "Run installer" : (fastUpgradeOnly ? "Upgrade Mast" : "Install"),
                        onCancel: { confirmMast = false },
                        onConfirm: {
                            confirmMast = false
                            if fastUpgradeOnly {
                                s.upgradeMast()
                            } else {
                                s.installMast()
                            }
                        }
                    )
                }
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirmMast)
    }

    /// Native ARM64 Wine runtime: optional Wine 12 + ARM64EC runtime on Apple Silicon (macOS 27+).
    @ViewBuilder var arm64: some View {
        let installed = s.arm64Installed
        let crossArch = s.arm64CrossArch
        let supported = Settings.arm64Supported
        let activeGptk = s.arm64Dmg ?? s.dmg ?? arm64Info?.autoGptk
        let activeLoader = s.arm64Loader ?? arm64Info?.autoLoader
        let loaderTaskID = (installed || !supported) ? "" : "\(revision):\(activeLoader?.path ?? "")"
        Panel {
            HStack {
                Text("Native ARM64 Wine").font(.title3.bold())
                Text("Optional · Not recommended")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(spiceGlow)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(spice.opacity(0.12), in: Capsule())
                    .overlay(Capsule().stroke(spice.opacity(0.30), lineWidth: 0.75))
                if !supported {
                    Text("macOS 27+")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if installed {
                    Button("Reinstall") { confirmARM64 = true }
                        .buttonStyle(ControlButton())
                        .disabled(s.running || confirmARM64)
                } else if arm64Skipped && supported {
                    if s.mastReady {
                        Button("Install") {
                            arm64Skipped = false
                            showArm64Setup = true
                        }
                        .buttonStyle(ControlButton())
                        .disabled(s.running)
                    } else {
                        Button("Install") { arm64Skipped = false }
                            .buttonStyle(ControlPrimary(accent: .spice))
                            .disabled(s.running)
                    }
                }
            }
            if !supported {
                Text("Hayt requires macOS 27 or newer for Native ARM64 Wine (Apple’s cross-architecture-support entitlement).")
                    .foregroundStyle(.secondary)
            } else if s.settingUp {
                SetupProgressPanel(
                    progress: s.setupProgress ?? SetupProgress.parse(kind: s.setupKind ?? .arm64, output: s.output),
                    showSession: showSession
                )
            } else if installed {
                if s.arm64LegacyLoader {
                    row("Installed with FEX-darwin (auto-fetched macOS 12 SDK loader).", true)
                    Text("Apple CrossArchitecture.framework cannot run under the auto-fetched macOS 12 SDK loader (it traps on x18 ABI switching). To use CrossArch, reinstall with an SDK 13+ signed loader (self-signed Apple Developer profile or CrossOver Preview). Mast Framework is faster and recommended.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else if crossArch {
                    row("Installed with Apple CrossArchitecture.framework. Choose Apple CrossArch under Active runtime below.", true)
                    Text("Mast Framework is faster and recommended for everyday play. Keep Native ARM64 Wine only if you want to test CrossArch or FEX (you can reclaim its disk space under Storage below).")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    row("Installed with FEX-darwin. Choose FEX-darwin under Active runtime below.", true)
                    Text("Mast Framework is faster and recommended for everyday play. Keep Native ARM64 Wine only if you want to test CrossArch or FEX (you can reclaim its disk space under Storage below).")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("Optional: add Apple Game Porting Toolkit 4.0 beta 4+ .dmg to upgrade from FEX to Apple CrossArchitecture.framework.")
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        LauncherExternalLink(title: "Download GPTK 4 from Apple ↗", destination: URL(string: "https://developer.apple.com/download/all/?q=game%20porting%20toolkit")!)
                        Button("Choose .dmg…") { s.choose("arm64dmg") }
                            .buttonStyle(ControlButton())
                        if let activeGptk {
                            Text(activeGptk.lastPathComponent).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                            Button("Upgrade to CrossArchitecture") { confirmARM64 = true }
                                .buttonStyle(CompactPrimary(accent: .spice))
                                .disabled(s.running)
                        }
                    }
                }
            } else if arm64Skipped {
                Text(s.mastReady
                    ? "Not installed. Mast Framework is ready and recommended, so you do not need Native ARM64 Wine."
                    : "Setup postponed. Use Mast Framework above (recommended), or install Native ARM64 Wine as an optional fallback.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("Not recommended for most players. Mast Framework above is faster, takes about 2 minutes and 4 GB instead of ~20 minutes and 20 GB, and is the primary runtime for Hayt. Only install Native ARM64 Wine if you specifically want to test Wine 12 + CrossArch/FEX or need a fallback runtime (requires macOS 27+).")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if s.mastReady {
                    LauncherDisclosureButton(
                        title: "Advanced install options",
                        isExpanded: $showArm64Setup,
                        collapsedTitle: "Show advanced install options",
                        expandedTitle: "Hide advanced install options"
                    )
                }
                if !s.mastReady || showArm64Setup {
                    if let core {
                        let space = (core.freeGB ?? 20) >= 20 || installed
                        row("Xcode Command Line Tools", core.tools)
                        if !core.tools { command("xcode-select --install") }
                        row("Homebrew", core.brew)
                        if !core.brew { LauncherExternalLink(title: "Install Homebrew, then check again ↗", destination: URL(string: "https://brew.sh/")!) }
                        if let gb = core.freeGB { row("\(gb) GB available on this disk (20 GB needed)", space) }
                        Divider()
                        row("Shaders: Direct-AIR 2.7 (built-in, no Metal Shader Converter needed)", true)
                        Divider()
                        if let info = arm64Info {
                            let loader = s.arm64Loader ?? info.autoLoader
                            let loaderValid = loader != nil && loaderCheck?.url == loader && loaderCheck?.problem == nil
                            let hasSigning = loader != nil ? loaderValid : true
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
                                    .buttonStyle(ControlButton())
                                if s.arm64Loader != nil {
                                    Button("Clear") { s.arm64Loader = nil }
                                        .buttonStyle(ControlButton())
                                }
                                Button("Choose .provisionprofile…") { s.choose("provisionprofile") }
                                    .buttonStyle(ControlButton())
                                if s.arm64Profile != nil {
                                    Button("Clear") { s.arm64Profile = nil }
                                        .buttonStyle(ControlButton())
                                }
                            }
                            Divider()
                            if let activeGptk {
                                row("Apple CrossArchitecture disk image: \(activeGptk.lastPathComponent)", true)
                                HStack {
                                    Button("Choose different .dmg…") { s.choose("arm64dmg") }
                                        .buttonStyle(ControlButton())
                                    if s.arm64Dmg != nil {
                                        Button("Clear") { s.arm64Dmg = nil }
                                            .buttonStyle(ControlButton())
                                    }
                                }
                            } else {
                                Text("Optional: Apple Game Porting Toolkit 4.0 beta 4+ .dmg enables Apple CrossArchitecture.framework (faster than FEX). Without it, setup installs FEX-darwin and you can upgrade anytime.")
                                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                                HStack {
                                    LauncherExternalLink(title: "Download GPTK 4 from Apple ↗", destination: URL(string: "https://developer.apple.com/download/all/?q=game%20porting%20toolkit")!)
                                    Button("Choose .dmg…") { s.choose("arm64dmg") }
                                        .buttonStyle(ControlButton())
                                }
                            }
                            HStack {
                                if s.mastReady {
                                    Button("Install Native ARM64 Wine") { confirmARM64 = true }
                                        .buttonStyle(ControlButton())
                                        .disabled(s.running || confirmARM64 || !core.tools || !core.brew || !space || !hasSigning)
                                } else {
                                    Button("Install Native ARM64 Wine") { confirmARM64 = true }
                                        .buttonStyle(CompactPrimary(accent: .spice))
                                        .disabled(s.running || confirmARM64 || !core.tools || !core.brew || !space || !hasSigning)
                                }
                                Button("Skip for now") { arm64Skipped = true }
                                    .buttonStyle(LauncherLink(.subtle))
                            }
                        } else {
                            CheckProgressBar(progress: arm64Progress)
                            HStack {
                                Button("Skip for now") { arm64Skipped = true }
                                    .buttonStyle(LauncherLink(.subtle))
                            }
                        }
                    } else {
                        CheckProgressBar(progress: coreProgress)
                    }
                }
            }
            if confirmARM64 && !s.settingUp {
                InlineSetupConfirmation(
                    title: installed ? "Update Native ARM64 Wine?" : "Install Native ARM64 Wine?",
                    message: "This runs ./setup.sh --wine from \(root.path). It installs Homebrew build tools, downloads llvm-mingw and the ARM64EC SDK, builds native ARM64 Wine 12 + FEX/CrossArchitecture and the ARM64 Metal bridge, and compiles the hayt CLI. Allow about 20 minutes and 20 GB on the first run. If self-signing, allow the macOS Keychain prompt. Keep Hayt open.",
                    confirmLabel: installed ? "Run setup" : "Install and build",
                    onCancel: { confirmARM64 = false },
                    onConfirm: {
                        confirmARM64 = false
                        arm64Skipped = false
                        s.installARM64()
                    }
                )
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirmARM64)
        .task(id: loaderTaskID) {
            guard !installed, supported, let loader = s.arm64Loader ?? arm64Info?.autoLoader else {
                loaderCheck = nil
                return
            }
            loaderCheck = nil
            let problem = await Task.detached { Settings.arm64LoaderProblem(root: root, loader: loader) }.value
            if !Task.isCancelled { loaderCheck = LoaderCheck(url: loader, problem: problem) }
        }
    }

    /// The optional FSR 4 upscaler: offered once Hayt itself is set up, and skippable.
    @ViewBuilder var fsr: some View {
        let installed = s.fsrInstalled
        let needsUpdate = s.fsrNeedsUpdate
        let recent = ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 26, minorVersion: 0, patchVersion: 0))
        Panel {
            HStack {
                Text("FSR 4 upscaler").font(.title3.bold())
                Text(needsUpdate ? "Update required" : (Settings.fsrDefaultOnChip ? "Recommended" : "Optional"))
                    .font(.callout)
                    .foregroundStyle(needsUpdate ? spiceGlow : .secondary)
                Spacer()
                if installed {
                    Button("Reinstall") { confirmFSR = true }
                        .buttonStyle(ControlButton())
                        .disabled(s.running || confirmFSR)
                } else if fsrSkipped && !needsUpdate {
                    Button("Install") { confirmFSR = true }
                        .buttonStyle(ControlPrimary(accent: .spice))
                        .disabled(s.running || confirmFSR || !recent || core?.tools != true)
                }
            }
            if installed {
                row("Installed (v5.3). Graphics → Upscaler uses FSR 4 Lite unless you choose another."
                    + (Settings.fsrNative ? "" : " It costs more GPU time on M1 to M4 than on M5; MetalFX temporal is on the same menu."), true)
            } else if !recent {
                Text("FSR 4 needs macOS 26 or newer. MetalFX temporal upscales on this Mac.").foregroundStyle(.secondary)
            } else if s.settingUp && s.setupKind == .fsr {
                SetupProgressPanel(
                    progress: s.setupProgress ?? SetupProgress.parse(kind: .fsr, output: s.output),
                    showSession: showSession
                )
            } else {
                if needsUpdate {
                    row("Outdated FSR 4 runtime detected (v4.7 or earlier). Reinstall to update to v5.3 before playing with FSR 4.", false)
                    Text("Or switch Graphics → Upscaler to MetalFX temporal if you prefer not to update right now.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else if fsrSkipped {
                    Text("Skipped. MetalFX temporal upscales until you install it.").foregroundStyle(.secondary)
                } else {
                    Text("AMD’s FSR 4 keeps thin details such as overhead wires steady while the camera moves. Installing takes seconds (no full Xcode needed) and downloads 74 MB from a community Metal port’s v5.3 release; about 270 MB is kept in your Library folder. Without it, MetalFX temporal upscales as before."
                         + (Settings.fsrNative ? "" : " On M1 to M4 it costs more GPU time than on M5; once installed it is the default, and MetalFX temporal stays a choice on Graphics → Upscaler."))
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let info = core, !info.tools {
                    row("Xcode Command Line Tools", false)
                    command("xcode-select --install")
                }
                if needsUpdate || !fsrSkipped {
                    HStack {
                        Button(needsUpdate ? "Update to FSR 4 v5.3" : "Install FSR 4") { confirmFSR = true }
                            .buttonStyle(CompactPrimary(accent: .spice))
                            .disabled(s.running || confirmFSR || core?.tools != true)
                        if !needsUpdate {
                            Button("Skip for now") { fsrSkipped = true }
                                .buttonStyle(LauncherLink(.subtle))
                        }
                    }
                }
            }
            if confirmFSR && !s.settingUp {
                InlineSetupConfirmation(
                    title: installed ? "Reinstall FSR 4?" : needsUpdate ? "Update FSR 4 to v5.3?" : "Install FSR 4?",
                    message: "This runs bridge/fsr4/install.sh from \(root.path). It downloads the FSR 4 Metal port’s v5.3 release from GitHub, which includes AMD’s model data, into \(Settings.fsrDownload.path), compiles it for this Mac and builds a second Metal bridge. Quit the game first. Keep Hayt open.",
                    confirmLabel: "Download and install",
                    onCancel: { confirmFSR = false },
                    onConfirm: {
                        confirmFSR = false
                        fsrSkipped = false
                        s.installFSR()
                    }
                )
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirmFSR)
    }

    /// The optional AMD Redstone ML frame generation installer: explicit opt-in, needs only Xcode CLT + Python 3.9+.
    @ViewBuilder var redstone: some View {
        let installed = s.redstoneInstalled
        let recent = ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 26, minorVersion: 0, patchVersion: 0))
        Panel {
            HStack {
                Text("AMD Redstone frame generation").font(.title3.bold())
                Text(Settings.redstoneDefaultOnChip ? "Recommended" : "Optional").font(.callout).foregroundStyle(.secondary)
                Spacer()
                if installed {
                    Button("Reinstall") { confirmRedstone = true }
                        .buttonStyle(ControlButton())
                        .disabled(s.running || confirmRedstone)
                } else if redstoneSkipped {
                    Button("Install") { confirmRedstone = true }
                        .buttonStyle(ControlPrimary(accent: .spice))
                        .disabled(s.running || confirmRedstone || !recent || core?.tools != true)
                }
            }
            if installed {
                row("Installed. On M3, M4, and M5, Graphics → Frame generation defaults to AMD Redstone (falling back to MetalFX if unsupported); M1 and M2 default to MetalFX.", true)
            } else if !recent {
                Text("Frame generation needs macOS 26 or newer.").foregroundStyle(.secondary)
            } else if s.settingUp && s.setupKind == .redstone {
                SetupProgressPanel(
                    progress: s.setupProgress ?? SetupProgress.parse(kind: .redstone, output: s.output),
                    showSession: showSession
                )
            } else {
                if redstoneSkipped {
                    Text("Skipped. MetalFX handles frame generation until you install AMD Redstone.").foregroundStyle(.secondary)
                } else {
                    Text("AMD’s ML frame generation model runs beside MetalFX as an optional choice (default on M3/M4/M5 once installed). Installing takes about 20 seconds (~33 MB on disk, no full Xcode needed): downloads AMD’s 35 MiB FidelityFX SDK 2.4.0 DLL, converts the model locally, runs a quick GPU smoke check, and deletes the DLL.")
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let info = core, !info.tools {
                    row("Xcode Command Line Tools", false)
                    command("xcode-select --install")
                }
                if !redstoneSkipped {
                    HStack {
                        Button("Install AMD Redstone") { confirmRedstone = true }
                            .buttonStyle(CompactPrimary(accent: .spice))
                            .disabled(s.running || confirmRedstone || core?.tools != true)
                        Button("Skip for now") { redstoneSkipped = true }
                            .buttonStyle(LauncherLink(.subtle))
                    }
                }
            }
            if confirmRedstone && !s.settingUp {
                InlineSetupConfirmation(
                    title: installed ? "Reinstall AMD Redstone?" : "Install AMD Redstone?",
                    message: "This runs bridge/redstone/install.sh from \(root.path). It downloads AMD’s 35 MiB FidelityFX SDK 2.4.0 DLL (and pinned SPIRV-Cross if needed), converts the model locally into \(Settings.redstoneDirectory.path), runs a GPU smoke test, and deletes the DLL immediately afterward. Keep Hayt open.",
                    confirmLabel: "Download and install",
                    onCancel: { confirmRedstone = false },
                    onConfirm: {
                        confirmRedstone = false
                        redstoneSkipped = false
                        s.installRedstone()
                    }
                )
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirmRedstone)
    }

    private var checkAgainButton: some View {
        Button {
            s.setupPrerequisitesReady = false
            s.refreshInstallState(invalidateCache: true)
            revision += 1
        } label: {
            Label("Check again", systemImage: "arrow.clockwise")
        }
        .buttonStyle(ControlButton())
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
                TelemetryChip(
                    text: missing ? "Action needed" : "Ready",
                    icon: missing ? "exclamationmark.triangle.fill" : "checkmark.circle.fill",
                    tint: missing ? .orange : ibad
                )
            }
            if root.path.contains("/AppTranslocation/") {
                Text("macOS is running a temporary copy of Hayt because the downloaded folder is still quarantined, so Hayt can’t see setup.sh. Quit Hayt, run this in Terminal (adjust the path if you extracted the folder elsewhere), then open Hayt.app again:")
                command("xattr -dr com.apple.quarantine \(originalFolder ?? "~/Downloads/Hayt")")
                HStack {
                    Spacer()
                    checkAgainButton
                }
            } else if !source {
                Text("Hayt can’t find its source files. Choose your extracted Hayt folder containing setup.sh, or download the complete project.")
                HStack(spacing: 10) {
                    Button("Choose Hayt folder…") { s.locateHaytFolder() }
                        .buttonStyle(CompactPrimary(accent: .spice))
                    LauncherExternalLink(title: "Get Hayt on GitHub ↗", destination: URL(string: "https://github.com/dartersfloss/hayt")!)
                    Spacer()
                    checkAgainButton
                }
            } else {
                ForEach(files, id: \.0) { name, ok in
                    row(name, ok)
                }
                Divider().overlay(Color.white.opacity(0.06))
                HStack(spacing: 8) {
                    Button("Show Hayt folder") { NSWorkspace.shared.open(root) }
                        .buttonStyle(ControlButton())
                    if !s.inApplications && !root.path.contains("/AppTranslocation/") && fm.fileExists(atPath: root.appendingPathComponent("Hayt.app").path) {
                        Button("Add to Applications") { s.addToApplications() }
                            .buttonStyle(ControlButton())
                    }
                    Button("Read setup guide") { NSWorkspace.shared.open(root.appendingPathComponent("README.md")) }
                        .buttonStyle(ControlButton())
                    if !missing {
                        Button(expand ? "Hide setup" : "Review setup") { expand.toggle() }
                            .buttonStyle(ControlButton())
                    }
                    Spacer()
                    checkAgainButton
                }
                if s.settingUp {
                    SetupProgressPanel(
                        progress: s.setupProgress ?? SetupProgress.parse(kind: s.setupKind ?? (s.activeTranslator == "mast" ? .mast : .arm64), output: s.output),
                        showSession: showSession
                    )
                } else if missing || expand {
                    let isMast = s.activeTranslator == "mast"
                    let needGB = isMast ? 4 : 20
                    Divider()
                    Text(isMast
                         ? "First Mast setup takes about 2 minutes and needs internet, 4 GB of free space and an Apple Silicon Mac with at least 16 GB of memory."
                         : "First ARM64 Wine setup takes about 20 minutes and needs internet, 20 GB of free space and an Apple Silicon Mac with at least 16 GB of memory.")
                    if let core {
                        row("Xcode Command Line Tools", core.tools)
                        if !core.tools { command("xcode-select --install") }
                        row("Homebrew", core.brew)
                        if !core.brew { LauncherExternalLink(title: "Install Homebrew, then check again ↗", destination: URL(string: "https://brew.sh/")!) }
                        let alreadyBuilt = isMast ? s.mastReady : fm.isExecutableFile(atPath: root.appendingPathComponent("target/wine-arm64/bin/wine").path)
                        let space = (core.freeGB ?? needGB) >= needGB || alreadyBuilt
                        if let gb = core.freeGB { row("\(gb) GB available on this disk", space) }
                        if confirm {
                            InlineSetupConfirmation(
                                title: "Run setup on this Mac?",
                                message: s.activeTranslator == "mast"
                                    ? "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. It installs Mast Framework and builds Hayt’s runtime and Metal bridges. Allow about 2 minutes and 4 GB. Keep Hayt open."
                                    : "This runs ./setup.sh from \(root.path). Only continue if you trust this folder. Setup installs missing Homebrew packages and Rust tools, builds Native ARM64 Wine 12 + ARM64EC and the ARM64 Metal bridge, and compiles the hayt CLI. Allow about 20 minutes and 20 GB for the first build. Keep Hayt open.",
                                confirmLabel: s.setupActionTitle,
                                onCancel: { confirm = false },
                                onConfirm: {
                                    confirm = false
                                    s.setup()
                                }
                            )
                        } else {
                            Button(s.setupActionTitle) { confirm = true }
                                .buttonStyle(CompactPrimary(accent: .spice))
                                .disabled(s.running || !core.tools || !core.brew || !space)
                        }
                    } else {
                        CheckProgressBar(progress: coreProgress)
                    }
                }
            }
        }
        .animation(.easeInOut(duration: 0.18), value: confirm)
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
            .buttonStyle(ControlButton())
        }
    }
}
