import SwiftUI
import UniformTypeIdentifiers

let root = Bundle.main.bundleURL.deletingLastPathComponent()
let fm = FileManager.default
let logs = root.appendingPathComponent("bench-logs")
let shaderAdvice = """
Hayt translates shaders from the game’s shader pack before play, pre-warming Metal IR and standalone compute pipelines. The first scan can take a few minutes; later starts skip it when the pack and settings match.

To avoid in-game pipeline stutters altogether, use Graphics → Prepare all pipelines (or select All pipelines before launch) to prebuild the full Metal pipeline archive outside the game.
"""

@MainActor
final class Session: ObservableObject {
    private let defaults: UserDefaults
    let profile: LaunchProfile
    private var importing = false
    @Published var effectiveConfig: EffectiveConfig?
    @Published var settings: Settings {
        didSet {
            if !importing { defaults.set(try? JSONEncoder().encode(settings), forKey: profile.key) }
            refreshEffectiveConfig()
        }
    }

    var activeTranslator: String { settings.effectiveTranslator(root: root) }

    func refreshEffectiveConfig() {
        effectiveConfig = RunConfigBridge.resolve(
            root: root,
            profile: settings.selectedProfile,
            overrides: settings.launchEnvironment(fsrInstalled: fsrInstalled),
            hostOverride: "runtime=\(activeTranslator)"
        )
    }

    func apply(_ preview: ConfigFile.Preview) throws {
        guard !running else { return }
        let confirmed = try preview.confirmed(settings, fsrInstalled: fsrInstalled, reducedGrid: fsrReducedGrid)
        try confirmed.save(to: defaults, key: profile.key)
        importing = true
        defer { importing = false }
        settings = confirmed.settings
    }
    @Published var running = false
    @Published var settingUp = false
    @Published var benchmarkModeActive = false
    @Published var liveBenchmark: LiveBenchmarkStatus?
    @Published var benchmarkReport: BenchmarkReportParseResult?
    @Published var dmg: URL?
    @Published var arm64Dmg: URL?
    @Published var arm64Loader: URL?
    @Published var arm64Profile: URL?
    @Published var status = "Idle"
    @Published var output = ""
    @Published var error: String?
    @Published var log: URL?
    private var task: Process?
    private var temporary = false
    private var timer: Timer?
    private var telemetrySampler: LiveTelemetrySampler?

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        do {
            profile = try LaunchProfile(path: ProcessInfo.processInfo.environment["HAYT_LAUNCHER_PRESET"])
        } catch {
            FileHandle.standardError.write(Data("Cannot open launcher preset. Check its path and settings.\n".utf8))
            exit(EXIT_FAILURE)
        }
        settings = profile.restore(defaults.data(forKey: profile.key))
        // Bring the Wine prefixes' saves and controls into the saves folder before the Controls page reads them.
        if savesShared { SavesFolder.run(root: root, ["prepare"], environment: launchEnvironment) }
        savesFolder = SavesFolder.current(environment: launchEnvironment)
        refreshEffectiveConfig()
    }

    struct PendingSaveImport: Identifiable {
        let id = UUID()
        let url: URL
        let preview: String
    }

    @Published var savesFolder = SavesFolder.current()
    @Published var savesNotice: String?
    @Published var pendingSaveImport: PendingSaveImport?
    private var launchEnvironment: [String: String] { settings.process(root: root).environment ?? [:] }
    /// False when HAYT_SAVES_FOLDER=0, HAYT_DATA_DIR or data_dir in hayt.toml keep saves elsewhere.
    var savesShared: Bool { SavesFolder.used(by: launchEnvironment, root: root) }
    var savesDefault: Bool {
        savesFolder.resolvingSymlinksInPath() == SavesFolder.defaultFolder(environment: launchEnvironment).resolvingSymlinksInPath()
    }

    /// Previews a non-destructive save import before asking the user to confirm.
    func importSavesFolder() {
        guard !running else { return }
        savesNotice = nil
        pendingSaveImport = nil
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Preview Import"
        panel.message = "Choose a Saves folder, a title folder containing saves/, a Wine prefix / CrossOver bottle, or a Mast container. Nothing in the source folder is modified; differing copies are kept in Backups."
        guard panel.runModal() == .OK, let url = panel.url?.resolvingSymlinksInPath() else { return }
        let result = SavesFolder.runCapture(root: root, ["import", "--preview", url.path], environment: launchEnvironment)
        if result.ok {
            pendingSaveImport = PendingSaveImport(url: url, preview: result.message)
        } else {
            error = "Could not import saves.\n\n" + result.message
        }
    }

    /// Executes a previously previewed non-destructive save import.
    func confirmImportSaves() {
        guard !running, let pending = pendingSaveImport else { return }
        pendingSaveImport = nil
        let result = SavesFolder.runCapture(root: root, ["import", pending.url.path], environment: launchEnvironment)
        if result.ok {
            savesNotice = result.message.isEmpty ? "Saves imported into your Hayt Saves folder." : result.message
        } else {
            error = "Could not import saves.\n\n" + result.message
        }
        savesFolder = SavesFolder.current(environment: launchEnvironment)
    }

    /// Copies the saves folder into one the player picks (tools/macos/saves-folder.sh set) and uses it from then on.
    func chooseSavesFolder() {
        guard !running else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = "Use This Folder"
        panel.message = "Your saves, in-game settings and controls are copied here. The current folder is left as it is."
        guard panel.runModal() == .OK, let url = panel.url?.resolvingSymlinksInPath() else { return }
        moveSaves(["set", url.path])
    }

    func resetSavesFolder() {
        guard !running else { return }
        moveSaves(["reset"])
    }

    private func moveSaves(_ arguments: [String]) {
        savesNotice = nil
        if let problem = SavesFolder.run(root: root, arguments, environment: launchEnvironment) {
            error = "Your saves stay where they were.\n\n" + problem
        }
        savesFolder = SavesFolder.current(environment: launchEnvironment)
    }

    var checks: [(String, Bool)] {
        let hasCli = RunConfigBridge.cliBinary(root: root) != nil
        if activeTranslator == "mast" {
            return [
                ("Hayt source folder", fm.fileExists(atPath: root.appendingPathComponent("setup.sh").path)),
                ("Hayt host CLI", hasCli),
                ("Mast Framework", mastInstalled),
                ("Mast external bridge support", mastExternalBridgesOK),
                ("Mast Metal & native bridges", mastBridgesInstalled),
            ]
        }
        return [
            ("Hayt source folder", fm.fileExists(atPath: root.appendingPathComponent("setup.sh").path)),
            ("Hayt host CLI", hasCli),
            ("Native ARM64 Wine", arm64Installed),
            ("ARM64 Metal bridge", fm.fileExists(atPath: root.appendingPathComponent("target/metal-arm64/aarch64-unix/hayt_metal.so").path)),
        ]
    }

    var mastInstalled: Bool { Settings.mastInstalled(root: root) }
    var mastExternalBridgesOK: Bool { Settings.mastSupportsExternalBridges(root: root) }
    var mastBridgesInstalled: Bool { Settings.mastBridgesInstalled(root: root) }
    var mastReady: Bool { Settings.mastReady(root: root) }
    var arm64Installed: Bool { Settings.arm64Installed(root: root) }
    var arm64CrossArch: Bool { Settings.arm64CrossArchInstalled(root: root) }

    var needsSetup: Bool { checks.contains { !$0.1 } }

    func choose(_ kind: String) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = kind == "folder"
        panel.canChooseFiles = !panel.canChooseDirectories
        if kind == "loader" {
            panel.allowedContentTypes = [.applicationBundle, .zip]
            panel.treatsFilePackagesAsDirectories = false
        } else if panel.canChooseFiles {
            let ext = kind == "arm64dmg" ? "dmg" : kind
            panel.allowedContentTypes = [UTType(filenameExtension: ext) ?? .data]
        }
        guard panel.runModal() == .OK, let url = panel.url?.resolvingSymlinksInPath() else { return }
        switch kind {
        case "dmg": dmg = url
        case "arm64dmg": arm64Dmg = url
        case "loader": arm64Loader = url
        case "provisionprofile": arm64Profile = url
        case "folder": settings.folder = url.path
        case "toml": settings.profile = url.path
        default:
            settings.exe = url.path
            settings.folder = url.deletingLastPathComponent().path
        }
    }

    func refresh() {
        guard let log, let file = try? FileHandle(forReadingFrom: log) else { return }
        defer { try? file.close() }
        guard let end = try? file.seekToEnd() else { return }
        try? file.seek(toOffset: end > 12000 ? end - 12000 : 0)
        if let data = try? file.read(upToCount: 12000) {
            let tail = String(decoding: data, as: UTF8.self)
            if output != tail { output = tail }
        }
        if running, !settingUp, let sampler = telemetrySampler, let pid = task?.processIdentifier {
            sampler.sample(rootPid: pid)
            updateLiveBenchmark(sampler: sampler)
        }
    }

    private func updateLiveBenchmark(sampler: LiveTelemetrySampler) {
        let snap = sampler.snapshot
        let frame = BenchmarkReport.latestFrameSummary(fromTail: output)
        liveBenchmark = LiveBenchmarkStatus(
            elapsedText: BenchmarkReport.formatDuration(snap.durationSeconds),
            latestFPS: frame?.fps,
            peakRAMGB: Double(snap.peakProcessTreeBytes) / 1_073_741_824.0,
            thermalLevel: snap.peakThermalLevel,
            thermalLabel: TelemetrySnapshot.thermalLabel(snap.peakThermalLevel),
            gpuErrors: frame?.gpuErrors ?? 0,
            benchmarkMode: benchmarkModeActive
        )
    }

    func cleanUp() {
        if temporary, !running, let log { try? fm.removeItem(at: log) }
    }

    func start(prepareRecent: Bool = false, prewarmMode: String? = nil, benchmarkMode: Bool = false) {
        guard !running else { return }
        if let issue = settings.problem(root: root) { error = issue; return }
        if needsSetup { error = "Missing components. See System for setup instructions."; return }
        if fsrUpdateBlocksPlay {
            error = "FSR 4 v5.3 update required. Reinstall FSR 4 in System, or switch Graphics → Upscaler to MetalFX temporal."
            return
        }
        run(settings.process(root: root, prepareRecent: prepareRecent, prewarmMode: prewarmMode, benchmarkMode: benchmarkMode),
            setup: false,
            benchmarkMode: benchmarkMode && prewarmMode == nil && !prepareRecent)
    }

    func startBenchmark() {
        start(benchmarkMode: true)
    }

    func setup() {
        guard !running else { return }
        run(Settings.setupProcess(root: root, dmg: dmg), setup: true)
    }

    /// Automatic Mast Framework + bridge + runtime installer (System page).
    func installMast() {
        guard !running else { return }
        run(Settings.mastSetupProcess(root: root), setup: true)
    }

    var fsrInstalled: Bool { Settings.fsrInstalled(root: root) }
    var fsrNeedsUpdate: Bool { Settings.fsrNeedsUpdate(root: root) }
    var fsrUpdateBlocksPlay: Bool { settings.fsrUpdateBlocksPlay(root: root) }
    var fsrReducedGrid: Bool { Settings.fsrReducedGrid(root: root) }

    /// The optional FSR 4 upscaler, from the System page. Its log is kept in bench-logs like setup's.
    func installFSR() {
        guard !running else { return }
        run(Settings.fsrProcess(root: root), setup: true)
    }

    /// The optional Native ARM64 Wine runtime, from the System page. Its log is kept in bench-logs like setup's.
    func installARM64() {
        guard !running else { return }
        run(Settings.arm64SetupProcess(root: root, dmg: arm64Dmg ?? dmg, signedLoader: arm64Loader, profile: arm64Profile), setup: true)
    }

    private func run(_ p: Process, setup: Bool, benchmarkMode: Bool = false) {
        cleanUp()
        do {
            temporary = !setup && !settings.keepLog
            let dir = temporary ? fm.temporaryDirectory : logs
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let file = dir.appendingPathComponent("hayt-\(UUID().uuidString).log")
            try Data().write(to: file, options: .withoutOverwriting)
            log = file
            benchmarkReport = nil
            liveBenchmark = nil
            benchmarkModeActive = benchmarkMode
            telemetrySampler = nil
            let writer = try FileHandle(forWritingTo: file)
            defer { try? writer.close() }
            p.standardOutput = writer
            p.standardError = writer
            p.standardInput = FileHandle.nullDevice
            p.terminationHandler = { [weak self] proc in
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.timer?.invalidate()
                    self.refresh()
                    if !setup, let sampler = self.telemetrySampler, let logURL = self.log {
                        let finalSnapshot = sampler.finish(rootPid: nil)
                        let fullLog = (try? String(contentsOf: logURL, encoding: .utf8)) ?? self.output
                        self.benchmarkReport = BenchmarkReport.parse(
                            logText: fullLog,
                            telemetry: finalSnapshot,
                            hardware: BenchmarkHardware.current(),
                            build: BuildMeta.detect(root: root),
                            benchmarkModeLaunch: self.benchmarkModeActive
                        )
                    }
                    self.telemetrySampler = nil
                    self.benchmarkModeActive = false
                    self.liveBenchmark = nil
                    self.running = false
                    self.task = nil
                    self.settingUp = false
                    self.status = proc.terminationStatus == 0 ? (setup ? "Setup complete" : "Session ended") : "Exit code \(proc.terminationStatus)"
                    if proc.terminationStatus != 0 { self.error = "Hayt stopped. See Session for details.\n\n" + String(self.output.suffix(450)) }
                }
            }
            try p.run()
            task = p
            output = ""
            running = true
            settingUp = setup
            status = setup ? "Setting up" : (benchmarkMode ? "Benchmarking (FG Off)" : "Running")
            if !setup {
                let sampler = LiveTelemetrySampler()
                sampler.start(rootPid: p.processIdentifier)
                telemetrySampler = sampler
                updateLiveBenchmark(sampler: sampler)
            }
            timer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.refresh() }
            }
        } catch { self.error = error.localizedDescription }
    }
}
