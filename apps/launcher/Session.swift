import SwiftUI
import UniformTypeIdentifiers

let root = Settings.resolveRoot()
let fm = FileManager.default
let logs = root.appendingPathComponent("bench-logs")
let shaderAdvice = """
Before launch: Hayt prepares the game's base shaders and Metal IR offline. The first scan takes a few minutes, and later starts skip it when your graphics settings stay the same.

In game: The first time you visit a new area or see a new visual effect, Metal finishes caching its scene-specific pipeline once (brief hitches that disappear on future visits). You can optionally run Graphics -> Prepare all pipelines beforehand to prebuild more upfront, though some first-sight effects still cache in game.
"""

struct InstallState: Equatable, Sendable {
    let hasSource: Bool
    let hasCli: Bool
    let mastInstalled: Bool
    let mastExternalBridgesOK: Bool
    let mastBridgesInstalled: Bool
    let mastInstalledVersion: String?
    let mastNeedsUpgrade: Bool
    let arm64Installed: Bool
    let arm64CrossArch: Bool
    let arm64LegacyLoader: Bool
    let hasArm64MetalSo: Bool
    let fsrInstalled: Bool
    let fsrNeedsUpdate: Bool
    let fsrReducedGrid: Bool
    let redstoneInstalled: Bool
    let inApplications: Bool
    let preferredTranslator: String

    var mastReady: Bool {
        mastInstalled && mastExternalBridgesOK && mastBridgesInstalled
    }

    static func probe(root: URL) -> InstallState {
        let fm = FileManager.default
        let hasSource = fm.fileExists(atPath: root.appendingPathComponent("setup.sh").path)
        let hasCli = RunConfigBridge.cliBinary(root: root) != nil
        let mastInstalled = Settings.mastInstalled(root: root)
        let mastExternalBridgesOK = Settings.mastSupportsExternalBridges(root: root)
        let mastBridgesInstalled = Settings.mastBridgesInstalled(root: root)
        let mastInstalledVersion = mastInstalled ? Settings.stockMastAppVersion(root: root) : nil
        let mastNeedsUpgrade = mastInstalled && Settings.mastNeedsUpgrade(root: root)
        let arm64Installed = Settings.arm64Installed(root: root)
        let arm64CrossArch = Settings.arm64CrossArchInstalled(root: root)
        let arm64LegacyLoader = Settings.arm64CrossArchBlockedByLegacyLoader(root: root)
        let hasArm64MetalSo = fm.fileExists(atPath: root.appendingPathComponent("target/metal-arm64/aarch64-unix/hayt_metal.so").path)
        let fsrInstalled = Settings.fsrInstalled(root: root)
        let fsrNeedsUpdate = fsrInstalled ? false : Settings.fsrNeedsUpdate(root: root)
        let fsrReducedGrid = Settings.fsrReducedGrid(root: root)
        let redstoneInstalled = Settings.redstoneInstalled()
        let inApplications = Settings.isLinkedInApplications(root: root)
        let preferredTranslator: String = {
            if mastExternalBridgesOK { return "mast" }
            if arm64Installed { return (arm64CrossArch && !arm64LegacyLoader) ? "crossarch" : "fex" }
            return "mast"
        }()
        return InstallState(
            hasSource: hasSource,
            hasCli: hasCli,
            mastInstalled: mastInstalled,
            mastExternalBridgesOK: mastExternalBridgesOK,
            mastBridgesInstalled: mastBridgesInstalled,
            mastInstalledVersion: mastInstalledVersion,
            mastNeedsUpgrade: mastNeedsUpgrade,
            arm64Installed: arm64Installed,
            arm64CrossArch: arm64CrossArch,
            arm64LegacyLoader: arm64LegacyLoader,
            hasArm64MetalSo: hasArm64MetalSo,
            fsrInstalled: fsrInstalled,
            fsrNeedsUpdate: fsrNeedsUpdate,
            fsrReducedGrid: fsrReducedGrid,
            redstoneInstalled: redstoneInstalled,
            inApplications: inApplications,
            preferredTranslator: preferredTranslator
        )
    }
}

@MainActor
final class Session: ObservableObject {
    private let defaults: UserDefaults
    let profile: LaunchProfile
    private var importing = false
    @Published var effectiveConfig: EffectiveConfig?
    @Published var baselineConfig: EffectiveConfig?
    @Published var hasHDRDisplay: Bool = Displays.hasHDRDisplay
    @Published var maxDisplayHz: Int = Displays.maxDisplayHz
    @Published var connectedDisplays: [ConnectedDisplay] = Displays.connected()
    @Published var installState: InstallState
    @Published var setupPrerequisitesReady = false
    @Published var customPresetSelected = false
    @Published var savedCustomSnapshot: CustomPresetSnapshot? = nil
    @Published var lastSessionPeakRAMGB: Double?
    @Published var memorySnapshot: HostMemorySnapshot = .current()
    var memoryPressure: HostMemoryPressure { memorySnapshot.pressure }
    @Published var settings: Settings {
        didSet {
            if !importing { scheduleSettingsSave() }
            if oldValue.selectedProfile != settings.selectedProfile
                || oldValue.values != settings.values
                || oldValue.extra != settings.extra
                || oldValue.exe != settings.exe {
                refreshEffectiveConfig()
            }
        }
    }

    @Published var dismissedPreflightSignature: String? = nil
    private var saveWorkItem: DispatchWorkItem?
    private var resolveWorkItem: DispatchWorkItem?
    private var resolveGeneration = 0
    private var baselineCacheKey: String?
    private var memoryRefreshTimer: Timer?

    var activeTranslator: String {
        switch settings.values[wineRuntime.id] {
        case "arm64-mast": return "mast"
        case "arm64-crossarch": return "crossarch"
        case "arm64-fex": return "fex"
        default: return installState.preferredTranslator
        }
    }

    private func scheduleSettingsSave() {
        saveWorkItem?.cancel()
        let snapshot = settings
        let key = profile.key
        let store = defaults
        let item = DispatchWorkItem {
            if let data = try? JSONEncoder().encode(snapshot) {
                store.set(data, forKey: key)
            }
        }
        saveWorkItem = item
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.2, execute: item)
    }

    func flushSettingsSave() {
        guard saveWorkItem != nil else { return }
        saveWorkItem?.cancel()
        saveWorkItem = nil
        if let data = try? JSONEncoder().encode(settings) {
            defaults.set(data, forKey: profile.key)
        }
    }

    func refreshInstallState(invalidateCache: Bool = false, completion: (() -> Void)? = nil) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            if invalidateCache {
                Settings.invalidateMastBridgeCache()
            }
            let fresh = InstallState.probe(root: root)
            DispatchQueue.main.async {
                guard let self else { return }
                if self.installState != fresh {
                    self.installState = fresh
                }
                completion?()
            }
        }
    }

    func refreshMemorySnapshot() {
        let fresh = HostMemorySnapshot.current()
        if fresh.pressure != memorySnapshot.pressure
            || fresh.lowPowerMode != memorySnapshot.lowPowerMode
            || abs(Int64(fresh.usedBytes) - Int64(memorySnapshot.usedBytes)) >= 64 * 1024 * 1024 {
            memorySnapshot = fresh
        }
        syncMemoryRefreshTimer()
    }

    private func syncMemoryRefreshTimer() {
        let est = effectiveConfig?.memory_estimate
        let shouldPoll = !running && (
            activeMemoryWarning != nil
                || memorySnapshot.pressure != .normal
                || est?.isTight == true
                || est?.isRisky == true
                || est?.isExceeds == true
        )
        if shouldPoll {
            if memoryRefreshTimer == nil {
                memoryRefreshTimer = Timer.scheduledTimer(withTimeInterval: 10, repeats: true) { [weak self] _ in
                    Task { @MainActor in self?.refreshMemorySnapshot() }
                }
            }
        } else {
            memoryRefreshTimer?.invalidate()
            memoryRefreshTimer = nil
        }
    }

    func refreshDisplays() {
        let hdr = Displays.hasHDRDisplay
        if hasHDRDisplay != hdr { hasHDRDisplay = hdr }
        let hz = Displays.maxDisplayHz
        if maxDisplayHz != hz { maxDisplayHz = hz }
        let displays = Displays.connected()
        if connectedDisplays != displays { connectedDisplays = displays }
    }

    func baselineValue(for optionID: String) -> String? {
        let key = optionID == "RAYS" ? "HAYT_RAYS" : optionID
        return baselineConfig?.env[key] ?? effectiveConfig?.env[key]
    }

    var isMemoryHardBlocked: Bool {
        guard !settings.allowOverMemoryLaunch else { return false }
        return effectiveConfig?.memory_estimate?.isExceeds == true
    }

    var activeMemoryWarning: MemoryHeadroomWarning? {
        guard let cfg = effectiveConfig, let est = cfg.memory_estimate else { return nil }
        let isSeriesX = settings.effectiveIsSeriesX(effective: cfg)
        let rawRays = (settings.values["RAYS"] ?? cfg.env["HAYT_RAYS"] ?? "0").lowercased()
        let raysOn = ["1", "hw", "hybrid", "compute"].contains(rawRays)
        return MemoryHeadroomWarning.evaluate(
            snapshot: memorySnapshot,
            estimate: est,
            isSeriesX: isSeriesX,
            raysOn: raysOn,
            hostRamGB: cfg.host.ram_gb
        )
    }

    var setupActionTitle: String {
        Settings.setupActionTitle(
            activeTranslator: activeTranslator,
            mastInstalled: mastInstalled,
            mastExternalBridgesOK: mastExternalBridgesOK
        )
    }

    func selectPreset(_ profileID: String, clearSavedCustom: Bool = false) {
        if clearSavedCustom {
            savedCustomSnapshot = nil
        } else if let snap = settings.captureCustomSnapshot() {
            savedCustomSnapshot = snap
        }
        customPresetSelected = false
        settings.selectPreset(profileID)
        refreshEffectiveConfig(immediate: true)
    }

    @discardableResult
    func restoreCustomPreset() -> Bool {
        guard settings.activePresetID != "custom", let snap = savedCustomSnapshot else { return false }
        customPresetSelected = false
        settings.restoreCustomSnapshot(snap)
        refreshEffectiveConfig(immediate: true)
        return true
    }

    func refreshEffectiveConfig(immediate: Bool = false) {
        resolveWorkItem?.cancel()
        resolveGeneration += 1
        let gen = resolveGeneration
        let profileName = settings.selectedProfile
        let overrides = settings.launchEnvironment(fsrInstalled: fsrInstalled)
        let hostOverride = "runtime=\(activeTranslator)"
        let baseKey = "\(profileName)|\(hostOverride)"
        let needBaseline = baselineCacheKey != baseKey || baselineConfig == nil
        let work = DispatchWorkItem { [weak self] in
            let resolved = RunConfigBridge.resolve(
                root: root,
                profile: profileName,
                overrides: overrides,
                hostOverride: hostOverride
            )
            let baseline: EffectiveConfig?
            if needBaseline {
                baseline = overrides.isEmpty
                    ? resolved
                    : RunConfigBridge.resolve(
                        root: root,
                        profile: profileName,
                        overrides: [:],
                        hostOverride: hostOverride
                    )
            } else {
                baseline = nil
            }
            let snapshot = HostMemorySnapshot.current()
            DispatchQueue.main.async {
                guard let self, self.resolveGeneration == gen else { return }
                if self.effectiveConfig != resolved {
                    self.effectiveConfig = resolved
                }
                if needBaseline {
                    self.baselineConfig = baseline
                    self.baselineCacheKey = baseKey
                }
                if snapshot.pressure != self.memorySnapshot.pressure
                    || snapshot.lowPowerMode != self.memorySnapshot.lowPowerMode
                    || abs(Int64(snapshot.usedBytes) - Int64(self.memorySnapshot.usedBytes)) >= 64 * 1024 * 1024 {
                    self.memorySnapshot = snapshot
                }
                self.syncMemoryRefreshTimer()
                self.evaluatePrewarmIfNeeded()
            }
        }
        resolveWorkItem = work
        if immediate {
            DispatchQueue.global(qos: .userInitiated).async(execute: work)
        } else {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.22, execute: work)
        }
    }

    func apply(_ preview: ConfigFile.Preview) throws {
        guard !running else { return }
        let confirmed = try preview.confirmed(settings, fsrInstalled: fsrInstalled, reducedGrid: fsrReducedGrid)
        try confirmed.save(to: defaults, key: profile.key)
        importing = true
        defer { importing = false }
        settings = confirmed.settings
    }
    @Published var running = false {
        didSet { if running != oldValue { updateRestPreparation() } }
    }
    @Published var settingUp = false
    @Published var setupKind: SetupKind?
    @Published var setupProgress: SetupProgress?
    @Published var setupJustCompleted = false
    @Published var benchmarkModeActive = false
    @Published var liveBenchmark: LiveBenchmarkStatus?
    @Published var benchmarkReport: BenchmarkReportParseResult?
    @Published var matchedBaseline: BaselineSnapshot?
    @Published var benchmarkReportDismissed = false
    @Published var currentSessionExperimentReported = false
    @Published var currentSessionExperimentFeedback: ExperimentFeedback? = nil
    @Published var currentSessionMetalWatchSubmitted = false
    private var baselineComparisonActive = false
    private var pendingExperimentReport: BenchmarkReport?
    @Published var lastDiagnosis: DiagnosisReportDTO?
    @Published var lastSessionExitCode: Int? = nil
    @Published var diagnosisDismissed = false
    @Published var workaroundsState: WorkaroundsStateDTO?
    @Published var snapArmed = false
    @Published var lastTroubleshootCandidate: TroubleshootCandidateDTO?
    @Published var lastSnapStatus: String?
    @Published var cacheResetNotice: String?
    @Published var storageCleanup: StorageCleanupReport?
    @Published var scanningStorage = false
    @Published var cleaningStorage = false
    @Published var storageNotice: String?
    @Published var launchPhase: LaunchPhase = .starting
    @Published var launchElapsedText = ""
    private var launchStartedAt: Date?
    private var launchCancelledByUser = false
    @Published var buildMeta: BuildMeta
    @Published var metalWatchSubmittedKey = ""
    @Published var metalWatchDismissedKey = ""
    @Published var pastSessions: [PastSessionRecord] = []
    @Published var pastSessionsScanning = false
    @Published var pastSessionNotice: String? = nil
    private var dismissedPastLogPaths: [String] = []
    @Published var acknowledgedShaderHashes: [String] = []
    @Published var experimentCardDismissed = false
    @Published var preparedAllPipelinesFingerprints: [String] = []
    @Published var preparePipelinesHintDismissed = false
    @Published var prewarmState: PrewarmGateState = .idle {
        didSet { if prewarmState != oldValue { updateRestPreparation() } }
    }
    /// The quiet preparation of everything else is under way (`RestPreparation`), and how far it is.
    @Published var restRunning = false
    @Published var restProgress: PrewarmProgress?
    private var restTask: Process?
    @Published var prewarmMode = "auto"
    @Published var prepareAllPipelinesAfterPrewarm = false
    @Published var prewarmHasEarlyPipelines = false
    @Published var prewarmModeLabel = "Shaders & Metal IR"
    @Published var launchAfterPrewarm = false
    @Published var pgoState: PgoTuningState = .unavailable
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
    private var prewarmTask: Process?
    private var prewarmTimer: Timer?
    private var prewarmCancelTimer: Timer?
    private var sigtermSource: DispatchSourceSignal?
    private var prewarmGeneration = 0
    private var lastPrewarmFingerprint: String?
    private var activePrewarmFingerprint: String?
    private var prewarmLogTail = ""
    private var prewarmLineBuffer = ""
    private var pgoTask: Process?
    private var pgoCancelTimer: Timer?
    private var pgoGeneration = 0
    private var pgoLineBuffer = ""
    private var pgoLogTail = ""

    private var metalWatchSubmittedDefaultsKey: String {
        profile.isolated ? "\(profile.key).metalWatchSubmittedKey" : "metalWatchSubmittedKey"
    }

    private var metalWatchDismissedDefaultsKey: String {
        profile.isolated ? "\(profile.key).metalWatchDismissedKey" : "metalWatchDismissedKey"
    }

    private var dismissedPastLogPathsDefaultsKey: String {
        "hayt.dismissedPastLogPaths"
    }

    var unsubmittedPastSessionCount: Int {
        pastSessions.filter { !$0.submittedToMetalWatch }.count
    }

    private var acknowledgedShaderHashesDefaultsKey: String {
        profile.isolated ? "\(profile.key).acknowledgedShaderHashes" : "hayt.acknowledgedShaderHashes"
    }

    private var experimentCardDismissedDefaultsKey: String {
        profile.isolated ? "\(profile.key).experimentCardDismissed" : "hayt.experimentCardDismissed"
    }

    private var preparedAllPipelinesDefaultsKey: String {
        profile.isolated ? "\(profile.key).preparedAllPipelines" : "hayt.preparedAllPipelines"
    }

    private var preparePipelinesDismissedDefaultsKey: String {
        profile.isolated ? "\(profile.key).preparePipelinesHintDismissed" : "hayt.preparePipelinesHintDismissed"
    }

    var isApple7Or8: Bool {
        if let fam = effectiveConfig?.host.gpu_family, fam > 0 {
            return fam >= 7 && fam <= 8
        }
        return Settings.isApple7Or8
    }

    var eligibleExperiments: [ExperimentID] {
        let host = effectiveConfig?.host
        let ramGB = host?.ram_gb ?? Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))
        let macosMajor = host?.macos_major ?? ProcessInfo.processInfo.operatingSystemVersion.majorVersion
        return ExperimentCatalog.eligible(
            gpuFamily: host?.gpu_family,
            fallbackApple7Or8: Settings.isApple7Or8,
            ramGB: ramGB,
            macosMajor: macosMajor,
            raysEnabled: settings.effectiveRaysEnabled(effective: effectiveConfig),
            maxDisplayHz: Displays.maxDisplayHz,
            redstoneActive: settings.isRedstoneActive(redstoneInstalled: redstoneInstalled),
            fsrInstalled: fsrInstalled,
            fsrReducedGrid: fsrReducedGrid
        )
    }

    var isPgoBuilding: Bool { pgoState.isBuilding }

    var showsExperimentCard: Bool {
        ExperimentCatalog.shouldShowCard(
            eligible: eligibleExperiments,
            needsSetup: needsSetup,
            running: running,
            settingUp: settingUp,
            hasExe: !settings.exe.isEmpty,
            anyActive: settings.anyExperimentActive,
            dismissed: experimentCardDismissed,
            pgoActiveOrBusy: pgoState.keepsCardVisible
        )
    }

    func selectMeshPullStepOrOff(_ step: Settings.MeshPullStep?) {
        if let step {
            settings.selectMeshPullStep(step)
        } else {
            settings.setMeshPullTestEnabled(false)
        }
    }

    func selectBoundsTestStepOrOff(_ step: Settings.BoundsTestStep?) {
        settings.selectBoundsTestStep(step)
    }

    func selectNoFenceStepOrOff(_ step: Settings.NoFenceStep?) {
        settings.selectNoFenceStep(step)
    }

    func setExperiment(_ id: ExperimentID, enabled: Bool) {
        settings.setExperiment(id, enabled: enabled)
    }

    func enableRecommendedExperiments() {
        let ramGB = effectiveConfig?.host.ram_gb ?? Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))
        settings.enableRecommendedExperiments(from: eligibleExperiments, ramGB: ramGB)
    }

    func disableAllExperiments() {
        settings.disableAllExperiments()
    }

    func dismissExperimentCard() {
        experimentCardDismissed = true
        defaults.set(true, forKey: experimentCardDismissedDefaultsKey)
    }

    var hasPreparedAllPipelinesForCurrentConfig: Bool {
        !settings.exe.isEmpty && preparedAllPipelinesFingerprints.contains(currentPrewarmFingerprint())
    }

    var isWarmingBaseShaders: Bool {
        prewarmState.isWarming && prewarmMode != "pipelines"
    }

    var showsPreparePipelinesPrompt: Bool {
        PreparePipelinesPrompt.shouldShow(
            needsSetup: needsSetup,
            settingUp: settingUp,
            running: running,
            updateBlocked: mastUpgradeBlocksPlay || fsrUpdateBlocksPlay,
            memBlocked: isMemoryHardBlocked,
            hasExe: !settings.exe.isEmpty,
            prewarmDisabled: settings.prewarmDisabled,
            prewarmState: prewarmState,
            prewarmMode: prewarmMode,
            alreadyPrepared: hasPreparedAllPipelinesForCurrentConfig,
            dismissed: preparePipelinesHintDismissed
        )
    }

    var preparePipelinesTimeEstimate: String {
        let ramGB = effectiveConfig?.host.ram_gb ?? Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))
        return PreparePipelinesPrompt.timeEstimate(ramGB: ramGB, baseWarm: prewarmState == .warm || isWarmingBaseShaders)
    }

    func requestPrepareAllPipelines() {
        if isWarmingBaseShaders {
            prepareAllPipelinesAfterPrewarm = true
        } else {
            prepareAllPipelinesAfterPrewarm = false
            startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
        }
    }

    func cancelQueuedPrepareAllPipelines() {
        prepareAllPipelinesAfterPrewarm = false
    }

    func dismissPreparePipelinesHint() {
        prepareAllPipelinesAfterPrewarm = false
        preparePipelinesHintDismissed = true
        defaults.set(true, forKey: preparePipelinesDismissedDefaultsKey)
    }

    func recordPreparedAllPipelines(fingerprint: String) {
        guard !fingerprint.isEmpty else { return }
        preparedAllPipelinesFingerprints.removeAll { $0 == fingerprint }
        preparedAllPipelinesFingerprints.append(fingerprint)
        if preparedAllPipelinesFingerprints.count > 16 {
            preparedAllPipelinesFingerprints.removeFirst(preparedAllPipelinesFingerprints.count - 16)
        }
        defaults.set(preparedAllPipelinesFingerprints, forKey: preparedAllPipelinesDefaultsKey)
    }

    func clearPreparedAllPipelines(fingerprint: String? = nil) {
        if let fingerprint {
            let before = preparedAllPipelinesFingerprints.count
            preparedAllPipelinesFingerprints.removeAll { $0 == fingerprint }
            guard preparedAllPipelinesFingerprints.count != before else { return }
        } else {
            guard !preparedAllPipelinesFingerprints.isEmpty else { return }
            preparedAllPipelinesFingerprints.removeAll()
        }
        defaults.set(preparedAllPipelinesFingerprints, forKey: preparedAllPipelinesDefaultsKey)
    }

    var activeShaderCacheKey: String {
        (effectiveConfig?.shader_hash).flatMap { $0.isEmpty ? nil : $0 } ?? settings.selectedProfile
    }

    var showsFirstRunShaderNote: Bool {
        !running && !settingUp && !needsSetup && !settings.exe.isEmpty
            && prewarmState == .warm
            && !acknowledgedShaderHashes.contains(activeShaderCacheKey)
    }

    func acknowledgeFirstRunShaderNote() {
        let key = activeShaderCacheKey
        guard !key.isEmpty, !acknowledgedShaderHashes.contains(key) else { return }
        acknowledgedShaderHashes.append(key)
        if acknowledgedShaderHashes.count > 32 {
            acknowledgedShaderHashes.removeFirst(acknowledgedShaderHashes.count - 32)
        }
        defaults.set(acknowledgedShaderHashes, forKey: acknowledgedShaderHashesDefaultsKey)
    }

    var preflightFixPlan: Settings.PreflightFixPlan {
        guard let cfg = effectiveConfig else { return Settings.PreflightFixPlan(keys: []) }
        return settings.preflightFixPlan(for: cfg)
    }

    func fixPreflightSettings() {
        guard let cfg = effectiveConfig else { return }
        let plan = settings.preflightFixPlan(for: cfg)
        let clearedSaved = settings.applyPreflightFix(for: cfg)
        var clearedShell = 0
        for key in plan.shellKeys {
            unsetenv(key)
            clearedShell += 1
        }
        if clearedSaved > 0 || clearedShell > 0 {
            dismissedPreflightSignature = nil
            refreshEffectiveConfig(immediate: true)
        }
    }

    func resetPreflightToAuto() {
        selectPreset("default", clearSavedCustom: true)
        settings.extra.removeAll()
        settings.profile = ""
        dismissedPreflightSignature = nil
        refreshEffectiveConfig(immediate: true)
    }

    func dismissPreflightNotes(signature: String) {
        dismissedPreflightSignature = signature
    }

    var currentMetalWatchKey: String {
        BenchmarkReport.submissionKey(build: buildMeta, profile: settings.selectedProfile)
    }

    var readyBenchmarkReport: BenchmarkReport? {
        if case .ready(let report) = benchmarkReport { return report }
        return nil
    }

    var postSessionCTAState: PostSessionCTAState? {
        guard let report = readyBenchmarkReport else { return nil }
        let hasIssue = currentSessionExperimentFeedback?.visuals == .minorGlitches
            || currentSessionExperimentFeedback?.visuals == .broken
            || currentSessionExperimentFeedback?.stability == .crashed
        return PostSessionCTAState(
            showExperimentStep: report.hasActiveExperiments,
            experimentReported: currentSessionExperimentReported,
            metalWatchSubmitted: currentSessionMetalWatchSubmitted,
            isNetImprovement: report.isNetImprovement(against: matchedBaseline),
            hasIssueFeedback: hasIssue
        )
    }

    var showsHelpImproveResultsInCard: Bool {
        showsMetalWatchPostSessionBanner && (readyBenchmarkReport?.hasActiveExperiments == true)
    }

    var showsStandaloneMetalWatchBanner: Bool {
        showsMetalWatchPostSessionBanner && (readyBenchmarkReport?.hasActiveExperiments == false)
    }

    var currentExperimentRecoveryAdvice: ExperimentRecoveryAdvice? {
        guard let report = readyBenchmarkReport, report.hasActiveExperiments else { return nil }
        let comp = matchedBaseline.flatMap { report.compare(against: $0) }
        return ExperimentRecoveryAdvice.evaluate(
            report: report,
            comparison: comp,
            exitCode: lastSessionExitCode,
            feedback: currentSessionExperimentFeedback,
            currentMeshPull: settings.meshPullStep
        )
    }

    var showsEarlyExperimentCrashRecovery: Bool {
        !running && !settingUp && readyBenchmarkReport == nil && (lastSessionExitCode ?? 0) != 0 && settings.anyExperimentActive
    }

    func markCurrentExperimentReported(feedback: ExperimentFeedback? = nil) {
        currentSessionExperimentFeedback = feedback
        currentSessionExperimentReported = true
    }

    var showsMetalWatchPostSessionBanner: Bool {
        !running && !settingUp && !benchmarkReportDismissed && readyBenchmarkReport != nil
    }

    var showsPostExitTriageCard: Bool {
        !running && !settingUp && !diagnosisDismissed && (lastDiagnosis?.shouldAutoSurface == true)
    }

    var showsPostExitSnapCard: Bool {
        !running && !settingUp && !diagnosisDismissed && !showsPostExitTriageCard && (lastDiagnosis?.hasCapturedSnaps == true)
    }

    func dismissDiagnosis() {
        diagnosisDismissed = true
    }

    func refreshWorkarounds() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let state = TroubleshootBridge.listWorkarounds(root: root)
            DispatchQueue.main.async {
                guard let self else { return }
                if self.workaroundsState != state {
                    self.workaroundsState = state
                }
            }
        }
    }

    func saveWorkaround(key: String, value: String, reason: String) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let ok = TroubleshootBridge.addWorkaround(root: root, key: key, value: value, reason: reason)
            DispatchQueue.main.async {
                guard let self else { return }
                if ok {
                    self.refreshWorkarounds()
                    self.refreshEffectiveConfig(immediate: true)
                } else {
                    self.error = "Could not save workaround \(key)=\(value)."
                }
            }
        }
    }

    func removeWorkaround(key: String) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let ok = TroubleshootBridge.removeWorkaround(root: root, key: key)
            DispatchQueue.main.async {
                guard let self else { return }
                if ok {
                    self.refreshWorkarounds()
                    self.refreshEffectiveConfig(immediate: true)
                } else {
                    self.error = "Could not remove workaround \(key)."
                }
            }
        }
    }

    func triggerSnapNow() {
        guard running, !settingUp, snapArmed else { return }
        lastSnapStatus = "Capturing 6-frame burst…"
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let res = TroubleshootBridge.triggerSnap(root: root, frames: 6, stride: 1)
            DispatchQueue.main.async {
                guard let self else { return }
                if let res {
                    self.lastSnapStatus = "Saved \(res.label) (\(res.frames)f)"
                } else {
                    self.lastSnapStatus = "Snap trigger unavailable"
                }
            }
        }
    }

    func resetCacheConfirmed() {
        guard !running else { return }
        cacheResetNotice = nil
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = TroubleshootBridge.resetCacheConfirmed(root: root)
            DispatchQueue.main.async {
                guard let self else { return }
                if result.ok {
                    self.cacheResetNotice = result.message
                    self.clearPreparedAllPipelines()
                    self.lastPrewarmFingerprint = nil
                    self.evaluatePrewarmIfNeeded()
                } else {
                    self.error = result.message
                }
            }
        }
    }

    func refreshStorageCleanup() {
        guard !scanningStorage, !cleaningStorage else { return }
        scanningStorage = true
        let repoRoot = root
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let report = Settings.probeStorageCleanup(root: repoRoot)
            DispatchQueue.main.async {
                guard let self else { return }
                self.storageCleanup = report
                self.scanningStorage = false
            }
        }
    }

    func cleanStorage(includeWineRuntime: Bool) {
        guard !running, !cleaningStorage else { return }
        cleaningStorage = true
        storageNotice = nil
        let repoRoot = root
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = Settings.runStorageCleanup(root: repoRoot, includeWineRuntime: includeWineRuntime)
            let updatedState = InstallState.probe(root: repoRoot)
            let updatedReport = Settings.probeStorageCleanup(root: repoRoot) ?? result.report
            DispatchQueue.main.async {
                guard let self else { return }
                self.cleaningStorage = false
                self.installState = updatedState
                self.storageCleanup = updatedReport
                if result.ok {
                    if includeWineRuntime && !updatedState.arm64Installed,
                       let currentRuntime = self.settings.values[wineRuntime.id],
                       currentRuntime == "arm64-fex" || currentRuntime == "arm64-crossarch" {
                        self.settings.values[wineRuntime.id] = nil
                    }
                    self.storageNotice = result.message
                    self.refreshEffectiveConfig(immediate: true)
                } else {
                    self.error = result.message
                }
            }
        }
    }

    var showsMetalWatchCallout: Bool {
        !needsSetup && !running && !settingUp && !settings.exe.isEmpty
            && !showsMetalWatchPostSessionBanner
            && currentMetalWatchKey != metalWatchSubmittedKey
            && currentMetalWatchKey != metalWatchDismissedKey
    }

    func dismissBenchmarkBanner() {
        benchmarkReportDismissed = true
    }

    func markMetalWatchSubmitted(for report: BenchmarkReport) {
        let key = currentMetalWatchKey
        metalWatchSubmittedKey = key
        defaults.set(key, forKey: metalWatchSubmittedDefaultsKey)
        let matchCandidate = PastSessionRecord(
            id: UUID().uuidString,
            recordedAt: Date(),
            source: .launcherHistory,
            sourcePath: nil,
            submittedToMetalWatch: true,
            submittedAt: Date(),
            report: report
        )
        let target = pastSessions.first { $0.dedupFingerprint == matchCandidate.dedupFingerprint } ?? matchCandidate
        SessionHistoryStore.markSubmitted(target)
        if let cur = readyBenchmarkReport {
            let curFP = PastSessionRecord(
                id: "",
                recordedAt: Date(),
                source: .launcherHistory,
                sourcePath: nil,
                submittedToMetalWatch: false,
                submittedAt: nil,
                report: cur
            ).dedupFingerprint
            if curFP == matchCandidate.dedupFingerprint {
                currentSessionMetalWatchSubmitted = true
            }
        }
        refreshPastSessions()
    }

    func refreshPastSessions() {
        guard !pastSessionsScanning else { return }
        pastSessionsScanning = true
        let dismissed = Set(dismissedPastLogPaths.map { URL(fileURLWithPath: $0).standardizedFileURL.path })
        let currentBuild = buildMeta
        let benchLogsDir = logs
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let hw = BenchmarkHardware.current()
            let found = PastSessionDiscovery.discover(
                benchLogsDir: benchLogsDir,
                hardware: hw,
                build: currentBuild,
                dismissedPaths: dismissed
            )
            DispatchQueue.main.async {
                guard let self else { return }
                self.pastSessions = found
                self.pastSessionsScanning = false
            }
        }
    }

    func importPastLog() {
        pastSessionNotice = nil
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Import Log"
        panel.message = "Choose a Hayt session .log file or a hayt bench run folder containing hayt.log."
        var types: [UTType] = [.plainText, .folder]
        if let logType = UTType(filenameExtension: "log") {
            types.insert(logType, at: 0)
        }
        panel.allowedContentTypes = types
        guard panel.runModal() == .OK, let url = panel.url?.resolvingSymlinksInPath() else { return }
        let currentBuild = buildMeta
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let hw = BenchmarkHardware.current()
            let result = PastSessionDiscovery.parseFromLogFile(
                url: url,
                hardware: hw,
                build: currentBuild,
                source: .imported
            )
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let rec):
                    if let path = rec.sourcePath {
                        let norm = URL(fileURLWithPath: path).standardizedFileURL.path
                        if self.dismissedPastLogPaths.contains(norm) {
                            self.dismissedPastLogPaths.removeAll { $0 == norm }
                            self.defaults.set(self.dismissedPastLogPaths, forKey: self.dismissedPastLogPathsDefaultsKey)
                        }
                    }
                    let saved = SessionHistoryStore.record(
                        report: rec.report,
                        source: .imported,
                        sourcePath: rec.sourcePath,
                        now: rec.recordedAt
                    )
                    let fps = String(format: "%.2f med FPS", saved.report.fpsMedian)
                    self.pastSessionNotice = "Imported \(url.lastPathComponent) (\(fps))."
                    self.refreshPastSessions()
                case .failure(let err):
                    self.error = "Could not import log.\n\n\(err.message)"
                }
            }
        }
    }

    func markPastSessionSubmitted(_ record: PastSessionRecord) {
        SessionHistoryStore.markSubmitted(record)
        if let idx = pastSessions.firstIndex(where: { $0.id == record.id }) {
            pastSessions[idx].submittedToMetalWatch = true
            pastSessions[idx].submittedAt = Date()
        }
        let key = record.report.submissionKey
        if key == currentMetalWatchKey {
            metalWatchSubmittedKey = key
            defaults.set(key, forKey: metalWatchSubmittedDefaultsKey)
        }
        if let cur = readyBenchmarkReport {
            let curFP = PastSessionRecord(
                id: "",
                recordedAt: Date(),
                source: .launcherHistory,
                sourcePath: nil,
                submittedToMetalWatch: false,
                submittedAt: nil,
                report: cur
            ).dedupFingerprint
            if curFP == record.dedupFingerprint {
                currentSessionMetalWatchSubmitted = true
            }
        }
        refreshPastSessions()
    }

    func removePastSession(_ record: PastSessionRecord) {
        SessionHistoryStore.remove(id: record.id)
        if let path = record.sourcePath,
           record.source == .benchLogs || record.source == .cliLastSession {
            let norm = URL(fileURLWithPath: path).standardizedFileURL.path
            if !dismissedPastLogPaths.contains(norm) {
                dismissedPastLogPaths.append(norm)
                if dismissedPastLogPaths.count > 100 {
                    dismissedPastLogPaths.removeFirst(dismissedPastLogPaths.count - 100)
                }
                defaults.set(dismissedPastLogPaths, forKey: dismissedPastLogPathsDefaultsKey)
            }
        }
        pastSessions.removeAll { $0.id == record.id }
    }

    func dismissMetalWatchCallout() {
        let key = currentMetalWatchKey
        metalWatchDismissedKey = key
        defaults.set(key, forKey: metalWatchDismissedDefaultsKey)
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        let bundleVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)
            .flatMap { $0.isEmpty ? nil : $0 } ?? "dev"
        self.buildMeta = BuildMeta(appVersion: bundleVersion, gitShortSHA: nil, gitDirty: false)
        self.installState = InstallState.probe(root: root)
        do {
            profile = try LaunchProfile(path: ProcessInfo.processInfo.environment["HAYT_LAUNCHER_PRESET"])
        } catch {
            FileHandle.standardError.write(Data("Cannot open launcher preset. Check its path and settings.\n".utf8))
            exit(EXIT_FAILURE)
        }
        settings = profile.restore(defaults.data(forKey: profile.key))
        let storedPeak = defaults.double(forKey: "lastSessionPeakRAMGB")
        lastSessionPeakRAMGB = storedPeak > 0 ? storedPeak : nil
        metalWatchSubmittedKey = defaults.string(forKey: profile.isolated ? "\(profile.key).metalWatchSubmittedKey" : "metalWatchSubmittedKey") ?? ""
        metalWatchDismissedKey = defaults.string(forKey: profile.isolated ? "\(profile.key).metalWatchDismissedKey" : "metalWatchDismissedKey") ?? ""
        dismissedPastLogPaths = defaults.stringArray(forKey: "hayt.dismissedPastLogPaths") ?? []
        acknowledgedShaderHashes = defaults.stringArray(forKey: profile.isolated ? "\(profile.key).acknowledgedShaderHashes" : "hayt.acknowledgedShaderHashes") ?? []
        experimentCardDismissed = defaults.bool(forKey: experimentCardDismissedDefaultsKey)
        preparedAllPipelinesFingerprints = defaults.stringArray(forKey: preparedAllPipelinesDefaultsKey) ?? []
        preparePipelinesHintDismissed = defaults.bool(forKey: preparePipelinesDismissedDefaultsKey)
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let detected = BuildMeta.detect(root: root)
            DispatchQueue.main.async {
                guard let self, self.buildMeta != detected else { return }
                self.buildMeta = detected
            }
        }
        // Bring the Wine prefixes' saves and controls into the saves folder before the Controls page reads them.
        if savesShared { SavesFolder.run(root: root, ["prepare"], environment: launchEnvironment) }
        savesFolder = SavesFolder.current(environment: launchEnvironment)
        refreshEffectiveConfig(immediate: true)
        refreshWorkarounds()
        refreshPastSessions()
        refreshPgoStatus()
        installSigtermHandler()
    }

    private func installSigtermHandler() {
        signal(SIGTERM, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        source.setEventHandler { [weak self] in
            self?.cleanUp()
            Darwin.exit(0)
        }
        source.resume()
        sigtermSource = source
    }

    struct PendingSaveImport: Identifiable {
        let id = UUID()
        let url: URL
        let preview: String
    }

    @Published var savesFolder = SavesFolder.current()
    @Published var savesNotice: String?
    @Published var pendingSaveImport: PendingSaveImport?
    private var launchEnvironment: [String: String] {
        var env = Settings.baseEnvironment
        for (k, v) in settings.extra { env[k] = v }
        return env
    }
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
        if activeTranslator == "mast" {
            return [
                ("Hayt source folder", installState.hasSource),
                ("Hayt runtime CLI", installState.hasCli),
                ("Mast Framework", installState.mastInstalled),
                ("Compatible Mast version (\(Settings.recommendedMastVersion)+)", installState.mastExternalBridgesOK),
                ("Hayt Metal graphics support", installState.mastBridgesInstalled),
            ]
        }
        return [
            ("Hayt source folder", installState.hasSource),
            ("Hayt host CLI", installState.hasCli),
            ("Native ARM64 Wine", installState.arm64Installed),
            ("ARM64 Metal bridge", installState.hasArm64MetalSo),
        ]
    }

    var mastInstalled: Bool { installState.mastInstalled }
    var mastExternalBridgesOK: Bool { installState.mastExternalBridgesOK }
    var mastBridgesInstalled: Bool { installState.mastBridgesInstalled }
    var mastInstalledVersion: String? { installState.mastInstalledVersion }
    var mastNeedsUpgrade: Bool { installState.mastNeedsUpgrade }
    var mastUpgradeBlocksPlay: Bool { activeTranslator == "mast" && installState.mastNeedsUpgrade }
    var mastReady: Bool { installState.mastReady && !installState.mastNeedsUpgrade }
    var arm64Installed: Bool { installState.arm64Installed }
    var arm64CrossArch: Bool { installState.arm64CrossArch }
    var arm64LegacyLoader: Bool { installState.arm64LegacyLoader }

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
        if running, settingUp {
            setupProgress = SetupProgress.parse(kind: setupKind ?? .mast, output: output)
        }
        if running, !settingUp, let sampler = telemetrySampler, let pid = task?.processIdentifier {
            sampler.sample(rootPid: pid)
            updateLiveBenchmark(sampler: sampler)
        }
        if running, !settingUp {
            let parsed = LaunchPhase.parse(output: output, hasFrameTelemetry: liveBenchmark?.latestFPS != nil)
            if launchPhase != .inGame && parsed != launchPhase {
                launchPhase = parsed
            }
            if launchPhase.isPreparing {
                let now = Date()
                let totalElapsed = Int(now.timeIntervalSince(launchStartedAt ?? now))
                if totalElapsed >= 2 {
                    if totalElapsed >= 60 {
                        launchElapsedText = String(format: "%d:%02d", totalElapsed / 60, totalElapsed % 60)
                    } else {
                        launchElapsedText = "\(totalElapsed)s"
                    }
                } else {
                    launchElapsedText = ""
                }
                status = launchPhase.title
            } else {
                launchElapsedText = ""
                status = benchmarkModeActive
                    ? "Benchmarking (FG Off)"
                    : (snapArmed ? "Game running · Visual Snap armed" : "Game running")
            }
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
        sigtermSource?.cancel()
        sigtermSource = nil
        flushSettingsSave()
        cancelBackgroundPrewarm()
        if isPgoBuilding {
            cancelPgoTask()
        }
        memoryRefreshTimer?.invalidate()
        memoryRefreshTimer = nil
        if temporary, !running, let log { try? fm.removeItem(at: log) }
    }

    private func currentPrewarmFingerprint() -> String {
        let shaderKey = (effectiveConfig?.shader_hash).flatMap { $0.isEmpty ? nil : $0 } ?? settings.selectedProfile
        let cacheDir = settings.extra["HAYT_CACHE_DIR"] ?? ""
        return "\(settings.exe)|\(activeTranslator)|\(cacheDir)|\(settings.prewarmDisabled)|\(isMemoryHardBlocked)|\(mastUpgradeBlocksPlay)|\(fsrUpdateBlocksPlay)|\(shaderKey)"
    }

    func evaluatePrewarmIfNeeded() {
        let fingerprint = currentPrewarmFingerprint()
        if needsSetup || mastUpgradeBlocksPlay || fsrUpdateBlocksPlay || settings.exe.isEmpty || settings.problem(root: root) != nil || settings.prewarmDisabled || isMemoryHardBlocked {
            prewarmCancelTimer?.invalidate()
            prewarmCancelTimer = nil
            cancelBackgroundPrewarm()
            prewarmState = .idle
            lastPrewarmFingerprint = fingerprint
            return
        }
        if running { return }
        if let task = prewarmTask, task.isRunning, let activeFP = activePrewarmFingerprint {
            if fingerprint == activeFP {
                prewarmCancelTimer?.invalidate()
                prewarmCancelTimer = nil
                lastPrewarmFingerprint = fingerprint
                return
            }
            lastPrewarmFingerprint = fingerprint
            prewarmCancelTimer?.invalidate()
            prewarmCancelTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: false) { [weak self] _ in
                Task { @MainActor in
                    guard let self, self.prewarmCancelTimer != nil else { return }
                    self.prewarmCancelTimer = nil
                    guard !self.running else { return }
                    if self.currentPrewarmFingerprint() != self.activePrewarmFingerprint {
                        self.cancelBackgroundPrewarm()
                        self.lastPrewarmFingerprint = nil
                        self.evaluatePrewarmIfNeeded()
                    }
                }
            }
            return
        }
        prewarmCancelTimer?.invalidate()
        prewarmCancelTimer = nil
        if fingerprint == lastPrewarmFingerprint && prewarmState != .idle { return }
        lastPrewarmFingerprint = fingerprint
        cancelBackgroundPrewarm()
        prewarmGeneration += 1
        let gen = prewarmGeneration
        if prewarmState == .idle {
            prewarmState = .checking
        }
        let profileName = settings.selectedProfile
        let overrides = settings.launchEnvironment(fsrInstalled: fsrInstalled)
        let hostOverride = "runtime=\(activeTranslator)"
        let exePath = settings.exe
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = RunConfigBridge.checkPrewarm(
                root: root,
                profile: profileName,
                overrides: overrides,
                hostOverride: hostOverride,
                exe: exePath
            )
            DispatchQueue.main.async {
                guard let self, self.prewarmGeneration == gen, !self.running else { return }
                self.prewarmHasEarlyPipelines = result?.has_early_pipelines ?? false
                if result?.warm == true {
                    self.prewarmState = .warm
                } else {
                    self.clearPreparedAllPipelines(fingerprint: fingerprint)
                    self.scheduleAutoPrewarm(gen: gen, seconds: 5)
                }
            }
        }
    }

    private func scheduleAutoPrewarm(gen: Int, seconds: Int) {
        prewarmTimer?.invalidate()
        prewarmState = .coldPending(secondsRemaining: seconds)
        var remaining = seconds
        prewarmTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] timer in
            Task { @MainActor in
                guard let self, self.prewarmGeneration == gen, !self.running else {
                    timer.invalidate()
                    return
                }
                remaining -= 1
                if remaining <= 0 {
                    timer.invalidate()
                    self.prewarmTimer = nil
                    self.startBackgroundPrewarm(fullSpeed: false)
                } else {
                    self.prewarmState = .coldPending(secondsRemaining: remaining)
                }
            }
        }
    }

    func startBackgroundPrewarm(fullSpeed: Bool, mode: String = "auto") {
        let isManual = mode != "auto"
        prewarmTimer?.invalidate()
        prewarmTimer = nil
        prewarmCancelTimer?.invalidate()
        prewarmCancelTimer = nil
        if needsSetup || running || settings.exe.isEmpty { return }
        if isManual {
            if let issue = settings.problem(root: root) {
                error = issue
                return
            }
            cancelBackgroundPrewarm()
        } else {
            if settings.prewarmDisabled { return }
            if let existing = prewarmTask, existing.isRunning { return }
        }
        prewarmGeneration += 1
        let gen = prewarmGeneration
        let startedFP = currentPrewarmFingerprint()
        prewarmLogTail = ""
        prewarmLineBuffer = ""
        prewarmMode = mode
        switch mode {
        case "pipelines": prewarmModeLabel = "All pipelines"
        case "recent": prewarmModeLabel = "Recent pipelines"
        default: prewarmModeLabel = "Shaders & Metal IR"
        }
        prewarmState = .warming(nil)
        let jobs: Int? = fullSpeed ? nil : max(2, ProcessInfo.processInfo.activeProcessorCount - 2)
        let p = settings.prewarmProcess(root: root, mode: mode, backgroundJobs: jobs)
        let errPipe = Pipe()
        p.standardOutput = FileHandle.nullDevice
        p.standardError = errPipe
        p.standardInput = FileHandle.nullDevice
        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            let chunk = String(decoding: data, as: UTF8.self)
            DispatchQueue.main.async {
                guard let self, self.prewarmGeneration == gen else { return }
                self.consumePrewarmChunk(chunk)
            }
        }
        p.terminationHandler = { [weak self] proc in
            errPipe.fileHandleForReading.readabilityHandler = nil
            DispatchQueue.main.async {
                guard let self, self.prewarmGeneration == gen else { return }
                let finishedFP = self.activePrewarmFingerprint
                self.prewarmTask = nil
                self.activePrewarmFingerprint = nil
                self.prewarmCancelTimer?.invalidate()
                self.prewarmCancelTimer = nil
                if proc.terminationStatus == 0 {
                    if let finishedFP, finishedFP != self.currentPrewarmFingerprint() {
                        self.prepareAllPipelinesAfterPrewarm = false
                        self.lastPrewarmFingerprint = nil
                        self.evaluatePrewarmIfNeeded()
                        return
                    }
                    if self.prewarmMode == "pipelines" {
                        self.prepareAllPipelinesAfterPrewarm = false
                        self.recordPreparedAllPipelines(fingerprint: finishedFP ?? self.currentPrewarmFingerprint())
                    } else if self.prepareAllPipelinesAfterPrewarm {
                        let shouldLaunch = self.launchAfterPrewarm
                        self.prepareAllPipelinesAfterPrewarm = false
                        self.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                        self.launchAfterPrewarm = shouldLaunch
                        return
                    }
                    self.prewarmState = .warm
                    if self.launchAfterPrewarm {
                        self.launchAfterPrewarm = false
                        self.start()
                    }
                } else if proc.terminationReason == .exit {
                    self.prepareAllPipelinesAfterPrewarm = false
                    self.launchAfterPrewarm = false
                    let tail = self.prewarmLogTail.trimmingCharacters(in: .whitespacesAndNewlines)
                    let msg = tail.isEmpty
                        ? "Shader preparation failed (exit \(proc.terminationStatus))."
                        : "Shader preparation failed (exit \(proc.terminationStatus)). \(String(tail.suffix(180)))"
                    self.prewarmState = .failed(msg)
                }
            }
        }
        do {
            try p.run()
            prewarmTask = p
            activePrewarmFingerprint = startedFP
        } catch {
            prepareAllPipelinesAfterPrewarm = false
            launchAfterPrewarm = false
            activePrewarmFingerprint = nil
            prewarmState = .failed("Could not start shader prep: \(error.localizedDescription)")
        }
    }

    /// Starts the quiet preparation when nothing else is to do, and stops it when something is.
    private func updateRestPreparation() {
        let volume = try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        guard RestPreparation.shouldRun(
            ready: prewarmState == .warm,
            running: running || settingUp,
            blocked: needsSetup || mastUpgradeBlocksPlay || fsrUpdateBlocksPlay || isMemoryHardBlocked || settings.exe.isEmpty,
            prewarmDisabled: settings.prewarmDisabled,
            alreadyPrepared: hasPreparedAllPipelinesForCurrentConfig,
            lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled,
            freeBytes: volume?.volumeAvailableCapacityForImportantUsage
        ) else {
            stopRestPreparation()
            return
        }
        guard restTask == nil else { return }
        let fingerprint = currentPrewarmFingerprint()
        let p = settings.prewarmProcess(root: root, mode: "pipelines", backgroundJobs: RestPreparation.jobs(cores: ProcessInfo.processInfo.activeProcessorCount))
        p.qualityOfService = .utility
        let output = Pipe()
        p.standardOutput = FileHandle.nullDevice
        p.standardError = output
        p.standardInput = FileHandle.nullDevice
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            let lines = String(decoding: data, as: UTF8.self).split(separator: "\n")
            guard let progress = lines.compactMap({ PrewarmProgress.parse(line: String($0)) }).last else { return }
            DispatchQueue.main.async {
                guard let self, self.restTask === p else { return }
                self.restProgress = progress
            }
        }
        p.terminationHandler = { [weak self] proc in
            output.fileHandleForReading.readabilityHandler = nil
            DispatchQueue.main.async {
                guard let self, self.restTask === proc else { return }
                self.restTask = nil
                self.restRunning = false
                self.restProgress = nil
                // A failure is not shown: the title runs without, and the next start of the launcher tries again.
                if proc.terminationReason == .exit, proc.terminationStatus == 0 {
                    self.recordPreparedAllPipelines(fingerprint: fingerprint)
                }
            }
        }
        do {
            try p.run()
            restTask = p
            restRunning = true
        } catch {
            restTask = nil
        }
    }

    private func stopRestPreparation() {
        guard let p = restTask else { return }
        restTask = nil
        restRunning = false
        restProgress = nil
        if p.isRunning {
            Self.terminateProcessTree(rootPid: p.processIdentifier)
        }
    }

    private func consumePrewarmChunk(_ chunk: String) {
        prewarmLogTail = String((prewarmLogTail + chunk).suffix(600))
        prewarmLineBuffer += chunk
        let parts = prewarmLineBuffer.components(separatedBy: "\n")
        if let last = parts.last {
            prewarmLineBuffer = last
        }
        for line in parts.dropLast() {
            if let prog = PrewarmProgress.parse(line: line) {
                prewarmState = .warming(prog)
            }
        }
    }

    func armLaunchAfterPrewarm() {
        if prewarmCancelTimer != nil {
            prewarmCancelTimer?.invalidate()
            prewarmCancelTimer = nil
            cancelBackgroundPrewarm()
            launchAfterPrewarm = true
            startBackgroundPrewarm(fullSpeed: true)
            return
        }
        launchAfterPrewarm = true
        switch prewarmState {
        case .coldPending, .failed, .checking:
            startBackgroundPrewarm(fullSpeed: true)
        case .warm:
            launchAfterPrewarm = false
            start()
        case .idle, .warming:
            break
        }
    }

    func cancelLaunchAfterPrewarm() {
        launchAfterPrewarm = false
    }

    nonisolated private static func childPIDs(of parentPid: Int32) -> [Int32] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        p.arguments = ["-P", String(parentPid)]
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            let data = out.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return String(decoding: data, as: UTF8.self)
                .split(whereSeparator: \.isNewline)
                .compactMap { Int32($0.trimmingCharacters(in: .whitespaces)) }
        } catch {
            return []
        }
    }

    nonisolated private static func terminateProcessTree(rootPid: Int32) {
        for child in childPIDs(of: rootPid) {
            terminateProcessTree(rootPid: child)
        }
        _ = Darwin.kill(rootPid, SIGTERM)
    }

    /// Cancel an in-progress pre-launch build or shader prep cleanly (terminating the full child tree).
    func cancelPreparingLaunch() {
        guard running, !settingUp, launchPhase.isPreparing, let p = task else { return }
        launchCancelledByUser = true
        status = "Cancelling…"
        let rootPid = p.processIdentifier
        DispatchQueue.global(qos: .userInitiated).async {
            Self.terminateProcessTree(rootPid: rootPid)
            if p.isRunning {
                p.terminate()
            }
        }
    }

    func cancelBackgroundPrewarm(resetToIdle: Bool = false) {
        stopRestPreparation()
        prewarmTimer?.invalidate()
        prewarmTimer = nil
        prewarmCancelTimer?.invalidate()
        prewarmCancelTimer = nil
        activePrewarmFingerprint = nil
        prewarmGeneration += 1
        launchAfterPrewarm = false
        prepareAllPipelinesAfterPrewarm = false
        if resetToIdle {
            prewarmState = .idle
        }
        if let p = prewarmTask {
            prewarmTask = nil
            if p.isRunning {
                Self.terminateProcessTree(rootPid: p.processIdentifier)
                if p.isRunning {
                    p.terminate()
                }
            }
        }
    }

    func refreshPgoStatus() {
        guard !isPgoBuilding else { return }
        let targetRoot = root
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let next = Settings.probePgoStatus(root: targetRoot)
            DispatchQueue.main.async {
                guard let self, !self.isPgoBuilding else { return }
                self.pgoState = next
            }
        }
    }

    func startPgoTrain() {
        runPgoAction("train", initialState: .buildingTrain(label: "Checking developer tools", fraction: 0.03))
    }

    func startPgoFinish() {
        runPgoAction("finish", initialState: .buildingOptimized(label: "Combining recorded session data", fraction: 0.05))
    }

    func startPgoRevert() {
        runPgoAction("revert", initialState: .reverting(label: "Rebuilding standard runtime", fraction: 0.05))
    }

    func cancelPgoTask() {
        pgoCancelTimer?.invalidate()
        pgoCancelTimer = nil
        pgoGeneration += 1
        if let p = pgoTask {
            pgoTask = nil
            if p.isRunning {
                let rootPid = p.processIdentifier
                DispatchQueue.global(qos: .userInitiated).async {
                    Self.terminateProcessTree(rootPid: rootPid)
                    if p.isRunning {
                        p.terminate()
                    }
                    Thread.sleep(forTimeInterval: 0.4)
                    if p.isRunning {
                        _ = Darwin.kill(rootPid, SIGKILL)
                    }
                }
            }
        }
        pgoState = .idle
        refreshPgoStatus()
    }

    private func runPgoAction(_ action: String, initialState: PgoTuningState) {
        guard !running && !settingUp && !isPgoBuilding else { return }
        cancelBackgroundPrewarm()
        pgoGeneration += 1
        let gen = pgoGeneration
        pgoLineBuffer = ""
        pgoLogTail = ""
        pgoState = initialState
        let p = Settings.pgoProcess(root: root, action: action)
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        p.standardInput = FileHandle.nullDevice
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            let chunk = String(decoding: data, as: UTF8.self)
            DispatchQueue.main.async {
                guard let self, self.pgoGeneration == gen else { return }
                self.consumePgoChunk(chunk, action: action)
            }
        }
        p.terminationHandler = { [weak self] proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            DispatchQueue.main.async {
                guard let self, self.pgoGeneration == gen else { return }
                self.pgoTask = nil
                self.pgoCancelTimer?.invalidate()
                self.pgoCancelTimer = nil
                if !self.pgoLineBuffer.isEmpty {
                    self.consumePgoLine(self.pgoLineBuffer, action: action)
                    self.pgoLineBuffer = ""
                }
                if proc.terminationStatus == 0 {
                    self.pgoState = .idle
                    self.refreshInstallState(invalidateCache: true)
                    self.refreshPgoStatus()
                } else {
                    let msg = self.lastMeaningfulPgoLine() ?? "Engine tuning failed (exit \(proc.terminationStatus))."
                    self.pgoState = .failed(message: msg, canRevert: action != "revert")
                }
            }
        }
        do {
            try p.run()
            pgoTask = p
        } catch {
            pgoState = .failed(message: error.localizedDescription, canRevert: false)
        }
    }

    private func consumePgoChunk(_ chunk: String, action: String) {
        pgoLogTail.append(chunk)
        if pgoLogTail.count > 4000 {
            pgoLogTail = String(pgoLogTail.suffix(4000))
        }
        pgoLineBuffer.append(chunk)
        while let range = pgoLineBuffer.rangeOfCharacter(from: .newlines) {
            let line = String(pgoLineBuffer[..<range.lowerBound])
            pgoLineBuffer.removeSubrange(..<range.upperBound)
            consumePgoLine(line, action: action)
        }
    }

    private func consumePgoLine(_ line: String, action: String) {
        guard let prog = PgoProgressLine.parse(line) else { return }
        switch action {
        case "train":
            pgoState = .buildingTrain(label: prog.label, fraction: prog.fraction)
        case "finish":
            pgoState = .buildingOptimized(label: prog.label, fraction: prog.fraction)
        case "revert":
            pgoState = .reverting(label: prog.label, fraction: prog.fraction)
        default:
            break
        }
    }

    private func lastMeaningfulPgoLine() -> String? {
        for raw in pgoLogTail.split(whereSeparator: \.isNewline).reversed() {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix("HAYT_PGO_PROGRESS ") { continue }
            return line
        }
        return nil
    }

    func start(prepareRecent: Bool = false, prewarmMode: String? = nil, benchmarkMode: Bool = false) {
        guard !running && !isPgoBuilding else { return }
        if let issue = settings.problem(root: root) { error = issue; return }
        if needsSetup { error = "Missing components. See System for setup instructions."; return }
        if mastUpgradeBlocksPlay {
            error = "Mast \(Settings.recommendedMastVersion) or newer is required. Upgrade Mast before playing."
            return
        }
        if fsrUpdateBlocksPlay {
            error = "FSR 4 v5.3 update required. Reinstall FSR 4 in System, or switch Graphics → Upscaler to MetalFX temporal."
            return
        }
        if !prepareRecent && prewarmMode == nil && isMemoryHardBlocked {
            error = "This configuration exceeds your Mac’s GPU memory limit. Switch to a lower-memory profile, or enable Allow launches over memory limit in Advanced."
            return
        }
        let isGameplay = prewarmMode == nil && !prepareRecent
        run(settings.process(root: root, prepareRecent: prepareRecent, prewarmMode: prewarmMode, benchmarkMode: benchmarkMode),
            setup: false,
            benchmarkMode: benchmarkMode && isGameplay,
            isGameplaySession: isGameplay)
    }

    func startBenchmark() {
        start(benchmarkMode: true)
    }

    func startBaselineComparison() {
        guard !running && !isPgoBuilding else { return }
        if let issue = settings.problem(root: root) { error = issue; return }
        if needsSetup { error = "Missing components. See System for setup instructions."; return }
        if mastUpgradeBlocksPlay {
            error = "Mast \(Settings.recommendedMastVersion) or newer is required. Upgrade Mast before playing."
            return
        }
        if fsrUpdateBlocksPlay {
            error = "FSR 4 v5.3 update required. Reinstall FSR 4 in System, or switch Graphics → Upscaler to MetalFX temporal."
            return
        }
        if isMemoryHardBlocked {
            error = "This configuration exceeds your Mac’s GPU memory limit. Switch to a lower-memory profile, or enable Allow launches over memory limit in Advanced."
            return
        }
        pendingExperimentReport = readyBenchmarkReport.flatMap { $0.hasActiveExperiments ? $0 : nil }
        baselineComparisonActive = true
        run(settings.process(root: root, bypassExperiments: true),
            setup: false,
            benchmarkMode: false,
            isGameplaySession: true)
    }

    func startTroubleshoot(options: TroubleshootLaunchOptions, candidate: TroubleshootCandidateDTO? = nil) {
        guard !running && !isPgoBuilding else { return }
        if let issue = settings.problem(root: root) { error = issue; return }
        if needsSetup { error = "Missing components. See System for setup instructions."; return }
        let switchingAwayFromMast = options.runtimeOverride != nil && options.runtimeOverride != "mast"
        if mastUpgradeBlocksPlay && !switchingAwayFromMast {
            error = "Mast \(Settings.recommendedMastVersion) or newer is required. Upgrade Mast before playing."
            return
        }
        if fsrUpdateBlocksPlay {
            error = "FSR 4 v5.3 update required. Reinstall FSR 4 in System, or switch Graphics → Upscaler to MetalFX temporal."
            return
        }
        if candidate?.id == "disable-active-experiments" {
            settings.disableAllExperiments()
        } else if candidate?.id == "disable-mesh-pull" {
            settings.setMeshPullTestEnabled(false)
        }
        if isMemoryHardBlocked && options.profileOverride != "16gb-safe" && options.extraOverrides["HAYT_RAYS"] != "0" {
            error = "This configuration exceeds your Mac’s GPU memory limit. Switch to a lower-memory profile, or enable Allow launches over memory limit in Advanced."
            return
        }
        snapArmed = options.armSnap
        lastSnapStatus = nil
        lastTroubleshootCandidate = candidate
        run(
            settings.process(root: root, troubleshoot: options),
            setup: false,
            benchmarkMode: false,
            isGameplaySession: true
        )
    }

    func setup() {
        guard !running && !isPgoBuilding else { return }
        let kind: SetupKind = activeTranslator == "mast" ? .mast : .arm64
        run(Settings.setupProcess(root: root, dmg: dmg), setup: true, setupKind: kind)
    }

    /// Automatic Mast Framework + bridge + runtime installer (Play / System page).
    func installMast() {
        guard !running && !isPgoBuilding else { return }
        run(Settings.mastSetupProcess(root: root), setup: true, setupKind: .mast)
    }

    /// Fast stock Mast.app upgrade (`--upgrade-mast-only`) for existing users on Mast < 1.0.40.
    func upgradeMast() {
        guard !running && !isPgoBuilding else { return }
        run(Settings.mastUpgradeProcess(root: root), setup: true, setupKind: .mast)
    }

    var fsrInstalled: Bool { installState.fsrInstalled }
    var fsrNeedsUpdate: Bool { installState.fsrNeedsUpdate }
    var fsrUpdateBlocksPlay: Bool { settings.wantsFSR4 && fsrNeedsUpdate }
    var fsrReducedGrid: Bool { installState.fsrReducedGrid }
    var redstoneInstalled: Bool { installState.redstoneInstalled }
    var inApplications: Bool { installState.inApplications }

    func addToApplications() {
        let targetRoot = root
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let problem = Settings.installApplicationsLink(root: targetRoot)
            DispatchQueue.main.async {
                guard let self else { return }
                if let problem { self.error = problem }
                self.refreshInstallState(invalidateCache: true)
            }
        }
    }

    func locateHaytFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Select Hayt Folder"
        panel.message = "Choose the extracted Hayt folder containing setup.sh."
        guard panel.runModal() == .OK, let url = panel.url?.resolvingSymlinksInPath() else { return }
        guard Settings.saveRootPath(url) else {
            error = "That folder doesn’t contain setup.sh and .hayt-root. Choose the extracted Hayt folder."
            return
        }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration) { [weak self] _, openError in
            DispatchQueue.main.async {
                if let openError {
                    self?.error = "Saved Hayt folder. Quit and reopen Hayt.app to finish (\(openError.localizedDescription))."
                } else {
                    NSApp.terminate(nil)
                }
            }
        }
    }

    /// The optional FSR 4 upscaler, from the System page. Its log is kept in bench-logs like setup's.
    func installFSR() {
        guard !running && !isPgoBuilding else { return }
        run(Settings.fsrProcess(root: root), setup: true, setupKind: .fsr)
    }

    /// The optional AMD Redstone ML frame generation installer, from the System page.
    func installRedstone() {
        guard !running && !isPgoBuilding else { return }
        run(Settings.redstoneProcess(root: root), setup: true, setupKind: .redstone)
    }

    /// The optional Native ARM64 Wine runtime, from the System page. Its log is kept in bench-logs like setup's.
    func installARM64() {
        guard !running && !isPgoBuilding else { return }
        run(Settings.arm64SetupProcess(root: root, dmg: arm64Dmg ?? dmg, signedLoader: arm64Loader, profile: arm64Profile), setup: true, setupKind: .arm64)
    }

    private func run(_ p: Process, setup: Bool, setupKind: SetupKind? = nil, benchmarkMode: Bool = false, isGameplaySession: Bool = false) {
        cancelBackgroundPrewarm()
        cleanUp()
        if isGameplaySession && pgoState == .recording {
            try? fm.createDirectory(atPath: "/tmp/hayt-pgo/bridge", withIntermediateDirectories: true)
            try? fm.createDirectory(atPath: "/tmp/hayt-pgo/native", withIntermediateDirectories: true)
        }
        do {
            temporary = !setup && !settings.keepLog
            let dir = temporary ? fm.temporaryDirectory : logs
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let file = dir.appendingPathComponent("hayt-\(UUID().uuidString).log")
            try Data().write(to: file, options: .withoutOverwriting)
            log = file
            if setup {
                let kind = setupKind ?? (activeTranslator == "mast" ? .mast : .arm64)
                self.setupKind = kind
                self.setupProgress = SetupProgress.parse(kind: kind, output: "")
                self.setupJustCompleted = false
            } else {
                self.setupKind = nil
                self.setupProgress = nil
            }
            if isGameplaySession {
                benchmarkReport = nil
                matchedBaseline = nil
                benchmarkReportDismissed = false
                currentSessionExperimentReported = false
                currentSessionExperimentFeedback = nil
                currentSessionMetalWatchSubmitted = false
                lastDiagnosis = nil
                lastSessionExitCode = nil
                diagnosisDismissed = false
                lastSnapStatus = nil
            } else {
                snapArmed = false
            }
            let wasSnapArmed = isGameplaySession && snapArmed
            let wasBaselineComparison = isGameplaySession && baselineComparisonActive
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
                    let wasCancelled = self.launchCancelledByUser
                    self.launchCancelledByUser = false
                    self.baselineComparisonActive = false
                    if !wasCancelled, isGameplaySession, let sampler = self.telemetrySampler, let logURL = self.log {
                        self.acknowledgeFirstRunShaderNote()
                        let finalSnapshot = sampler.finish(rootPid: nil)
                        if finalSnapshot.peakProcessTreeBytes > 0 {
                            let peakGB = Double(finalSnapshot.peakProcessTreeBytes) / 1_073_741_824.0
                            self.lastSessionPeakRAMGB = peakGB
                            self.defaults.set(peakGB, forKey: "lastSessionPeakRAMGB")
                        }
                        let fullLog = (try? String(contentsOf: logURL, encoding: .utf8)) ?? self.output
                        let detectedBuild = BuildMeta.detect(root: root)
                        self.buildMeta = detectedBuild
                        let parsed = BenchmarkReport.parse(
                            logText: fullLog,
                            telemetry: finalSnapshot,
                            hardware: BenchmarkHardware.current(),
                            build: detectedBuild,
                            benchmarkModeLaunch: self.benchmarkModeActive,
                            launchedExperiments: wasBaselineComparison ? [] : self.settings.activeExperimentTags
                        )
                        if case .ready(let report) = parsed {
                            SessionHistoryStore.record(
                                report: report,
                                source: .launcherHistory,
                                sourcePath: self.temporary ? nil : logURL.path
                            )
                            self.refreshPastSessions()
                            if !report.hasActiveExperiments {
                                let priorBaseline = BaselineStore.matching(for: report)
                                let saved = BaselineStore.record(report)
                                if let expReport = self.pendingExperimentReport,
                                   let snap = saved ?? BaselineStore.matching(for: expReport),
                                   snap.matchKey == expReport.baselineMatchKey {
                                    self.benchmarkReport = .ready(expReport)
                                    self.matchedBaseline = snap
                                } else {
                                    self.benchmarkReport = parsed
                                    self.matchedBaseline = priorBaseline
                                }
                                self.pendingExperimentReport = nil
                            } else {
                                self.benchmarkReport = parsed
                                self.matchedBaseline = BaselineStore.matching(for: report)
                                self.pendingExperimentReport = nil
                            }
                        } else {
                            self.benchmarkReport = parsed
                            self.matchedBaseline = nil
                            self.pendingExperimentReport = nil
                        }
                        self.benchmarkReportDismissed = false
                        let diagProfile = self.settings.selectedProfile
                        let diagOverrides = self.settings.launchEnvironment(fsrInstalled: self.fsrInstalled)
                        let exitCode = Int(proc.terminationStatus)
                        self.lastSessionExitCode = exitCode
                        DispatchQueue.global(qos: .utility).async { [weak self] in
                            let diag = TroubleshootBridge.diagnose(
                                root: root,
                                logPath: logURL,
                                profile: diagProfile,
                                overrides: diagOverrides,
                                includeSnaps: wasSnapArmed,
                                exitCode: exitCode
                            )
                            DispatchQueue.main.async {
                                guard let self else { return }
                                self.lastDiagnosis = diag
                                self.diagnosisDismissed = false
                            }
                        }
                    }
                    self.snapArmed = false
                    self.launchPhase = .starting
                    self.launchElapsedText = ""
                    self.launchStartedAt = nil
                    self.telemetrySampler = nil
                    self.benchmarkModeActive = false
                    self.liveBenchmark = nil
                    self.running = false
                    self.task = nil
                    self.settingUp = false
                    self.setupKind = nil
                    self.setupProgress = nil
                    self.refreshWorkarounds()
                    self.refreshPgoStatus()
                    self.refreshInstallState(invalidateCache: true) { [weak self] in
                        guard let self else { return }
                        if setup && proc.terminationStatus == 0 {
                            self.setupJustCompleted = !self.needsSetup
                            self.refreshEffectiveConfig(immediate: true)
                        } else {
                            self.lastPrewarmFingerprint = nil
                            self.evaluatePrewarmIfNeeded()
                        }
                    }
                    self.status = wasCancelled
                        ? "Launch cancelled"
                        : (proc.terminationStatus == 0 ? (setup ? "Setup complete" : "Session ended") : "Exit code \(proc.terminationStatus)")
                    if !wasCancelled && proc.terminationStatus != 0 {
                        self.error = "Hayt stopped. See Session for details.\n\n" + String(self.output.suffix(450))
                    }
                    self.syncMemoryRefreshTimer()
                }
            }
            try p.run()
            task = p
            output = ""
            launchCancelledByUser = false
            launchPhase = .starting
            launchElapsedText = ""
            launchStartedAt = setup ? nil : Date()
            running = true
            settingUp = setup
            syncMemoryRefreshTimer()
            status = setup ? "Setting up" : (benchmarkMode ? "Starting benchmark…" : LaunchPhase.starting.title)
            if isGameplaySession {
                let sampler = LiveTelemetrySampler()
                sampler.start(rootPid: p.processIdentifier)
                telemetrySampler = sampler
                updateLiveBenchmark(sampler: sampler)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
                self?.refresh()
            }
            timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.refresh() }
            }
        } catch { self.error = error.localizedDescription }
    }
}
