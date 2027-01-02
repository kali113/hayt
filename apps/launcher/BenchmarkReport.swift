import Darwin
import Foundation
import IOKit
import IOKit.ps

@_silgen_name("proc_listchildpids")
private func hayt_proc_listchildpids(_ ppid: Int32, _ buffer: UnsafeMutableRawPointer?, _ buffersize: Int32) -> Int32

@_silgen_name("proc_pid_rusage")
private func hayt_proc_pid_rusage(_ pid: Int32, _ flavor: Int32, _ buffer: UnsafeMutableRawPointer) -> Int32

// MARK: - Hardware & Build Metadata

struct BenchmarkHardware: Codable, Equatable {
    var model: String
    var chip: String
    var gpuCores: Int?
    var ramGB: Int
    var macOSVersion: String
    var macOSBuild: String
    var powerSource: String

    var shortChip: String {
        chip.replacingOccurrences(of: "Apple ", with: "")
    }

    var oneLine: String {
        var parts = [
            "Model: \(model.isEmpty ? "Unknown" : model)",
            "Chip: \(chip.isEmpty ? "Unknown" : chip)",
        ]
        if let gpuCores {
            parts.append("GPU: \(gpuCores)c")
        }
        parts.append("RAM: \(ramGB) GB")
        if macOSBuild.isEmpty {
            parts.append("macOS: \(macOSVersion)")
        } else {
            parts.append("macOS: \(macOSVersion) (\(macOSBuild))")
        }
        return parts.joined(separator: " | ")
    }

    static func current() -> BenchmarkHardware {
        let model = sysctlString("hw.model")
        let chip = sysctlString("machdep.cpu.brand_string")
        let build = sysctlString("kern.osversion")
        let v = ProcessInfo.processInfo.operatingSystemVersion
        let version = v.patchVersion > 0
            ? "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
            : "\(v.majorVersion).\(v.minorVersion)"
        let ramGB = Int(ProcessInfo.processInfo.physicalMemory >> 30)
        return BenchmarkHardware(
            model: model,
            chip: chip,
            gpuCores: queryAGXGPUCores(),
            ramGB: ramGB,
            macOSVersion: version,
            macOSBuild: build,
            powerSource: currentPowerSource()
        )
    }

    private static func sysctlString(_ key: String) -> String {
        var size = 0
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, size > 0 else { return "" }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(key, &bytes, &size, nil, 0) == 0 else { return "" }
        return String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func queryAGXGPUCores() -> Int? {
        guard let matching = IOServiceMatching("AGXAccelerator") else { return nil }
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS else {
            return nil
        }
        defer { IOObjectRelease(iterator) }
        while true {
            let service = IOIteratorNext(iterator)
            if service == 0 { break }
            defer { IOObjectRelease(service) }
            if let prop = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() {
                if let num = prop as? NSNumber {
                    let count = num.intValue
                    if count > 0 { return count }
                }
            }
        }
        return nil
    }

    static func currentPowerSource() -> String {
        guard let blob = IOPSCopyPowerSourcesInfo()?.takeRetainedValue() else {
            return "AC power"
        }
        guard let source = IOPSGetProvidingPowerSourceType(blob)?.takeRetainedValue() as String? else {
            return "AC power"
        }
        return source == kIOPMBatteryPowerKey ? "Battery" : "AC power"
    }
}

struct BuildMeta: Codable, Equatable {
    var appVersion: String
    var gitShortSHA: String?
    var gitDirty: Bool

    var displayString: String {
        var text = "v\(appVersion)"
        if let sha = gitShortSHA, !sha.isEmpty {
            text += " (\(sha)\(gitDirty ? ", modified" : ""))"
        }
        return text
    }

    static func detect(root: URL) -> BuildMeta {
        let version = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)
            .flatMap { $0.isEmpty ? nil : $0 } ?? "dev"
        let gitPath = root.appendingPathComponent(".git").path
        guard FileManager.default.fileExists(atPath: gitPath) else {
            return BuildMeta(appVersion: version, gitShortSHA: nil, gitDirty: false)
        }
        let sha = runGit(root: root, args: ["rev-parse", "--short", "HEAD"])
            .flatMap { $0.isEmpty ? nil : $0 }
        let dirtyOutput = runGit(root: root, args: ["status", "--porcelain"]) ?? ""
        return BuildMeta(appVersion: version, gitShortSHA: sha, gitDirty: !dirtyOutput.isEmpty)
    }

    private static func runGit(root: URL, args: [String]) -> String? {
        let p = Process()
        let out = Pipe()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        p.arguments = ["-C", root.path] + args
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return nil }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { return nil }
        return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Live Process Tree & Host Telemetry

struct TelemetrySnapshot: Codable, Equatable {
    var startedAt: Date
    var endedAt: Date?
    var peakProcessTreeBytes: UInt64
    var initialSwapBytes: UInt64
    var peakSwapBytes: UInt64
    var peakThermalLevel: Int
    var powerSource: String
    var sampleCount: Int

    var swapDeltaBytes: UInt64 {
        peakSwapBytes > initialSwapBytes ? peakSwapBytes - initialSwapBytes : 0
    }

    var durationSeconds: TimeInterval {
        max(0, (endedAt ?? Date()).timeIntervalSince(startedAt))
    }

    static func thermalLabel(_ level: Int) -> String {
        switch level {
        case 0: "Nominal"
        case 1: "Fair"
        case 2: "Serious"
        case 3: "Critical"
        default: "Unknown"
        }
    }

    static func thermalLevel(from state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: 0
        case .fair: 1
        case .serious: 2
        case .critical: 3
        @unknown default: 0
        }
    }
}

struct LiveFrameSnapshot: Equatable {
    var fps: Double
    var gpuErrors: Int
}

struct LiveBenchmarkStatus: Equatable {
    var elapsedText: String
    var latestFPS: Double?
    var peakRAMGB: Double
    var thermalLevel: Int
    var thermalLabel: String
    var gpuErrors: Int
    var benchmarkMode: Bool
}

final class LiveTelemetrySampler {
    private(set) var snapshot: TelemetrySnapshot

    init() {
        let now = Date()
        let swap = Self.currentSwapUsedBytes()
        snapshot = TelemetrySnapshot(
            startedAt: now,
            endedAt: nil,
            peakProcessTreeBytes: 0,
            initialSwapBytes: swap,
            peakSwapBytes: swap,
            peakThermalLevel: TelemetrySnapshot.thermalLevel(from: ProcessInfo.processInfo.thermalState),
            powerSource: BenchmarkHardware.currentPowerSource(),
            sampleCount: 0
        )
    }

    func start(rootPid: Int32) {
        snapshot.startedAt = Date()
        let swap = Self.currentSwapUsedBytes()
        snapshot.initialSwapBytes = swap
        snapshot.peakSwapBytes = swap
        snapshot.peakThermalLevel = TelemetrySnapshot.thermalLevel(from: ProcessInfo.processInfo.thermalState)
        snapshot.powerSource = BenchmarkHardware.currentPowerSource()
        sample(rootPid: rootPid)
    }

    func sample(rootPid: Int32) {
        let treeBytes = Self.processTreeBytes(rootPid: rootPid)
        if treeBytes > snapshot.peakProcessTreeBytes {
            snapshot.peakProcessTreeBytes = treeBytes
        }
        let swap = Self.currentSwapUsedBytes()
        if swap > snapshot.peakSwapBytes {
            snapshot.peakSwapBytes = swap
        }
        let thermal = TelemetrySnapshot.thermalLevel(from: ProcessInfo.processInfo.thermalState)
        if thermal > snapshot.peakThermalLevel {
            snapshot.peakThermalLevel = thermal
        }
        snapshot.sampleCount += 1
    }

    func finish(rootPid: Int32?) -> TelemetrySnapshot {
        if let rootPid, rootPid > 0 {
            sample(rootPid: rootPid)
        }
        snapshot.endedAt = Date()
        return snapshot
    }

    static func processTreeBytes(rootPid: Int32) -> UInt64 {
        guard rootPid > 0 else { return 0 }
        let maxPids = 128
        var visited = Set<Int32>()
        var queue: [Int32] = [rootPid]
        visited.insert(rootPid)
        var total: UInt64 = 0
        var childBuf = [Int32](repeating: 0, count: 64)
        let bufBytes = Int32(childBuf.count * MemoryLayout<Int32>.stride)

        var idx = 0
        while idx < queue.count && visited.count <= maxPids {
            let pid = queue[idx]
            idx += 1
            total &+= processFootprintBytes(pid: pid)

            // proc_listchildpids returns the number of pid_t entries written (not bytes).
            let count = Int(childBuf.withUnsafeMutableBytes { raw -> Int32 in
                hayt_proc_listchildpids(pid, raw.baseAddress, bufBytes)
            })
            if count > 0 {
                for i in 0..<min(count, childBuf.count) {
                    let child = childBuf[i]
                    if child > 0 && visited.count < maxPids && visited.insert(child).inserted {
                        queue.append(child)
                    }
                }
            }
        }
        return total
    }

    private static func processFootprintBytes(pid: Int32) -> UInt64 {
        var info = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &info) { ptr in
            hayt_proc_pid_rusage(pid, RUSAGE_INFO_V4, UnsafeMutableRawPointer(ptr))
        }
        guard rc == 0 else { return 0 }
        return info.ri_phys_footprint > 0 ? info.ri_phys_footprint : info.ri_resident_size
    }

    static func currentSwapUsedBytes() -> UInt64 {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 else {
            return 0
        }
        return swap.xsu_used
    }
}

// MARK: - Log Parser & Benchmark Report

enum BenchmarkReportParseResult: Equatable {
    case ready(BenchmarkReport)
    case insufficientData(gameplayWindows: Int)
}

struct BenchmarkReport: Codable, Equatable {
    enum FrameGenMode: String, Codable, Equatable {
        case off
        case metalfx
        case redstone

        var isEnabled: Bool { self != .off }

        var shortBadge: String {
            switch self {
            case .off: "NATIVE FPS · FG OFF"
            case .metalfx: "RENDERED FPS · METALFX FG"
            case .redstone: "RENDERED FPS · REDSTONE FG"
            }
        }

        var description: String {
            switch self {
            case .off: "OFF (pure native FPS)"
            case .metalfx: "MetalFX FG ON (rendered-only native FPS reported; includes FG GPU cost)"
            case .redstone: "AMD Redstone FG ON (rendered-only native FPS reported; includes FG GPU cost)"
            }
        }

        var metalWatchDropdownValue: String {
            switch self {
            case .off:
                "Frame Generation OFF (preferred - pure native FPS)"
            case .metalfx, .redstone:
                "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)"
            }
        }

        static func fromManifest(_ raw: String?) -> FrameGenMode {
            guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                  !raw.isEmpty else {
                return .off
            }
            if raw == "redstone" || raw.hasPrefix("redstone/") { return .redstone }
            if raw == "0" || raw == "false" || raw == "off" || raw == "no" { return .off }
            return .metalfx
        }

        static func resolveRedstoneTokens(from raw: String?, hint: String? = nil) -> (mode: String, ane: String?)? {
            guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                  raw == "redstone" || raw.hasPrefix("redstone/") else {
                return nil
            }
            let tokens = raw.hasPrefix("redstone/")
                ? raw.split(separator: "/").dropFirst().map(String.init)
                : []
            let precedence = ["extrap", "auto", "4x", "3x", "2x"]
            let modeTok: String
            if let found = precedence.first(where: { tokens.contains($0) }) {
                modeTok = found
            } else if let hintNorm = hint?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                      precedence.contains(hintNorm) {
                modeTok = hintNorm
            } else {
                modeTok = "2x"
            }
            let aneTok = ["ane-worker", "ane-force", "ane"].first(where: { tokens.contains($0) })
            return (modeTok, aneTok)
        }

        static func redstoneVariantLabel(from raw: String?, hint: String? = nil) -> String? {
            guard let resolved = resolveRedstoneTokens(from: raw, hint: hint) else {
                return nil
            }
            let modeLabel: String
            switch resolved.mode {
            case "2x": modeLabel = "2x"
            case "3x": modeLabel = "3x"
            case "4x": modeLabel = "4x"
            case "auto": modeLabel = "Auto"
            case "extrap": modeLabel = "6-DOF Extrap"
            default: modeLabel = "2x"
            }
            var parts = [modeLabel]
            switch resolved.ane {
            case "ane": parts.append("ANE")
            case "ane-force": parts.append("ANE Force")
            case "ane-worker": parts.append("ANE Worker")
            default: break
            }
            return parts.joined(separator: ", ")
        }

        func mwBenchV22Mode(manifestFG: String?, hint: String? = nil) -> String? {
            switch self {
            case .off:
                return nil
            case .metalfx:
                return "metalfx"
            case .redstone:
                guard let resolved = Self.resolveRedstoneTokens(from: manifestFG ?? "redstone", hint: hint) else {
                    return "redstone/2x"
                }
                if let ane = resolved.ane {
                    return "redstone/\(resolved.mode)/\(ane)"
                }
                return "redstone/\(resolved.mode)"
            }
        }
    }

    struct Manifest: Codable, Equatable {
        var rawLine: String
        var profile: String?
        var intent: String?
        var effective: String?
        var console: String?
        var output: String?
        var upscaler: String?
        var rays: String?
        var fg: String?
        var hdr: String?
        var host: String?
        var overrides: String?
        var fallbacks: String?
    }

    struct RectVertexSummary: Codable, Equatable {
        var made: Int
        var skipped: Int
        var errors: Int

        var compactBadge: String {
            "Rect-Vertex: made=\(made) · skipped=\(skipped) · err=\(errors)"
        }
    }

    struct MeshPullSummary: Codable, Equatable {
        var mode: String?
        var ringCapacityMiB: Int?
        var peakRingMiB: Double?
        var totalDraws: Int
        var totalGroups: Int
        var totalDropped: Int
        var windows: Int
        var leanReads: Bool? = nil
        var leanF16: Bool? = nil
        var once: Bool? = nil
        var clip: Bool? = nil
        var linked: Bool? = nil
        var oneEnc: Bool? = nil
        var ahead: Bool? = nil

        var modeLabel: String { mode ?? "on" }

        var stepTag: String {
            if mode == "depth" { return "depth" }
            if clip == false && linked == false { return "safe-full" }
            if ringCapacityMiB == 256 { return "full-256m" }
            if mode == "all" { return "full" }
            return modeLabel
        }

        var compactBadge: String {
            if let peak = peakRingMiB, let cap = ringCapacityMiB {
                return String(format: "Mesh-Pull (%@): peak %.1f/%d MiB · dropped=%d", stepTag, peak, cap, totalDropped)
            }
            return "Mesh-Pull (\(stepTag)): dropped=\(totalDropped)"
        }
    }

    var hardware: BenchmarkHardware
    var build: BuildMeta
    var telemetry: TelemetrySnapshot
    var manifest: Manifest?
    var benchmarkModeLaunch: Bool
    var frameGenMode: FrameGenMode
    var rectVertex: RectVertexSummary? = nil
    var meshPull: MeshPullSummary? = nil
    var noBoundsComputeActive: Bool = false
    var noFenceShaders: Int? = nil
    var noFenceAll: Bool = false
    var rtLaneMode: String? = nil
    var launchedExperiments: [String] = []
    var renderResolution: String? = nil
    var reducedRTSwitches: Bool = false
    var worldDensityReduced: Bool? = nil
    var redstoneModeHint: String? = nil

    var isWorldDensityReduced: Bool { worldDensityReduced == true }

    var fpsLow1: Double? {
        guard let p99 = p99MsMedian, p99 > 0 else { return nil }
        return 1000.0 / p99
    }

    var activeExperimentTags: [String] {
        var tags: [String] = []
        func appendUnique(_ tag: String) {
            if !tags.contains(tag) { tags.append(tag) }
        }
        if let mp = meshPull { appendUnique("mesh-pull \(mp.stepTag)") }
        if rectVertex != nil { appendUnique("rect-vertex") }
        if noBoundsComputeActive { appendUnique("bounds-gfx") }
        if noFenceShaders != nil { appendUnique(noFenceAll ? "nofence-all" : "nofence") }
        if let rt = rtLaneMode { appendUnique(rt == "2" ? "rt-lane-wide" : "rt-lane") }
        if let overrides = manifest?.overrides {
            let tokens = overrides.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            if tokens.contains(where: { $0.lowercased() == "hayt_fg_multiplier=auto" }) {
                appendUnique("fg-auto")
            }
            if tokens.contains(where: { ["hayt_fg_extrapolate=1", "hayt_fg_extrapolate=on", "hayt_fg_extrapolate=true"].contains($0.lowercased()) }) {
                appendUnique("fg-extrap")
            }
        }
        if let resolved = FrameGenMode.resolveRedstoneTokens(from: manifest?.fg, hint: redstoneModeHint) {
            if resolved.mode == "auto" { appendUnique("fg-auto") }
            if resolved.mode == "extrap" { appendUnique("fg-extrap") }
        }
        for tag in launchedExperiments {
            if tag.hasPrefix("mesh-pull ") && meshPull != nil { continue }
            if (tag == "nofence" || tag == "nofence-all") && noFenceShaders != nil { continue }
            if tag == "rt-lane" && rtLaneMode != nil { continue }
            appendUnique(tag)
        }
        return tags
    }

    var hasActiveExperiments: Bool { !activeExperimentTags.isEmpty }

    var peakRamGB: Double? {
        telemetry.peakProcessTreeBytes > 0
            ? Double(telemetry.peakProcessTreeBytes) / 1_073_741_824.0
            : nil
    }

    var gpuFamilyTag: String {
        guard let host = manifest?.host?.lowercased(),
              let r = host.range(of: #"apple\d+"#, options: .regularExpression) else {
            return "unknown"
        }
        return String(host[r])
    }

    var baselineMatchKey: String? {
        guard let m = manifest,
              let host = m.host?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !host.isEmpty,
              let console = m.console?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !console.isEmpty,
              let output = m.output?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !output.isEmpty else {
            return nil
        }
        let upscaler = (m.upscaler ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let rays = (m.rays ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let fg = (m.fg ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let hdr = (m.hdr ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return "\(host)|\(console)|\(output)|\(upscaler)|rays=\(rays)|fg=\(fg)|hdr=\(hdr)"
    }

    var isEligibleBaseline: Bool {
        !hasActiveExperiments && warmCache && gpuErrorsMax == 0 && measuredWindows >= 4 && baselineMatchKey != nil
    }

    func isNetImprovement(against baseline: BaselineSnapshot?, now: Date = Date()) -> Bool {
        guard warmCache, gpuErrorsMax == 0, measuredWindows >= 4, let baseline else {
            return false
        }
        return compare(against: baseline, now: now)?.isNetImprovement == true
    }

    func compare(against baseline: BaselineSnapshot, now: Date = Date()) -> ExperimentComparison? {
        guard warmCache,
              baseline.warmCache,
              let key = baselineMatchKey,
              key == baseline.matchKey else {
            return nil
        }
        let fpsDelta = fpsMedian - baseline.fpsMedian
        let fpsDeltaPct = baseline.fpsMedian > 0 ? (fpsDelta / baseline.fpsMedian) * 100.0 : 0
        let gpuMsDelta = gpuMsMedian - baseline.gpuMsMedian
        let gpuMsDeltaPct = baseline.gpuMsMedian > 0 ? (gpuMsDelta / baseline.gpuMsMedian) * 100.0 : 0
        let p10Delta = fpsP10 - baseline.fpsP10
        let peakRamDeltaGB: Double? = {
            guard let cur = peakRamGB, let base = baseline.peakRamGB else { return nil }
            return cur - base
        }()
        let wrappedDeltaMiB: Int? = {
            guard let cur = peakWrappedMiB, let base = baseline.peakWrappedMiB else { return nil }
            return cur - base
        }()
        let physicalDeltaMiB: Int? = {
            guard let cur = peakPhysicalMiB, let base = baseline.peakPhysicalMiB else { return nil }
            return cur - base
        }()
        let ageSeconds = max(0, now.timeIntervalSince(baseline.recordedAt))
        let ageLabel: String
        if ageSeconds < 3600 {
            ageLabel = "<1h ago"
        } else if ageSeconds < 86_400 {
            ageLabel = "same day"
        } else {
            ageLabel = "\(Int(ageSeconds / 86_400))d ago"
        }
        return ExperimentComparison(
            baseline: baseline,
            fpsMedian: fpsMedian,
            fpsP10: fpsP10,
            gpuMsMedian: gpuMsMedian,
            peakRamGB: peakRamGB,
            peakWrappedMiB: peakWrappedMiB,
            peakPhysicalMiB: peakPhysicalMiB,
            gpuErrorsMax: gpuErrorsMax,
            hitchesTotal: hitchesTotal,
            fpsDelta: fpsDelta,
            fpsDeltaPct: fpsDeltaPct,
            gpuMsDelta: gpuMsDelta,
            gpuMsDeltaPct: gpuMsDeltaPct,
            p10Delta: p10Delta,
            peakRamDeltaGB: peakRamDeltaGB,
            wrappedDeltaMiB: wrappedDeltaMiB,
            physicalDeltaMiB: physicalDeltaMiB,
            fpsCappedNear30: (29.5...30.5).contains(baseline.fpsMedian) && (29.5...30.5).contains(fpsMedian),
            baselineAgeLabel: ageLabel
        )
    }

    static func submissionKey(build: BuildMeta, profile: String) -> String {
        let ver = (build.gitShortSHA?.isEmpty == false) ? build.gitShortSHA! : build.appVersion
        let trimmed = profile.trimmingCharacters(in: .whitespacesAndNewlines)
        let prof = trimmed.isEmpty ? "default" : trimmed
        return "\(ver)::\(prof)"
    }

    var submissionKey: String {
        Self.submissionKey(build: build, profile: manifest?.profile ?? "default")
    }

    var totalGameplayWindows: Int
    var trimmedWarmupWindows: Int
    var measuredWindows: Int
    var sessionDurationSeconds: Double

    var fpsMedian: Double
    var fpsMean: Double
    var fpsP10: Double
    var fpsMin: Double
    var frameMsMedian: Double
    var frameMsMean: Double
    var gpuMsMedian: Double
    var gpuMsMean: Double
    var cpuGapMsMedian: Double
    var p99MsMedian: Double?
    var worstMsMax: Double

    var hitchesTotal: Int
    var over100MsTotal: Int?
    var gpuErrorsMax: Int
    var skippedTotal: Int
    var peakWrappedMiB: Int?
    var peakPhysicalMiB: Int?

    var metalCompiler: String?
    var metalShardsRead: Int?
    var irHits: Int?
    var irMisses: Int?
    var irMissesDelta: Int?
    var warmCache: Bool

    private static let ansiRegex = try! NSRegularExpression(pattern: "\u{001B}\\[[0-9;]*m")
    private static let kvRegex = try! NSRegularExpression(pattern: #"([A-Za-z0-9_]+)=([^\s]+)"#)
    private static let isoRegex = try! NSRegularExpression(pattern: #"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)"#)
    private static let metalCacheRegex = try! NSRegularExpression(
        pattern: #"hayt_metal:\s*shader cache\s+.+?\s+\(compiler=([^,]+),\s*(\d+)\s+(?:shards|pipeline archives) read"#
    )
    private static let rectVertexPipelineRegex = try! NSRegularExpression(
        pattern: #"HAYT_METAL_RECT_VERTEX:\s*a vertex program for its rectangles.*?why=(?:"([^"]+)"|([^\s]+))"#
    )
    private static let meshPullEnabledRegex = try! NSRegularExpression(
        pattern: #"HAYT_METAL_MESH_PULL enabled"#
    )
    private static let meshPullRingRegex = try! NSRegularExpression(
        pattern: #"hayt_metal:\s*HAYT_METAL_MESH_PULL\s+ring=(\d+)\s+MiB(?:.*?\bahead=(\d+))?(?:.*?\bone_enc=(\d+))?"#
    )
    private static let meshPullWindowRegex = try! NSRegularExpression(
        pattern: #"hayt_metal:\s*mesh-pull\s*\(5\s*s\):\s*draws=(\d+)\s+groups=(\d+)\s+peak=([0-9.]+)/(\d+)\s+MiB\s+dropped=(\d+)"#
    )
    private static let rtLaneModeRegex = try! NSRegularExpression(
        pattern: #"HAYT_MTL4_RT_LANE=(\d+)"#
    )
    private static let fsr4ResRegex = try! NSRegularExpression(
        pattern: #"first FSR 4 frame encoded\s+(\d+x\d+)\s*->\s*(\d+x\d+)"#
    )
    private static let mfxScalerResRegex = try! NSRegularExpression(
        pattern: #"MetalFX(?:\s*4|4)?\s+(?:temporal|spatial)\s+scaler(?:\s+created)?\s+(\d+x\d+)\s*->\s*(\d+x\d+)"#
    )
    private static let redstoneResRegex = try! NSRegularExpression(
        pattern: #"AMD Redstone(?:\s+active\s*\((?:m3,\s*)?|\s+)(\d+x\d+)\s*->\s*(\d+x\d+)"#
    )
    private static let redstoneMultRegex = try! NSRegularExpression(
        pattern: #"multiplier=(2x|3x|4x|auto)\b"#,
        options: [.caseInsensitive]
    )
    private static let mfxCtxRenderRegex = try! NSRegularExpression(
        pattern: #"MetalFX upscaler context created .*?max_render=\[(\d+),\s*(\d+)\]"#
    )
    private static let renderScaleResRegex = try! NSRegularExpression(
        pattern: #"render scale\s+on:\s+[0-9.]+\s+\((\d+x\d+);"#
    )
    private static let popDensityRegex = try! NSRegularExpression(
        pattern: #"(?:crowd|traffic)\s+density\s+([0-9.]+)"#
    )
    private static let drawScaleRegex = try! NSRegularExpression(
        pattern: #"draw distance:\s*the world detail scale set to\s+([0-9.]+)"#
    )
    private static let manifestRegex = try! NSRegularExpression(pattern: #"hayt-run:\s+.+$"#)
    private static let macUserPathRegex = try! NSRegularExpression(pattern: #"/Users/[^\s,;:'"()\[\]]+"#)
    private static let winUserPathRegex = try! NSRegularExpression(
        pattern: #"[A-Za-z]:\\Users\\[^\s,;:'"()\[\]]+"#,
        options: [.caseInsensitive]
    )
    private static let wineZPathRegex = try! NSRegularExpression(
        pattern: #"Z:\\[^\s,;:'"()\[\]]+"#,
        options: [.caseInsensitive]
    )
    private static let exeNameRegex = try! NSRegularExpression(
        pattern: #"\b[A-Za-z0-9._-]+\.exe\b"#,
        options: [.caseInsensitive]
    )

    static let defaultSubmitBaseURL = "https://github.com/metalwatch-vi/metalwatch-vi.github.io/issues/new"
    static let haytIssueBaseURL = "https://github.com/dartersfloss/hayt/issues/new"
    static let trackerHomeURL = URL(string: "https://metalwatch-vi.github.io/")!

    private struct FrameSummaryRow {
        var ts: Date?
        var fps: Double
        var frameMs: Double
        var gpuMs: Double
        var cpuGapMs: Double
        var worstMs: Double
        var hitches: Int
        var gpuErrors: Int
        var skipped: Int
        var wrappedMiB: Int?
        var physicalMiB: Int?
    }

    private struct CPUBreakdownRow {
        var ts: Date?
        var p99Ms: Double
        var over100Ms: Int
    }

    private struct IRSample {
        var ts: Date?
        var hits: Int
        var misses: Int
    }

    static func stripANSI(_ text: String) -> String {
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return ansiRegex.stringByReplacingMatches(in: text, range: range, withTemplate: "")
    }

    static func sanitize(_ text: String) -> String {
        var out = text
        for regex in [macUserPathRegex, winUserPathRegex, wineZPathRegex] {
            let range = NSRange(out.startIndex..<out.endIndex, in: out)
            out = regex.stringByReplacingMatches(in: out, range: range, withTemplate: "<path>")
        }
        let exeRange = NSRange(out.startIndex..<out.endIndex, in: out)
        out = exeNameRegex.stringByReplacingMatches(in: out, range: exeRange, withTemplate: "<title>")
        return out
    }

    static func formatDuration(_ seconds: Double) -> String {
        let total = max(0, Int(seconds.rounded()))
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        if h > 0 { return "\(h)h \(m)m \(s)s" }
        if m > 0 { return "\(m)m \(s)s" }
        return "\(s)s"
    }

    static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        if sorted.count == 1 { return sorted[0] }
        let pos = Double(sorted.count - 1) * (p / 100.0)
        let lo = Int(floor(pos))
        let hi = Int(ceil(pos))
        if lo == hi { return sorted[lo] }
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - Double(lo))
    }

    private static func median(_ values: [Double]) -> Double {
        percentile(values, 50.0)
    }

    private static func mean(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        return values.reduce(0, +) / Double(values.count)
    }

    private static func parseKeyValues(_ line: String) -> [String: String] {
        var out: [String: String] = [:]
        let range = NSRange(line.startIndex..<line.endIndex, in: line)
        for match in kvRegex.matches(in: line, range: range) {
            guard match.numberOfRanges >= 3,
                  let kr = Range(match.range(at: 1), in: line),
                  let vr = Range(match.range(at: 2), in: line) else { continue }
            out[String(line[kr])] = String(line[vr])
        }
        return out
    }

    static func isWarmIRCache(
        measuredWindows: Int,
        irHits: Int?,
        irMisses: Int?,
        irMissesDelta: Int?
    ) -> Bool {
        let steadyMisses = irMissesDelta ?? 0
        let totalMisses = irMisses ?? 0
        if steadyMisses <= 15 && totalMisses <= 50 {
            return true
        }
        let measuredMinutes = Double(measuredWindows * 5) / 60.0
        guard measuredMinutes >= 10.0 else { return false }
        let totalIR = (irHits ?? 0) + (irMisses ?? 0)
        guard totalIR > 0 else { return false }
        let hitRatio = Double(irHits ?? 0) / Double(totalIR)
        let steadyRate = Double(steadyMisses) / measuredMinutes
        let totalRate = Double(totalMisses) / measuredMinutes
        return hitRatio >= 0.96 && steadyRate <= 1.0 && totalRate <= 1.5
    }

    static func truncateCleanly(_ text: String, maxLength: Int) -> String {
        guard text.count > maxLength else { return text }
        let cutIdx = text.index(text.startIndex, offsetBy: maxLength)
        let prefix = String(text[..<cutIdx])
        var result: String
        if let lastNewline = prefix.lastIndex(of: "\n") {
            result = String(prefix[..<lastNewline])
        } else {
            result = prefix
        }
        let fenceCount = result.components(separatedBy: "```").count - 1
        if fenceCount % 2 == 1 {
            result += "\n```"
        }
        return result
    }

    fileprivate static func parseISOTimestamp(_ line: String) -> Date? {
        let range = NSRange(line.startIndex..<line.endIndex, in: line)
        guard let match = isoRegex.firstMatch(in: line, range: range),
              match.numberOfRanges >= 2,
              let tr = Range(match.range(at: 1), in: line) else { return nil }
        let raw = String(line[tr])
        let frac = ISO8601DateFormatter()
        frac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = frac.date(from: raw) { return d }
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return plain.date(from: raw)
    }

    private static func parseManifest(_ line: String) -> Manifest? {
        let range = NSRange(line.startIndex..<line.endIndex, in: line)
        guard let match = manifestRegex.firstMatch(in: line, range: range),
              let mr = Range(match.range(at: 0), in: line) else { return nil }
        let raw = sanitize(String(line[mr]).trimmingCharacters(in: .whitespaces))
        let kv = parseKeyValues(raw)
        return Manifest(
            rawLine: raw,
            profile: kv["profile"],
            intent: kv["intent"],
            effective: kv["effective"],
            console: kv["console"],
            output: kv["out"],
            upscaler: kv["up"],
            rays: kv["rays"],
            fg: kv["fg"],
            hdr: kv["hdr"],
            host: kv["host"],
            overrides: kv["overrides"],
            fallbacks: kv["fallbacks"]
        )
    }

    static func latestFrameSummary(fromTail tail: String) -> LiveFrameSnapshot? {
        let clean = stripANSI(tail)
        let lines = clean.split(whereSeparator: \.isNewline)
        for raw in lines.reversed() where raw.contains("metal frame summary") {
            let kv = parseKeyValues(String(raw))
            if let fpsStr = kv["fps"], let fps = Double(fpsStr) {
                let errs = kv["gpu_errors"].flatMap { Double($0) }.map { Int($0) } ?? 0
                return LiveFrameSnapshot(fps: fps, gpuErrors: errs)
            }
        }
        return nil
    }

    static func parse(
        logText: String,
        telemetry: TelemetrySnapshot,
        hardware: BenchmarkHardware,
        build: BuildMeta,
        benchmarkModeLaunch: Bool,
        launchedExperiments: [String] = []
    ) -> BenchmarkReportParseResult {
        var manifest: Manifest?
        var metalCompiler: String?
        var metalShardsRead: Int?
        var irSamples: [IRSample] = []
        var summaries: [FrameSummaryRow] = []
        var cpuRows: [CPUBreakdownRow] = []
        var rectVertexSeen = false
        var rectVertexMade = 0
        var rectVertexSkipped = 0
        var rectVertexErrors = 0
        var pullSeen = false
        var pullMode: String?
        var pullRingMiB: Int?
        var pullPeakMiB: Double?
        var pullDraws = 0
        var pullGroups = 0
        var pullDropped = 0
        var pullWindows = 0
        var pullLeanReads: Bool?
        var pullLeanF16: Bool?
        var pullOnce: Bool?
        var pullClip: Bool?
        var pullLinked: Bool?
        var pullOneEnc: Bool?
        var pullAhead: Bool?
        var noBoundsComputeActive = false
        var noFenceSeen = false
        var noFenceAll = false
        var noFenceShaderCount = 0
        var rtLaneMode: String?
        var renderResolution: String?
        var fallbackRenderResolution: String?
        var reducedRTSwitches = false
        var worldDensityReduced = false
        var redstoneModeHint: String?

        func parseBoolFlag(_ raw: String?) -> Bool? {
            guard let v = raw?.trimmingCharacters(in: CharacterSet(charactersIn: "\"'")).lowercased() else {
                return nil
            }
            if v == "true" || v == "1" { return true }
            if v == "false" || v == "0" { return false }
            return nil
        }

        let cleaned = stripANSI(logText)
        for rawLine in cleaned.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let isManifest = manifest == nil && line.contains("hayt-run:")
            let isMetalCache = line.contains("hayt_metal: shader cache")
            let isIR = line.contains("shaders from the cache and translated so far")
            let isSummary = line.contains("metal frame summary")
            let isCPU = line.contains("metal cpu breakdown")
            let isRectVertex = line.contains("HAYT_METAL_RECT_VERTEX")
            let isPull = line.contains("HAYT_METAL_MESH_PULL") || line.contains("mesh-pull (5 s):")
            let isBoundsGfx = line.contains("HAYT_METAL_BOUNDS: Direct-AIR bounds checks kept on graphics stages")
            let isNoFence = line.contains("HAYT_NOFENCE:")
            let isRtLane = line.contains("HAYT_MTL4_RT_LANE")
            let isFsr4Res = renderResolution == nil && line.contains("first FSR 4 frame encoded")
            let isMfxScalerRes = renderResolution == nil && line.contains("MetalFX") && line.contains("scaler")
            let isRedstoneRes = renderResolution == nil && line.contains("AMD Redstone") && line.contains("->")
            let isRedstoneExtrap = redstoneModeHint != "extrap" && line.contains("AMD Redstone 6-DOF extrapolation enabled")
            let isRedstoneMult = redstoneModeHint != "extrap" && line.contains("AMD Redstone frame generation enabled")
            let isMfxCtxRes = renderResolution == nil && fallbackRenderResolution == nil && line.contains("MetalFX upscaler context created")
            let isRenderScaleRes = renderResolution == nil && fallbackRenderResolution == nil && line.contains("render scale")
            let isAlphaLight = !reducedRTSwitches && line.contains("HAYT_ALPHA_LIGHT: the ray-traced alpha light volume is")
            let isRaySkip = !reducedRTSwitches && line.contains("HAYT_RAY_SKIP")
            let isPopulation = !worldDensityReduced && line.contains("population ")
            let isDrawScale = !worldDensityReduced && line.contains("draw distance: the world detail scale set to")
            if !(isManifest || isMetalCache || isIR || isSummary || isCPU || isRectVertex || isPull || isBoundsGfx || isNoFence || isRtLane || isFsr4Res || isMfxScalerRes || isRedstoneRes || isRedstoneExtrap || isRedstoneMult || isMfxCtxRes || isRenderScaleRes || isAlphaLight || isRaySkip || isPopulation || isDrawScale) {
                continue
            }

            if isRedstoneExtrap {
                redstoneModeHint = "extrap"
            } else if isRedstoneMult {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = redstoneMultRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line) {
                    redstoneModeHint = String(line[r]).lowercased()
                }
            }

            if isAlphaLight || isRaySkip {
                reducedRTSwitches = true
            }
            if isPopulation {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                for m in popDensityRegex.matches(in: line, range: range) where m.numberOfRanges >= 2 {
                    if let r = Range(m.range(at: 1), in: line),
                       let v = Double(line[r]), v < 0.999 {
                        worldDensityReduced = true
                        break
                    }
                }
            }
            if isDrawScale {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = drawScaleRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line),
                   let v = Double(line[r]), v < 0.999 {
                    worldDensityReduced = true
                }
            }
            if isFsr4Res {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = fsr4ResRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line) {
                    renderResolution = String(line[r])
                }
            } else if isMfxScalerRes {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = mfxScalerResRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line) {
                    renderResolution = String(line[r])
                }
            } else if isRedstoneRes {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = redstoneResRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line) {
                    renderResolution = String(line[r])
                }
            } else if isMfxCtxRes {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = mfxCtxRenderRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 3,
                   let wr = Range(m.range(at: 1), in: line),
                   let hr = Range(m.range(at: 2), in: line) {
                    fallbackRenderResolution = "\(line[wr])x\(line[hr])"
                }
            } else if isRenderScaleRes {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = renderScaleResRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let r = Range(m.range(at: 1), in: line) {
                    fallbackRenderResolution = String(line[r])
                }
            }

            if isBoundsGfx {
                noBoundsComputeActive = true
            }
            if isNoFence {
                if line.contains("compute pre-write heap UAV texture loads") {
                    noFenceSeen = true
                    if line.contains("all=true") {
                        noFenceAll = true
                    }
                } else if line.contains("own_reads pass enabled for compute shader") {
                    noFenceSeen = true
                    noFenceShaderCount += 1
                }
            }
            if isRtLane {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let m = rtLaneModeRegex.firstMatch(in: line, range: range),
                   m.numberOfRanges >= 2,
                   let mr = Range(m.range(at: 1), in: line) {
                    rtLaneMode = String(line[mr])
                } else if line.contains("ray tracing structures are marked to build beside") && rtLaneMode == nil {
                    rtLaneMode = "1"
                }
            }
            if !(isManifest || isMetalCache || isIR || isSummary || isCPU || isRectVertex || isPull) {
                continue
            }

            if isRectVertex {
                rectVertexSeen = true
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let match = rectVertexPipelineRegex.firstMatch(in: line, range: range) {
                    let whyRange = match.range(at: 1).location != NSNotFound ? match.range(at: 1) : match.range(at: 2)
                    if let r = Range(whyRange, in: line) {
                        let why = String(line[r])
                        if why == "made" {
                            rectVertexMade += 1
                        } else if why == "not a program for it" {
                            rectVertexSkipped += 1
                        } else {
                            rectVertexErrors += 1
                        }
                    }
                }
                if !(isManifest || isMetalCache || isIR || isSummary || isCPU || isPull) { continue }
            }

            if isPull {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if meshPullEnabledRegex.firstMatch(in: line, range: range) != nil {
                    pullSeen = true
                    let pkv = parseKeyValues(line)
                    if let rawMode = pkv["mode"] {
                        let cleanedMode = rawMode.trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                        if !cleanedMode.isEmpty { pullMode = cleanedMode }
                    }
                    if let b = parseBoolFlag(pkv["lean_reads"]) { pullLeanReads = b }
                    if let b = parseBoolFlag(pkv["lean_f16"]) { pullLeanF16 = b }
                    if let b = parseBoolFlag(pkv["once"]) { pullOnce = b }
                    if let b = parseBoolFlag(pkv["clip"]) { pullClip = b }
                    if let b = parseBoolFlag(pkv["linked"]) { pullLinked = b }
                } else if let m = meshPullRingRegex.firstMatch(in: line, range: range),
                          m.numberOfRanges >= 2,
                          let cr = Range(m.range(at: 1), in: line) {
                    pullSeen = true
                    pullRingMiB = Int(line[cr])
                    if m.numberOfRanges >= 3, m.range(at: 2).location != NSNotFound, let ah = Range(m.range(at: 2), in: line) {
                        pullAhead = parseBoolFlag(String(line[ah]))
                    }
                    if m.numberOfRanges >= 4, m.range(at: 3).location != NSNotFound, let oe = Range(m.range(at: 3), in: line) {
                        pullOneEnc = parseBoolFlag(String(line[oe]))
                    }
                } else if let m = meshPullWindowRegex.firstMatch(in: line, range: range),
                          m.numberOfRanges >= 6,
                          let dr = Range(m.range(at: 1), in: line),
                          let gr = Range(m.range(at: 2), in: line),
                          let pr = Range(m.range(at: 3), in: line),
                          let cr = Range(m.range(at: 4), in: line),
                          let opr = Range(m.range(at: 5), in: line) {
                    pullSeen = true
                    pullWindows += 1
                    pullDraws += Int(line[dr]) ?? 0
                    pullGroups += Int(line[gr]) ?? 0
                    if let peak = Double(line[pr]) {
                        pullPeakMiB = max(pullPeakMiB ?? 0, peak)
                    }
                    pullRingMiB = Int(line[cr]) ?? pullRingMiB
                    pullDropped += Int(line[opr]) ?? 0
                }
                if !(isManifest || isMetalCache || isIR || isSummary || isCPU) { continue }
            }

            if isManifest {
                manifest = parseManifest(line)
                if !(isSummary || isCPU) { continue }
            }

            if isMetalCache {
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if let match = metalCacheRegex.firstMatch(in: line, range: range),
                   match.numberOfRanges >= 3,
                   let cr = Range(match.range(at: 1), in: line),
                   let sr = Range(match.range(at: 2), in: line) {
                    metalCompiler = String(line[cr]).trimmingCharacters(in: .whitespaces)
                    metalShardsRead = Int(line[sr])
                }
                continue
            }

            let ts = parseISOTimestamp(line)
            let kv = parseKeyValues(line)

            if isIR {
                if let h = kv["hits"].flatMap({ Double($0) }).map({ Int($0) }),
                   let m = kv["misses"].flatMap({ Double($0) }).map({ Int($0) }) {
                    irSamples.append(IRSample(ts: ts, hits: h, misses: m))
                }
                continue
            }

            if isSummary {
                guard let fps = kv["fps"].flatMap(Double.init),
                      let frameMs = kv["frame_ms"].flatMap(Double.init),
                      let gpuMs = kv["gpu_ms"].flatMap(Double.init) else { continue }
                let row = FrameSummaryRow(
                    ts: ts,
                    fps: fps,
                    frameMs: frameMs,
                    gpuMs: gpuMs,
                    cpuGapMs: max(0.0, frameMs - gpuMs),
                    worstMs: kv["worst_ms"].flatMap(Double.init) ?? 0.0,
                    hitches: kv["hitches"].flatMap({ Double($0) }).map({ Int($0) }) ?? 0,
                    gpuErrors: kv["gpu_errors"].flatMap({ Double($0) }).map({ Int($0) }) ?? 0,
                    skipped: kv["skipped"].flatMap({ Double($0) }).map({ Int($0) }) ?? 0,
                    wrappedMiB: kv["wrapped_mib"].flatMap({ Double($0) }).map({ Int($0) }),
                    physicalMiB: kv["physical_mib"].flatMap({ Double($0) }).map({ Int($0) })
                )
                summaries.append(row)
                continue
            }

            if isCPU {
                guard let p99 = kv["p99_ms"].flatMap(Double.init) else { continue }
                let over100 = kv["over_100ms"].flatMap({ Double($0) }).map({ Int($0) }) ?? 0
                cpuRows.append(CPUBreakdownRow(ts: ts, p99Ms: p99, over100Ms: over100))
            }
        }

        let fgMode = FrameGenMode.fromManifest(manifest?.fg)

        let gameplay = summaries.filter { $0.gpuMs >= 2.0 && $0.fps <= 140.0 }
        guard gameplay.count >= 2 else {
            return .insufficientData(gameplayWindows: gameplay.count)
        }

        let trimCount: Int
        if gameplay.count >= 30 {
            trimCount = 12
        } else if gameplay.count >= 6 {
            trimCount = 2
        } else {
            trimCount = 0
        }
        let measured = Array(gameplay.dropFirst(trimCount))
        let fpsValues = measured.map(\.fps)
        let frameValues = measured.map(\.frameMs)
        let gpuValues = measured.map(\.gpuMs)
        let cpuGapValues = measured.map(\.cpuGapMs)

        let startTs = measured.first?.ts
        let endTs = measured.last?.ts
        let matchedCPUs: [CPUBreakdownRow]
        if let startTs, let endTs {
            matchedCPUs = cpuRows.filter { row in
                guard let t = row.ts else { return false }
                return t >= startTs && t <= endTs
            }
        } else {
            matchedCPUs = cpuRows
        }

        let p99Median: Double? = matchedCPUs.isEmpty ? nil : median(matchedCPUs.map(\.p99Ms))
        let over100Total: Int? = matchedCPUs.isEmpty ? nil : matchedCPUs.reduce(0) { $0 + $1.over100Ms }

        let hitchesTotal = measured.reduce(0) { $0 + $1.hitches }
        let gpuErrorsMax = measured.map(\.gpuErrors).max() ?? 0
        let skippedTotal = measured.reduce(0) { $0 + $1.skipped }
        let wrappedPeak = measured.compactMap(\.wrappedMiB).max()
        let physicalPeak = measured.compactMap(\.physicalMiB).max()

        let irHits = irSamples.last?.hits
        let irMisses = irSamples.last?.misses
        let irMissesDelta: Int?
        if let lastMiss = irSamples.last?.misses, let firstGameplayTs = gameplay.first?.ts {
            let beforeOrAtStart = irSamples.last { ($0.ts ?? .distantPast) <= firstGameplayTs }
            irMissesDelta = max(0, lastMiss - (beforeOrAtStart?.misses ?? irSamples.first?.misses ?? lastMiss))
        } else {
            irMissesDelta = irSamples.count >= 2
                ? max(0, irSamples.last!.misses - irSamples.first!.misses)
                : nil
        }

        let maxWarmSkipped = max(50, measured.count * 6)
        let warmCache = (metalShardsRead ?? 0) > 0
            && Self.isWarmIRCache(
                measuredWindows: measured.count,
                irHits: irHits,
                irMisses: irMisses,
                irMissesDelta: irMissesDelta
            )
            && skippedTotal <= maxWarmSkipped

        let durationSeconds: Double
        if telemetry.durationSeconds > 0 {
            durationSeconds = telemetry.durationSeconds
        } else if let s = gameplay.first?.ts, let e = gameplay.last?.ts, e > s {
            durationSeconds = e.timeIntervalSince(s) + 5.0
        } else {
            durationSeconds = Double(measured.count * 5)
        }

        let rectVertexSummary: RectVertexSummary? = rectVertexSeen
            ? RectVertexSummary(made: rectVertexMade, skipped: rectVertexSkipped, errors: rectVertexErrors)
            : nil
        let meshPullSummary: MeshPullSummary? = pullSeen
            ? MeshPullSummary(
                mode: pullMode,
                ringCapacityMiB: pullRingMiB,
                peakRingMiB: pullPeakMiB,
                totalDraws: pullDraws,
                totalGroups: pullGroups,
                totalDropped: pullDropped,
                windows: pullWindows,
                leanReads: pullLeanReads,
                leanF16: pullLeanF16,
                once: pullOnce,
                clip: pullClip,
                linked: pullLinked,
                oneEnc: pullOneEnc,
                ahead: pullAhead
            )
            : nil

        let report = BenchmarkReport(
            hardware: hardware,
            build: build,
            telemetry: telemetry,
            manifest: manifest,
            benchmarkModeLaunch: benchmarkModeLaunch,
            frameGenMode: fgMode,
            rectVertex: rectVertexSummary,
            meshPull: meshPullSummary,
            noBoundsComputeActive: noBoundsComputeActive,
            noFenceShaders: noFenceSeen ? noFenceShaderCount : nil,
            noFenceAll: noFenceAll,
            rtLaneMode: rtLaneMode,
            launchedExperiments: launchedExperiments,
            renderResolution: renderResolution ?? fallbackRenderResolution,
            reducedRTSwitches: reducedRTSwitches && (manifest?.rays == "1" || manifest?.rays == "compute"),
            worldDensityReduced: worldDensityReduced ? true : nil,
            redstoneModeHint: redstoneModeHint,
            totalGameplayWindows: gameplay.count,
            trimmedWarmupWindows: trimCount,
            measuredWindows: measured.count,
            sessionDurationSeconds: durationSeconds,
            fpsMedian: median(fpsValues),
            fpsMean: mean(fpsValues),
            fpsP10: percentile(fpsValues, 10.0),
            fpsMin: fpsValues.min() ?? 0,
            frameMsMedian: median(frameValues),
            frameMsMean: mean(frameValues),
            gpuMsMedian: median(gpuValues),
            gpuMsMean: mean(gpuValues),
            cpuGapMsMedian: median(cpuGapValues),
            p99MsMedian: p99Median,
            worstMsMax: measured.map(\.worstMs).max() ?? 0,
            hitchesTotal: hitchesTotal,
            over100MsTotal: over100Total,
            gpuErrorsMax: gpuErrorsMax,
            skippedTotal: skippedTotal,
            peakWrappedMiB: wrappedPeak,
            peakPhysicalMiB: physicalPeak,
            metalCompiler: metalCompiler,
            metalShardsRead: metalShardsRead,
            irHits: irHits,
            irMisses: irMisses,
            irMissesDelta: irMissesDelta,
            warmCache: warmCache
        )
        return .ready(report)
    }

    // MARK: - Formatting

    var measuredDurationSeconds: Double {
        Double(measuredWindows * 5)
    }

    var metricsLine: String {
        var extra = ""
        if let over = over100MsTotal {
            extra = ", \(over) frames >100 ms"
        }
        let low1Segment = fpsLow1.map { String(format: "1%% low %.1f, ", $0) } ?? ""
        return String(
            format: "%.2f avg / %.2f median native FPS (%.1f ms frame, %.1f ms GPU, %.1f ms CPU gap, %@p10 %.1f, slowest 5s %.1f%@)",
            fpsMean, fpsMedian, frameMsMedian, gpuMsMedian, cpuGapMsMedian, low1Segment, fpsP10, fpsMin, extra
        )
    }

    var stabilityLine: String {
        let measured = measuredDurationSeconds
        let total = max(sessionDurationSeconds, measured)
        var parts = ["\(Self.formatDuration(measured)) measured / \(Self.formatDuration(total)) total crash-free"]
        if let over = over100MsTotal {
            parts.append("\(over) frames >100 ms")
        }
        if telemetry.peakProcessTreeBytes > 0 {
            let gb = Double(telemetry.peakProcessTreeBytes) / 1_073_741_824.0
            parts.append(String(format: "%.2f GB peak RAM", gb))
        }
        if telemetry.sampleCount > 0 {
            let swapMiB = Int((Double(telemetry.swapDeltaBytes) / 1_048_576.0).rounded())
            parts.append("\(swapMiB) MiB swap delta")
            parts.append("thermal level \(telemetry.peakThermalLevel) (\(TelemetrySnapshot.thermalLabel(telemetry.peakThermalLevel)))")
        }
        parts.append("\(gpuErrorsMax) GPU errors")
        parts.append("\(hitchesTotal) hitches")
        if telemetry.sampleCount > 0 {
            parts.append(telemetry.powerSource)
        }
        return parts.joined(separator: ", ")
    }

    static func runtimeAnnotation(for host: String) -> String {
        if host.contains("arm64-mast") { return " (Zero Wine / Zero Rosetta)" }
        if host.contains("arm64-crossarch") { return " (ARM64 Wine CrossArch)" }
        if host.contains("arm64-fex") { return " (ARM64 Wine FEX)" }
        return ""
    }

    var visualsLine: String {
        guard let m = manifest else { return "" }
        var parts: [String] = []
        if let out = m.output {
            let resIn = (renderResolution?.isEmpty == false) ? renderResolution! : out
            parts.append("\(resIn)->\(out)")
        } else if let renderRes = renderResolution, !renderRes.isEmpty {
            parts.append(renderRes)
        }
        if let up = m.upscaler { parts.append(up) }
        if let rays = m.rays { parts.append("rays=\(rays)") }
        if let hdr = m.hdr, hdr != "0" { parts.append("hdr=\(hdr)") }
        return parts.joined(separator: ", ")
    }

    private static func jsonString(_ value: String) -> String {
        var out = "\""
        out.reserveCapacity(value.count + 2)
        for ch in value.unicodeScalars {
            switch ch {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if ch.value < 0x20 {
                    out += String(format: "\\u%04x", ch.value)
                } else {
                    out.unicodeScalars.append(ch)
                }
            }
        }
        out += "\""
        return out
    }

    private var mwBenchV22RTLabel: String {
        switch manifest?.rays {
        case "0": return "Off"
        case "1": return reducedRTSwitches ? "Reduced" : "Full"
        case "compute": return reducedRTSwitches ? "Reduced" : "Compute"
        default: return "Unknown"
        }
    }

    /// Frozen 9-field MW_BENCH_V22 single-line JSON contract for MetalWatch v2.2.
    var mwBenchV22Line: String? {
        guard let low1 = fpsLow1 else { return nil }
        let resOut = manifest?.output?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let rawIn = renderResolution?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let resIn = !rawIn.isEmpty ? rawIn : resOut
        guard !resIn.isEmpty else { return nil }

        var hwFields: [String] = ["\"chip\":\(Self.jsonString(hardware.shortChip))"]
        if let cores = hardware.gpuCores, cores > 0 {
            hwFields.append("\"gpu_cores\":\(cores)")
        }
        hwFields.append("\"ram_gb\":\(hardware.ramGB)")

        var extFields: [String] = []
        if !resOut.isEmpty {
            extFields.append("\"res_out\":\(Self.jsonString(resOut))")
        }
        if let fgDetail = frameGenMode.mwBenchV22Mode(manifestFG: manifest?.fg, hint: redstoneModeHint) {
            extFields.append("\"fg_mode\":\(Self.jsonString(fgDetail))")
        }
        let power = telemetry.powerSource.lowercased().contains("battery") ? "battery" : "ac"
        extFields.append("\"power\":\(Self.jsonString(power))")
        extFields.append(String(format: "\"p10\":%.1f", fpsP10))
        if let over = over100MsTotal {
            extFields.append("\"frames_gt100ms\":\(over)")
        }
        if telemetry.peakProcessTreeBytes > 0 {
            let gb = Double(telemetry.peakProcessTreeBytes) / 1_073_741_824.0
            extFields.append(String(format: "\"peak_ram_gb\":%.2f", gb))
        }
        if telemetry.sampleCount > 0 {
            let swapMiB = Int((Double(telemetry.swapDeltaBytes) / 1_048_576.0).rounded())
            extFields.append("\"swap_mb\":\(swapMiB)")
        }
        extFields.append("\"gpu_err\":\(gpuErrorsMax)")

        let durationS = Int(measuredDurationSeconds.rounded())
        let fgVal = frameGenMode.isEnabled ? 1 : 0
        let density = isWorldDensityReduced ? "reduced" : "full"
        let json = "{"
            + "\"hardware\":{\(hwFields.joined(separator: ","))},"
            + String(format: "\"fps_avg\":%.2f,", fpsMean)
            + String(format: "\"fps_median\":%.2f,", fpsMedian)
            + String(format: "\"low1\":%.1f,", low1)
            + "\"res_in\":\(Self.jsonString(resIn)),"
            + "\"rt\":\(Self.jsonString(mwBenchV22RTLabel)),"
            + "\"duration_s\":\(durationS),"
            + "\"fg\":\(fgVal),"
            + "\"world_density\":\(Self.jsonString(density)),"
            + "\"extended\":{\(extFields.joined(separator: ","))}"
            + "}"
        return "MW_BENCH_V22 \(json)"
    }

    private var profileDropdownValue: String {
        if manifest?.console == "series-x" { return "Xbox Series X" }
        return "Xbox Series S"
    }

    private var rayTracingDropdownValue: String {
        switch manifest?.rays {
        case "1":
            return reducedRTSwitches
                ? "Reduced switches (RT distance, cadence or alpha)"
                : "Hardware Metal RT (M3+ ray queries - Full or Indoors)"
        case "compute":
            return reducedRTSwitches
                ? "Reduced switches (RT distance, cadence or alpha)"
                : "Software / Compute BVH RT (default translated compute RT)"
        case "0":
            return "RT / BVH Disabled (RT Off / BVH_BUILDER=0)"
        default:
            return "Stock defaults / Not sure"
        }
    }

    private var sourceURLFieldValue: String {
        let base = "https://github.com/dartersfloss/hayt"
        if let sha = build.gitShortSHA, !sha.isEmpty {
            return "\(base) (v\(build.appVersion), commit \(sha)\(build.gitDirty ? ", modified" : ""))"
        }
        return "\(base) (v\(build.appVersion))"
    }

    private var buildTypeDropdownValue: String {
        build.gitDirty
            ? "Custom build (open PRs, local patches, or custom branch)"
            : "Stock release / unmodified main"
    }

    var frameGenDescription: String {
        if frameGenMode == .redstone,
           let variant = FrameGenMode.redstoneVariantLabel(from: manifest?.fg, hint: redstoneModeHint) {
            return "AMD Redstone FG ON (\(variant); rendered-only native FPS reported; includes FG GPU cost)"
        }
        return frameGenMode.description
    }

    var markdown: String {
        let cacheState = warmCache ? "WARM" : "COLD"
        let heading = frameGenMode.isEnabled
            ? "### Hayt Session Report (Text Only, Rendered-Only Native FPS)"
            : "### Hayt Benchmark Report (Text Only, FG Off)"
        var lines: [String] = [
            heading,
            "",
            "- **Hardware:** \(hardware.oneLine)",
            "- **Build:** Hayt \(build.displayString)",
            "- **Source:** \(sourceURLFieldValue)",
        ]
        if let host = manifest?.host {
            lines.append("- **Runtime / Host:** `\(host)`\(Self.runtimeAnnotation(for: host))")
        }
        if let profile = manifest?.profile {
            lines.append("- **Profile:** `\(profile)` (\(profileDropdownValue))")
        }
        if !visualsLine.isEmpty {
            lines.append("- **Visuals:** \(visualsLine)")
        }
        lines.append("- **Frame Generation:** \(frameGenDescription)")
        lines.append("- **Cache Status:** \(cacheState)" + (metalShardsRead.map { " (\($0) Metal shards read\(metalCompiler.map { ", \($0)" } ?? ""))" } ?? ""))
        if let rv = rectVertex {
            lines.append("- **Rectangle Vertex Path:** active (made=\(rv.made), skipped=\(rv.skipped), errors=\(rv.errors))")
        }
        if let mp = meshPull {
            var parts = ["mode=\(mp.modeLabel)", "step=\(mp.stepTag)"]
            let moreTags = [(mp.clip == true ? "clip" : nil), (mp.linked == true ? "linked" : nil)].compactMap { $0 }
            if !moreTags.isEmpty {
                parts.append("more=\(moreTags.joined(separator: ","))")
            } else if mp.clip == false && mp.linked == false {
                parts.append("more=off")
            }
            if mp.leanReads == true && mp.leanF16 == true {
                parts.append("lean=reads,f16")
            } else if mp.leanReads == true {
                parts.append("lean=reads")
            } else if mp.leanF16 == true {
                parts.append("lean=f16")
            }
            if mp.once == true {
                parts.append("once=1")
            }
            if mp.oneEnc == true {
                parts.append("one_enc=1")
            }
            if mp.ahead == true {
                parts.append("ahead=1")
            }
            if let peak = mp.peakRingMiB, let cap = mp.ringCapacityMiB {
                parts.append(String(format: "peak %.1f / %d MiB", peak, cap))
            }
            if mp.windows > 0 {
                parts.append("draws=\(mp.totalDraws)")
                parts.append("dropped=\(mp.totalDropped)")
            }
            lines.append("- **Compute Mesh-Pull:** active (\(parts.joined(separator: ", ")))")
        }
        if !activeExperimentTags.isEmpty {
            var details = activeExperimentTags
            let nfTag = noFenceAll ? "nofence-all" : "nofence"
            if let nf = noFenceShaders, nf > 0, let idx = details.firstIndex(of: nfTag) {
                details[idx] = "\(nfTag) (\(nf) shaders)"
            }
            lines.append("- **Active Experiments:** \(details.joined(separator: ", "))")
        }
        lines.append("")
        lines.append("**Native Performance (\(measuredWindows) measured 5s windows, \(trimmedWarmupWindows) warmup trimmed of \(totalGameplayWindows) total):**")
        lines.append("- \(metricsLine)")
        if let p99 = p99MsMedian, let low1 = fpsLow1 {
            let over = over100MsTotal ?? 0
            lines.append(String(format: "- Frame pacing: 1%% low %.1f FPS (p99 %.1f ms), worst %.0f ms, %d frames >100 ms, skipped=%d", low1, p99, worstMsMax, over, skippedTotal))
        } else if let p99 = p99MsMedian {
            let over = over100MsTotal ?? 0
            lines.append(String(format: "- Frame pacing: p99 %.1f ms, worst %.0f ms, %d frames >100 ms, skipped=%d", p99, worstMsMax, over, skippedTotal))
        } else if let over = over100MsTotal {
            lines.append(String(format: "- Frame pacing: worst %.0f ms, %d frames >100 ms, skipped=%d", worstMsMax, over, skippedTotal))
        } else {
            lines.append(String(format: "- Frame pacing: worst %.0f ms, skipped=%d", worstMsMax, skippedTotal))
        }
        lines.append("")
        lines.append("**Stability & Memory:**")
        lines.append("- \(stabilityLine)")
        if let wrapped = peakWrappedMiB, let physical = peakPhysicalMiB {
            lines.append("- Peak GPU memory: wrapped=\(wrapped) MiB, physical=\(physical) MiB")
        }
        if let hits = irHits, let misses = irMisses {
            let delta = irMissesDelta.map { ", steady-state delta=+\($0)" } ?? ""
            lines.append("- Shader IR cache: hits=\(hits), misses=\(misses)\(delta)")
        }
        var fenceLines: [String] = []
        if let rawManifest = manifest?.rawLine {
            fenceLines.append(Self.sanitize(rawManifest))
        }
        if let v22 = mwBenchV22Line {
            fenceLines.append(v22)
        }
        if !fenceLines.isEmpty {
            lines.append("")
            lines.append("```text")
            lines.append(contentsOf: fenceLines)
            lines.append("```")
        }
        return Self.sanitize(lines.joined(separator: "\n"))
    }

    func experimentIssueURL(
        overrideBase: String? = nil,
        baseline: BaselineSnapshot? = nil,
        feedback: ExperimentFeedback? = nil,
        now: Date = Date()
    ) -> URL? {
        let baseRaw: String
        if let override = overrideBase?.trimmingCharacters(in: .whitespacesAndNewlines), !override.isEmpty {
            guard override.hasPrefix("https://") else { return nil }
            baseRaw = override
        } else {
            baseRaw = Self.haytIssueBaseURL
        }
        guard var components = URLComponents(string: baseRaw), components.scheme == "https" else {
            return nil
        }

        let chip = hardware.shortChip.isEmpty ? "Apple Silicon" : hardware.shortChip
        let resTag = manifest?.output ?? "native"
        let tags = activeExperimentTags.isEmpty ? ["baseline"] : activeExperimentTags
        let comparison = baseline.flatMap { compare(against: $0, now: now) }
        let titleMetric = comparison?.titleSummary ?? String(format: "%.2f med native FPS", fpsMedian)
        let title = String(
            format: "[Experiment Test] %@ (%d GB) %@: %@ — %@",
            chip,
            hardware.ramGB,
            resTag,
            titleMetric,
            tags.joined(separator: ", ")
        )
        var labels = ["experiment", "benchmark"]
        if meshPull != nil { labels.append("mesh-pull") }
        let sourceCard = "Hayt.app Help Improve Hayt (\(build.displayString))"
        var reportBlocks: [String] = [
            "<!-- hayt-experiment-card: \(gpuFamilyTag) -->",
            "- **Submitted from:** \(sourceCard)",
            "",
        ]
        if let comparison {
            reportBlocks.append(comparison.markdownTable)
            reportBlocks.append("")
        } else if !warmCache {
            reportBlocks.append("> **Baseline:** Not compared (this run used a cold shader cache).")
            reportBlocks.append("")
        } else {
            reportBlocks.append("> **Baseline:** No matching warm baseline on file yet for this host/profile/output.")
            reportBlocks.append("")
        }
        reportBlocks.append(markdown)
        let reportBody = Self.sanitize(reportBlocks.joined(separator: "\n"))

        var items: [URLQueryItem] = [
            URLQueryItem(name: "template", value: "experiment-test.yml"),
            URLQueryItem(name: "labels", value: labels.joined(separator: ",")),
            URLQueryItem(name: "title", value: title),
            URLQueryItem(name: "source_card", value: sourceCard),
        ]
        if let visuals = feedback?.visuals {
            items.append(URLQueryItem(name: "visuals", value: visuals.rawValue))
        }
        if let stability = feedback?.stability {
            items.append(URLQueryItem(name: "stability", value: stability.rawValue))
        }
        if let rawNote = feedback?.notes.trimmingCharacters(in: .whitespacesAndNewlines), !rawNote.isEmpty {
            let cleanNote = String(Self.sanitize(rawNote).prefix(800))
            items.append(URLQueryItem(name: "notes", value: cleanNote))
        }
        items.append(URLQueryItem(name: "report", value: reportBody))
        components.queryItems = items
        if let encoded = components.percentEncodedQuery {
            components.percentEncodedQuery = encoded.replacingOccurrences(of: "+", with: "%2B")
        }
        return components.url
    }

    func meshPullIssueURL(overrideBase: String? = nil) -> URL? {
        let baseRaw: String
        if let override = overrideBase?.trimmingCharacters(in: .whitespacesAndNewlines), !override.isEmpty {
            guard override.hasPrefix("https://") else { return nil }
            baseRaw = override
        } else {
            baseRaw = Self.haytIssueBaseURL
        }
        guard var components = URLComponents(string: baseRaw), components.scheme == "https" else {
            return nil
        }

        let chip = hardware.shortChip.isEmpty ? "Apple Silicon" : hardware.shortChip
        let resTag = manifest?.output ?? "native"
        let modeTag = meshPull.map { "mesh-pull \($0.stepTag)" } ?? "baseline off"
        let title = String(
            format: "[M1/M2 Mesh-Pull Test] %@ / %d GB: %@ — %.2f med native FPS (%@)",
            chip,
            hardware.ramGB,
            resTag,
            fpsMedian,
            modeTag
        )
        let body = Self.sanitize([
            "- **Visuals** (any missing geometry, black patches, flicker, or Z-fighting?):",
            "- **Baseline comparison** (optional — turn Mesh-Pull Off, play the same spot ~30s, and paste Copy Report here):",
            "- **Notes:**",
            "",
            "---",
            "",
            markdown,
        ].joined(separator: "\n"))
        components.queryItems = [
            URLQueryItem(name: "title", value: title),
            URLQueryItem(name: "labels", value: "mesh-pull,benchmark"),
            URLQueryItem(name: "body", value: body),
        ]
        if let encoded = components.percentEncodedQuery {
            components.percentEncodedQuery = encoded.replacingOccurrences(of: "+", with: "%2B")
        }
        return components.url
    }

    func submitURL(overrideBase: String? = ProcessInfo.processInfo.environment["HAYT_BENCHMARK_SUBMIT_URL"]) -> URL? {
        let baseRaw: String
        if let override = overrideBase?.trimmingCharacters(in: .whitespacesAndNewlines), !override.isEmpty {
            guard override.hasPrefix("https://") else { return nil }
            baseRaw = override
        } else {
            baseRaw = Self.defaultSubmitBaseURL
        }
        guard var components = URLComponents(string: baseRaw), components.scheme == "https" else {
            return nil
        }

        let resTag = manifest?.output ?? "native"
        let fgSuffix = frameGenMode.isEnabled ? " (FG on)" : ""
        let title = String(
            format: "[Mac Test] Hayt on %@ / %d GB: %@ / %.2f median native FPS%@",
            hardware.shortChip.isEmpty ? "Apple Silicon" : hardware.shortChip,
            hardware.ramGB,
            resTag,
            fpsMedian,
            fgSuffix
        )
        // Clean-room policy: omit `track` because upstream dropdown strings embed
        // third-party port names; the Hayt runtime is documented in `notes`.
        let notesText = Self.truncateCleanly(markdown, maxLength: 2400)
        components.queryItems = [
            URLQueryItem(name: "template", value: "benchmark_report.yml"),
            URLQueryItem(name: "labels", value: "benchmark"),
            URLQueryItem(name: "title", value: title),
            URLQueryItem(name: "project", value: "Hayt"),
            URLQueryItem(name: "source_url", value: sourceURLFieldValue),
            URLQueryItem(name: "build_type", value: buildTypeDropdownValue),
            URLQueryItem(name: "hardware", value: hardware.oneLine),
            URLQueryItem(name: "profile", value: profileDropdownValue),
            URLQueryItem(name: "ray_tracing", value: rayTracingDropdownValue),
            URLQueryItem(name: "fg_mode", value: frameGenMode.metalWatchDropdownValue),
            URLQueryItem(name: "metrics", value: metricsLine),
            URLQueryItem(name: "stability", value: stabilityLine),
            URLQueryItem(name: "visuals", value: visualsLine),
            URLQueryItem(name: "notes", value: notesText),
        ]
        // URLComponents leaves literal '+' unescaped in query values, which GitHub form
        // prefill decodes as a space (e.g. "delta=+1" -> "delta= 1").
        if let encoded = components.percentEncodedQuery {
            components.percentEncodedQuery = encoded.replacingOccurrences(of: "+", with: "%2B")
        }
        return components.url
    }
}

// MARK: - Baseline Persistence & Experiment Comparison

struct BaselineSnapshot: Codable, Equatable {
    var matchKey: String
    var recordedAt: Date
    var appVersion: String
    var gitShortSHA: String?
    var profile: String
    var warmCache: Bool
    var measuredWindows: Int
    var sessionDurationSeconds: Double
    var fpsMedian: Double
    var fpsMean: Double
    var fpsP10: Double
    var gpuMsMedian: Double
    var worstMsMax: Double
    var peakRamGB: Double?
    var peakWrappedMiB: Int?
    var peakPhysicalMiB: Int?
    var swapDeltaMiB: Double
    var gpuErrorsMax: Int
    var hitchesTotal: Int
    var manifestRaw: String?

    init?(report: BenchmarkReport, recordedAt: Date = Date()) {
        guard report.isEligibleBaseline, let key = report.baselineMatchKey else { return nil }
        self.matchKey = key
        self.recordedAt = recordedAt
        self.appVersion = report.build.appVersion
        self.gitShortSHA = report.build.gitShortSHA
        self.profile = report.manifest?.profile ?? "default"
        self.warmCache = report.warmCache
        self.measuredWindows = report.measuredWindows
        self.sessionDurationSeconds = report.sessionDurationSeconds
        self.fpsMedian = report.fpsMedian
        self.fpsMean = report.fpsMean
        self.fpsP10 = report.fpsP10
        self.gpuMsMedian = report.gpuMsMedian
        self.worstMsMax = report.worstMsMax
        self.peakRamGB = report.peakRamGB
        self.peakWrappedMiB = report.peakWrappedMiB
        self.peakPhysicalMiB = report.peakPhysicalMiB
        self.swapDeltaMiB = Double(report.telemetry.swapDeltaBytes) / 1_048_576.0
        self.gpuErrorsMax = report.gpuErrorsMax
        self.hitchesTotal = report.hitchesTotal
        self.manifestRaw = report.manifest.map { BenchmarkReport.sanitize($0.rawLine) }
    }
}

enum BaselineStore {
    static let maxEntries = 32

    static let defaultFileURL: URL = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Application Support/Hayt/baselines.json")

    static func load(from url: URL = defaultFileURL) -> [String: BaselineSnapshot] {
        guard let data = try? Data(contentsOf: url) else { return [:] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return (try? decoder.decode([String: BaselineSnapshot].self, from: data)) ?? [:]
    }

    @discardableResult
    static func record(
        _ report: BenchmarkReport,
        at url: URL = defaultFileURL,
        now: Date = Date()
    ) -> BaselineSnapshot? {
        guard let snap = BaselineSnapshot(report: report, recordedAt: now) else { return nil }
        var map = load(from: url)
        map[snap.matchKey] = snap
        if map.count > maxEntries {
            let kept = map.values.sorted { $0.recordedAt > $1.recordedAt }.prefix(maxEntries)
            map = Dictionary(uniqueKeysWithValues: kept.map { ($0.matchKey, $0) })
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(map) {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: url, options: .atomic)
        }
        return snap
    }

    static func matching(for report: BenchmarkReport, at url: URL = defaultFileURL) -> BaselineSnapshot? {
        guard report.warmCache, let key = report.baselineMatchKey else { return nil }
        guard let snap = load(from: url)[key], snap.warmCache else { return nil }
        return snap
    }
}

struct ExperimentComparison: Equatable {
    var baseline: BaselineSnapshot
    var fpsMedian: Double
    var fpsP10: Double
    var gpuMsMedian: Double
    var peakRamGB: Double?
    var peakWrappedMiB: Int?
    var peakPhysicalMiB: Int?
    var gpuErrorsMax: Int
    var hitchesTotal: Int
    var fpsDelta: Double
    var fpsDeltaPct: Double
    var gpuMsDelta: Double
    var gpuMsDeltaPct: Double
    var p10Delta: Double
    var peakRamDeltaGB: Double?
    var wrappedDeltaMiB: Int?
    var physicalDeltaMiB: Int?
    var fpsCappedNear30: Bool
    var baselineAgeLabel: String

    var isNetImprovement: Bool {
        guard gpuErrorsMax == 0 else { return false }
        if fpsCappedNear30 {
            return gpuMsDelta <= -0.5
        }
        return (fpsDelta >= 0.5 || fpsDeltaPct >= 2.0) || (fpsDelta >= -0.3 && gpuMsDelta <= -1.0)
    }

    var titleSummary: String {
        let ramSuffix: String = {
            guard let d = peakRamDeltaGB, abs(d) >= 0.05 else { return "" }
            return String(format: ", %+.2f GB RAM", d)
        }()
        if fpsCappedNear30 {
            return String(format: "%.2f med FPS (30-cap; %+.1f ms GPU%@)", fpsMedian, gpuMsDelta, ramSuffix)
        }
        return String(
            format: "%.2f → %.2f med FPS (%+.1f%%, %+.1f ms GPU%@)",
            baseline.fpsMedian, fpsMedian, fpsDeltaPct, gpuMsDelta, ramSuffix
        )
    }

    var compactBannerSummary: String {
        var parts: [String] = []
        if fpsCappedNear30 {
            parts.append("30 fps cap")
            parts.append(String(format: "%+.1f ms GPU (%+.1f%%)", gpuMsDelta, gpuMsDeltaPct))
        } else {
            parts.append(String(format: "%+.1f%% FPS", fpsDeltaPct))
            parts.append(String(format: "%+.1f ms GPU", gpuMsDelta))
        }
        if let d = peakRamDeltaGB, abs(d) >= 0.05 {
            parts.append(String(format: "%+.2f GB RAM", d))
        }
        return "\(parts.joined(separator: " · ")) vs warm baseline (\(baselineAgeLabel))"
    }

    var markdownTable: String {
        var lines: [String] = [
            "### Baseline vs Experiments (Matched Warm Cache)",
            "",
            "Matched warm baseline (`\(baseline.profile)`, \(baseline.measuredWindows) windows, recorded \(baselineAgeLabel)):",
        ]
        if fpsCappedNear30 {
            lines.append("_Note: Both runs are near the 30 fps cap — compare GPU time (ms) and RAM for headroom._")
        }
        lines.append("")
        lines.append("| Metric | Baseline (Off) | Experiments (On) | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        lines.append(String(
            format: "| Native FPS (median) | %.2f | %.2f | %+.2f (%+.1f%%) |",
            baseline.fpsMedian, fpsMedian, fpsDelta, fpsDeltaPct
        ))
        lines.append(String(
            format: "| Native FPS (p10) | %.2f | %.2f | %+.2f |",
            baseline.fpsP10, fpsP10, p10Delta
        ))
        lines.append(String(
            format: "| GPU time (median) | %.1f ms | %.1f ms | %+.1f ms (%+.1f%%) |",
            baseline.gpuMsMedian, gpuMsMedian, gpuMsDelta, gpuMsDeltaPct
        ))
        if let bRam = baseline.peakRamGB, let eRam = peakRamGB, let dRam = peakRamDeltaGB {
            lines.append(String(
                format: "| Peak RAM | %.2f GB | %.2f GB | %+.2f GB |",
                bRam, eRam, dRam
            ))
        }
        if let bw = baseline.peakWrappedMiB, let bp = baseline.peakPhysicalMiB,
           let ew = peakWrappedMiB, let ep = peakPhysicalMiB,
           let dw = wrappedDeltaMiB, let dp = physicalDeltaMiB {
            lines.append(String(
                format: "| Peak GPU (wrapped / physical) | %d / %d MiB | %d / %d MiB | %+d / %+d MiB |",
                bw, bp, ew, ep, dw, dp
            ))
        }
        lines.append(String(
            format: "| GPU errors / hitches | %d / %d | %d / %d | %+d / %+d |",
            baseline.gpuErrorsMax, baseline.hitchesTotal,
            gpuErrorsMax, hitchesTotal,
            gpuErrorsMax - baseline.gpuErrorsMax, hitchesTotal - baseline.hitchesTotal
        ))
        return lines.joined(separator: "\n")
    }
}

struct ExperimentRecoveryAdvice: Equatable {
    enum Action: Equatable {
        case stepDownMeshPull(Settings.MeshPullStep)
        case turnAllOff
        case openTroubleshoot

        var buttonTitle: String {
            switch self {
            case .stepDownMeshPull(.lowRAM): "Step down to 256 MiB"
            case .stepDownMeshPull(.safeFull): "Step down to Safe full"
            case .stepDownMeshPull(.depthOnly): "Step down to Depth only"
            case .stepDownMeshPull(.full): "Use Full Mesh-Pull"
            case .turnAllOff: "Turn All Off"
            case .openTroubleshoot: "Troubleshoot"
            }
        }
    }

    var headline: String
    var detail: String
    var primaryAction: Action
    var secondaryAction: Action?

    static func evaluate(
        report: BenchmarkReport,
        comparison: ExperimentComparison?,
        exitCode: Int?,
        feedback: ExperimentFeedback?,
        currentMeshPull: Settings.MeshPullStep?
    ) -> ExperimentRecoveryAdvice? {
        let hasGpuError = report.gpuErrorsMax > 0
        let crashed = (exitCode ?? 0) != 0 || feedback?.stability == .crashed
        let droppedMesh = (report.meshPull?.totalDropped ?? 0) > 0
        let badVisuals = feedback?.visuals == .minorGlitches || feedback?.visuals == .broken
        let regressed = comparison.map { !$0.isNetImprovement && ($0.fpsDelta <= -0.5 || $0.gpuMsDelta >= 1.0) } ?? false

        guard hasGpuError || crashed || droppedMesh || badVisuals || regressed else {
            return nil
        }

        let headline: String
        if crashed {
            headline = "Run ended unexpectedly with tests active"
        } else if hasGpuError {
            headline = "GPU errors detected (\(report.gpuErrorsMax))"
        } else if droppedMesh {
            headline = "Mesh-Pull ring dropped geometry"
        } else if badVisuals {
            headline = "Visual issue reported"
        } else {
            headline = "Slower than your baseline"
        }

        if let mpStep = currentMeshPull {
            switch mpStep {
            case .full:
                return ExperimentRecoveryAdvice(
                    headline: headline,
                    detail: "Try stepping Mesh-Pull down to the 256 MiB ring (or turn all tests off) after reporting this run.",
                    primaryAction: .stepDownMeshPull(.lowRAM),
                    secondaryAction: .turnAllOff
                )
            case .lowRAM:
                return ExperimentRecoveryAdvice(
                    headline: headline,
                    detail: "Try stepping Mesh-Pull down to Safe full (plain mesh only) or turn all tests off after reporting.",
                    primaryAction: .stepDownMeshPull(.safeFull),
                    secondaryAction: .turnAllOff
                )
            case .safeFull:
                return ExperimentRecoveryAdvice(
                    headline: headline,
                    detail: "Try stepping Mesh-Pull down to Depth only or turn all tests off after reporting.",
                    primaryAction: .stepDownMeshPull(.depthOnly),
                    secondaryAction: .turnAllOff
                )
            case .depthOnly:
                break
            }
        }

        if report.activeExperimentTags.count > 1 {
            return ExperimentRecoveryAdvice(
                headline: headline,
                detail: "Report this run in Step 1 first, then turn all tests off or re-test one toggle at a time to isolate the cause.",
                primaryAction: .turnAllOff,
                secondaryAction: .openTroubleshoot
            )
        }

        return ExperimentRecoveryAdvice(
            headline: headline,
            detail: "Report this run in Step 1 first, then turn the test off to return to your baseline.",
            primaryAction: .turnAllOff,
            secondaryAction: .openTroubleshoot
        )
    }
}

struct PostSessionCTAState: Equatable {
    var showExperimentStep: Bool
    var experimentReported: Bool
    var metalWatchSubmitted: Bool
    var isNetImprovement: Bool
    var hasIssueFeedback: Bool = false

    var pulseExperimentButton: Bool {
        showExperimentStep && !experimentReported
    }

    var pulseMetalWatchButton: Bool {
        isNetImprovement && !hasIssueFeedback && !metalWatchSubmitted && (!showExperimentStep || experimentReported)
    }

    var experimentButtonTitle: String {
        experimentReported ? "1. Reported to Hayt" : "1. Report to Hayt ↗"
    }

    var metalWatchButtonTitle: String {
        if metalWatchSubmitted {
            return showExperimentStep ? "2. Submitted to MetalWatch" : "Submitted to MetalWatch"
        }
        return showExperimentStep ? "2. Submit to MetalWatch ↗" : "Submit to MetalWatch ↗"
    }
}

struct ExperimentFeedback: Equatable {
    enum VisualsRating: String, CaseIterable, Identifiable {
        case clean = "Clean — no visual glitches"
        case minorGlitches = "Minor glitches (flicker, pop-in, or small artifacts)"
        case broken = "Broken — major artifacts or missing geometry"

        var id: String { rawValue }
    }

    enum StabilityRating: String, CaseIterable, Identifiable {
        case smooth = "Crash-free & smooth"
        case stutters = "Crash-free with stutters or hitches"
        case crashed = "Crashed, hung, or GPU reset"

        var id: String { rawValue }
    }

    var visuals: VisualsRating? = nil
    var stability: StabilityRating? = nil
    var notes: String = ""
}

// MARK: - Persistent Session History & Past Log Discovery

struct PastSessionRecord: Codable, Equatable, Identifiable {
    enum Source: String, Codable, Equatable {
        case launcherHistory
        case benchLogs
        case cliLastSession
        case imported

        var badgeLabel: String {
            switch self {
            case .launcherHistory: "Saved"
            case .benchLogs: "bench-logs"
            case .cliLastSession: "CLI"
            case .imported: "Imported"
            }
        }
    }

    var id: String
    var recordedAt: Date
    var source: Source
    var sourcePath: String?
    var submittedToMetalWatch: Bool
    var submittedAt: Date?
    var report: BenchmarkReport

    var dedupFingerprint: String {
        let profileOrEff = report.manifest?.effective ?? report.manifest?.profile ?? "default"
        let fpsKey = Int((report.fpsMedian * 100).rounded())
        let durKey = Int((report.sessionDurationSeconds / 10).rounded())
        return "\(profileOrEff)|\(report.totalGameplayWindows)|\(fpsKey)|\(durKey)"
    }
}

enum SessionHistoryStore {
    static let maxEntries = 25

    static let defaultFileURL: URL = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Application Support/Hayt/session-history.json")

    static func load(from url: URL = defaultFileURL) -> [PastSessionRecord] {
        guard let data = try? Data(contentsOf: url) else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = (try? decoder.decode([PastSessionRecord].self, from: data)) ?? []
        return decoded.sorted { $0.recordedAt > $1.recordedAt }
    }

    static func save(_ records: [PastSessionRecord], to url: URL = defaultFileURL) {
        let sorted = Array(records.sorted { $0.recordedAt > $1.recordedAt }.prefix(maxEntries))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(sorted) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }

    @discardableResult
    static func record(
        report: BenchmarkReport,
        source: PastSessionRecord.Source = .launcherHistory,
        sourcePath: String? = nil,
        submitted: Bool = false,
        at url: URL = defaultFileURL,
        now: Date = Date()
    ) -> PastSessionRecord {
        let normalizedPath = sourcePath.map { URL(fileURLWithPath: $0).standardizedFileURL.path }
        let candidate = PastSessionRecord(
            id: UUID().uuidString,
            recordedAt: now,
            source: source,
            sourcePath: normalizedPath,
            submittedToMetalWatch: submitted,
            submittedAt: submitted ? now : nil,
            report: report
        )
        var list = load(from: url)
        var preservedSubmitted = submitted
        var preservedSubmittedAt: Date? = submitted ? now : nil
        var preservedID = candidate.id
        var preservedRecordedAt = now

        list.removeAll { existing in
            let samePath = normalizedPath != nil && existing.sourcePath == normalizedPath
            let sameFP = existing.dedupFingerprint == candidate.dedupFingerprint
            if samePath || sameFP {
                if existing.submittedToMetalWatch {
                    preservedSubmitted = true
                    preservedSubmittedAt = existing.submittedAt ?? now
                }
                if samePath {
                    preservedID = existing.id
                    preservedRecordedAt = max(existing.recordedAt, now)
                }
                return true
            }
            return false
        }

        let final = PastSessionRecord(
            id: preservedID,
            recordedAt: source == .imported ? now : preservedRecordedAt,
            source: source,
            sourcePath: normalizedPath,
            submittedToMetalWatch: preservedSubmitted,
            submittedAt: preservedSubmittedAt,
            report: report
        )
        list.insert(final, at: 0)
        save(list, to: url)
        return final
    }

    @discardableResult
    static func markSubmitted(
        _ record: PastSessionRecord,
        at url: URL = defaultFileURL,
        now: Date = Date()
    ) -> [PastSessionRecord] {
        var list = load(from: url)
        if let idx = list.firstIndex(where: {
            $0.id == record.id
                || (record.sourcePath != nil && $0.sourcePath == record.sourcePath)
                || $0.dedupFingerprint == record.dedupFingerprint
        }) {
            list[idx].submittedToMetalWatch = true
            list[idx].submittedAt = now
        } else {
            var copy = record
            copy.submittedToMetalWatch = true
            copy.submittedAt = now
            list.insert(copy, at: 0)
        }
        save(list, to: url)
        return load(from: url)
    }

    @discardableResult
    static func remove(id: String, at url: URL = defaultFileURL) -> [PastSessionRecord] {
        var list = load(from: url)
        list.removeAll { $0.id == id }
        save(list, to: url)
        return load(from: url)
    }
}

enum PastSessionDiscovery {
    struct LogImportError: Error, LocalizedError, Equatable {
        var message: String
        var errorDescription: String? { message }
    }

    static let maxLogBytes: UInt64 = 64 * 1024 * 1024

    static func defaultCLILastSessionLog(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let xdg = environment["XDG_CACHE_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !xdg.isEmpty {
            return URL(fileURLWithPath: xdg).appendingPathComponent("hayt/last-session.log")
        }
        let home = environment["HOME"].flatMap { $0.isEmpty ? nil : $0 } ?? NSHomeDirectory()
        return URL(fileURLWithPath: home).appendingPathComponent(".cache/hayt/last-session.log")
    }

    static func parseFromLogFile(
        url: URL,
        hardware: BenchmarkHardware,
        build: BuildMeta,
        source: PastSessionRecord.Source = .imported
    ) -> Result<PastSessionRecord, LogImportError> {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        let target: URL
        if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
            target = url.appendingPathComponent("hayt.log")
        } else {
            target = url
        }
        guard fm.fileExists(atPath: target.path) else {
            return .failure(LogImportError(message: "Log file not found: \(target.lastPathComponent)"))
        }
        let attrs = (try? fm.attributesOfItem(atPath: target.path)) ?? [:]
        let fileSize = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        if fileSize > maxLogBytes {
            return .failure(LogImportError(message: "Log file is larger than 64 MiB and cannot be imported directly."))
        }
        guard let data = try? Data(contentsOf: target) else {
            return .failure(LogImportError(message: "Could not read log file: \(target.lastPathComponent)"))
        }
        let text = String(decoding: data, as: UTF8.self)
        guard text.contains("metal frame summary") else {
            return .failure(LogImportError(message: "No gameplay telemetry found in this log (setup or prewarm log)."))
        }

        let clean = BenchmarkReport.stripANSI(text)
        var firstTs: Date?
        var lastTs: Date?
        for rawLine in clean.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if let ts = BenchmarkReport.parseISOTimestamp(trimmed) {
                if firstTs == nil { firstTs = ts }
                lastTs = ts
            }
        }
        let modDate = (attrs[.modificationDate] as? Date) ?? Date()
        let recordedAt = lastTs ?? modDate
        let startTs = firstTs ?? recordedAt
        let endTs: Date? = (firstTs != nil && lastTs != nil && lastTs! > firstTs!) ? lastTs : nil
        let telemetry = TelemetrySnapshot(
            startedAt: startTs,
            endedAt: endTs,
            peakProcessTreeBytes: 0,
            initialSwapBytes: 0,
            peakSwapBytes: 0,
            peakThermalLevel: 0,
            powerSource: hardware.powerSource,
            sampleCount: 0
        )
        let parsed = BenchmarkReport.parse(
            logText: text,
            telemetry: telemetry,
            hardware: hardware,
            build: build,
            benchmarkModeLaunch: false,
            launchedExperiments: []
        )
        switch parsed {
        case .ready(let report):
            let normalized = target.standardizedFileURL.path
            return .success(
                PastSessionRecord(
                    id: UUID().uuidString,
                    recordedAt: recordedAt,
                    source: source,
                    sourcePath: normalized,
                    submittedToMetalWatch: false,
                    submittedAt: nil,
                    report: report
                )
            )
        case .insufficientData(let count):
            return .failure(LogImportError(message: "Not enough gameplay windows in this log (found \(count), need at least 2)."))
        }
    }

    static func discover(
        historyURL: URL = SessionHistoryStore.defaultFileURL,
        benchLogsDir: URL,
        cliLastSessionLog: URL = defaultCLILastSessionLog(),
        hardware: BenchmarkHardware = .current(),
        build: BuildMeta,
        dismissedPaths: Set<String> = [],
        maxDiskLogs: Int = 25
    ) -> [PastSessionRecord] {
        let fm = FileManager.default
        var results = SessionHistoryStore.load(from: historyURL)
        var seenPaths = dismissedPaths
        var seenFingerprints = Set<String>()
        for rec in results {
            if let p = rec.sourcePath {
                seenPaths.insert(URL(fileURLWithPath: p).standardizedFileURL.path)
            }
            seenFingerprints.insert(rec.dedupFingerprint)
        }

        var candidates: [(URL, PastSessionRecord.Source, Date)] = []
        if let entries = try? fm.contentsOfDirectory(
            at: benchLogsDir,
            includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) {
            var logEntries: [(URL, Date, UInt64)] = []
            for entry in entries where entry.pathExtension.lowercased() == "log" {
                let vals = try? entry.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
                let size = UInt64(vals?.fileSize ?? 0)
                guard size >= 512, size <= maxLogBytes else { continue }
                let mtime = vals?.contentModificationDate ?? .distantPast
                logEntries.append((entry, mtime, size))
            }
            logEntries.sort { $0.1 > $1.1 }
            for item in logEntries.prefix(maxDiskLogs) {
                candidates.append((item.0, .benchLogs, item.1))
            }
        }

        if fm.fileExists(atPath: cliLastSessionLog.path) {
            let vals = try? cliLastSessionLog.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
            let size = UInt64(vals?.fileSize ?? 0)
            if size >= 512, size <= maxLogBytes {
                candidates.append((cliLastSessionLog, .cliLastSession, vals?.contentModificationDate ?? .distantPast))
            }
        }

        for (url, source, _) in candidates {
            let norm = url.standardizedFileURL.path
            if seenPaths.contains(norm) { continue }
            seenPaths.insert(norm)
            if case .success(let rec) = parseFromLogFile(url: url, hardware: hardware, build: build, source: source) {
                if seenFingerprints.insert(rec.dedupFingerprint).inserted {
                    results.append(rec)
                }
            }
        }

        results.sort { $0.recordedAt > $1.recordedAt }
        return results
    }
}
