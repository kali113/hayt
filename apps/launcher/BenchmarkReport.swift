import Darwin
import Foundation
import IOKit
import IOKit.ps

@_silgen_name("proc_listchildpids")
private func hayt_proc_listchildpids(_ ppid: Int32, _ buffer: UnsafeMutableRawPointer?, _ buffersize: Int32) -> Int32

@_silgen_name("proc_pid_rusage")
private func hayt_proc_pid_rusage(_ pid: Int32, _ flavor: Int32, _ buffer: UnsafeMutableRawPointer) -> Int32

// MARK: - Hardware & Build Metadata

struct BenchmarkHardware: Equatable {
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

struct BuildMeta: Equatable {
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

struct TelemetrySnapshot: Equatable {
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

struct BenchmarkReport: Equatable {
    enum FrameGenMode: Equatable {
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
            if raw == "redstone" { return .redstone }
            if raw == "0" || raw == "false" || raw == "off" || raw == "no" { return .off }
            return .metalfx
        }
    }

    struct Manifest: Equatable {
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

    struct RectVertexSummary: Equatable {
        var made: Int
        var skipped: Int
        var errors: Int

        var compactBadge: String {
            "Rect-Vertex: made=\(made) · skipped=\(skipped) · err=\(errors)"
        }
    }

    var hardware: BenchmarkHardware
    var build: BuildMeta
    var telemetry: TelemetrySnapshot
    var manifest: Manifest?
    var benchmarkModeLaunch: Bool
    var frameGenMode: FrameGenMode
    var rectVertex: RectVertexSummary? = nil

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

    private static func parseISOTimestamp(_ line: String) -> Date? {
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
        benchmarkModeLaunch: Bool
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

        let cleaned = stripANSI(logText)
        for rawLine in cleaned.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let isManifest = manifest == nil && line.contains("hayt-run:")
            let isMetalCache = line.contains("hayt_metal: shader cache")
            let isIR = line.contains("shaders from the cache and translated so far")
            let isSummary = line.contains("metal frame summary")
            let isCPU = line.contains("metal cpu breakdown")
            let isRectVertex = line.contains("HAYT_METAL_RECT_VERTEX")
            if !(isManifest || isMetalCache || isIR || isSummary || isCPU || isRectVertex) {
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

        let steadyMisses = irMissesDelta ?? 0
        let totalMisses = irMisses ?? 0
        let maxWarmSkipped = max(50, measured.count * 6)
        let warmCache = (metalShardsRead ?? 0) > 0
            && steadyMisses <= 15
            && totalMisses <= 50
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

        let report = BenchmarkReport(
            hardware: hardware,
            build: build,
            telemetry: telemetry,
            manifest: manifest,
            benchmarkModeLaunch: benchmarkModeLaunch,
            frameGenMode: fgMode,
            rectVertex: rectVertexSummary,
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
        return String(
            format: "%.2f avg / %.2f median native FPS (%.1f ms frame, %.1f ms GPU, %.1f ms CPU gap, p10 %.1f, slowest 5s %.1f%@)",
            fpsMean, fpsMedian, frameMsMedian, gpuMsMedian, cpuGapMsMedian, fpsP10, fpsMin, extra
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
        let swapMiB = Int((Double(telemetry.swapDeltaBytes) / 1_048_576.0).rounded())
        parts.append("\(swapMiB) MiB swap delta")
        parts.append("thermal level \(telemetry.peakThermalLevel) (\(TelemetrySnapshot.thermalLabel(telemetry.peakThermalLevel)))")
        parts.append("\(gpuErrorsMax) GPU errors")
        parts.append("\(hitchesTotal) hitches")
        parts.append(telemetry.powerSource)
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
        if let out = m.output { parts.append(out) }
        if let up = m.upscaler { parts.append(up) }
        if let rays = m.rays { parts.append("rays=\(rays)") }
        if let hdr = m.hdr, hdr != "0" { parts.append("hdr=\(hdr)") }
        return parts.joined(separator: ", ")
    }

    private var profileDropdownValue: String {
        if manifest?.console == "series-x" { return "Xbox Series X" }
        return "Xbox Series S"
    }

    private var rayTracingDropdownValue: String {
        switch manifest?.rays {
        case "1": "Hardware Metal RT (M3+ ray queries - Full or Indoors)"
        case "compute": "Software / Compute BVH RT (default translated compute RT)"
        case "0": "RT / BVH Disabled (RT Off / BVH_BUILDER=0)"
        default: "Stock defaults / Not sure"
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
        lines.append("- **Frame Generation:** \(frameGenMode.description)")
        lines.append("- **Cache Status:** \(cacheState)" + (metalShardsRead.map { " (\($0) Metal shards read\(metalCompiler.map { ", \($0)" } ?? ""))" } ?? ""))
        if let rv = rectVertex {
            lines.append("- **Rectangle Vertex Path:** active (made=\(rv.made), skipped=\(rv.skipped), errors=\(rv.errors))")
        }
        lines.append("")
        lines.append("**Native Performance (\(measuredWindows) measured 5s windows, \(trimmedWarmupWindows) warmup trimmed of \(totalGameplayWindows) total):**")
        lines.append("- \(metricsLine)")
        if let p99 = p99MsMedian {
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
        if let rawManifest = manifest?.rawLine {
            lines.append("")
            lines.append("```text")
            lines.append(Self.sanitize(rawManifest))
            lines.append("```")
        }
        return Self.sanitize(lines.joined(separator: "\n"))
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
        let notesText = String(markdown.prefix(1400))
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
