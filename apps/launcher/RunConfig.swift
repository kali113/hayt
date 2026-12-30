import Foundation
import Metal

/// Typed representation of `hayt config --effective --format json`.
struct EffectiveConfig: Decodable, Equatable {
    struct Host: Decodable, Equatable {
        let gpu_family: Int
        let ram_gb: Int
        let macos_major: Int
        let runtime: String
        let fsr4_installed: Bool
        let redstone_installed: Bool?
        let fanless: Bool?
        let chip_tier: String?
    }

    struct MemoryBreakdownItem: Decodable, Equatable, Identifiable {
        let id: String
        let label: String
        let low_mb: Int
        let high_mb: Int

        var formattedRange: String {
            if low_mb == high_mb {
                return Self.formatSigned(low_mb)
            }
            if high_mb < 0 {
                return String(format: "−%.1f–%.1f GB", Double(-high_mb) / 1024.0, Double(-low_mb) / 1024.0)
            }
            if low_mb >= 0 {
                return String(format: "%.1f–%.1f GB", Double(low_mb) / 1024.0, Double(high_mb) / 1024.0)
            }
            return "\(Self.formatSigned(low_mb)) to \(Self.formatSigned(high_mb))"
        }

        private static func formatSigned(_ mb: Int) -> String {
            let gb = Double(abs(mb)) / 1024.0
            let sign = mb < 0 ? "−" : (mb > 0 ? "+" : "")
            return String(format: "%@%.1f GB", sign, gb)
        }
    }

    struct MemoryEstimate: Decodable, Equatable {
        let low_mb: Int
        let high_mb: Int
        let overflow_mb: Int?
        let working_set_mb: Int
        let effective_budget_mb: Int
        let host_ram_mb: Int
        let status: String
        let headline: String
        let advice: String
        let breakdown: [MemoryBreakdownItem]

        init(
            low_mb: Int,
            high_mb: Int,
            overflow_mb: Int? = nil,
            working_set_mb: Int,
            effective_budget_mb: Int,
            host_ram_mb: Int,
            status: String,
            headline: String,
            advice: String,
            breakdown: [MemoryBreakdownItem]
        ) {
            self.low_mb = low_mb
            self.high_mb = high_mb
            self.overflow_mb = overflow_mb
            self.working_set_mb = working_set_mb
            self.effective_budget_mb = effective_budget_mb
            self.host_ram_mb = host_ram_mb
            self.status = status
            self.headline = headline
            self.advice = advice
            self.breakdown = breakdown
        }

        var lowGB: Double { Double(low_mb) / 1024.0 }
        var highGB: Double { Double(high_mb) / 1024.0 }
        var overflowMB: Int { overflow_mb ?? max(0, high_mb - effective_budget_mb) }
        var overflowGB: Double { Double(overflowMB) / 1024.0 }
        var workingSetGB: Double { Double(working_set_mb) / 1024.0 }
        var effectiveBudgetGB: Double { Double(effective_budget_mb) / 1024.0 }
        var hostRAMGB: Double { Double(host_ram_mb) / 1024.0 }

        var isComfortable: Bool { status == "comfortable" }
        var isTight: Bool { status == "tight" }
        var isRisky: Bool { status == "risky" }
        var isExceeds: Bool { status == "exceeds" }
        var isOverBudget: Bool { isExceeds || isRisky || overflowMB > 0 }

        var rangeLabel: String {
            String(format: "~%.1f–%.1f of %.1f GB", lowGB, highGB, effectiveBudgetGB)
        }

        func fitHeadline(chipName: String, ramGB: Int) -> String {
            let target = chipName.isEmpty ? "\(ramGB) GB Mac" : "\(chipName) (\(ramGB) GB)"
            if isExceeds { return "Exceeds your \(target) limit — likely to crash" }
            if isRisky { return "Over limit at peak on your \(target) — may stutter or crash" }
            if isTight { return "Tight fit for your \(target)" }
            return "Fits your \(target)"
        }
    }

    struct Fallback: Decodable, Equatable, Identifiable {
        let key: String
        let value: String
        let rule: String
        var id: String { "\(key)=\(value):\(rule)" }
    }

    struct Diagnostic: Decodable, Equatable, Identifiable {
        let severity: String
        let key: String
        let message: String
        var id: String { "\(severity):\(key):\(message)" }
    }

    let profile: String
    let intent_hash: String
    let effective_hash: String
    let shader_hash: String?
    let manifest: String
    let host: Host
    let env: [String: String]
    let sources: [String: String]
    let fallbacks: [Fallback]
    let diagnostics: [Diagnostic]
    let memory_estimate: MemoryEstimate?
}

/// Bridge between SwiftUI `Hayt.app` and the native Rust `hayt` CLI (`apps/hayt-cli`).
/// Ensures GUI previews and launches share one source of truth with zero duplicated defaults.
enum RunConfigBridge {
    /// Locate the compiled native macOS `hayt` CLI binary.
    static func cliBinary(root: URL) -> URL? {
        let fm = FileManager.default
        let candidates = [
            root.appendingPathComponent("target/release/hayt"),
            root.appendingPathComponent("target/debug/hayt"),
        ]
        for url in candidates where fm.isExecutableFile(atPath: url.path) {
            return url
        }
        return nil
    }

    /// Discover declarative TOML profiles in `<root>/profiles/*.toml`.
    static func availableProfiles(root: URL) -> [String] {
        let dir = root.appendingPathComponent("profiles")
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else {
            return ["default"]
        }
        let names = items
            .filter { $0.pathExtension == "toml" }
            .map { $0.deletingPathExtension().lastPathComponent }
            .sorted()
        return names.isEmpty ? ["default"] : names
    }

    /// Decode JSON output from `hayt config --effective --format json`.
    static func decode(_ data: Data) throws -> EffectiveConfig {
        try JSONDecoder().decode(EffectiveConfig.self, from: data)
    }

    /// Metal `recommendedMaxWorkingSetSize` in MiB for the active Apple Silicon GPU.
    static let hostWorkingSetMB: Int? = {
        guard let bytes = MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize, bytes > 0 else {
            return nil
        }
        return Int(bytes >> 20)
    }()

    /// Invoke `hayt config --effective --profile <name> --format json` and parse the result.
    static func resolve(
        root: URL,
        profile: String,
        overrides: [String: String] = [:],
        hostOverride: String? = nil
    ) -> EffectiveConfig? {
        guard let bin = cliBinary(root: root) else { return nil }
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = bin
        var args = ["config", "--effective", "--profile", profile.isEmpty ? "default" : profile, "--format", "json"]
        var hostTokens: [String] = []
        if let host = hostOverride, !host.isEmpty {
            hostTokens.append(host)
        }
        let hasWorkingSet = hostOverride?.contains("working_set") == true
        let isSimulatedRAM = hostOverride?.contains("ram=") == true || hostOverride?.contains("ram_gb=") == true
        if !hasWorkingSet && !isSimulatedRAM, let ws = hostWorkingSetMB, ws > 0 {
            hostTokens.append("working_set=\(ws)")
        }
        if !hostTokens.isEmpty {
            args += ["--host", hostTokens.joined(separator: ",")]
        }
        for (k, v) in overrides.sorted(by: { $0.key < $1.key }) where k.hasPrefix("HAYT_") && !v.isEmpty {
            args += ["--set", "\(k)=\(v)"]
        }
        p.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["HAYT_REPO_ROOT"] = root.path
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            guard !data.isEmpty else { return nil }
            return try decode(data)
        } catch {
            return nil
        }
    }

    /// Invoke `hayt prewarm --check` to determine whether the active profile's
    /// shader cache is warm without initializing Metal or building runtimes.
    static func checkPrewarm(
        root: URL,
        profile: String,
        overrides: [String: String] = [:],
        hostOverride: String? = nil,
        exe: String
    ) -> PrewarmCheckResult? {
        guard !exe.isEmpty, let bin = cliBinary(root: root) else { return nil }
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = bin
        var args = ["prewarm", "--check", "--profile", profile.isEmpty ? "default" : profile]
        var hostTokens: [String] = []
        if let host = hostOverride, !host.isEmpty {
            hostTokens.append(host)
        }
        if !hostTokens.isEmpty {
            args += ["--host", hostTokens.joined(separator: ",")]
        }
        for (k, v) in overrides.sorted(by: { $0.key < $1.key }) where k.hasPrefix("HAYT_") && !v.isEmpty {
            args += ["--set", "\(k)=\(v)"]
        }
        args.append(exe)
        p.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["HAYT_REPO_ROOT"] = root.path
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            guard !data.isEmpty else { return nil }
            let text = String(decoding: data, as: UTF8.self)
            if let jsonLine = text
                .split(whereSeparator: \.isNewline)
                .map({ $0.trimmingCharacters(in: .whitespaces) })
                .last(where: { $0.hasPrefix("{") && $0.hasSuffix("}") }),
               let lineData = jsonLine.data(using: .utf8)
            {
                return try JSONDecoder().decode(PrewarmCheckResult.self, from: lineData)
            }
            return try JSONDecoder().decode(PrewarmCheckResult.self, from: data)
        } catch {
            return nil
        }
    }
}

/// JSON result emitted by `hayt prewarm --check`.
struct PrewarmCheckResult: Decodable, Equatable {
    let warm: Bool
    let mode: String?
    let reason: String?
    let has_early_pipelines: Bool?
}

/// Parsed progress emitted by `hayt-rt translate` lines:
/// `hayt-prewarm: stage=shaders|pipelines done=123 total=456 pct=27 elapsed_s=14`
/// or `hayt-prewarm: stage=done warm=1`.
struct PrewarmProgress: Equatable {
    let stage: String
    let done: Int
    let total: Int
    let pct: Int
    let elapsedSeconds: Int

    var fraction: Double? {
        if stage == "done" { return 1.0 }
        guard total > 0 else { return nil }
        return min(1.0, max(0.0, Double(done) / Double(total)))
    }

    var stageTitle: String {
        switch stage {
        case "shaders": return "Preparing shaders & Metal IR"
        case "pipelines": return "Building Metal pipelines"
        case "done": return "Shaders ready"
        default: return "Preparing shaders"
        }
    }

    var detailLine: String {
        if stage == "done" { return "Cache ready." }
        if total <= 0 {
            return elapsedSeconds > 0 ? "Indexing… · \(elapsedSeconds)s" : "Indexing…"
        }
        let fmt = NumberFormatter()
        fmt.numberStyle = .decimal
        let doneStr = fmt.string(from: NSNumber(value: done)) ?? "\(done)"
        let totalStr = fmt.string(from: NSNumber(value: total)) ?? "\(total)"
        return "\(doneStr) / \(totalStr) (\(pct)%) · \(elapsedSeconds)s"
    }

    static func parse(line: String) -> PrewarmProgress? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = trimmed.range(of: "hayt-prewarm:") else { return nil }
        let body = trimmed[range.upperBound...].trimmingCharacters(in: .whitespaces)
        var fields: [String: String] = [:]
        for token in body.split(separator: " ") {
            let parts = token.split(separator: "=", maxSplits: 1)
            if parts.count == 2 {
                fields[String(parts[0])] = String(parts[1])
            }
        }
        guard let stage = fields["stage"], !stage.isEmpty else { return nil }
        let done = Int(fields["done"] ?? "") ?? 0
        let total = Int(fields["total"] ?? "") ?? 0
        let pct = Int(fields["pct"] ?? "") ?? (stage == "done" ? 100 : (total > 0 ? min(100, done * 100 / total) : 0))
        let elapsed = Int(fields["elapsed_s"] ?? "") ?? 0
        return PrewarmProgress(stage: stage, done: done, total: total, pct: pct, elapsedSeconds: elapsed)
    }
}

/// Launcher-side shader cache gate state driving Play button gating and progress UI.
enum PrewarmGateState: Equatable {
    case idle
    case checking
    case warm
    case coldPending(secondsRemaining: Int)
    case warming(PrewarmProgress?)
    case failed(String)

    var blocksDirectLaunch: Bool {
        switch self {
        case .idle, .warm: return false
        case .checking, .coldPending, .warming, .failed: return true
        }
    }

    var showsStatusCard: Bool {
        switch self {
        case .coldPending, .warming, .failed: return true
        case .idle, .checking, .warm: return false
        }
    }

    var isWarming: Bool {
        if case .warming = self { return true }
        return false
    }

    var isWarm: Bool {
        if case .warm = self { return true }
        return false
    }
}
