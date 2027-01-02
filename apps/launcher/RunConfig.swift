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
            String(format: "~%.1f–%.1f of %.1f GB GPU", lowGB, highGB, effectiveBudgetGB)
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

    struct PreflightNote: Equatable, Identifiable {
        let id: String
        let text: String
        let isConflict: Bool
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

    /// Fallbacks whose key or shared fallback rule does not already have a
    /// human-readable entry in `diagnostics`, preventing duplicate raw-rule lines
    /// (such as paired `HAYT_FSR4` + `HAYT_UPSCALER` entries under one rule).
    var deduplicatedFallbacks: [Fallback] {
        let diagKeys = Set(diagnostics.map(\.key))
        let coveredRules = Set(fallbacks.filter { diagKeys.contains($0.key) }.map(\.rule))
        return fallbacks.filter { !diagKeys.contains($0.key) && !coveredRules.contains($0.rule) }
    }

    var hasPreflightConflict: Bool {
        diagnostics.contains { $0.severity.lowercased() == "conflict" }
    }

    /// Raw technical fallback and diagnostic lines shown inside the collapsed
    /// "Technical details" disclosure for debugging.
    var technicalPreflightLines: [String] {
        var lines: [String] = []
        for fb in deduplicatedFallbacks {
            lines.append("Fallback: \(fb.key)=\(fb.value) (\(fb.rule))")
        }
        for diag in diagnostics {
            lines.append("\(diag.severity.capitalized) [\(diag.key)]: \(diag.message)")
        }
        return lines
    }

    /// Plain-language descriptions of automatic Mac adjustments and setting conflicts
    /// suitable for display on the Play tab without raw `HAYT_*` switch jargon.
    var preflightNotes: [PreflightNote] {
        preflightNotes(fixableKeys: [])
    }

    func preflightNotes(fixableKeys: Set<String> = [], shellKeys: Set<String> = []) -> [PreflightNote] {
        var notes: [PreflightNote] = []
        var seenGroups = Set<String>()
        var ruleByKey: [String: String] = [:]
        for fb in fallbacks {
            ruleByKey[fb.key] = Self.normalizedFallbackRule(fb.rule)
        }

        func appendNote(id: String, text: String, isConflict: Bool = false, group: String? = nil) {
            if let group {
                guard seenGroups.insert(group).inserted else { return }
            }
            notes.append(PreflightNote(id: id, text: text, isConflict: isConflict))
        }

        for diag in diagnostics {
            let key = diag.key
            let msg = diag.message
            let lowerMsg = msg.lowercased()
            let rule = ruleByKey[key] ?? ""
            let isConflict = diag.severity.lowercased() == "conflict"

            if isConflict {
                if shellKeys.contains(key) {
                    if let suggestion = Self.extractSuggestedKey(from: msg) {
                        appendNote(
                            id: "conflict:\(key)",
                            text: "An unrecognized startup option was ignored (did you mean “\(suggestion)”?). Click Fix settings to clear it for this session.",
                            isConflict: true
                        )
                    } else {
                        appendNote(
                            id: "conflict:shell",
                            text: "An unrecognized startup option was ignored. Click Fix settings to clear it for this session.",
                            isConflict: true,
                            group: "conflict:shell"
                        )
                    }
                } else if fixableKeys.contains(key) {
                    if let suggestion = Self.extractSuggestedKey(from: msg) {
                        appendNote(
                            id: "conflict:\(key)",
                            text: "An unrecognized custom option was ignored (did you mean “\(suggestion)”?). Click Fix settings to remove it.",
                            isConflict: true
                        )
                    } else {
                        appendNote(
                            id: "conflict:saved",
                            text: "An unrecognized custom option was ignored. Click Fix settings to remove it.",
                            isConflict: true,
                            group: "conflict:saved"
                        )
                    }
                } else {
                    if let suggestion = Self.extractSuggestedKey(from: msg) {
                        appendNote(
                            id: "conflict:\(key)",
                            text: "An unrecognized option from a config file was ignored (did you mean “\(suggestion)”?). Click Reset to Auto to restore safe defaults.",
                            isConflict: true
                        )
                    } else {
                        appendNote(
                            id: "conflict:external",
                            text: "An unrecognized option from a config file was ignored. Click Reset to Auto to restore safe defaults.",
                            isConflict: true,
                            group: "conflict:external"
                        )
                    }
                }
                continue
            }

            if rule == "fsr4-apple7-8-fallback" || (key == "HAYT_UPSCALER" && lowerMsg.contains("apple 7-8")) {
                appendNote(
                    id: "rule:fsr4-apple7-8-fallback",
                    text: "Switched upscaling to MetalFX Temporal — it runs faster than FSR 4 on M1 and M2 Macs.",
                    group: "fsr4-apple7-8-fallback"
                )
            } else if rule == "fsr4-not-installed" || (key == "HAYT_UPSCALER" && lowerMsg.contains("not installed")) {
                appendNote(
                    id: "rule:fsr4-not-installed",
                    text: "Switched upscaling to MetalFX Temporal because FSR 4 isn’t installed on this Mac.",
                    group: "fsr4-not-installed"
                )
            } else if rule == "macos26-mtl4-compiler-crash" || key == "HAYT_METAL_MTL4_COMPILER" {
                appendNote(
                    id: "rule:macos26-mtl4-compiler-crash",
                    text: "Adjusted Metal 4 shader compilation for macOS 26 to prevent startup crashes.",
                    group: "macos26-mtl4-compiler-crash"
                )
            } else if rule == "macos-pre26-no-mtl4" || lowerMsg.contains("requires macos 26+") {
                appendNote(
                    id: "rule:macos-pre26-no-mtl4",
                    text: "Turned off Metal 4 and Frame Generation because they require macOS 26 or newer.",
                    group: "macos-pre26-no-mtl4"
                )
            } else if rule == "fg-multiplier-requires-redstone"
                || (key == "HAYT_FG_MULTIPLIER" && lowerMsg.contains("redstone"))
            {
                appendNote(
                    id: "rule:fg-multiplier-requires-redstone",
                    text: "Set Frame Generation back to 2× (Auto, 3×, and 4× require AMD Redstone).",
                    group: "fg-multiplier-requires-redstone"
                )
            } else if rule == "invalid-fg-multiplier"
                || (key == "HAYT_FG_MULTIPLIER" && lowerMsg.contains("invalid"))
            {
                appendNote(
                    id: "rule:invalid-fg-multiplier",
                    text: "Reset an invalid Frame Generation multiplier back to 2×.",
                    group: "invalid-fg-multiplier"
                )
            } else if rule == "fg-ane-requires-redstone"
                || (key == "HAYT_REDSTONE_NEURAL" && lowerMsg.contains("redstone"))
            {
                appendNote(
                    id: "rule:fg-ane-requires-redstone",
                    text: "Turned off Neural Engine frame generation (requires AMD Redstone).",
                    group: "fg-ane-requires-redstone"
                )
            } else if rule == "invalid-fg-ane"
                || (key == "HAYT_REDSTONE_NEURAL" && lowerMsg.contains("invalid"))
            {
                appendNote(
                    id: "rule:invalid-fg-ane",
                    text: "Reset an invalid Neural Engine frame generation setting to Off.",
                    group: "invalid-fg-ane"
                )
            } else if rule == "fg-extrapolate-requires-redstone"
                || (key == "HAYT_FG_EXTRAPOLATE" && lowerMsg.contains("redstone"))
            {
                appendNote(
                    id: "rule:fg-extrapolate-requires-redstone",
                    text: "Turned off low-latency frame extrapolation (requires AMD Redstone).",
                    group: "fg-extrapolate-requires-redstone"
                )
            } else if rule == "invalid-fg-extrapolate"
                || (key == "HAYT_FG_EXTRAPOLATE" && lowerMsg.contains("invalid"))
            {
                appendNote(
                    id: "rule:invalid-fg-extrapolate",
                    text: "Reset an invalid frame extrapolation setting to Off.",
                    group: "invalid-fg-extrapolate"
                )
            } else if key == "HAYT_FPS_CAP" && msg.contains("HAYT_FRAME_RATE") {
                appendNote(
                    id: "rule:fps-cap-frame-rate",
                    text: "Your Frame Rate setting takes priority over your FPS cap.",
                    group: "fps-cap-frame-rate"
                )
            } else if rule == "invalid-fps-cap" || (key == "HAYT_FPS_CAP" && lowerMsg.contains("invalid")) {
                appendNote(
                    id: "rule:invalid-fps-cap",
                    text: "Reset an invalid FPS cap back to uncapped.",
                    group: "invalid-fps-cap"
                )
            } else if rule == "residency-detach-requires-keep" || key == "HAYT_METAL_RESIDENCY_KEEP" {
                appendNote(
                    id: "rule:residency-detach-requires-keep",
                    text: "Kept GPU memory residency active for 250 ms for stability.",
                    group: "residency-detach-requires-keep"
                )
            } else if key == "HAYT_METAL_BOUNDS" && (lowerMsg.contains("gpu hangs") || lowerMsg.contains("apple family 7/8")) {
                appendNote(
                    id: "rule:metal-bounds-apple7-8",
                    text: "Turning off all GPU bounds checks on M1/M2 can hang the GPU — reset to safe defaults or use Skip extra compute checks.",
                    group: "metal-bounds-apple7-8"
                )
            } else {
                appendNote(
                    id: diag.id,
                    text: Self.stripCLIHint(from: msg),
                    isConflict: false
                )
            }
        }

        for fb in deduplicatedFallbacks {
            let rule = Self.normalizedFallbackRule(fb.rule)
            switch rule {
            case "safe-mode", "safe-mode-full":
                appendNote(
                    id: "rule:safe-mode",
                    text: "Safe Mode temporarily turned off advanced graphics features for troubleshooting.",
                    group: "safe-mode"
                )
            case "fsr4-apple7-8-fallback":
                appendNote(
                    id: "rule:fsr4-apple7-8-fallback",
                    text: "Switched upscaling to MetalFX Temporal — it runs faster than FSR 4 on M1 and M2 Macs.",
                    group: "fsr4-apple7-8-fallback"
                )
            case "fsr4-not-installed":
                appendNote(
                    id: "rule:fsr4-not-installed",
                    text: "Switched upscaling to MetalFX Temporal because FSR 4 isn’t installed on this Mac.",
                    group: "fsr4-not-installed"
                )
            case "macos26-mtl4-compiler-crash":
                appendNote(
                    id: "rule:macos26-mtl4-compiler-crash",
                    text: "Adjusted Metal 4 shader compilation for macOS 26 to prevent startup crashes.",
                    group: "macos26-mtl4-compiler-crash"
                )
            case "macos-pre26-no-mtl4":
                appendNote(
                    id: "rule:macos-pre26-no-mtl4",
                    text: "Turned off Metal 4 and Frame Generation because they require macOS 26 or newer.",
                    group: "macos-pre26-no-mtl4"
                )
            case "fg-multiplier-requires-redstone":
                appendNote(
                    id: "rule:fg-multiplier-requires-redstone",
                    text: "Set Frame Generation back to 2× (Auto, 3×, and 4× require AMD Redstone).",
                    group: "fg-multiplier-requires-redstone"
                )
            case "invalid-fg-multiplier":
                appendNote(
                    id: "rule:invalid-fg-multiplier",
                    text: "Reset an invalid Frame Generation multiplier back to 2×.",
                    group: "invalid-fg-multiplier"
                )
            case "fg-ane-requires-redstone":
                appendNote(
                    id: "rule:fg-ane-requires-redstone",
                    text: "Turned off Neural Engine frame generation (requires AMD Redstone).",
                    group: "fg-ane-requires-redstone"
                )
            case "invalid-fg-ane":
                appendNote(
                    id: "rule:invalid-fg-ane",
                    text: "Reset an invalid Neural Engine frame generation setting to Off.",
                    group: "invalid-fg-ane"
                )
            case "fg-extrapolate-requires-redstone":
                appendNote(
                    id: "rule:fg-extrapolate-requires-redstone",
                    text: "Turned off low-latency frame extrapolation (requires AMD Redstone).",
                    group: "fg-extrapolate-requires-redstone"
                )
            case "invalid-fg-extrapolate":
                appendNote(
                    id: "rule:invalid-fg-extrapolate",
                    text: "Reset an invalid frame extrapolation setting to Off.",
                    group: "invalid-fg-extrapolate"
                )
            case "invalid-fps-cap":
                appendNote(
                    id: "rule:invalid-fps-cap",
                    text: "Reset an invalid FPS cap back to uncapped.",
                    group: "invalid-fps-cap"
                )
            case "residency-detach-requires-keep":
                appendNote(
                    id: "rule:residency-detach-requires-keep",
                    text: "Kept GPU memory residency active for 250 ms for stability.",
                    group: "residency-detach-requires-keep"
                )
            default:
                appendNote(
                    id: fb.id,
                    text: "Adjusted a hardware compatibility setting automatically for this Mac (see Technical details).",
                    group: "fallback:\(rule)"
                )
            }
        }

        return notes
    }

    private static func normalizedFallbackRule(_ raw: String) -> String {
        raw.hasPrefix("fallback:") ? String(raw.dropFirst("fallback:".count)) : raw
    }

    private static func extractSuggestedKey(from message: String) -> String? {
        guard let marker = message.range(of: "did you mean '") else { return nil }
        let rest = message[marker.upperBound...]
        guard let end = rest.firstIndex(of: "'") else { return nil }
        let cand = String(rest[..<end])
        return cand.isEmpty ? nil : cand
    }

    private static func stripCLIHint(from message: String) -> String {
        if let range = message.range(of: " (pass --allow-var ") {
            return String(message[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return message
    }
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
        env.removeValue(forKey: "HAYT_LAUNCHER_PRESET")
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
        env.removeValue(forKey: "HAYT_LAUNCHER_PRESET")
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
        case "shaders": return "Preparing base shaders & Metal IR"
        case "pipelines": return "Building Metal pipelines"
        case "done": return "Base shaders ready"
        default: return "Preparing base shaders"
        }
    }

    func stepInfo(mode: String, hasEarlyPipelines: Bool) -> (step: Int, total: Int)? {
        if mode == "recent" { return nil }
        if mode == "pipelines" {
            return (stage == "shaders" ? 1 : 2, 2)
        }
        if stage == "pipelines" || hasEarlyPipelines {
            return (stage == "shaders" ? 1 : 2, 2)
        }
        return nil
    }

    var detailLine: String {
        if stage == "done" { return "Base cache ready. New scenes in game cache once on first sight." }
        if total <= 0 {
            let label: String
            switch stage {
            case "pipelines": label = "Indexing pipelines…"
            case "shaders": label = "Scanning shaders…"
            default: label = "Indexing…"
            }
            return elapsedSeconds > 0 ? "\(label) · \(elapsedSeconds)s" : label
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

/// Hardware-fit advisory for M1/M2 and 16-18 GB Macs running over-specced graphics overrides,
/// surfaced inside the Play & Graphics Hardware-Fit Card (`MemoryFitCard`) alongside RAM warnings.
struct HardwareFitAdvisory: Equatable {
    let title: String
    let message: String
    let targetProfileID: String
    let buttonTitle: String

    private static func outputWidthPx(_ raw: String?) -> Int? {
        guard let raw else { return nil }
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if s.isEmpty { return nil }
        if s == "4k" || s == "2160p" { return 3840 }
        if s == "1440p" { return 2560 }
        if s == "1080p" { return 1920 }
        if let x = s.firstIndex(of: "x") {
            return Int(s[..<x].trimmingCharacters(in: .whitespaces))
        }
        return nil
    }

    static func evaluate(config: EffectiveConfig) -> HardwareFitAdvisory? {
        let env = config.env
        var heavy: [String] = []
        if env["HAYT_CONSOLE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "series-x" {
            heavy.append("Series X")
        }
        let rays = (env["HAYT_RAYS"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !rays.isEmpty && rays != "0" && rays != "off" {
            heavy.append("Ray tracing")
        }
        if env["HAYT_PRO"]?.trimmingCharacters(in: .whitespacesAndNewlines) == "1" {
            heavy.append("Pro graphics")
        }
        if env["HAYT_FULL_REFLECTIONS"]?.trimmingCharacters(in: .whitespacesAndNewlines) == "1" {
            heavy.append("Full reflections")
        }
        if let w = outputWidthPx(env["HAYT_OUTPUT"]), w >= 2560 {
            heavy.append("1440p+ output")
        }
        guard !heavy.isEmpty else { return nil }

        if config.host.ram_gb <= 18 {
            return HardwareFitAdvisory(
                title: "Heavy settings for a \(config.host.ram_gb) GB Mac",
                message: "\(heavy.joined(separator: ", ")) can lower FPS or run out of memory on \(config.host.ram_gb) GB Macs. Switch to 16 GB Safe for smooth performance.",
                targetProfileID: "16gb-safe",
                buttonTitle: "Use 16 GB Safe"
            )
        }
        if config.host.gpu_family <= 8 {
            var gpuHeavy = heavy.filter { ["Ray tracing", "Pro graphics", "Full reflections"].contains($0) }
            if heavy.contains("1440p+ output"),
               (config.host.chip_tier == "base" || config.host.ram_gb <= 24) {
                gpuHeavy.append("1440p+ output")
            }
            if !gpuHeavy.isEmpty {
                return HardwareFitAdvisory(
                    title: "Heavy settings for M1/M2 (Apple \(config.host.gpu_family))",
                    message: "\(gpuHeavy.joined(separator: ", ")) are demanding on Apple \(config.host.gpu_family) GPUs and lower FPS. Switch to Auto for hardware-tuned performance.",
                    targetProfileID: "default",
                    buttonTitle: "Use Auto"
                )
            }
        }
        return nil
    }
}

/// Plain-language lifecycle stage for an active gameplay launch, parsed from live `hayt run` output.
enum LaunchPhase: Equatable {
    case starting
    case preparingShaders(percent: Int?)
    case buildingRuntime(step: Int, totalSteps: Int, stepLabel: String?)
    case buildingBridge
    case launchingGame
    case inGame

    var isPreparing: Bool {
        self != .inGame
    }

    /// Determinate fraction only when real exact counts exist (shader prewarm); nil renders a smooth continuous bar.
    var progressFraction: Double? {
        switch self {
        case .preparingShaders(let pct):
            return pct.map { min(1.0, max(0.05, Double($0) / 100.0)) }
        case .starting, .buildingRuntime, .buildingBridge, .launchingGame, .inGame:
            return nil
        }
    }

    var badgeText: String? {
        switch self {
        case .preparingShaders(let pct):
            return pct.map { "\($0)%" }
        case .buildingRuntime(let step, let total, _):
            return "Step \(step) of \(total)"
        case .starting, .buildingBridge, .launchingGame, .inGame:
            return nil
        }
    }

    var title: String {
        switch self {
        case .starting: return "Starting Hayt…"
        case .preparingShaders(let pct):
            if let pct { return "Preparing shaders (\(pct)%)…" }
            return "Preparing shaders…"
        case .buildingRuntime: return "Finishing Hayt update…"
        case .buildingBridge: return "Updating graphics support…"
        case .launchingGame: return "Launching game…"
        case .inGame: return "Game running"
        }
    }

    var detail: String {
        switch self {
        case .starting:
            return "Checking your settings and shader cache before opening the game."
        case .preparingShaders:
            return "Pre-translating shaders so gameplay stays smooth. The game will open automatically."
        case .buildingRuntime(let step, _, let stepLabel):
            if step >= 4 {
                return "Finishing up (final step usually takes ~1 min) · One-time step after an update. Future launches start right away."
            }
            let label = (stepLabel?.isEmpty == false) ? stepLabel! : "Preparing core files"
            return "\(label) · One-time step after an update (1-2 min). Future launches start right away."
        case .buildingBridge:
            return "Updating Metal graphics support (about 15 seconds). The game will open automatically."
        case .launchingGame:
            return "Starting the game window. This usually takes a few seconds."
        case .inGame:
            return "Game session is active."
        }
    }

    private static let runtimeMilestones: [(crate: String, step: Int, label: String)] = [
        ("hayt-metal-proto", 1, "Preparing core files"),
        ("hayt-shader", 1, "Preparing core files"),
        ("hayt-core", 1, "Preparing core files"),
        ("hayt-metal-bridge", 1, "Preparing core files"),
        ("hayt-pipeline", 1, "Preparing core files"),
        ("hayt-loader", 1, "Preparing core files"),
        ("hayt-replay", 1, "Preparing core files"),
        ("hayt-audio", 1, "Preparing core files"),
        ("hayt-game", 1, "Preparing core files"),
        ("hayt-gpu", 2, "Optimizing Metal graphics"),
        ("hayt-input", 3, "Setting up controllers & game support"),
        ("hayt-hle", 3, "Setting up controllers & game support"),
        ("hayt-runtime", 4, "Finishing up"),
        ("hayt_rt", 4, "Finishing up"),
    ]

    /// Parse the latest plain-language stage from live `hayt run` log output.
    static func parse(output: String, hasFrameTelemetry: Bool = false) -> LaunchPhase {
        if hasFrameTelemetry { return .inGame }
        var phase: LaunchPhase = .starting
        var runtimeStepIndex = 1
        var runtimeStepLabel: String? = nil
        for raw in output.split(whereSeparator: \.isNewline) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }
            let lower = line.lowercased()
            if lower.contains("metal frame summary")
                || (lower.contains("fps=") && (lower.contains("gpu=") || lower.contains("gpu_ms=") || lower.contains("frame=")))
                || lower.contains("first present")
                || lower.contains("swapchain created") {
                return .inGame
            }
            if lower.contains("hayt: building x86_64 runtime")
                || lower.contains("hayt: building arm64ec runtime")
                || lower.contains("hayt: building native host runtime")
                || lower.contains("blocking waiting for file lock") {
                if runtimeStepLabel == nil {
                    runtimeStepLabel = "Preparing core files"
                }
                phase = .buildingRuntime(step: runtimeStepIndex, totalSteps: 4, stepLabel: runtimeStepLabel)
            } else if line.hasPrefix("Compiling ") {
                let crateName = line.dropFirst("Compiling ".count)
                    .split(whereSeparator: \.isWhitespace)
                    .first
                    .map(String.init) ?? ""
                if let hit = runtimeMilestones.first(where: { $0.crate == crateName }) {
                    if hit.step >= runtimeStepIndex {
                        runtimeStepIndex = hit.step
                        runtimeStepLabel = hit.label
                    }
                } else if runtimeStepLabel == nil {
                    runtimeStepLabel = "Preparing core files"
                }
                phase = .buildingRuntime(step: runtimeStepIndex, totalSteps: 4, stepLabel: runtimeStepLabel)
            } else if lower.contains("hayt: building arm64 metal bridge")
                || lower.contains("hayt: building native arm64 mast bridge")
                || lower.contains("hayt: re-signing") {
                phase = .buildingBridge
            } else if lower.contains("hayt-prewarm:") {
                if lower.contains("stage=done") {
                    phase = .launchingGame
                } else {
                    let pct = PrewarmProgress.parse(line: line)?.pct
                    phase = .preparingShaders(percent: pct)
                }
            } else if lower.contains("hayt: checking shader cache")
                || lower.contains("hayt: prewarming mast shader cache") {
                phase = .preparingShaders(percent: nil)
            } else if lower.contains("shader pack scan skipped")
                || lower.contains("hayt: synced mast shader cache")
                || line.hasPrefix("Finished `")
                || line.hasPrefix("Finished release") {
                phase = .launchingGame
            } else if phase == .starting
                && (lower.contains("hayt_gpu") || lower.contains("hayt_metal") || lower.contains("mast:")) {
                phase = .launchingGame
            }
        }
        return phase
    }
}
