import Foundation

/// Symptom categories matching `crates/hayt-core/src/diagnose.rs` (`--symptom <arg>`).
enum TroubleshootSymptom: String, CaseIterable, Identifiable, Equatable {
    case water
    case flicker
    case fg
    case stutter
    case crash
    case memory

    var id: String { rawValue }

    var label: String {
        switch self {
        case .water: return "Water / geometry"
        case .flicker: return "Flicker / shimmer"
        case .fg: return "Frame gen / HUD"
        case .stutter: return "Stutter / pacing"
        case .crash: return "Crash / GPU hang"
        case .memory: return "Memory / OOM"
        }
    }

    var icon: String {
        switch self {
        case .water: return "drop.triangle"
        case .flicker: return "sparkles"
        case .fg: return "square.stack.3d.forward.dottedline"
        case .stutter: return "waveform.path.ecg"
        case .crash: return "exclamationmark.octagon"
        case .memory: return "memorychip"
        }
    }
}

/// Typed JSON DTOs emitted by `hayt diagnose --json`.
struct DiagnosisLogSummaryDTO: Decodable, Equatable {
    let has_log: Bool
    let exit_code: Int?
    let gpu_errors_max: Int
    let mtl4_halted: Bool
    let handoff_gate_timeouts: Int?
    let fg_presenter_timed_out: Bool?
    let late_cb_count: Int?
    let late_cb_max_ms: Int?
    let mtl4_silent_stall: Bool?
    let mtl4_queue_replaces: Int?
    let access_revoked: Bool
    let oom_detected: Bool
    let jetsam_sigkill: Bool?
    let thermal_pressure_max: Int?
    let headless_window_error: Bool?
    let shader_cache_error: Bool
    let redstone_error: Bool
    let mast_sigbus: Bool
    let guest_crash_exception: String?
    let guest_crash_site: String?
    let guest_crash_null_write: Bool?
    let ir_misses_total: Int?
    let gameplay_windows: Int
    let hitches_total: Int?
    let worst_frame_ms: Int?
    let worst_gameplay_frame_ms: Int?
    let stutter_windows: Int?
    let pipeline_skips_total: Int?
    let pipeline_skip_windows: Int?
    let gameplay_fps_median: Double?
    let gameplay_gpu_ms_median: Double?
    let redstone_ane_active: Bool?
    let redstone_ane_untested: Bool?
    let redstone_ane_fallbacks: Int?
    let redstone_ane_busy_total: Int?
    let mesh_pull_dropped_total: Int?
    let snap_markers_count: Int
}

struct DiagnosisFindingDTO: Decodable, Equatable, Identifiable {
    let id: String
    let severity: String
    let title: String
    let detail: String
    let rule: String
}

struct NonDefaultOverrideDTO: Decodable, Equatable, Identifiable {
    let key: String
    let value: String
    let default_value: String
    let source: String
    let stale_workaround_version: String?
    let risk_note: String?
    var id: String { "\(key)=\(value):\(source)" }
}

struct ChangedSinceGoodDTO: Decodable, Equatable, Identifiable {
    let key: String
    let previous_value: String
    let current_value: String
    let title: String
    var id: String { key }
}

struct TroubleshootCandidateDTO: Decodable, Equatable, Identifiable {
    let id: String
    let title: String
    let reason: String
    let env_overrides: [String: String]
    let cli_flags: [String]
    let retry_command: String
    let safe_mode: String
    let cache_bypass: Bool
    let rebuilds_shaders: Bool
    let requires_confirmation: Bool
    let confirmation_prompt: String?
    let changed_since_last_good: Bool
    let pinpointed: Bool

    /// True if this candidate launches an installer (`hayt install mast`) rather than `hayt run`.
    var isMastUpgradeAction: Bool {
        cli_flags.contains("hayt install mast")
    }

    /// Single `KEY=VAL` override pair suitable for saving to `workarounds.toml`.
    var primaryWorkaroundPair: (key: String, value: String)? {
        guard env_overrides.count == 1, let pair = env_overrides.first else { return nil }
        return (pair.key, pair.value)
    }

    /// Profile ID if this candidate tests a `--profile <id>` switch (e.g. `16gb-safe` or `default`).
    var targetProfileOverride: String? {
        guard let idx = cli_flags.firstIndex(of: "--profile"), idx + 1 < cli_flags.count else {
            return nil
        }
        return cli_flags[idx + 1]
    }

    /// Convert a diagnostic candidate into non-mutating `TroubleshootLaunchOptions`.
    func toLaunchOptions(armSnap: Bool, confirmed: Bool = false) -> TroubleshootLaunchOptions {
        var opts = TroubleshootLaunchOptions()
        opts.armSnap = armSnap
        if safe_mode == "fast" || safe_mode == "full" {
            opts.safeMode = safe_mode
        }
        if cache_bypass && confirmed {
            opts.resetCacheConfirmed = true
        }
        // Extract --profile <name> or --runtime <name> if present in cli_flags.
        var i = 0
        while i < cli_flags.count {
            let flag = cli_flags[i]
            if flag == "--profile", i + 1 < cli_flags.count {
                opts.profileOverride = cli_flags[i + 1]
                i += 2
                continue
            }
            if flag == "--runtime", i + 1 < cli_flags.count {
                opts.runtimeOverride = cli_flags[i + 1]
                i += 2
                continue
            }
            if flag == "--no-workarounds" {
                opts.noWorkarounds = true
            }
            i += 1
        }
        var overrides = env_overrides
        if cache_bypass {
            // `--reset-cache --yes` sets HAYT_METAL_NO_CACHE and isolated temp cache cleanly.
            overrides.removeValue(forKey: "HAYT_METAL_NO_CACHE")
        }
        opts.extraOverrides = overrides
        return opts
    }
}

struct SnapSessionSummaryDTO: Decodable, Equatable {
    let snap_dir_local: String
    let snap_count: Int
    let burst_count: Int
    let worst_blink_tile: Double?
    let min_ssim: Double?
}

struct DiagnosisReportDTO: Decodable, Equatable {
    let confidence: String
    let headline: String
    let hayt_version: String
    let git_short_sha: String?
    let host_summary: String
    let profile: String
    let manifest_line: String
    let symptom: String?
    let log_summary: DiagnosisLogSummaryDTO
    let findings: [DiagnosisFindingDTO]
    let non_default_overrides: [NonDefaultOverrideDTO]
    let changed_since_last_good: [ChangedSinceGoodDTO]
    let candidates: [TroubleshootCandidateDTO]
    let snap_summary: SnapSessionSummaryDTO?

    var shouldAutoSurface: Bool {
        confidence == "pinpointed"
            || confidence == "unclear"
            || log_summary.gpu_errors_max > 0
            || (log_summary.exit_code ?? 0) != 0
            || (log_summary.handoff_gate_timeouts ?? 0) > 0
            || (log_summary.fg_presenter_timed_out ?? false)
            || (log_summary.mtl4_silent_stall ?? false)
            || (log_summary.jetsam_sigkill ?? false)
            || (log_summary.headless_window_error ?? false)
            || (log_summary.thermal_pressure_max ?? 0) >= 2
            || log_summary.guest_crash_exception != nil
            || (log_summary.hitches_total ?? 0) >= 3
            || (log_summary.stutter_windows ?? 0) >= 3
            || (log_summary.pipeline_skips_total ?? 0) >= 200
            || (log_summary.pipeline_skip_windows ?? 0) >= 4
    }

    var hasCapturedSnaps: Bool {
        (snap_summary?.snap_count ?? 0) > 0
    }
}

/// Typed JSON DTOs emitted by `hayt workaround list --json`.
struct LastKnownGoodDTO: Decodable, Equatable {
    let version: String
    let git_sha: String
    let profile: String
    let effective_hash: String
    let intent_hash: String
    let saved_at_unix: UInt64
    let soak_snapshot: [String: String]
}

struct WorkaroundEntryDTO: Decodable, Equatable, Identifiable {
    let key: String
    let value: String
    let added_version: String
    let reason: String
    let saved_at_unix: UInt64
    let stale: Bool
    var id: String { key }
}

struct WorkaroundsStateDTO: Decodable, Equatable {
    let schema_version: Int
    let current_version: String
    let path: String?
    let last_known_good: LastKnownGoodDTO?
    let workarounds: [WorkaroundEntryDTO]
}

/// Typed JSON DTO emitted by `hayt snap --json`.
struct SnapTriggerDTO: Decodable, Equatable {
    let label: String
    let frames: Int
    let stride: Int
    let snap_dir: String
    let trigger_path: String
    let moment_path: String
}

/// Clean-room text-only GitHub issue draft parsed from `hayt diagnose --issue`.
struct CleanRoomIssueDraft: Equatable {
    let title: String
    let body: String
    let url: URL?
}

/// Bridge between `Hayt.app` and the native Rust `hayt` CLI (`diagnose`, `workaround`, `snap`, `cache`).
/// Keeps 100% of diagnostic rules, soaking metadata, and clean-room sanitization in `hayt-core`.
enum TroubleshootBridge {
    static func decodeDiagnosis(_ data: Data) throws -> DiagnosisReportDTO {
        try JSONDecoder().decode(DiagnosisReportDTO.self, from: data)
    }

    static func decodeWorkarounds(_ data: Data) throws -> WorkaroundsStateDTO {
        try JSONDecoder().decode(WorkaroundsStateDTO.self, from: data)
    }

    static func decodeSnapTrigger(_ data: Data) throws -> SnapTriggerDTO {
        try JSONDecoder().decode(SnapTriggerDTO.self, from: data)
    }

    /// Parse stdout from `hayt diagnose --issue` into `(title, body, url)`.
    static func parseIssueDraft(_ text: String) -> CleanRoomIssueDraft? {
        let lines = text.components(separatedBy: .newlines)
        guard let titleLine = lines.first(where: { $0.hasPrefix("Title: ") }) else { return nil }
        let title = String(titleLine.dropFirst("Title: ".count)).trimmingCharacters(in: .whitespaces)
        let urlMarker = "Pre-filled GitHub Issue URL (clean-room text only):"
        let url: URL?
        let body: String
        if let markerRange = text.range(of: urlMarker) {
            let afterMarker = text[markerRange.upperBound...]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let urlLine = afterMarker.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
            url = urlLine.hasPrefix("https://") ? URL(string: urlLine) : nil
            let beforeMarker = String(text[..<markerRange.lowerBound])
            if let titleRange = beforeMarker.range(of: titleLine) {
                body = String(beforeMarker[titleRange.upperBound...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                body = beforeMarker.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        } else {
            url = nil
            if let titleRange = text.range(of: titleLine) {
                body = String(text[titleRange.upperBound...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                body = text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return CleanRoomIssueDraft(title: title, body: body, url: url)
    }

    private static func runCLI(root: URL, args: [String], extraEnv: [String: String] = [:]) -> (status: Int32, stdout: Data, stderr: String)? {
        guard let bin = RunConfigBridge.cliBinary(root: root) else { return nil }
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = bin
        p.arguments = args
        var env = Settings.baseEnvironment
        env["HAYT_REPO_ROOT"] = root.path
        for (k, v) in extraEnv { env[k] = v }
        p.environment = env
        let outPipe = Pipe()
        let errPipe = Pipe()
        p.standardOutput = outPipe
        p.standardError = errPipe
        p.standardInput = FileHandle.nullDevice
        do {
            try p.run()
            let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return (p.terminationStatus, outData, String(decoding: errData, as: UTF8.self))
        } catch {
            return nil
        }
    }

    static func diagnose(
        root: URL,
        logPath: URL? = nil,
        profile: String = "default",
        overrides: [String: String] = [:],
        symptom: TroubleshootSymptom? = nil,
        includeSnaps: Bool = false,
        noWorkarounds: Bool = false,
        exitCode: Int? = nil
    ) -> DiagnosisReportDTO? {
        var args = ["diagnose"]
        if let logPath {
            args.append(logPath.path)
        }
        args += ["--profile", profile.isEmpty ? "default" : profile]
        for (k, v) in overrides.sorted(by: { $0.key < $1.key }) where k.hasPrefix("HAYT_") && !v.isEmpty {
            args += ["--set", "\(k)=\(v)"]
        }
        if let symptom {
            args += ["--symptom", symptom.rawValue]
        }
        if includeSnaps {
            args.append("--snaps")
        }
        if noWorkarounds {
            args.append("--no-workarounds")
        }
        if let exitCode {
            args += ["--exit-code", String(exitCode)]
        }
        args.append("--json")
        guard let res = runCLI(root: root, args: args), res.status == 0, !res.stdout.isEmpty else {
            return nil
        }
        return try? decodeDiagnosis(res.stdout)
    }

    static func issueDraft(
        root: URL,
        logPath: URL? = nil,
        profile: String = "default",
        symptom: TroubleshootSymptom? = nil,
        confirmedWorkaround: String? = nil,
        includeSnaps: Bool = false,
        exitCode: Int? = nil
    ) -> CleanRoomIssueDraft? {
        var args = ["diagnose"]
        if let logPath {
            args.append(logPath.path)
        }
        args += ["--profile", profile.isEmpty ? "default" : profile]
        if let symptom {
            args += ["--symptom", symptom.rawValue]
        }
        if let wa = confirmedWorkaround?.trimmingCharacters(in: .whitespacesAndNewlines), !wa.isEmpty {
            args += ["--confirmed-workaround", wa]
        }
        if includeSnaps {
            args.append("--snaps")
        }
        if let exitCode {
            args += ["--exit-code", String(exitCode)]
        }
        args.append("--issue")
        guard let res = runCLI(root: root, args: args), res.status == 0, !res.stdout.isEmpty else {
            return nil
        }
        return parseIssueDraft(String(decoding: res.stdout, as: UTF8.self))
    }

    static func listWorkarounds(root: URL) -> WorkaroundsStateDTO? {
        guard let res = runCLI(root: root, args: ["workaround", "list", "--json"]),
              res.status == 0, !res.stdout.isEmpty
        else {
            return nil
        }
        return try? decodeWorkarounds(res.stdout)
    }

    static func addWorkaround(root: URL, key: String, value: String, reason: String) -> Bool {
        var args = ["workaround", "add", "\(key)=\(value)"]
        if !reason.isEmpty {
            args += ["--reason", reason]
        }
        return runCLI(root: root, args: args)?.status == 0
    }

    static func removeWorkaround(root: URL, key: String) -> Bool {
        runCLI(root: root, args: ["workaround", "remove", key])?.status == 0
    }

    static func triggerSnap(root: URL, frames: Int = 6, stride: Int = 1) -> SnapTriggerDTO? {
        let args = ["snap", "--frames", String(frames), "--stride", String(stride), "--json"]
        guard let res = runCLI(root: root, args: args), res.status == 0, !res.stdout.isEmpty else {
            return nil
        }
        return try? decodeSnapTrigger(res.stdout)
    }

    /// Execute confirmed `hayt cache reset --yes` (caller MUST show explicit confirmation UI first).
    static func resetCacheConfirmed(root: URL) -> (ok: Bool, message: String) {
        guard let res = runCLI(root: root, args: ["cache", "reset", "--yes"]) else {
            return (false, "Could not run hayt CLI to reset shader cache.")
        }
        let outText = String(decoding: res.stdout, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let errText = res.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if res.status == 0 {
            return (true, outText.isEmpty ? "Shader and pipeline cache cleared." : outText)
        }
        return (false, errText.isEmpty ? "Cache reset failed (exit \(res.status))." : errText)
    }

    /// List sorted local PNG burst files strictly on this Mac (never uploaded).
    static func localSnapImages(in directoryPath: String) -> [URL] {
        guard !directoryPath.isEmpty else { return [] }
        let dir = URL(fileURLWithPath: directoryPath, isDirectory: true)
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        return items
            .filter { $0.pathExtension.lowercased() == "png" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}
