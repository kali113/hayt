import AppKit
import SwiftUI

/// Compact banner shown on Play when shared persistent workarounds (`workarounds.toml`) are active.
struct ActiveWorkaroundsBanner: View {
    @ObservedObject var s: Session
    let onOpenTroubleshooter: () -> Void

    var body: some View {
        if let state = s.workaroundsState, !state.workarounds.isEmpty {
            let staleCount = state.workarounds.filter(\.stale).count
            Panel {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Label("Active troubleshooting workaround\(state.workarounds.count == 1 ? "" : "s")", systemImage: "wrench.and.screwdriver.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        if staleCount > 0 {
                            TelemetryChip(text: "Retest default on v\(state.current_version)", icon: "arrow.counterclockwise", tint: spiceGlow)
                        }
                        Spacer()
                        Button("Troubleshoot", action: onOpenTroubleshooter)
                            .buttonStyle(ControlButton())
                    }
                    ForEach(state.workarounds) { w in
                        HStack(spacing: 8) {
                            Text("\(w.key)=\(w.value)")
                                .font(.caption.monospaced())
                                .foregroundStyle(.white)
                            if !w.reason.isEmpty {
                                Text(w.reason)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            if w.stale {
                                Text("(from v\(w.added_version))")
                                    .font(.caption2)
                                    .foregroundStyle(spiceGlow)
                            }
                            Spacer()
                            Button("Remove") {
                                s.removeWorkaround(key: w.key)
                            }
                            .buttonStyle(LauncherLink(.destructive))
                        }
                    }
                    if !s.running && !s.settings.exe.isEmpty {
                        HStack(spacing: 10) {
                            Button("Test once without workarounds") {
                                s.startTroubleshoot(
                                    options: TroubleshootLaunchOptions(noWorkarounds: true),
                                    candidate: nil
                                )
                            }
                            .buttonStyle(ControlButton())
                            Text("Shared with CLI (`workarounds.toml`).")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
    }
}

/// Automatic post-exit triage card surfaced when a session crashes, logs GPU errors, or pinpoints a cause.
struct PostExitTriageCard: View {
    @ObservedObject var s: Session
    let report: DiagnosisReportDTO
    let onOpenTroubleshooter: () -> Void
    @ViewState private var pendingConfirmCandidate: TroubleshootCandidateDTO?

    var body: some View {
        let top = report.candidates.first
        let isRoutineCachingOnly = report.log_summary.gpu_errors_max == 0
            && (report.log_summary.exit_code ?? 0) == 0
            && report.findings.contains(where: { $0.id == "pipeline-compile-skips" })
            && !report.findings.contains(where: {
                $0.severity == "critical"
                    || $0.id == "frame-pacing-stutter"
                    || $0.id == "shader-cache-error"
            })
        let headerTitle = isRoutineCachingOnly ? "New Scene Effects Cached" : "Session Triage"
        let headerIcon = isRoutineCachingOnly
            ? "checkmark.circle.fill"
            : (report.confidence == "pinpointed" ? "stethoscope" : "exclamationmark.triangle.fill")
        let headerTint = isRoutineCachingOnly
            ? ibad
            : (report.confidence == "pinpointed" ? spiceGlow : coralAlert)
        let badgeText = isRoutineCachingOnly ? "INFO" : report.confidence.uppercased()
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Label(headerTitle, systemImage: headerIcon)
                        .font(.headline)
                        .foregroundStyle(headerTint)
                    TelemetryChip(
                        text: badgeText,
                        tint: headerTint
                    )
                    Spacer()
                    Button("Dismiss") { s.dismissDiagnosis() }
                        .buttonStyle(LauncherLink(.subtle))
                }
                Text(report.headline)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(.white)
                    .fixedSize(horizontal: false, vertical: true)

                ForEach(report.findings.prefix(3)) { f in
                    HStack(alignment: .top, spacing: 8) {
                        TelemetryChip(
                            text: f.severity.uppercased(),
                            tint: f.severity == "critical" ? coralAlert : (f.severity == "warning" ? spiceGlow : ibad)
                        )
                        VStack(alignment: .leading, spacing: 2) {
                            Text(f.title).font(.caption.weight(.semibold)).foregroundStyle(.white)
                            Text(f.detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }

                HStack(spacing: 10) {
                    let hasPipelineSkips = report.findings.contains(where: { $0.id == "pipeline-compile-skips" })
                    let hasPinpointedPrimary = report.confidence == "pinpointed" && top != nil
                    if hasPinpointedPrimary, let top, !s.running, !s.settings.exe.isEmpty {
                        if top.isMastUpgradeAction {
                            Button(top.title) { s.upgradeMast() }
                                .buttonStyle(CompactPrimary(accent: .spice))
                        } else {
                            Button("Retry: \(top.title)") {
                                if top.requires_confirmation {
                                    pendingConfirmCandidate = top
                                } else {
                                    s.startTroubleshoot(
                                        options: top.toLaunchOptions(armSnap: false),
                                        candidate: top
                                    )
                                }
                            }
                            .buttonStyle(CompactPrimary(accent: .spice))
                        }
                        if hasPipelineSkips {
                            Button("Prepare all pipelines") {
                                s.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                            }
                            .buttonStyle(CompactSecondary())
                        }
                    } else if hasPipelineSkips, !s.running, !s.settings.exe.isEmpty {
                        Button("Prepare all pipelines") {
                            s.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                        }
                        .buttonStyle(CompactPrimary(accent: .spice))
                    } else if let top, !s.running, !s.settings.exe.isEmpty {
                        if top.isMastUpgradeAction {
                            Button(top.title) { s.upgradeMast() }
                                .buttonStyle(CompactPrimary(accent: .spice))
                        } else {
                            Button("Retry: \(top.title)") {
                                if top.requires_confirmation {
                                    pendingConfirmCandidate = top
                                } else {
                                    s.startTroubleshoot(
                                        options: top.toLaunchOptions(armSnap: false),
                                        candidate: top
                                    )
                                }
                            }
                            .buttonStyle(CompactPrimary(accent: .spice))
                        }
                    }
                    Button("Open Troubleshooter", action: onOpenTroubleshooter)
                        .buttonStyle(CompactSecondary())
                }
                if let cand = pendingConfirmCandidate {
                    InlineBanner(
                        title: "Are you sure you want to run this test?",
                        message: cand.confirmation_prompt ?? "This troubleshooting test may recompile shaders and take longer to start. Are you sure you want to do this?",
                        icon: "exclamationmark.triangle.fill",
                        tint: coralAlert
                    ) {
                        Button("Continue") {
                            pendingConfirmCandidate = nil
                            s.startTroubleshoot(
                                options: cand.toLaunchOptions(armSnap: false, confirmed: true),
                                candidate: cand
                            )
                        }
                        .buttonStyle(DestructiveCapsule())
                        Button("Cancel") { pendingConfirmCandidate = nil }
                            .buttonStyle(SecondaryCapsule())
                    }
                }
            }
        }
        .animation(.easeInOut(duration: 0.18), value: pendingConfirmCandidate != nil)
    }
}

/// Compact post-exit card shown after a clean session when the user captured local visual burst snaps.
struct PostExitSnapCard: View {
    @ObservedObject var s: Session
    let snap: SnapSessionSummaryDTO
    let onOpenTroubleshooter: () -> Void

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Label(
                        "Glitch Capture Ready (\(snap.snap_count) frame\(snap.snap_count == 1 ? "" : "s"))",
                        systemImage: "camera.viewfinder"
                    )
                    .font(.headline)
                    .foregroundStyle(ibad)
                    if let blink = snap.worst_blink_tile {
                        TelemetryChip(
                            text: String(format: "Worst blink tile: %.1f", blink),
                            tint: blink >= 12.0 ? coralAlert : ibad
                        )
                    }
                    if let ssim = snap.min_ssim {
                        TelemetryChip(
                            text: String(format: "Min SSIM: %.3f", ssim),
                            tint: ssim < 0.85 ? spiceGlow : ibad
                        )
                    }
                    Spacer()
                    Button("Dismiss") { s.dismissDiagnosis() }
                        .buttonStyle(LauncherLink(.subtle))
                }
                Text("Saved locally on your Mac only. Inspect the captured frames in the Troubleshooter or reveal the folder in Finder.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 10) {
                    Button("Inspect in Troubleshooter", action: onOpenTroubleshooter)
                        .buttonStyle(CompactPrimary(accent: .spice))
                    Button("Reveal in Finder") {
                        NSWorkspace.shared.open(URL(fileURLWithPath: snap.snap_dir_local))
                    }
                    .buttonStyle(CompactSecondary())
                }
            }
        }
    }
}

/// Full-page Launcher Troubleshooter tab: clean-room issue reporting, symptom picker,
/// priority color-coded single-flag tests, local-only glitch capture viewer, Save Workaround, and confirmed Cache Reset.
struct TroubleshootPage: View {
    @ObservedObject var s: Session
    let rootURL: URL
    let onLaunched: () -> Void
    let onOpenFile: (String) -> Void

    @ViewState private var selectedSymptom: TroubleshootSymptom? = nil
    @ViewState private var armSnapForTest = true
    @ViewState private var report: DiagnosisReportDTO? = nil
    @ViewState private var loading = false
    @ViewState private var pendingConfirmCandidate: TroubleshootCandidateDTO? = nil
    @ViewState private var confirmCacheReset = false
    @ViewState private var selectedSnapURL: URL? = nil
    @ViewState private var copiedIssue = false
    @ViewState private var savedBanner: String? = nil
    @ViewState private var showDiagnosisTechnicalDetails = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
                    // Close-the-loop banner if user just finished a targeted test run
                    if let tested = s.lastTroubleshootCandidate, !s.running {
                        Panel {
                            VStack(alignment: .leading, spacing: 8) {
                                Label("Did this fix the issue?", systemImage: "checkmark.seal.fill")
                                    .font(.headline)
                                    .foregroundStyle(ibad)
                                Text("Last test run: \(tested.title)")
                                    .font(.callout)
                                    .foregroundStyle(.white)
                                HStack(spacing: 10) {
                                    if let pair = tested.primaryWorkaroundPair {
                                        Button("Yes, save workaround (\(pair.key)=\(pair.value))") {
                                            s.saveWorkaround(
                                                key: pair.key,
                                                value: pair.value,
                                                reason: selectedSymptom?.label ?? tested.title
                                            )
                                            savedBanner = "Saved \(pair.key)=\(pair.value) to shared workarounds.toml."
                                            reloadDiagnosis()
                                        }
                                        .buttonStyle(CompactPrimary(accent: .spice))
                                    } else if let prof = tested.targetProfileOverride {
                                        Button("Yes, switch profile to \(prof)") {
                                            s.selectPreset(prof)
                                            savedBanner = "Switched profile to \(prof)."
                                            reloadDiagnosis()
                                        }
                                        .buttonStyle(CompactPrimary(accent: .spice))
                                    }
                                    Button("Report Issue on GitHub ↗") {
                                        let wa = tested.primaryWorkaroundPair.map { "\($0.key)=\($0.value)" }
                                        openIssueDraft(confirmedWorkaround: wa)
                                    }
                                    .buttonStyle(CompactSecondary())
                                    Button(copiedIssue ? "Copied" : "Copy Text Report") {
                                        let wa = tested.primaryWorkaroundPair.map { "\($0.key)=\($0.value)" }
                                        copyIssueDraft(confirmedWorkaround: wa)
                                    }
                                    .buttonStyle(CompactSecondary())
                                }
                                if let savedBanner {
                                    Text(savedBanner).font(.caption).foregroundStyle(ibad)
                                }
                            }
                        }
                    }

                    // Top action card: let frustrated users report an issue immediately without jumping through hoops
                    Panel {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 8) {
                                Label("Need help or hit a bug?", systemImage: "ladybug.fill")
                                    .font(.headline)
                                    .foregroundStyle(.white)
                                Spacer()
                                Button("Report Issue on GitHub ↗") {
                                    openIssueDraft(confirmedWorkaround: nil)
                                }
                                .buttonStyle(CompactPrimary(accent: .spice))
                                Button(copiedIssue ? "Copied" : "Copy Text Report") {
                                    copyIssueDraft(confirmedWorkaround: nil)
                                }
                                .buttonStyle(CompactSecondary())
                            }
                            Text("Opens a pre-filled clean-room GitHub issue with your Mac model, settings, and crash or hitch counters. No game files, personal paths, or screenshots are ever included.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }

                    // Step 1: Symptom selector + Glitch Capture
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("1. What went wrong? (optional)")
                                .font(.headline)
                                .foregroundStyle(.white)
                            LazyVGrid(columns: [GridItem(.adaptive(minimum: 155), spacing: 8)], spacing: 8) {
                                ForEach(TroubleshootSymptom.allCases) { sym in
                                    let active = selectedSymptom == sym
                                    Button {
                                        selectedSymptom = active ? nil : sym
                                        reloadDiagnosis()
                                    } label: {
                                        HStack(spacing: 6) {
                                            Image(systemName: sym.icon)
                                            Text(sym.label).lineLimit(1)
                                        }
                                        .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(SelectableChipButton(isSelected: active))
                                }
                            }
                            Toggle(isOn: $armSnapForTest) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Enable in-game glitch capture (6-frame burst)")
                                        .font(.callout.weight(.medium))
                                        .foregroundStyle(.white)
                                    Text("Zero performance impact until used. Press Shift+F9 or Option+Shift+S in game (or click Capture Glitch in Logs & Reports) whenever you see a visual glitch to save 6 quick frames on your Mac.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .toggleStyle(.switch)
                            .padding(.top, 4)
                            HStack(spacing: 10) {
                                Button {
                                    s.startTroubleshoot(
                                        options: TroubleshootLaunchOptions(armSnap: true),
                                        candidate: nil
                                    )
                                    onLaunched()
                                } label: {
                                    Label("Play with Glitch Capture", systemImage: "camera.viewfinder")
                                }
                                .buttonStyle(CompactPrimary(accent: .spice))
                                .disabled(s.running || s.settings.exe.isEmpty)
                                Text("Starts the game with your normal settings, ready to capture a 6-frame glitch burst.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.top, 4)
                        }
                    }

                    if loading {
                        HStack(spacing: 10) {
                            ProgressView().controlSize(.small)
                            Text("Running Hayt diagnostics…").font(.callout).foregroundStyle(.secondary)
                        }
                    } else if let r = report {
                        // Findings & host health
                        Panel {
                            VStack(alignment: .leading, spacing: 10) {
                                let statusBadge: (label: String, tint: Color) = {
                                    switch r.confidence {
                                    case "clean": return ("Looks healthy", ibad)
                                    case "pinpointed": return ("Likely cause found", coralAlert)
                                    case "suspected": return ("Worth checking", spiceGlow)
                                    default: return ("Needs testing", spiceGlow)
                                    }
                                }()
                                let offersPreparePipelines = r.headline.localizedCaseInsensitiveContains("Prepare all pipelines")
                                    || r.findings.contains { ["pipeline-compile-skips", "first-run-shader-caching", "cold-shader-cache"].contains($0.id) }
                                let hasTechnicalMetrics = r.log_summary.has_log && r.log_summary.gameplay_windows > 0
                                let hasTechnicalDetails = hasTechnicalMetrics || !r.non_default_overrides.isEmpty || !r.changed_since_last_good.isEmpty

                                HStack(spacing: 8) {
                                    Text("2. Diagnosis")
                                        .font(.headline)
                                        .foregroundStyle(.white)
                                    diagnosisTag(statusBadge.label, tint: statusBadge.tint)
                                    if r.log_summary.gpu_errors_max > 0 {
                                        diagnosisTag("GPU errors: \(r.log_summary.gpu_errors_max)", tint: coralAlert)
                                    } else if r.log_summary.has_log {
                                        diagnosisTag("No GPU errors", tint: ibad)
                                    }
                                    if r.log_summary.redstone_ane_active == true,
                                       let fbs = r.log_summary.redstone_ane_fallbacks, fbs >= 2 {
                                        diagnosisTag("ANE fallbacks: \(fbs)", tint: coralAlert)
                                    }
                                    Spacer()
                                    if !r.candidates.isEmpty {
                                        Text("See fixes below ↓")
                                            .font(.caption.weight(.semibold))
                                            .foregroundStyle(spiceGlow)
                                    }
                                }

                                Text(r.headline)
                                    .font(.callout)
                                    .foregroundStyle(.white)
                                    .fixedSize(horizontal: false, vertical: true)

                                if offersPreparePipelines && !s.settings.exe.isEmpty {
                                    HStack(spacing: 10) {
                                        Button(s.prewarmState.isWarming ? "Preparing pipelines…" : "Prepare all pipelines") {
                                            s.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                                        }
                                        .buttonStyle(ControlPrimary(accent: .spice))
                                        .disabled(s.running || s.prewarmState.isWarming || s.settings.exe.isEmpty)
                                        Text("Prebuilds extra scene shaders upfront so new areas stutter less.")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                            .fixedSize(horizontal: false, vertical: true)
                                    }
                                }

                                if !r.changed_since_last_good.isEmpty {
                                    VStack(alignment: .leading, spacing: 4) {
                                        Text("Engine defaults updated since your last clean session:")
                                            .font(.caption.weight(.semibold))
                                            .foregroundStyle(spiceGlow)
                                        ForEach(r.changed_since_last_good) { c in
                                            Text("• \(c.title)")
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                        }
                                    }
                                }

                                ForEach(r.findings) { f in
                                    let sevLabel: String = {
                                        switch f.severity {
                                        case "critical": return "Alert"
                                        case "warning": return "Note"
                                        default: return "Tip"
                                        }
                                    }()
                                    let sevTint: Color = f.severity == "critical" ? coralAlert : (f.severity == "warning" ? spiceGlow : ibad)
                                    HStack(alignment: .top, spacing: 8) {
                                        diagnosisTag(sevLabel, tint: sevTint)
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(f.title).font(.caption.weight(.semibold)).foregroundStyle(.white)
                                            Text(f.detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                                        }
                                    }
                                }

                                if hasTechnicalDetails {
                                    LauncherDisclosureButton(
                                        title: "Technical details",
                                        isExpanded: $showDiagnosisTechnicalDetails
                                    )
                                    if showDiagnosisTechnicalDetails {
                                        VStack(alignment: .leading, spacing: 6) {
                                            if hasTechnicalMetrics {
                                                let stutters = r.log_summary.stutter_windows ?? 0
                                                let skips = r.log_summary.pipeline_skips_total ?? 0
                                                let hitches = r.log_summary.hitches_total ?? 0
                                                let metricLine: String = {
                                                    var parts: [String] = []
                                                    if let worst = r.log_summary.worst_gameplay_frame_ms {
                                                        parts.append("Worst frame: \(worst) ms")
                                                    }
                                                    parts.append("Stutter windows: \(stutters)")
                                                    parts.append("Pipeline skips: \(skips)")
                                                    if hitches > 0 { parts.append("Hitches: \(hitches)") }
                                                    if r.log_summary.redstone_ane_active == true {
                                                        let fbs = r.log_summary.redstone_ane_fallbacks ?? 0
                                                        parts.append(fbs > 0 ? "ANE fallbacks: \(fbs)" : "ANE: Active")
                                                    } else if r.log_summary.redstone_ane_untested == true {
                                                        parts.append("ANE: Untested")
                                                    }
                                                    return parts.joined(separator: " · ")
                                                }()
                                                Text(metricLine)
                                                    .font(.system(.caption, design: .monospaced))
                                                    .foregroundStyle(.secondary)
                                                    .textSelection(.enabled)
                                                    .fixedSize(horizontal: false, vertical: true)
                                            }
                                            if !r.changed_since_last_good.isEmpty {
                                                ForEach(r.changed_since_last_good) { c in
                                                    Text("Default changed: \(c.key) \(c.previous_value) -> \(c.current_value)")
                                                        .font(.system(.caption, design: .monospaced))
                                                        .foregroundStyle(.secondary)
                                                        .textSelection(.enabled)
                                                }
                                            }
                                            if !r.non_default_overrides.isEmpty {
                                                Text("Custom overrides active:")
                                                    .font(.caption.weight(.semibold))
                                                    .foregroundStyle(.secondary)
                                                ForEach(r.non_default_overrides) { o in
                                                    Text("• \(o.key)=\(o.value) (\(o.source))")
                                                        .font(.system(.caption, design: .monospaced))
                                                        .foregroundStyle(.secondary)
                                                        .textSelection(.enabled)
                                                }
                                            }
                                        }
                                        .padding(10)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(Color.black.opacity(0.24), in: RoundedRectangle(cornerRadius: 8))
                                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.08), lineWidth: 1))
                                    }
                                }
                            }
                        }

                        // Step 3: Filtered surgical test candidates (color-coded Red -> Orange -> Yellow)
                        Panel {
                            VStack(alignment: .leading, spacing: 10) {
                                Text("3. Suggested Fixes (Most Likely First)")
                                    .font(.headline)
                                    .foregroundStyle(.white)
                                let visibleCandidates = Array(r.candidates.prefix(6))
                                ForEach(Array(visibleCandidates.enumerated()), id: \.element.id) { idx, cand in
                                    let priority = priorityBadge(for: cand, index: idx)
                                    HStack(alignment: .top, spacing: 10) {
                                        RoundedRectangle(cornerRadius: 2)
                                            .fill(priority.tint)
                                            .frame(width: 3)
                                            .padding(.vertical, 2)
                                        VStack(alignment: .leading, spacing: 4) {
                                            HStack(spacing: 6) {
                                                TelemetryChip(text: priority.label, tint: priority.tint)
                                                if cand.changed_since_last_good {
                                                    TelemetryChip(text: "CHANGED", tint: ibad)
                                                }
                                                if cand.rebuilds_shaders {
                                                    TelemetryChip(text: "REBUILDS SHADERS", tint: Color.orange)
                                                }
                                            }
                                            Text(cand.title)
                                                .font(.callout.weight(.semibold))
                                                .foregroundStyle(.white)
                                            Text(cand.reason)
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                                .fixedSize(horizontal: false, vertical: true)
                                        }
                                        Spacer()
                                        if cand.isMastUpgradeAction {
                                            Button("Upgrade Mast") {
                                                s.upgradeMast()
                                                onLaunched()
                                            }
                                            .buttonStyle(ControlPrimary(accent: .spice))
                                            .disabled(s.running)
                                        } else {
                                            Button("Test Run") {
                                                if cand.requires_confirmation {
                                                    pendingConfirmCandidate = cand
                                                } else {
                                                    launchCandidate(cand, confirmed: false)
                                                }
                                            }
                                            .buttonStyle(ControlPrimary(accent: .spice))
                                            .disabled(s.running || s.settings.exe.isEmpty)
                                            .help(cand.retry_command)
                                        }
                                    }
                                    .padding(10)
                                    .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
                                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(priority.tint.opacity(0.26), lineWidth: 1))
                                }
                                if let cand = pendingConfirmCandidate {
                                    InlineBanner(
                                        title: "Run “\(cand.title)”?",
                                        message: cand.confirmation_prompt ?? "This troubleshooting test will recompile shaders on launch and take longer to start. Are you sure you want to do this?",
                                        icon: "exclamationmark.triangle.fill",
                                        tint: coralAlert
                                    ) {
                                        Button("Continue") {
                                            pendingConfirmCandidate = nil
                                            launchCandidate(cand, confirmed: true)
                                        }
                                        .buttonStyle(DestructiveCapsule())
                                        Button("Cancel") { pendingConfirmCandidate = nil }
                                            .buttonStyle(SecondaryCapsule())
                                    }
                                }
                            }
                        }

                        // Step 4: Local-only glitch capture burst viewer (strictly on this Mac)
                        if let snaps = r.snap_summary, snaps.snap_count > 0 {
                            let images = TroubleshootBridge.localSnapImages(in: snaps.snap_dir_local)
                            Panel {
                                VStack(alignment: .leading, spacing: 10) {
                                    HStack(spacing: 8) {
                                        Label("Local Glitch Capture (\(snaps.snap_count) frames)", systemImage: "camera.viewfinder")
                                            .font(.headline)
                                            .foregroundStyle(.white)
                                        if let blink = snaps.worst_blink_tile {
                                            TelemetryChip(text: String(format: "Blink %.2f", blink), tint: blink > 5.0 ? coralAlert : ibad)
                                        }
                                        if let ssim = snaps.min_ssim {
                                            TelemetryChip(text: String(format: "Min SSIM %.4f", ssim))
                                        }
                                        Spacer()
                                        Button("Reveal in Finder") {
                                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: snaps.snap_dir_local)])
                                        }
                                        .buttonStyle(ControlButton())
                                    }
                                    Text("Local only: snap PNGs stay strictly on your Mac for side-by-side comparison and are never attached to GitHub issues.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    if let chosen = selectedSnapURL ?? images.first,
                                       let nsImg = NSImage(contentsOf: chosen) {
                                        Image(nsImage: nsImg)
                                            .resizable()
                                            .aspectRatio(contentMode: .fit)
                                            .frame(maxHeight: 240)
                                            .clipShape(RoundedRectangle(cornerRadius: 8))
                                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.14), lineWidth: 1))
                                        Text(chosen.lastPathComponent)
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(.secondary)
                                    }
                                    if images.count > 1 {
                                        ScrollView(.horizontal, showsIndicators: true) {
                                            HStack(spacing: 8) {
                                                ForEach(images, id: \.self) { imgURL in
                                                    let isSel = (selectedSnapURL ?? images.first) == imgURL
                                                    Button {
                                                        selectedSnapURL = imgURL
                                                    } label: {
                                                        VStack(spacing: 3) {
                                                            if let thumb = NSImage(contentsOf: imgURL) {
                                                                Image(nsImage: thumb)
                                                                    .resizable()
                                                                    .aspectRatio(contentMode: .fill)
                                                                    .frame(width: 96, height: 54)
                                                                    .clipped()
                                                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                                                            }
                                                            Text(imgURL.deletingPathExtension().lastPathComponent)
                                                                .font(.caption2.monospaced())
                                                                .lineLimit(1)
                                                        }
                                                        .padding(4)
                                                        .background(isSel ? spice.opacity(0.22) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
                                                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(isSel ? spiceGlow : Color.white.opacity(0.10), lineWidth: 1))
                                                    }
                                                    .buttonStyle(.plain)
                                                    .pointerStyle(.link)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Maintenance / Last Resort: Shader & Pipeline Cache Reset
                        Panel {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack(spacing: 10) {
                                    Label("Shader & Pipeline Cache", systemImage: "internaldrive")
                                        .font(.headline)
                                        .foregroundStyle(.white)
                                    Spacer()
                                    Button("Reset Shader Cache…", role: .destructive) {
                                        confirmCacheReset = true
                                    }
                                    .buttonStyle(ControlButton())
                                    .disabled(s.running || confirmCacheReset)
                                }
                                if confirmCacheReset {
                                    InlineBanner(
                                        title: "Reset shader and pipeline cache?",
                                        message: "This will delete cached Metal pipelines and translated shaders. Your next launch will recompile shaders and take longer. Are you sure you want to do this?",
                                        icon: "trash",
                                        tint: coralAlert
                                    ) {
                                        Button("Reset Cache") {
                                            confirmCacheReset = false
                                            s.resetCacheConfirmed()
                                        }
                                        .buttonStyle(DestructiveCapsule())
                                        Button("Cancel") { confirmCacheReset = false }
                                            .buttonStyle(SecondaryCapsule())
                                    }
                                }
                                Text("Hayt caches translated shaders and Metal pipelines on your Mac so the game starts quickly and stays smooth. Brief hitches when visiting new areas for the first time are normal and fix themselves once cached; do not reset your shader cache for normal first-run caching. Only reset this cache if you see visual corruption, shader archive load errors, or crashes during loading after a macOS update. Your saves and settings are never touched, and your next launch will re-prepare base shaders before play.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                                if let notice = s.cacheResetNotice {
                                    Text(notice).font(.caption).foregroundStyle(ibad)
                                }
                                HStack(spacing: 10) {
                                    Button("Mac guide") { onOpenFile("docs/macos.md") }
                                        .buttonStyle(ControlButton())
                                    Button("Tuning guide") { onOpenFile("docs/tuning.md") }
                                        .buttonStyle(ControlButton())
                                }
                                .padding(.top, 4)
                            }
                        }
                    }

                    // Diagnostic Logs: opt-in persistent logs + stutter recording (>100 ms)
                    Panel {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 10) {
                                Label("Diagnostic Logs", systemImage: "doc.text.magnifyingglass")
                                    .font(.headline)
                                    .foregroundStyle(.white)
                                Spacer()
                                Button("Show Logs Folder") {
                                    try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
                                    NSWorkspace.shared.open(logs)
                                }
                                .buttonStyle(ControlButton())
                            }
                            Toggle(isOn: $s.settings.keepLog) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Save diagnostic logs")
                                        .font(.callout.weight(.medium))
                                        .foregroundStyle(.white)
                                    Text("Keeps full session logs on disk and records frames slower than 100 ms for bug reports. Leave off for normal play.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            .toggleStyle(.switch)
                        }
                    }
        }
        .onAppear {
            if let existing = s.lastDiagnosis {
                report = existing
            }
            reloadDiagnosis()
        }
        .onChange(of: s.running) { _, isRunning in
            if !isRunning {
                reloadDiagnosis()
            }
        }
        .onChange(of: s.lastDiagnosis) { _, fresh in
            if selectedSymptom == nil, let fresh {
                report = fresh
                selectedSnapURL = nil
            } else if !s.running {
                reloadDiagnosis()
            }
        }
        .onChange(of: s.workaroundsState) { _, _ in
            if !s.running {
                reloadDiagnosis()
            }
        }
        .animation(.easeInOut(duration: 0.18), value: pendingConfirmCandidate != nil)
        .animation(.easeInOut(duration: 0.18), value: confirmCacheReset)
    }

    private func diagnosisTag(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium))
            .foregroundStyle(tint.opacity(0.92))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 4))
            .allowsHitTesting(false)
    }

    private func priorityBadge(for cand: TroubleshootCandidateDTO, index: Int) -> (label: String, tint: Color) {
        if cand.pinpointed {
            return ("LIKELY FIX", coralAlert)
        }
        if cand.id == "enable-redstone-ane-worker" {
            return ("OPTIMIZATION", ibad)
        }
        if cand.changed_since_last_good || (cand.safe_mode == "off" && (index < 2 || selectedSymptom != nil)) {
            return ("TRY NEXT", Color.orange)
        }
        return ("BROADER TEST", amberWarn)
    }

    private func launchCandidate(_ cand: TroubleshootCandidateDTO, confirmed: Bool) {
        s.startTroubleshoot(
            options: cand.toLaunchOptions(armSnap: armSnapForTest, confirmed: confirmed),
            candidate: cand
        )
        onLaunched()
    }

    private func reloadDiagnosis() {
        loading = true
        let logURL = s.log
        let profile = s.settings.selectedProfile
        let overrides = s.settings.launchEnvironment(fsrInstalled: s.fsrInstalled)
        let symptom = selectedSymptom
        let root = rootURL
        let exitCode = s.lastSessionExitCode
        DispatchQueue.global(qos: .userInitiated).async {
            let fresh = TroubleshootBridge.diagnose(
                root: root,
                logPath: logURL,
                profile: profile,
                overrides: overrides,
                symptom: symptom,
                includeSnaps: true,
                exitCode: exitCode
            )
            DispatchQueue.main.async {
                self.report = fresh
                self.selectedSnapURL = nil
                self.loading = false
            }
        }
    }

    private func openIssueDraft(confirmedWorkaround: String?) {
        let logURL = s.log
        let profile = s.settings.selectedProfile
        let symptom = selectedSymptom
        let root = rootURL
        let exitCode = s.lastSessionExitCode
        DispatchQueue.global(qos: .userInitiated).async {
            let draft = TroubleshootBridge.issueDraft(
                root: root,
                logPath: logURL,
                profile: profile,
                symptom: symptom,
                confirmedWorkaround: confirmedWorkaround,
                includeSnaps: true,
                exitCode: exitCode
            )
            DispatchQueue.main.async {
                if let url = draft?.url {
                    NSWorkspace.shared.open(url)
                }
            }
        }
    }

    private func copyIssueDraft(confirmedWorkaround: String?) {
        let logURL = s.log
        let profile = s.settings.selectedProfile
        let symptom = selectedSymptom
        let root = rootURL
        let exitCode = s.lastSessionExitCode
        DispatchQueue.global(qos: .userInitiated).async {
            let draft = TroubleshootBridge.issueDraft(
                root: root,
                logPath: logURL,
                profile: profile,
                symptom: symptom,
                confirmedWorkaround: confirmedWorkaround,
                includeSnaps: true,
                exitCode: exitCode
            )
            DispatchQueue.main.async {
                if let draft {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString("\(draft.title)\n\n\(draft.body)", forType: .string)
                    self.copiedIssue = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self.copiedIssue = false }
                }
            }
        }
    }
}
