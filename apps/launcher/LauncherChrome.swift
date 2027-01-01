import AppKit
import SwiftUI

let coralAlert = Color(red: 0.94, green: 0.36, blue: 0.30)

struct DestructiveCapsule: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 16)
            .frame(height: 36)
            .background(coralAlert.opacity(configuration.isPressed ? 0.78 : 0.92), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.18), lineWidth: 1))
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
    }
}

struct InlineBanner<Actions: View>: View {
    let title: String
    let message: String
    var icon: String = "info.circle.fill"
    var tint: Color = spice
    @ViewBuilder let actions: () -> Actions

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(title, systemImage: icon)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(tint == spice ? spiceGlow : tint)
            if !message.isEmpty {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.86))
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            HStack(spacing: 10) {
                actions()
            }
            .padding(.top, 2)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(obsidian.opacity(0.82), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(tint.opacity(0.42), lineWidth: 1))
    }
}

struct DropdownChoice: Equatable {
    let value: String?
    let label: String
    let disabled: Bool

    init(_ value: String?, _ label: String, disabled: Bool = false) {
        self.value = value
        self.label = label
        self.disabled = disabled
    }
}

private final class FixedPopUpButton: NSPopUpButton {
    var fixedWidth: CGFloat = 215

    override var intrinsicContentSize: NSSize {
        let base = super.intrinsicContentSize
        return NSSize(width: fixedWidth, height: max(base.height, 26))
    }
}

struct FixedWidthPopUpButton: NSViewRepresentable {
    let items: [DropdownChoice]
    let selection: String?
    var width: CGFloat = 215
    var separatorAfterFirst: Bool = true
    let accessibilityLabel: String
    var disabledTooltip: String? = nil
    let onSelect: (String?) -> Void

    final class Coordinator: NSObject {
        var hasInitialized = false
        var lastItems: [DropdownChoice] = []
        var lastSelection: String?
        var lastEnabled = true
        var lastWidth: CGFloat = 215
        var lastA11y = ""
        var onSelect: (String?) -> Void

        init(onSelect: @escaping (String?) -> Void) {
            self.onSelect = onSelect
        }

        @objc func changed(_ sender: NSPopUpButton) {
            let obj = sender.selectedItem?.representedObject
            let newValue: String? = (obj is NSNull) ? nil : (obj as? String)
            if !hasInitialized || newValue != lastSelection {
                lastSelection = newValue
                onSelect(newValue)
            }
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(onSelect: onSelect)
    }

    func makeNSView(context: Context) -> NSPopUpButton {
        let button = FixedPopUpButton(frame: NSRect(x: 0, y: 0, width: width, height: 26), pullsDown: false)
        button.fixedWidth = width
        button.autoenablesItems = false
        button.lineBreakMode = .byTruncatingTail
        if let cell = button.cell as? NSPopUpButtonCell {
            cell.lineBreakMode = .byTruncatingTail
            cell.truncatesLastVisibleLine = true
        }
        button.setContentHuggingPriority(.required, for: .horizontal)
        button.setContentCompressionResistancePriority(.required, for: .horizontal)
        button.target = context.coordinator
        button.action = #selector(Coordinator.changed(_:))
        return button
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSPopUpButton, context: Context) -> CGSize? {
        CGSize(width: width, height: max(nsView.intrinsicContentSize.height, 26))
    }

    func updateNSView(_ nsView: NSPopUpButton, context: Context) {
        let coord = context.coordinator
        coord.onSelect = onSelect

        if let fixed = nsView as? FixedPopUpButton, fixed.fixedWidth != width {
            fixed.fixedWidth = width
            fixed.invalidateIntrinsicContentSize()
        }

        let effectiveEnabled = context.environment.isEnabled
        var effectiveItems = items
        if let sel = selection, !effectiveItems.contains(where: { $0.value == sel }) {
            effectiveItems.append(DropdownChoice(sel, sel))
        }

        if !coord.hasInitialized || effectiveItems != coord.lastItems {
            nsView.removeAllItems()
            if nsView.menu == nil {
                nsView.menu = NSMenu()
            }
            nsView.menu?.autoenablesItems = false
            for (idx, item) in effectiveItems.enumerated() {
                if separatorAfterFirst && idx == 1 && effectiveItems.first?.value == nil {
                    nsView.menu?.addItem(.separator())
                }
                let menuItem = NSMenuItem(title: item.label, action: nil, keyEquivalent: "")
                menuItem.representedObject = item.value ?? NSNull()
                menuItem.isEnabled = !item.disabled
                nsView.menu?.addItem(menuItem)
            }
            coord.lastItems = effectiveItems
        }

        let match = nsView.itemArray.first { item in
            guard !item.isSeparatorItem else { return false }
            if let sel = selection {
                return (item.representedObject as? String) == sel
            }
            return item.representedObject is NSNull
        }
        if let match {
            nsView.select(match)
        } else if let first = nsView.itemArray.first(where: { !$0.isSeparatorItem }) {
            nsView.select(first)
        }

        if !coord.hasInitialized || coord.lastEnabled != effectiveEnabled {
            nsView.isEnabled = effectiveEnabled
            coord.lastEnabled = effectiveEnabled
        }

        let selectedLabel = nsView.selectedItem?.title ?? effectiveItems.first?.label
        let tip = (!effectiveEnabled ? disabledTooltip : nil) ?? selectedLabel
        if nsView.toolTip != tip {
            nsView.toolTip = tip
        }

        if !coord.hasInitialized || coord.lastA11y != accessibilityLabel {
            nsView.setAccessibilityLabel(accessibilityLabel)
            coord.lastA11y = accessibilityLabel
        }

        coord.lastSelection = selection
        coord.lastWidth = width
        coord.hasInitialized = true
    }
}

func memoryFitTint(for est: EffectiveConfig.MemoryEstimate) -> Color {
    if est.isExceeds || est.isRisky { return coralAlert }
    if est.isTight { return spice }
    return ibad
}

// MARK: - Unified Memory Estimate & Hardware-Fit Card

struct MemoryFitCard: View {
    let config: EffectiveConfig
    let lastPeakRAMGB: Double?
    let memorySnapshot: HostMemorySnapshot
    let memoryWarning: MemoryHeadroomWarning?
    var isMemoryHardBlocked: Bool = false
    var compact: Bool = false
    var alertsOnly: Bool = false
    var initiallyExpanded: Bool = false
    var onSwitchProfile: ((String) -> Void)? = nil
    var onOpenAdvanced: (() -> Void)? = nil
    @ViewState private var expanded = false
    @ViewState private var copiedManifest = false

    static func hasAlert(config: EffectiveConfig, memoryWarning: MemoryHeadroomWarning?) -> Bool {
        guard let est = config.memory_estimate else { return false }
        return memoryWarning != nil
            || (!est.advice.isEmpty && (est.isExceeds || est.isRisky))
            || HardwareFitAdvisory.evaluate(config: config) != nil
    }

    @ViewBuilder
    private func advisoryBanners(
        est: EffectiveConfig.MemoryEstimate,
        tint: Color,
        isSeriesX: Bool,
        staticSeriesSFallback: String
    ) -> some View {
        if let warning = memoryWarning {
            let warnTint: Color = warning.severity == .critical ? coralAlert : spiceGlow
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(warnTint)
                Text(warning.message)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.92))
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                HStack(spacing: 8) {
                    if isMemoryHardBlocked, let onOpenAdvanced {
                        Button("Unlock in Advanced…") {
                            onOpenAdvanced()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .foregroundStyle(.white.opacity(0.84))
                        .fixedSize()
                    }
                    if let fallbackID = warning.fallbackProfileID,
                       let buttonTitle = warning.fallbackButtonTitle,
                       let onSwitchProfile {
                        Button(buttonTitle) {
                            onSwitchProfile(fallbackID)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(warnTint)
                        .controlSize(.small)
                        .fixedSize()
                    }
                }
            }
            .padding(.horizontal, 12).padding(.vertical, 9)
            .background(warnTint.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(warnTint.opacity(0.32), lineWidth: 1))
        } else if !est.advice.isEmpty && (!alertsOnly || est.isExceeds || est.isRisky) {
            HStack(spacing: 8) {
                Image(systemName: est.isRisky ? "exclamationmark.triangle.fill" : "info.circle.fill")
                    .font(.caption)
                    .foregroundStyle(tint)
                Text(est.advice)
                    .font(.caption)
                    .foregroundStyle(tint.opacity(0.92))
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                if isSeriesX, let onSwitchProfile {
                    Button("Switch to Series S") {
                        onSwitchProfile(staticSeriesSFallback)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .fixedSize()
                }
            }
            .padding(.horizontal, alertsOnly ? 12 : 0)
            .padding(.vertical, alertsOnly ? 9 : 0)
            .background(alertsOnly ? tint.opacity(0.12) : .clear, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(alertsOnly ? tint.opacity(0.32) : .clear, lineWidth: 1))
        }

        if memoryWarning == nil, let hwAdvisory = HardwareFitAdvisory.evaluate(config: config) {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "cpu")
                    .font(.callout)
                    .foregroundStyle(spiceGlow)
                VStack(alignment: .leading, spacing: 2) {
                    Text(hwAdvisory.title)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                    Text(hwAdvisory.message)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.86))
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                if let onSwitchProfile {
                    Button(hwAdvisory.buttonTitle) {
                        onSwitchProfile(hwAdvisory.targetProfileID)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(spice)
                    .controlSize(.small)
                    .fixedSize()
                }
            }
            .padding(.horizontal, 12).padding(.vertical, 9)
            .background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(spice.opacity(0.32), lineWidth: 1))
        }
    }

    var body: some View {
        let est = config.memory_estimate
        let tint = est.map(memoryFitTint) ?? ibad
        let idle = config.env["HAYT_IDLE_TEXTURE_MEMORY"].flatMap { $0.isEmpty || $0 == "0" ? nil : $0 }
        let isSeriesX = config.env["HAYT_CONSOLE"]?.lowercased() == "series-x"
        let staticSeriesSFallback = config.host.ram_gb <= 18 ? "16gb-safe" : "series-s-1080p-rt"

        if alertsOnly {
            if let est, Self.hasAlert(config: config, memoryWarning: memoryWarning) {
                VStack(alignment: .leading, spacing: 8) {
                    advisoryBanners(
                        est: est,
                        tint: tint,
                        isSeriesX: isSeriesX,
                        staticSeriesSFallback: staticSeriesSFallback
                    )
                }
            }
        } else {
        let inner = VStack(alignment: .leading, spacing: compact ? 8 : 11) {
                HStack(spacing: 10) {
                    Circle().fill(tint).frame(width: 8, height: 8)
                    Text(est?.fitHeadline(chipName: MacHardware.chipName, ramGB: config.host.ram_gb) ?? "Tuned for this Mac")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white.opacity(0.95))
                        .lineLimit(1)
                    Spacer()
                    if let est {
                        Text(est.rangeLabel)
                            .font(.system(.caption, design: .monospaced).weight(.semibold))
                            .foregroundStyle(tint)
                    }
                    if !initiallyExpanded {
                        Button {
                            withAnimation(.easeInOut(duration: 0.18)) { expanded.toggle() }
                        } label: {
                            HStack(spacing: 4) {
                                Text("Breakdown")
                                Image(systemName: expanded ? "chevron.up" : "chevron.down")
                                    .font(.caption2.weight(.semibold))
                            }
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }

                if let est {
                    let liveAvailGB: Double? = (memorySnapshot.physicalBytes > 0 && memorySnapshot.usedBytes > 0)
                        ? memorySnapshot.availableGB
                        : nil
                    MemoryRangeBar(estimate: est, tint: tint, availableGB: liveAvailGB)
                        .frame(height: compact ? 10 : 12)

                    HStack(spacing: 8) {
                        Text(String(format: "GPU limit: %.1f GB · Unified RAM: %d GB", est.effectiveBudgetGB, config.host.ram_gb))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        if est.overflowMB > 0 {
                            TelemetryChip(
                                text: est.isExceeds
                                    ? String(format: "+%.1f GB over limit — likely to crash", est.overflowGB)
                                    : String(format: "+%.1f GB over limit at peak", est.overflowGB),
                                icon: est.isExceeds ? "exclamationmark.octagon.fill" : "exclamationmark.triangle.fill",
                                tint: coralAlert
                            )
                        }
                        if memorySnapshot.pressure != .normal {
                            TelemetryChip(
                                text: memorySnapshot.pressure.label,
                                icon: "exclamationmark.triangle.fill",
                                tint: memorySnapshot.pressure == .critical ? coralAlert : spiceGlow
                            )
                        }
                        if memorySnapshot.lowPowerMode {
                            TelemetryChip(
                                text: "Low Power Mode",
                                icon: "battery.25",
                                tint: spiceGlow
                            )
                            .help("macOS Low Power Mode is on and will throttle CPU and GPU clocks. Turn it off in System Settings → Battery for full performance.")
                        }
                        Spacer()
                        if let lastPeakRAMGB, lastPeakRAMGB > 0 {
                            TelemetryChip(text: String(format: "Last peak: %.1f GB", lastPeakRAMGB), icon: "memorychip")
                        }
                        if !compact {
                            TelemetryChip(text: "Apple \(config.host.gpu_family)", tint: ibad)
                        }
                    }

                    advisoryBanners(
                        est: est,
                        tint: tint,
                        isSeriesX: isSeriesX,
                        staticSeriesSFallback: staticSeriesSFallback
                    )
                }

                if expanded || initiallyExpanded {
                    Divider().overlay(Color.white.opacity(0.06))
                    if let est {
                        VStack(spacing: 6) {
                            ForEach(est.breakdown) { item in
                                HStack {
                                    Text(item.label)
                                        .font(.caption)
                                        .foregroundStyle(.white.opacity(0.84))
                                    Spacer()
                                    Text(item.formattedRange)
                                        .font(.system(.caption, design: .monospaced))
                                        .foregroundStyle(item.high_mb < 0 ? ibad : .secondary)
                                }
                            }
                            if memorySnapshot.physicalBytes > 0 && memorySnapshot.usedBytes > 0 {
                                HStack {
                                    Text("Currently used by other apps")
                                        .font(.caption)
                                        .foregroundStyle(.white.opacity(0.84))
                                    Spacer()
                                    Text(String(format: "%.1f GB (%.1f GB free)", memorySnapshot.usedGB, memorySnapshot.availableGB))
                                        .font(.system(.caption, design: .monospaced))
                                        .foregroundStyle(memoryWarning != nil ? spiceGlow : .secondary)
                                }
                            }
                            if memorySnapshot.lowPowerMode {
                                HStack {
                                    Text("Power mode")
                                        .font(.caption)
                                        .foregroundStyle(.white.opacity(0.84))
                                    Spacer()
                                    Text("Low Power Mode (throttled)")
                                        .font(.system(.caption, design: .monospaced))
                                        .foregroundStyle(spiceGlow)
                                }
                            }
                            HStack {
                                Text("Idle texture cleanup")
                                    .font(.caption)
                                    .foregroundStyle(.white.opacity(0.84))
                                Spacer()
                                Text(idle.map { "After \($0)s idle" } ?? "Off")
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                            if est.effective_budget_mb < est.working_set_mb {
                                HStack {
                                    Text("Explicit budget cap")
                                        .font(.caption)
                                        .foregroundStyle(spiceGlow)
                                    Spacer()
                                    Text(String(format: "%.1f GB limit", est.effectiveBudgetGB))
                                        .font(.system(.caption, design: .monospaced))
                                        .foregroundStyle(spiceGlow)
                                }
                            }
                        }
                    }
                    HStack(spacing: 10) {
                        Text(config.manifest)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(copiedManifest ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(config.manifest, forType: .string)
                            copiedManifest = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedManifest = false }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(obsidian.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(.white.opacity(0.05), lineWidth: 1))
                }
        }
        if compact {
            inner
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(basalt, in: RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(
                            LinearGradient(
                                colors: [.white.opacity(0.10), .white.opacity(0.03)],
                                startPoint: .top, endPoint: .bottom
                            ),
                            lineWidth: 1
                        )
                )
                .shadow(color: .black.opacity(0.24), radius: 10, x: 0, y: 4)
        } else {
            Panel { inner }
        }
        }
    }
}

struct HeaderMemoryBar: View {
    let config: EffectiveConfig
    let lastPeakRAMGB: Double?
    let memorySnapshot: HostMemorySnapshot
    let memoryWarning: MemoryHeadroomWarning?
    var isMemoryHardBlocked: Bool = false
    var onSwitchProfile: (String) -> Void
    var onOpenAdvanced: () -> Void
    @ViewState private var showPopover = false

    var body: some View {
        let est = config.memory_estimate
        let tint = est.map(memoryFitTint) ?? ibad

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Circle().fill(tint).frame(width: 8, height: 8)
                Text(est?.fitHeadline(chipName: MacHardware.chipName, ramGB: config.host.ram_gb) ?? "Tuned for this Mac")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.95))
                    .lineLimit(1)
                Spacer(minLength: 8)
                if let est {
                    Text(est.rangeLabel)
                        .font(.system(.caption, design: .monospaced).weight(.semibold))
                        .foregroundStyle(tint)
                }
                Button {
                    showPopover.toggle()
                } label: {
                    HStack(spacing: 4) {
                        Text("Breakdown")
                        Image(systemName: showPopover ? "chevron.up" : "chevron.down")
                            .font(.caption2.weight(.semibold))
                    }
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .popover(isPresented: $showPopover, arrowEdge: .bottom) {
                    MemoryFitCard(
                        config: config,
                        lastPeakRAMGB: lastPeakRAMGB,
                        memorySnapshot: memorySnapshot,
                        memoryWarning: memoryWarning,
                        isMemoryHardBlocked: isMemoryHardBlocked,
                        compact: false,
                        initiallyExpanded: true,
                        onSwitchProfile: { id in
                            showPopover = false
                            onSwitchProfile(id)
                        },
                        onOpenAdvanced: {
                            showPopover = false
                            onOpenAdvanced()
                        }
                    )
                    .frame(width: 480)
                    .padding(12)
                }
            }

            if let est {
                let liveAvailGB: Double? = (memorySnapshot.physicalBytes > 0 && memorySnapshot.usedBytes > 0)
                    ? memorySnapshot.availableGB
                    : nil
                MemoryRangeBar(estimate: est, tint: tint, availableGB: liveAvailGB)
                    .frame(height: 8)

                HStack(spacing: 8) {
                    Text(String(format: "GPU limit: %.1f GB · Unified RAM: %d GB", est.effectiveBudgetGB, config.host.ram_gb))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if est.overflowMB > 0 {
                        TelemetryChip(
                            text: est.isExceeds
                                ? String(format: "+%.1f GB over limit — likely to crash", est.overflowGB)
                                : String(format: "+%.1f GB over limit at peak", est.overflowGB),
                            icon: est.isExceeds ? "exclamationmark.octagon.fill" : "exclamationmark.triangle.fill",
                            tint: coralAlert
                        )
                    }
                    if memorySnapshot.pressure != .normal {
                        TelemetryChip(
                            text: memorySnapshot.pressure.label,
                            icon: "exclamationmark.triangle.fill",
                            tint: memorySnapshot.pressure == .critical ? coralAlert : spiceGlow
                        )
                    }
                    if memorySnapshot.lowPowerMode {
                        TelemetryChip(
                            text: "Low Power Mode",
                            icon: "battery.25",
                            tint: spiceGlow
                        )
                        .help("macOS Low Power Mode is on and will throttle CPU and GPU clocks. Turn it off in System Settings → Battery for full performance.")
                    }
                    Spacer(minLength: 4)
                    if let lastPeakRAMGB, lastPeakRAMGB > 0 {
                        TelemetryChip(text: String(format: "Last peak: %.1f GB", lastPeakRAMGB), icon: "memorychip")
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct MemoryRangeBar: View {
    let estimate: EffectiveConfig.MemoryEstimate
    let tint: Color
    var availableGB: Double? = nil

    var body: some View {
        Canvas { ctx, size in
            let w = size.width
            let h = size.height
            let radius = h * 0.5
            let scaleMax = max(
                Double(estimate.working_set_mb),
                Double(estimate.effective_budget_mb),
                Double(estimate.high_mb) * 1.08,
                1024.0
            )
            let lowFrac = min(max(Double(estimate.low_mb) / scaleMax, 0), 1)
            let highFrac = min(max(Double(estimate.high_mb) / scaleMax, lowFrac), 1)
            let budgetFrac = min(max(Double(estimate.effective_budget_mb) / scaleMax, 0.05), 0.99)
            let budgetX = w * budgetFrac
            let lowW = w * lowFrac
            let highW = w * highFrac
            let inBudgetTint: Color = estimate.isComfortable ? ibad : spice

            let track = Path(roundedRect: CGRect(x: 0, y: 0, width: w, height: h), cornerRadius: radius)
            ctx.fill(track, with: .color(basaltRaised))
            ctx.stroke(track, with: .color(.white.opacity(0.08)), lineWidth: 1)

            func fillStriped(in layer: inout GraphicsContext, rect: CGRect, color: Color, fillAlpha: Double, stripeAlpha: Double) {
                guard rect.width > 0 else { return }
                layer.fill(Path(rect), with: .color(color.opacity(fillAlpha)))
                layer.drawLayer { stripeLayer in
                    stripeLayer.clip(to: Path(rect))
                    var stripes = Path()
                    var x = rect.minX - h
                    while x < rect.maxX + h {
                        stripes.move(to: CGPoint(x: x, y: h))
                        stripes.addLine(to: CGPoint(x: x + h, y: 0))
                        x += 6
                    }
                    stripeLayer.stroke(stripes, with: .color(color.opacity(stripeAlpha)), lineWidth: 1.5)
                }
            }

            ctx.drawLayer { layer in
                layer.clip(to: track)
                // In-budget portion (left of GPU limit tick)
                let inBudgetSolidW = min(lowW, budgetX)
                if inBudgetSolidW > 0 {
                    layer.fill(
                        Path(CGRect(x: 0, y: 0, width: inBudgetSolidW, height: h)),
                        with: .color(inBudgetTint.opacity(0.88))
                    )
                }
                let inBudgetBandEnd = min(highW, budgetX)
                if inBudgetBandEnd > inBudgetSolidW {
                    fillStriped(
                        in: &layer,
                        rect: CGRect(x: inBudgetSolidW, y: 0, width: inBudgetBandEnd - inBudgetSolidW, height: h),
                        color: inBudgetTint,
                        fillAlpha: 0.28,
                        stripeAlpha: 0.65
                    )
                }

                // Red overflow portion (right of GPU limit tick)
                if highW > budgetX {
                    let overSolidEnd = min(lowW, highW)
                    if overSolidEnd > budgetX {
                        layer.fill(
                            Path(CGRect(x: budgetX, y: 0, width: overSolidEnd - budgetX, height: h)),
                            with: .color(coralAlert.opacity(0.92))
                        )
                    }
                    let overBandStart = max(lowW, budgetX)
                    if highW > overBandStart {
                        fillStriped(
                            in: &layer,
                            rect: CGRect(x: overBandStart, y: 0, width: highW - overBandStart, height: h),
                            color: coralAlert,
                            fillAlpha: 0.42,
                            stripeAlpha: 0.88
                        )
                    }
                }
            }

            // Live available RAM marker when open apps pull free RAM below the GPU budget tick
            if let avail = availableGB, avail > 0, avail < estimate.effectiveBudgetGB {
                let availX = w * min(max((avail * 1024.0) / scaleMax, 0.02), 0.98)
                var availTick = Path()
                availTick.move(to: CGPoint(x: availX, y: 0))
                availTick.addLine(to: CGPoint(x: availX, y: h))
                ctx.stroke(
                    availTick,
                    with: .color(spiceGlow.opacity(0.9)),
                    style: StrokeStyle(lineWidth: 1.5, dash: [2.5, 2.0])
                )
            }

            // Crisp vertical GPU memory limit tick
            var tick = Path()
            tick.move(to: CGPoint(x: budgetX, y: -1))
            tick.addLine(to: CGPoint(x: budgetX, y: h + 1))
            ctx.stroke(tick, with: .color(.white.opacity(0.9)), lineWidth: 1.8)
        }
        .accessibilityLabel("Estimated memory \(estimate.rangeLabel)")
    }
}

// MARK: - Visual Preset Strip

struct PresetStrip: View {
    @ObservedObject var s: Session
    var compact: Bool = false
    var onSelectCustom: (() -> Void)? = nil
    var onMoreGraphics: (() -> Void)? = nil
    @ViewState private var hoveredID: String?

    var body: some View {
        if compact, let onMoreGraphics {
            Panel {
                content(unifiedCard: true, onMoreGraphics: onMoreGraphics)
            }
        } else {
            content(unifiedCard: false, onMoreGraphics: nil)
        }
    }

    @ViewBuilder
    private func content(unifiedCard: Bool, onMoreGraphics: (() -> Void)?) -> some View {
        let activeID = (s.settings.activePresetID == "custom" || s.customPresetSelected) ? "custom" : s.settings.activePresetID
        let focusID = hoveredID ?? activeID
        let focusedPreset = curatedPresets.first { $0.id == focusID }
        let hostRamGB = s.effectiveConfig?.host.ram_gb ?? Int(ProcessInfo.processInfo.physicalMemory >> 30)

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("QUALITY PRESET")
                    .font(.caption.bold())
                    .tracking(1.4)
                    .foregroundStyle(.secondary)
                Spacer()
                Menu {
                    ForEach(runProfile.choices, id: \.0) { value, label in
                        let ramTag: String = {
                            if let minRAM = Settings.recommendedMinRAMGB(forProfile: value),
                               hostRamGB > 0, hostRamGB < minRAM {
                                return " (Needs \(minRAM)+ GB)"
                            }
                            return ""
                        }()
                        Button {
                            s.selectPreset(value)
                        } label: {
                            if s.settings.selectedProfile == value && activeID == "custom" {
                                Label(label + ramTag, systemImage: "checkmark")
                            } else {
                                Text(label + ramTag)
                            }
                        }
                    }
                } label: {
                    Label("All profiles…", systemImage: "slider.horizontal.2.square")
                        .font(.caption.weight(.medium))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }

            HStack(spacing: 8) {
                ForEach(curatedPresets) { preset in
                    let needsBadge: String? = {
                        if let minRAM = preset.minRAMGB, hostRamGB > 0, hostRamGB < minRAM {
                            return "Needs \(minRAM)+ GB"
                        }
                        return nil
                    }()
                    presetTile(
                        id: preset.id,
                        title: preset.title,
                        badge: needsBadge,
                        isSelected: activeID == preset.id,
                        isInteractive: true
                    ) {
                        s.selectPreset(preset.id)
                    }
                }
                presetTile(
                    id: "custom",
                    title: "Custom",
                    badge: nil,
                    isSelected: activeID == "custom",
                    isInteractive: true
                ) {
                    if !s.restoreCustomPreset() {
                        onSelectCustom?()
                    }
                }
            }
            .onHover { hovering in
                if !hovering { hoveredID = nil }
            }

            let overrideCount = s.settings.modifiedOptionIDs.count
            let profileLabel = runProfile.choices.first { $0.0 == s.settings.selectedProfile }?.1 ?? s.settings.selectedProfile
            let basePresetTitle = curatedPresets.first { $0.id == s.settings.selectedProfile }?.title ?? profileLabel

            if compact {
                let summaryRow = HStack(spacing: 8) {
                    if let preset = focusedPreset {
                        let summaryItems = resolvedSummaryItems(for: preset)
                        Text(preset.title)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white.opacity(0.92))
                        Text("·")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(summaryItems.map(\.1).joined(separator: " · "))
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        if let minRAM = preset.minRAMGB, hostRamGB > 0, hostRamGB < minRAM {
                            Text("Needs \(minRAM)+ GB")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(coralAlert)
                                .padding(.horizontal, 6).padding(.vertical, 1)
                                .background(coralAlert.opacity(0.12), in: Capsule())
                        }
                        Spacer(minLength: 6)
                        if !unifiedCard, let onSelectCustom {
                            Button("Customize →") { onSelectCustom() }
                                .buttonStyle(.link)
                                .font(.caption)
                                .fixedSize()
                        }
                    } else if overrideCount > 0 {
                        Text("Custom")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        Text("· \(overrideCount) override\(overrideCount == 1 ? "" : "s") · Base: \(profileLabel)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Spacer(minLength: 6)
                        Button("Clear") {
                            s.selectPreset(s.settings.selectedProfile, clearSavedCustom: true)
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                        .fixedSize()
                        if !unifiedCard, let onSelectCustom {
                            Button("Edit in Graphics →") { onSelectCustom() }
                                .buttonStyle(.link)
                                .font(.caption)
                                .fixedSize()
                        }
                    } else {
                        Text("Custom")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        Text("· Fine-tune console, resolution, lighting, and graphics")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Spacer(minLength: 6)
                        if !unifiedCard, let onSelectCustom {
                            Button("Open Graphics →") { onSelectCustom() }
                                .buttonStyle(.link)
                                .font(.caption)
                                .fixedSize()
                        }
                    }
                }
                if unifiedCard {
                    summaryRow
                        .frame(minHeight: 18)
                    if let onMoreGraphics {
                        Divider()
                        QuickPerformanceBar(s: s, embedded: true, onMoreGraphics: onMoreGraphics)
                    }
                } else {
                    summaryRow
                        .frame(minHeight: 34)
                        .padding(.horizontal, 12).padding(.vertical, 8)
                        .background(basalt, in: RoundedRectangle(cornerRadius: 10))
                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(.white.opacity(0.06), lineWidth: 1))
                }
            } else {
                HStack(spacing: 12) {
                    if let preset = focusedPreset {
                        let summaryItems = resolvedSummaryItems(for: preset)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(preset.id == "default" ? "Auto (recommended for this Mac)" : preset.title)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.white.opacity(0.92))
                                if let minRAM = preset.minRAMGB, hostRamGB > 0, hostRamGB < minRAM {
                                    Text("Needs \(minRAM)+ GB unified memory")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(coralAlert)
                                }
                            }
                            Text(preset.subtitle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        HStack(spacing: 8) {
                            ForEach(summaryItems, id: \.0) { key, value in
                                VStack(alignment: .trailing, spacing: 1) {
                                    Text(key)
                                        .font(.system(size: 9.5, weight: .medium))
                                        .foregroundStyle(.secondary)
                                    Text(value)
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.90))
                                }
                            }
                        }
                    } else if overrideCount > 0 {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Custom settings")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(spiceGlow)
                            Text("Base: \(profileLabel) · \(overrideCount) override\(overrideCount == 1 ? "" : "s") active")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button("Clear preset overrides") {
                            s.selectPreset(s.settings.selectedProfile, clearSavedCustom: true)
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    } else if s.customPresetSelected {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Custom settings")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(spiceGlow)
                            Text("Customizing on top of \(profileLabel) — adjust any setting below to override it.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button("Back to \(basePresetTitle)") {
                            s.customPresetSelected = false
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    } else {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Custom settings")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(spiceGlow)
                            Text("Click to jump to individual console, resolution, lighting, and graphics controls below.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                }
                .frame(minHeight: 46)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(basalt, in: RoundedRectangle(cornerRadius: 11))
                .overlay(RoundedRectangle(cornerRadius: 11).stroke(.white.opacity(0.06), lineWidth: 1))
            }
        }
    }

    private func resolvedSummaryItems(for preset: IntentPreset) -> [(String, String)] {
        if preset.id == "default",
           s.settings.selectedProfile == "default",
           let cfg = s.baselineConfig ?? s.effectiveConfig {
            let console = cfg.env["HAYT_CONSOLE"]?.lowercased() == "series-x" ? "Series X" : "Series S"
            let rawOut = cfg.env["HAYT_OUTPUT"] ?? "1920x1080"
            let outShort: String = switch rawOut {
            case "3840x2160": "4K"
            case "2560x1440": "1440p"
            case "1920x1080": "1080p"
            case "1280x720": "720p"
            default: rawOut
            }
            let rays = ["1", "hw"].contains((cfg.env["HAYT_RAYS"] ?? "0").lowercased()) ? "HW RT" : "Stand-in"
            let rawFg = cfg.env["HAYT_METALFX_FG"] ?? "0"
            let rawMult = cfg.env["HAYT_FG_MULTIPLIER"] ?? "2"
            let rawAne = (cfg.env["HAYT_REDSTONE_NEURAL"] ?? "0").lowercased()
            let aneOn = ["1", "2", "3", "on", "force", "worker"].contains(rawAne)
            let fg: String
            if rawFg == "redstone" {
                let base = (rawMult == "3" || rawMult == "4") ? "Redstone \(rawMult)×" : "Redstone"
                fg = aneOn ? "\(base) · ANE" : base
            } else {
                fg = rawFg == "1" ? "On" : "Off"
            }
            return [("Console", console), ("Output", outShort), ("Lighting", rays), ("Frame Gen", fg)]
        }
        return preset.summary
    }

    private func presetTile(
        id: String,
        title: String,
        badge: String?,
        isSelected: Bool,
        isInteractive: Bool,
        action: @escaping () -> Void
    ) -> some View {
        let isHovered = hoveredID == id
        return Button {
            if isInteractive { action() }
        } label: {
            VStack(spacing: 2) {
                Text(title)
                    .font(.system(size: 12.5, weight: isSelected ? .bold : .medium))
                    .foregroundStyle(isSelected ? obsidian : (badge != nil ? .white.opacity(0.54) : .white.opacity(0.84)))
                    .lineLimit(1)
                if let badge {
                    Text(badge)
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(isSelected ? obsidian.opacity(0.8) : coralAlert.opacity(0.92))
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, badge != nil ? 5 : (compact ? 7 : 9))
            .background(
                isSelected
                    ? AnyShapeStyle(LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom))
                    : AnyShapeStyle(basaltRaised),
                in: RoundedRectangle(cornerRadius: 10)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(
                        isSelected ? Color.white.opacity(0.24)
                            : (isHovered ? Color.white.opacity(0.22)
                                : (badge != nil ? coralAlert.opacity(0.26) : Color.white.opacity(0.08))),
                        lineWidth: 1
                    )
            )
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            if hovering {
                hoveredID = id
            }
        }
    }
}

struct QuickPerformanceBar: View {
    @ObservedObject var s: Session
    var embedded: Bool = false
    var onMoreGraphics: () -> Void

    @ViewBuilder
    private func primaryControls(
        showFG: Bool,
        fgPaused: Bool,
        fgChoices: [DropdownChoice],
        capChoices: [DropdownChoice]
    ) -> some View {
        if showFG {
            HStack(spacing: 6) {
                Text("Frame gen")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .fixedSize()
                if fgPaused {
                    FixedWidthPopUpButton(
                        items: [DropdownChoice(nil, "Paused (< 60 FPS)")],
                        selection: nil,
                        width: 138,
                        separatorAfterFirst: false,
                        accessibilityLabel: "Frame generation"
                    ) { _ in }
                    .frame(width: 138)
                    .disabled(true)
                    .help("Frame generation pauses automatically below 60 FPS.")
                } else {
                    FixedWidthPopUpButton(
                        items: fgChoices,
                        selection: s.settings.values["HAYT_METALFX_FG"],
                        width: 138,
                        separatorAfterFirst: true,
                        accessibilityLabel: "Frame generation"
                    ) { selection in
                        s.settings.values["HAYT_METALFX_FG"] = selection
                    }
                    .frame(width: 138)
                    .disabled(s.running)
                    .help("Choose AMD Redstone, MetalFX, or Off. Pauses automatically when FPS cap is below 60.")
                }
            }
        }

        HStack(spacing: 6) {
            Text("FPS cap")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .fixedSize()
            FixedWidthPopUpButton(
                items: capChoices,
                selection: s.settings.values["HAYT_FPS_CAP"],
                width: 108,
                separatorAfterFirst: true,
                accessibilityLabel: "Frame-rate limit"
            ) { selection in
                s.settings.values["HAYT_FPS_CAP"] = selection
            }
            .frame(width: 108)
            .disabled(s.running)
            .help("Caps your frame rate for steadier pacing. Game default keeps 30 FPS native; Uncapped unlocks up to 240 FPS.")
        }
    }

    @ViewBuilder
    private func launchControls(skipChoices: [DropdownChoice]) -> some View {
        HStack(spacing: 6) {
            Text("Skip movies")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .fixedSize()
            FixedWidthPopUpButton(
                items: skipChoices,
                selection: s.settings.values["HAYT_SKIP_MOVIES"],
                width: 108,
                separatorAfterFirst: true,
                accessibilityLabel: "Skip movies"
            ) { selection in
                s.settings.values["HAYT_SKIP_MOVIES"] = selection
            }
            .frame(width: 108)
            .disabled(s.running)
            .help("Skips startup intro videos (or all Bink2 movies) to reach the menu faster.")
        }

        let autoStartOn = Binding<Bool>(
            get: { !(s.settings.values["HAYT_KEYS"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty },
            set: { s.settings.values["HAYT_KEYS"] = $0 ? "menu:Enter" : nil }
        )
        Toggle("Auto-load", isOn: autoStartOn)
            .toggleStyle(.checkbox)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
            .controlSize(.small)
            .fixedSize()
            .disabled(s.running)
            .help("Automatically presses Enter on startup and menu screens to load straight into your save, then turns off once in game (HAYT_KEYS=menu:Enter).")
    }

    var body: some View {
        let showFG = Settings.frameGeneration && s.settings.active.contains(where: { $0.id == "HAYT_METALFX_FG" })
        let fgPaused = s.settings.fgPausedByFpsCap
        let fgChoices: [DropdownChoice] = [
            DropdownChoice(nil, s.settings.frameGenerationDefault(redstoneInstalled: s.redstoneInstalled)),
            DropdownChoice("1", "MetalFX"),
            DropdownChoice("redstone", s.redstoneInstalled ? "AMD Redstone" : "AMD Redstone (not installed)", disabled: !s.redstoneInstalled),
            DropdownChoice("0", "Off"),
        ]
        let capDefaultLabel: String = {
            if let env = s.effectiveConfig?.env,
               (env["HAYT_FPS_CAP"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || env["HAYT_FPS_CAP"] == "0",
               let native = Int((env["HAYT_FRAME_RATE"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines)),
               native > 0 {
                if native >= 240 { return "Auto (Uncapped)" }
                let rawFg = (env["HAYT_METALFX_FG"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let fgOn = !rawFg.isEmpty && rawFg != "0" && rawFg != "off" && rawFg != "false"
                let mult = fgOn ? (rawFg == "redstone" ? (Int(env["HAYT_FG_MULTIPLIER"] ?? "2") ?? 2) : 2) : 1
                return "Auto (\(native * mult) FPS)"
            }
            return "Game default"
        }()
        let capChoices: [DropdownChoice] = [DropdownChoice(nil, capDefaultLabel)]
            + (allOptions.first(where: { $0.id == "HAYT_FPS_CAP" })?.choices ?? []).map {
                DropdownChoice($0.0, $0.0 == "uncapped" ? "Uncapped" : $0.1)
            }
        let skipChoices: [DropdownChoice] = [
            DropdownChoice(nil, "Off"),
            DropdownChoice("intro", "Intro movies"),
            DropdownChoice("all", "All movies"),
        ]
        let moreLink = Button("More in Graphics →") { onMoreGraphics() }
            .buttonStyle(.link)
            .font(.caption)
            .fixedSize()

        let row = ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                primaryControls(
                    showFG: showFG,
                    fgPaused: fgPaused,
                    fgChoices: fgChoices,
                    capChoices: capChoices
                )
                launchControls(skipChoices: skipChoices)
                Spacer(minLength: 6)
                moreLink
            }
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    primaryControls(
                        showFG: showFG,
                        fgPaused: fgPaused,
                        fgChoices: fgChoices,
                        capChoices: capChoices
                    )
                    Spacer(minLength: 0)
                }
                HStack(spacing: 10) {
                    launchControls(skipChoices: skipChoices)
                    Spacer(minLength: 6)
                    moreLink
                }
            }
        }

        if embedded {
            row
        } else {
            row
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(basalt, in: RoundedRectangle(cornerRadius: 11))
                .overlay(RoundedRectangle(cornerRadius: 11).stroke(.white.opacity(0.06), lineWidth: 1))
        }
    }
}

// MARK: - Option Badges, Native Controls, Section Reset

struct OptionBadgePill: View {
    let badge: OptionBadge
    private var tooltip: String {
        switch badge {
        case .experimental: return "Experimental setting."
        case .diagnostic: return "Diagnostic setting for troubleshooting."
        case .retranslatesShaders: return "Changing this refreshes your shader cache: base shaders re-prepare before launch, and new scenes re-cache once on first sight in game."
        }
    }
    var body: some View {
        let tint: Color = switch badge {
        case .experimental: spiceGlow
        case .diagnostic: coralAlert.opacity(0.92)
        case .retranslatesShaders: coralAlert
        }
        Text(badge.rawValue)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.12), in: Capsule())
            .overlay(Capsule().stroke(tint.opacity(0.32), lineWidth: 0.75))
            .help(tooltip)
    }
}

struct OptionSection: View {
    @ObservedObject var s: Session
    let title: String?
    let list: [Option]
    var onlyChanged = false
    var highlighted = false
    var onInstallFSR: (() -> Void)? = nil
    var onInstallRedstone: (() -> Void)? = nil

    var body: some View {
        let active = Set(s.settings.activeOptions(redstoneInstalled: s.redstoneInstalled).map(\.id))
        let modCount = s.settings.modifiedCount(in: list)
        let visible = onlyChanged ? list.filter { s.settings.isModified($0.id) } : list

        if !visible.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                if let title {
                    HStack(spacing: 8) {
                        Circle().fill(spice).frame(width: 5, height: 5)
                        Text(title.uppercased())
                            .font(.caption.bold())
                            .tracking(1.6)
                            .foregroundStyle(.secondary)
                        if modCount > 0 {
                            Text("\(modCount) changed")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(spiceGlow)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(spice.opacity(0.14), in: Capsule())
                        }
                        Spacer()
                        if modCount > 0 {
                            Button("Reset section") {
                                s.settings.resetSection(list)
                                s.refreshEffectiveConfig(immediate: true)
                            }
                            .buttonStyle(.link)
                            .font(.caption)
                        }
                    }
                    .frame(minHeight: 20)
                    .padding(.top, 6)
                }

                Panel {
                    ForEach(visible) { opt in
                        if opt.id != visible.first?.id { Divider() }
                        OptionRow(s: s, opt: opt, isEnabled: active.contains(opt.id), onInstallFSR: onInstallFSR, onInstallRedstone: onInstallRedstone)
                        if opt.id == "HAYT_KEYMAP" {
                            Divider()
                            DualSenseControls(settings: $s.settings, seed: s.profile.seed)
                        }
                    }
                }
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(spice.opacity(highlighted ? 0.65 : 0), lineWidth: 1.5)
                        .animation(.easeInOut(duration: 0.35), value: highlighted)
                )
            }
        }
    }
}

struct OptionRow: View {
    @ObservedObject var s: Session
    let opt: Option
    let isEnabled: Bool
    var contextLabel: String? = nil
    var onJump: (() -> Void)? = nil
    var onInstallFSR: (() -> Void)? = nil
    var onInstallRedstone: (() -> Void)? = nil
    @ViewState private var showDetail = false

    private static let defaultOnToggleIDs: Set<String> = [
        "HAYT_DEPTH_OF_FIELD", "HAYT_DARK_EDGES", "HAYT_VIGNETTE", "HAYT_HEAT_HAZE",
        "HAYT_SETTINGS_MENU", "HAYT_METALFX_FG_CLEAN", "HAYT_METAL_RETINA",
        "HAYT_HOST_PADS", "HAYT_ONE_PAD", "HAYT_PAD_RUMBLE", "HAYT_MOUSE_PAD", "HAYT_STEER_RAMP",
        "HAYT_METAL_NO_APP_NAP",
    ]

    private var rtEffective: Bool {
        let raw = (s.settings.values["RAYS"] ?? s.effectiveConfig?.env["HAYT_RAYS"] ?? "0").lowercased()
        return ["1", "hw", "hybrid", "compute"].contains(raw)
    }

    private var proLookEffective: Bool {
        let raw = s.settings.values["HAYT_PRO_LOOK"] ?? s.effectiveConfig?.env["HAYT_PRO_LOOK"]
        return raw == "1"
    }

    private var fpsOverlayEffective: Bool {
        let raw = s.settings.values["HAYT_METAL_FPS_OVERLAY"] ?? s.effectiveConfig?.env["HAYT_METAL_FPS_OVERLAY"]
        return raw == "1"
    }

    private var hdrBlocked: Bool {
        opt.id == "HAYT_HDR" && !s.hasHDRDisplay && s.settings.values["HAYT_HDR"] != "1"
    }

    private var hudScaleBlocked: Bool {
        opt.id == "HAYT_METAL_HUD_SCALE" && !fpsOverlayEffective
    }

    private var fullReflectionsBlocked: Bool {
        opt.id == "HAYT_FULL_REFLECTIONS" && !rtEffective
    }

    private var fgPausedByCap: Bool {
        opt.id == "HAYT_METALFX_FG" && s.settings.fgPausedByFpsCap
    }

    private var fromProBadge: Bool {
        opt.id == "HAYT_FULL_REFLECTIONS" && proLookEffective && rtEffective && s.settings.values["HAYT_FULL_REFLECTIONS"] == nil
    }

    private var rowEnabled: Bool {
        isEnabled && !hdrBlocked && !hudScaleBlocked && !fullReflectionsBlocked && !fgPausedByCap
    }

    private var dynamicSliderSuffix: String? {
        guard ["HAYT_CROWD_DENSITY", "HAYT_TRAFFIC_DENSITY", "HAYT_DRAW_SCALE"].contains(opt.id),
              s.settings.values[opt.id] != nil else { return nil }
        guard let effEst = s.effectiveConfig?.memory_estimate,
              let baseEst = s.baselineConfig?.memory_estimate else { return nil }
        let dLow = Double(effEst.low_mb - baseEst.low_mb) / 1024.0
        let dHigh = Double(effEst.high_mb - baseEst.high_mb) / 1024.0
        guard abs(dLow) >= 0.05 || abs(dHigh) >= 0.05 else { return nil }
        let sign = dHigh >= 0 ? "+" : "−"
        let lo = abs(min(dLow, dHigh))
        let hi = abs(max(dLow, dHigh))
        if abs(hi - lo) < 0.05 {
            return String(format: "Estimated RAM delta vs auto: %@%.1f GB.", sign, hi)
        }
        return String(format: "Estimated RAM delta vs auto: %@%.1f–%.1f GB.", sign, lo, hi)
    }

    var body: some View {
        let modified = s.settings.isModified(opt.id)
        let baseHint: String = {
            if hdrBlocked { return "No HDR display detected on this Mac." }
            if hudScaleBlocked { return "Turn on Frame rate and pipeline progress above to adjust overlay size." }
            if fullReflectionsBlocked { return "Requires Hardware or Compute rays." }
            if fgPausedByCap { return "Paused while Frame-rate limit is below 60 FPS (choose 60 FPS, Uncapped, or Game default to re-enable)." }
            if opt.id == "HAYT_FPS_CAP" && s.settings.fpsCapUncapped {
                return "Unlocks the title’s native frame-rate limit up to 240 FPS while keeping physics and driving at normal speed."
            }
            if opt.id == "HAYT_FPS_CAP", let cap = s.settings.fpsCapValue {
                if cap < 60 {
                    return "Locked at \(cap) FPS — frame generation pauses automatically below 60 FPS for lower latency and steady pacing."
                }
                let effFg = (s.effectiveConfig?.env["HAYT_METALFX_FG"] ?? s.settings.values["HAYT_METALFX_FG"] ?? "0").lowercased()
                let fgOn = !effFg.isEmpty && effFg != "0" && effFg != "off" && effFg != "false"
                if fgOn {
                    return "Locked at \(cap) FPS — Hayt coordinates frame generation automatically."
                }
                return "Locked at \(cap) FPS natively."
            }
            if opt.id == "HAYT_FG_MULTIPLIER" {
                let sel = s.settings.values["HAYT_FG_MULTIPLIER"] ?? "2"
                if sel == "3" || sel == "4" {
                    if s.maxDisplayHz < 100 {
                        return "Your display is \(s.maxDisplayHz) Hz — 3× and 4× are designed for 120 Hz displays and automatically stay at 2× above 30 base FPS."
                    }
                    if let cap = s.settings.fpsCapValue,
                       let effMult = s.effectiveConfig?.env["HAYT_FG_MULTIPLIER"],
                       effMult != sel {
                        return "Using \(effMult)× automatically to match your \(cap) FPS frame-rate limit."
                    }
                    if s.settings.fpsCapValue == nil {
                        return "Works best on 120 Hz displays with steady pacing — try setting Frame-rate limit below (such as 90 or 120 FPS) if frame rate fluctuates."
                    }
                }
            }
            if opt.id == "RAYS" { return s.settings.lightingHint }
            if opt.id == upscaler.id { return s.settings.upscalerHint(fsrInstalled: s.fsrInstalled) }
            if opt.id == wineRuntime.id { return s.settings.runtimeHint(arm64Installed: s.arm64Installed, crossArch: s.arm64CrossArch, mastInstalled: s.mastInstalled, legacyLoader: s.arm64LegacyLoader) }
            return opt.hint
        }()
        let hint = dynamicSliderSuffix.map { baseHint.isEmpty ? $0 : "\(baseHint) \($0)" } ?? baseHint

        HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(opt.name).fontWeight(.medium)
                    if modified {
                        Circle()
                            .fill(spice)
                            .frame(width: 6, height: 6)
                            .help("Overridden from profile/default")
                    }
                    if fromProBadge {
                        Text("From Pro")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundStyle(ibad)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(ibad.opacity(0.12), in: Capsule())
                            .overlay(Capsule().stroke(ibad.opacity(0.32), lineWidth: 0.75))
                    }
                    ForEach(opt.badges, id: \.self) { badge in
                        OptionBadgePill(badge: badge)
                    }
                    if !opt.detail.isEmpty {
                        Button {
                            showDetail.toggle()
                        } label: {
                            Image(systemName: "questionmark.circle")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("More about \(opt.name)")
                        .popover(isPresented: $showDetail, arrowEdge: .trailing) {
                            VStack(alignment: .leading, spacing: 8) {
                                Text(opt.name)
                                    .font(.subheadline.weight(.semibold))
                                Text(opt.detail)
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            .frame(width: 320, alignment: .leading)
                            .padding(14)
                        }
                    }
                    if let contextLabel {
                        Button {
                            onJump?()
                        } label: {
                            Text(contextLabel)
                                .font(.caption2.weight(.medium))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 6).padding(.vertical, 2)
                                .background(basaltRaised, in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                if !hint.isEmpty {
                    Text(hint)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if opt.id == upscaler.id && !s.fsrInstalled, let onInstallFSR {
                    Button {
                        onInstallFSR()
                    } label: {
                        Label(s.fsrNeedsUpdate ? "Update FSR 4 to v5.3…" : "Install FSR 4…", systemImage: "arrow.down.circle")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.link)
                    .padding(.top, 1)
                }
                if opt.id == "HAYT_METALFX_FG" && Settings.frameGeneration && !s.redstoneInstalled, let onInstallRedstone {
                    Button {
                        onInstallRedstone()
                    } label: {
                        Label("Install AMD Redstone…", systemImage: "arrow.down.circle")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.link)
                    .padding(.top, 1)
                }
            }
            .help(opt.id)

            Spacer(minLength: 10)

            HStack(spacing: 8) {
                if modified {
                    Button {
                        s.settings.values[opt.id] = nil
                        if opt.id == preferredDisplay.id {
                            s.settings.values[preferredDisplayName] = nil
                        }
                        s.refreshEffectiveConfig(immediate: true)
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Reset \(opt.name) to default")
                }

                control
                    .disabled(!rowEnabled)
            }
        }
    }

    @ViewBuilder
    private var control: some View {
        switch opt.resolvedControlStyle {
        case .toggle:
            toggleControl
        case .segmented:
            segmentedControl
        case .slider:
            sliderControl
        case .picker, .auto:
            pickerControl
        }
    }

    private func parseBool(_ raw: String?) -> Bool? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if trimmed.isEmpty { return nil }
        return trimmed != "0" && trimmed != "false" && trimmed != "off"
    }

    private var toggleControl: some View {
        let baselineIsOn: Bool = {
            if opt.id == "HAYT_FULL_REFLECTIONS" {
                return proLookEffective && rtEffective
            }
            if let base = parseBool(s.baselineValue(for: opt.id)) { return base }
            return Self.defaultOnToggleIDs.contains(opt.id)
        }()
        let isOn: Bool = {
            if let saved = parseBool(s.settings.values[opt.id]) { return saved }
            if opt.id == "HAYT_FULL_REFLECTIONS" { return proLookEffective && rtEffective }
            if let eff = parseBool(s.effectiveConfig?.env[opt.id]) { return eff }
            return baselineIsOn
        }()
        let isDefault = s.settings.values[opt.id] == nil
        return HStack(spacing: 8) {
            if isDefault {
                Text(fromProBadge ? "Pro" : "Default")
                    .font(.caption2)
                    .foregroundStyle(fromProBadge ? ibad : .secondary)
            }
            Toggle(opt.name, isOn: Binding(
                get: { isOn },
                set: { newVal in
                    s.settings.values[opt.id] = (newVal == baselineIsOn) ? nil : (newVal ? "1" : "0")
                }
            ))
            .toggleStyle(.switch)
            .labelsHidden()
        }
    }

    @ViewBuilder
    private var segmentedControl: some View {
        if opt.id == "HAYT_CONSOLE" {
            let effective = s.settings.values[opt.id] ?? (s.settings.effectiveIsSeriesX(effective: s.effectiveConfig) ? "series-x" : "series-s")
            let baselineVal = s.baselineValue(for: opt.id)?.lowercased()
            Picker(opt.name, selection: Binding<String>(
                get: { effective },
                set: { newVal in
                    s.settings.values[opt.id] = (baselineVal == newVal) ? nil : newVal
                    if let size = s.settings.values["HAYT_OUTPUT"], !s.settings.supportsOutput(size, effective: s.effectiveConfig) {
                        s.settings.values["HAYT_OUTPUT"] = nil
                    }
                }
            )) {
                Text("Series S").tag("series-s")
                Text("Series X").tag("series-x")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 215)
        } else if opt.id == "HAYT_METAL_ASPECT_16_9" {
            Picker(opt.name, selection: Binding<String?>(
                get: { s.settings.values[opt.id] },
                set: { s.settings.values[opt.id] = $0 }
            )) {
                Text("Fit 16:9").tag(nil as String?)
                Text("Stretch").tag(Optional("0"))
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 215)
        } else if opt.id == "HAYT_SERIES_S_POOLS" {
            let baselineVal = s.baselineValue(for: opt.id) == "fit" ? "fit" : "0"
            let effective = s.settings.values[opt.id] ?? (s.effectiveConfig?.env[opt.id] == "fit" ? "fit" : "0")
            Picker(opt.name, selection: Binding<String>(
                get: { effective },
                set: { newVal in
                    s.settings.values[opt.id] = (newVal == baselineVal) ? nil : newVal
                }
            )) {
                Text("Fit").tag("fit")
                Text("Game").tag("0")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 215)
        } else {
            pickerControl
        }
    }

    @ViewBuilder
    private var sliderControl: some View {
        if opt.id == renderQuality.id {
            let currentRaw = s.settings.values[opt.id]
            let isQuality = currentRaw == "quality"
            let numericPct: Double = {
                if let raw = currentRaw, raw.hasSuffix("%"), let v = Double(raw.dropLast()) {
                    return min(max(v, 50), 66)
                }
                return 58
            }()
            HStack(spacing: 8) {
                Button("Quality") {
                    s.settings.values[opt.id] = isQuality ? nil : "quality"
                }
                .buttonStyle(.plain)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(isQuality ? obsidian : .white.opacity(0.8))
                .padding(.horizontal, 7).padding(.vertical, 3)
                .background(isQuality ? spice : basaltRaised, in: Capsule())
                Slider(
                    value: Binding(
                        get: { numericPct },
                        set: { val in
                            let rounded = Int(val.rounded())
                            s.settings.values[opt.id] = rounded == 58 ? nil : "\(rounded)%"
                        }
                    ),
                    in: 50...66,
                    step: 1
                )
                .frame(width: 112)
                Text(isQuality ? "Quality" : currentRaw ?? "58% (auto)")
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(currentRaw == nil ? .secondary : .primary)
                    .frame(width: 72, alignment: .trailing)
            }
        } else {
            let pctValues = opt.choices.compactMap { pair -> (String, Double)? in
                let trimmed = pair.1.trimmingCharacters(in: CharacterSet(charactersIn: "%"))
                guard let num = Double(trimmed) else { return nil }
                return (pair.0, num)
            }
            if let first = pctValues.first, let last = pctValues.last, pctValues.count >= 2 {
                let fallbackPct: Double = opt.id == "HAYT_DRAW_SCALE" ? 70 : 50
                let baselinePct: Double = {
                    guard let raw = s.baselineValue(for: opt.id), let factor = Double(raw) else {
                        return fallbackPct
                    }
                    return (factor * 100.0).rounded()
                }()
                let currentRaw = s.settings.values[opt.id]
                let currentPct = pctValues.first { $0.0 == currentRaw }?.1 ?? baselinePct
                HStack(spacing: 8) {
                    Slider(
                        value: Binding(
                            get: { currentPct },
                            set: { val in
                                if let nearest = pctValues.min(by: { abs($0.1 - val) < abs($1.1 - val) }) {
                                    if Int(nearest.1.rounded()) == Int(baselinePct.rounded()) {
                                        s.settings.values[opt.id] = nil
                                    } else {
                                        s.settings.values[opt.id] = nearest.0
                                    }
                                }
                            }
                        ),
                        in: first.1...last.1,
                        step: 10
                    )
                    .frame(width: 136)
                    Text(currentRaw == nil ? "\(Int(baselinePct))% (auto)" : "\(Int(currentPct))%")
                        .font(.system(.caption, design: .monospaced))
                        .foregroundStyle(currentRaw == nil ? .secondary : .primary)
                        .frame(width: 72, alignment: .trailing)
                }
            } else {
                pickerControl
            }
        }
    }

    private var pickerControl: some View {
        let connected = opt.id == preferredDisplay.id ? s.connectedDisplays : []
        let fsr = opt.id != upscaler.id || s.fsrInstalled
        let grid = opt.id != upscaler.id || s.fsrReducedGrid
        let mastOk = s.mastInstalled
        let defaultText = opt.id == upscaler.id ? s.settings.upscalerDefault(fsrInstalled: fsr) : resolvedDefaultLabel
        let choices = opt.id == upscaler.id
            ? s.settings.upscalerChoices
            : opt.id == preferredDisplay.id
                ? s.settings.displayChoices(connected)
                : opt.choices
        let currentSelection = s.settings.values[opt.id]

        var dropdownItems: [DropdownChoice] = [DropdownChoice(nil, defaultText)]
        for (value, label) in choices {
            let itemLabel: String
            if opt.id == wineRuntime.id {
                itemLabel = s.settings.runtimeLabel(value, label, arm64Installed: s.arm64Installed, crossArch: s.arm64CrossArch, mastInstalled: mastOk, legacyLoader: s.arm64LegacyLoader)
            } else if opt.id == "HAYT_METALFX_FG" && value == "redstone" && !s.redstoneInstalled {
                itemLabel = label + " (not installed)"
            } else {
                itemLabel = s.settings.upscalerLabel(value, label, fsrInstalled: fsr, reducedGrid: grid)
            }
            let runtimeDisabled = opt.id == wineRuntime.id && (
                (value == "arm64-crossarch" && (!s.arm64Installed || !s.arm64CrossArch || s.arm64LegacyLoader))
                || (value == "arm64-fex" && !s.arm64Installed)
                || (value == "arm64-mast" && !mastOk))
            let redstoneDisabled = opt.id == "HAYT_METALFX_FG" && value == "redstone" && !s.redstoneInstalled
            let itemDisabled = (opt.id == "HAYT_OUTPUT" && !s.settings.supportsOutput(value, effective: s.effectiveConfig))
                || (!fsr && value.hasPrefix("fsr4-"))
                || (!grid && Settings.needsReducedGrid(value))
                || runtimeDisabled
                || redstoneDisabled
            dropdownItems.append(DropdownChoice(value, itemLabel, disabled: itemDisabled))
        }

        func select(_ selection: String?) {
            if opt.id == preferredDisplay.id {
                s.settings.selectDisplay(selection, connected: connected)
                return
            }
            s.settings.values[opt.id] = selection
            if let size = s.settings.values["HAYT_OUTPUT"], !s.settings.supportsOutput(size, effective: s.effectiveConfig) {
                s.settings.values["HAYT_OUTPUT"] = nil
            }
        }

        return FixedWidthPopUpButton(
            items: dropdownItems,
            selection: currentSelection,
            width: 215,
            separatorAfterFirst: true,
            accessibilityLabel: opt.name,
            onSelect: select
        )
        .frame(width: 215)
    }

    private var resolvedDefaultLabel: String {
        if opt.id == "HAYT_PROMPTS" { return s.settings.padDefault(opt) }
        if opt.id == "HAYT_METALFX_FG" { return s.settings.frameGenerationDefault(redstoneInstalled: s.redstoneInstalled) }
        if opt.id == "HAYT_TITLE_FIELD_reflection_quality" && proLookEffective && rtEffective {
            return "Default (Pro: Ultra)"
        }
        if opt.id == "HAYT_TITLE_FIELD_global_illumination_quality" && proLookEffective && rtEffective {
            return "Default (Pro: High)"
        }
        guard let cfg = s.effectiveConfig else { return opt.defaultLabel }
        switch opt.id {
        case "HAYT_PROFILE":
            let console = cfg.env["HAYT_CONSOLE"]?.lowercased() == "series-x" ? "Series X" : "Series S"
            let rawOut = cfg.env["HAYT_OUTPUT"] ?? "1920x1080"
            let outShort: String = switch rawOut {
            case "3840x2160": "4K"
            case "2560x1440": "1440p"
            case "1920x1080": "1080p"
            case "1280x720": "720p"
            default: rawOut
            }
            let rtTag = ["1", "hw"].contains((cfg.env["HAYT_RAYS"] ?? "0").lowercased()) ? " RT" : ""
            return "Auto (\(console) \(outShort)\(rtTag))"
        case "HAYT_OUTPUT":
            if let raw = cfg.env["HAYT_OUTPUT"], !raw.isEmpty {
                return "Auto (\(raw.replacingOccurrences(of: "x", with: " × ")))"
            }
            return opt.defaultLabel
        case "HAYT_UPSCALER_MODE":
            let raw = (cfg.env["HAYT_UPSCALER_MODE"] ?? "balanced").trimmingCharacters(in: .whitespacesAndNewlines)
            switch raw.lowercased() {
            case "performance", "50%": return "Auto (Performance · 50%)"
            case "balanced", "58%": return "Auto (Balanced · 58%)"
            case "quality": return "Auto (Quality)"
            default: return raw.isEmpty ? opt.defaultLabel : "Auto (\(raw))"
            }
        case "HAYT_FPS_CAP":
            let rawCap = (cfg.env["HAYT_FPS_CAP"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines)
            if (rawCap.isEmpty || rawCap == "0"),
               let native = Int((cfg.env["HAYT_FRAME_RATE"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines)),
               native > 0 {
                if native >= 240 { return "Auto (Uncapped · 240)" }
                let rawFg = (cfg.env["HAYT_METALFX_FG"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let fgOn = !rawFg.isEmpty && rawFg != "0" && rawFg != "off" && rawFg != "false"
                if fgOn {
                    let mult = rawFg == "redstone" ? (Int(cfg.env["HAYT_FG_MULTIPLIER"] ?? "2") ?? 2) : 2
                    return "Auto (\(native * mult) FPS · \(mult)× FG)"
                }
                return "Auto (\(native) FPS)"
            }
            return opt.defaultLabel
        case "HAYT_REDSTONE_NEURAL":
            switch (cfg.env["HAYT_REDSTONE_NEURAL"] ?? "0").lowercased() {
            case "3", "worker": return "Auto (ANE Worker)"
            case "1", "on": return "Auto (ANE In-process)"
            case "2", "force": return "Auto (ANE Force)"
            default: return "Auto (Off · GPU)"
            }
        case "RAYS":
            let raw = (cfg.env["HAYT_RAYS"] ?? "0").lowercased()
            return ["1", "hw"].contains(raw) ? "Auto (Hardware rays)" : "Auto (No rays)"
        default:
            return opt.defaultLabel
        }
    }
}

// MARK: - Sticky Bottom Launch Bar

struct StickyLaunchBar: View {
    @ObservedObject var s: Session
    @ObservedObject var updater: Updater
    @Binding var showActionsMenu: Bool
    var isOnPlayPage: Bool = false
    let onPrimaryAction: () -> Void

    var body: some View {
        let mastBlocked = !s.running && !s.needsSetup && s.mastUpgradeBlocksPlay
        let fsrBlocked = !s.running && !s.needsSetup && !mastBlocked && s.fsrUpdateBlocksPlay
        let updateBlocked = mastBlocked || fsrBlocked
        let memBlocked = !s.running && !s.needsSetup && !updateBlocked && !s.settings.exe.isEmpty && s.isMemoryHardBlocked
        let setupBlocked = s.needsSetup && !s.settingUp && isOnPlayPage && !s.setupPrerequisitesReady
        let gated = !s.running && !s.needsSetup && !updateBlocked && !s.settings.exe.isEmpty && !memBlocked && s.prewarmState.showsStatusCard
        let cancelQueued = gated && s.launchAfterPrewarm
        let showSplitMenu = !s.needsSetup && !s.settingUp
        let muted = memBlocked || (gated && !cancelQueued) || setupBlocked
        let statusColor: Color = s.running ? spice
            : (s.needsSetup || updateBlocked) ? .orange
            : s.settings.exe.isEmpty ? .secondary
            : memBlocked ? coralAlert
            : gated ? (s.prewarmState.isWarming ? spiceGlow : .orange)
            : ibad
        let statusLabel: String = {
            if s.settingUp { return "Setting up Hayt…" }
            if s.running { return s.status }
            if s.needsSetup { return "Setup needed" }
            if mastBlocked { return "Mast \(Settings.recommendedMastVersion) update required" }
            if fsrBlocked { return "FSR 4 v5.3 update required" }
            if s.settings.exe.isEmpty { return "Choose your game" }
            if memBlocked { return "Exceeds memory limit" }
            switch s.prewarmState {
            case .coldPending(let secs): return "Starter shaders prepare in \(secs)s"
            case .warming(let p):
                let stepInfo = p?.stepInfo(mode: s.prewarmMode, hasEarlyPipelines: s.prewarmHasEarlyPipelines)
                    ?? ((s.prewarmMode == "pipelines" || (s.prewarmMode == "auto" && s.prewarmHasEarlyPipelines)) ? (1, 2) : nil)
                let stepTag = stepInfo.map { "Step \($0.step)/\($0.total) · " } ?? ""
                let stageText: String
                if p?.stage == "pipelines" {
                    stageText = (p?.total ?? 0) > 0 ? "Building pipelines (\(p?.pct ?? 0)%)" : "Indexing pipelines…"
                } else {
                    stageText = (p?.total ?? 0) > 0 ? "Preparing shaders (\(p?.pct ?? 0)%)" : "Preparing shaders…"
                }
                return s.launchAfterPrewarm
                    ? "Launching after prep · \(stepTag)\(stageText)"
                    : "\(stepTag)\(stageText)"
            case .failed: return "Shader prep failed"
            case .checking, .warm, .idle:
                if let cfg = s.effectiveConfig, !cfg.preflightNotes.isEmpty {
                    return cfg.hasPreflightConflict
                        ? "Ready to play · settings issue"
                        : "Ready to play · settings adjusted"
                }
                return "Ready to play"
            }
        }()
        let subtitleLabel: String = {
            if s.settingUp {
                return "Keep Hayt open until setup finishes"
            }
            if s.running && s.launchPhase.isPreparing {
                return s.launchPhase.detail
            }
            if s.needsSetup {
                return "Complete one-time setup to configure and launch"
            }
            if !s.running && !s.settings.exe.isEmpty {
                switch s.prewarmState {
                case .coldPending:
                    return "Starting soon so launch is smooth — new areas or effects may still stutter once on first visit."
                case .warming(let prog):
                    let detail = prog?.detailLine ?? "Scanning shader pack…"
                    return "\(detail) · new areas may stutter once, then stay smooth"
                case .failed(let msg):
                    return msg
                case .checking, .warm, .idle:
                    break
                }
            }
            return s.settings.recipeSummary(effective: s.effectiveConfig, fsrInstalled: s.fsrInstalled, redstoneInstalled: s.redstoneInstalled)
        }()
        let buttonTitle: String = s.settingUp
            ? "View log"
            : s.running ? "View session"
            : s.needsSetup ? s.setupActionTitle
            : mastBlocked ? "Upgrade Mast"
            : fsrBlocked ? "Update FSR 4"
            : s.settings.exe.isEmpty ? "Choose .exe"
            : memBlocked ? "Over RAM limit"
            : cancelQueued ? "Cancel launch"
            : "Play"
        let buttonIcon: String = s.settingUp
            ? "text.alignleft"
            : s.running ? "waveform"
            : (s.needsSetup || updateBlocked) ? "arrow.down.circle.fill"
            : s.settings.exe.isEmpty ? "folder.fill"
            : memBlocked ? "exclamationmark.octagon.fill"
            : cancelQueued ? "xmark.circle.fill"
            : "play.fill"
        let primaryFG: Color = cancelQueued ? spiceGlow : (muted ? .white.opacity(0.72) : obsidian)
        let primaryBG: LinearGradient = cancelQueued
            ? LinearGradient(colors: [spice.opacity(0.24), spice.opacity(0.16)], startPoint: .top, endPoint: .bottom)
            : muted
                ? LinearGradient(colors: [Color.white.opacity(0.18), Color.white.opacity(0.12)], startPoint: .top, endPoint: .bottom)
                : LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom)
        let borderColor: Color = cancelQueued ? spice.opacity(0.45) : .white.opacity(muted ? 0.14 : 0.22)

        HStack(spacing: 14) {
            if s.running && !s.settingUp && s.launchPhase.isPreparing {
                ProgressView()
                    .controlSize(.small)
                    .tint(spiceGlow)
            } else {
                Circle().fill(statusColor).frame(width: 8, height: 8)
            }
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text(statusLabel)
                        .font(.subheadline.weight(.semibold))
                        .monospacedDigit()
                        .foregroundStyle(.white.opacity(0.95))
                    if s.running && !s.settingUp && s.launchPhase.isPreparing {
                        if let badge = s.launchPhase.badgeText {
                            Text(badge)
                                .font(.caption2.monospacedDigit().weight(.semibold))
                                .foregroundStyle(spiceGlow)
                        }
                        if !s.launchElapsedText.isEmpty {
                            Text("· \(s.launchElapsedText)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    if let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String {
                        Text("v\(version)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }
                Text(subtitleLabel)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                if s.running && !s.settingUp && s.launchPhase.isPreparing {
                    if let frac = s.launchPhase.progressFraction {
                        ProgressView(value: frac)
                            .progressViewStyle(.linear)
                            .tint(spice)
                            .frame(maxWidth: 260)
                            .padding(.top, 2)
                    } else {
                        ProgressView()
                            .progressViewStyle(.linear)
                            .tint(spice)
                            .frame(maxWidth: 260)
                            .padding(.top, 2)
                    }
                }
            }
            Spacer()
            if !s.running && !s.settingUp && !s.needsSetup && !s.settings.exe.isEmpty && !updateBlocked && !memBlocked {
                switch s.prewarmState {
                case .coldPending:
                    Button("Prepare now") {
                        s.startBackgroundPrewarm(fullSpeed: true)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                case .warming:
                    if !s.launchAfterPrewarm {
                        Button("Cancel") {
                            s.cancelBackgroundPrewarm(resetToIdle: true)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                case .failed:
                    Button("Retry") {
                        s.startBackgroundPrewarm(fullSpeed: true)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                case .checking, .warm, .idle:
                    EmptyView()
                }
            }
            HStack(spacing: 0) {
                Button(action: onPrimaryAction) {
                    HStack(spacing: 7) {
                        Image(systemName: buttonIcon)
                        Text(buttonTitle)
                    }
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(primaryFG)
                    .padding(.horizontal, 18)
                    .frame(height: 36)
                }
                .buttonStyle(.plain)
                .disabled(memBlocked || setupBlocked)
                .help(cancelQueued ? "Cancel automatic launch once shader prep finishes." : "")

                if showSplitMenu {
                    Rectangle()
                        .fill(cancelQueued ? spice.opacity(0.32) : (muted ? Color.white.opacity(0.14) : obsidian.opacity(0.22)))
                        .frame(width: 1, height: 20)

                    Button {
                        withAnimation(.easeInOut(duration: 0.16)) {
                            showActionsMenu.toggle()
                        }
                    } label: {
                        Image(systemName: "chevron.up")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(primaryFG)
                            .rotationEffect(.degrees(showActionsMenu ? 180 : 0))
                            .frame(width: 32, height: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("More launch actions")
                }
            }
            .background(primaryBG, in: Capsule())
            .overlay(Capsule().stroke(borderColor, lineWidth: 1))
            .shadow(color: (muted || cancelQueued) ? .clear : spice.opacity(0.18), radius: 10, x: 0, y: 3)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 11)
        .background(basalt)
        .overlay(alignment: .top) {
            if case .warming(let prog) = s.prewarmState {
                PrewarmEdgeBar(fraction: prog?.fraction)
            } else {
                Rectangle().fill(.white.opacity(0.08)).frame(height: 1)
            }
        }
        .animation(.easeInOut(duration: 0.2), value: s.prewarmState.isWarming)
    }
}

private struct PrewarmEdgeBar: View {
    let fraction: Double?
    @ViewState private var sweep = false

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Rectangle()
                    .fill(Color.white.opacity(0.08))
                if let frac = fraction {
                    let clamped = min(max(frac, 0.02), 1.0)
                    Rectangle()
                        .fill(LinearGradient(colors: [spice, spiceGlow], startPoint: .leading, endPoint: .trailing))
                        .frame(width: max(geo.size.width * clamped, 4))
                        .shadow(color: spice.opacity(0.55), radius: 3, x: 0, y: 0)
                        .animation(.easeOut(duration: 0.25), value: clamped)
                } else {
                    let barW = max(geo.size.width * 0.22, 64)
                    Rectangle()
                        .fill(LinearGradient(colors: [spice.opacity(0.15), spiceGlow, spice.opacity(0.15)], startPoint: .leading, endPoint: .trailing))
                        .frame(width: barW)
                        .offset(x: sweep ? geo.size.width : -barW)
                        .onAppear {
                            sweep = false
                            withAnimation(.linear(duration: 1.35).repeatForever(autoreverses: false)) {
                                sweep = true
                            }
                        }
                }
            }
        }
        .frame(height: 2.5)
        .clipped()
        .allowsHitTesting(false)
    }
}

struct LaunchActionsFlyout: View {
    @ObservedObject var s: Session
    @ObservedObject var updater: Updater
    let onDismiss: () -> Void
    let onBenchmark: () -> Void
    let onTroubleshoot: () -> Void
    let onPrewarmAll: () -> Void
    let onPrewarmRecent: () -> Void
    let onCopyCommand: () -> Void

    var body: some View {
        let memBlocked = !s.running && !s.needsSetup && !s.settings.exe.isEmpty && s.isMemoryHardBlocked
        let gated = !s.running && !s.needsSetup && !s.settings.exe.isEmpty && !memBlocked && s.prewarmState.showsStatusCard
        let canLaunch = !s.running && !s.needsSetup && !s.settings.exe.isEmpty && !memBlocked && !gated
        let canPrewarm = !s.running && !s.needsSetup && !s.settings.exe.isEmpty

        VStack(alignment: .leading, spacing: 4) {
            FlyoutActionRow(title: "Benchmark (FG Off)", icon: "stopwatch", disabled: !canLaunch) {
                onDismiss()
                onBenchmark()
            }
            FlyoutActionRow(title: "Troubleshoot & Glitch Capture…", icon: "wrench.and.screwdriver", disabled: false) {
                onDismiss()
                onTroubleshoot()
            }
            FlyoutActionRow(title: "Prepare all pipelines", icon: "cpu", disabled: !canPrewarm) {
                onDismiss()
                onPrewarmAll()
            }
            FlyoutActionRow(title: "Prepare recent pipelines", icon: "sparkles", disabled: !canPrewarm) {
                onDismiss()
                onPrewarmRecent()
            }
            Divider().overlay(Color.white.opacity(0.08)).padding(.vertical, 2)
            FlyoutActionRow(title: "Copy launch command", icon: "doc.on.doc", disabled: s.settings.exe.isEmpty) {
                onCopyCommand()
                onDismiss()
            }
            FlyoutActionRow(
                title: updater.checking ? "Checking for Updates…" : "Check for Updates…",
                icon: "arrow.triangle.2.circlepath",
                disabled: updater.checking || updater.installing
            ) {
                onDismiss()
                updater.check(manual: true)
            }
        }
        .padding(8)
        .frame(width: 245)
        .background(basalt, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(spice.opacity(0.30), lineWidth: 1))
        .shadow(color: .black.opacity(0.42), radius: 16, x: 0, y: 8)
    }
}

private struct FlyoutActionRow: View {
    let title: String
    let icon: String
    let disabled: Bool
    let action: () -> Void
    @ViewState private var hovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(disabled ? Color.secondary.opacity(0.5) : spiceGlow)
                    .frame(width: 16)
                Text(title)
                    .font(.callout)
                    .foregroundStyle(disabled ? Color.secondary.opacity(0.6) : Color.white.opacity(0.92))
                Spacer()
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(hovered && !disabled ? spice.opacity(0.14) : .clear, in: RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .onHover { hovered = $0 }
    }
}

// MARK: - Global Settings Search Results

struct SearchResultsView: View {
    @ObservedObject var s: Session
    let query: String
    let onClear: () -> Void
    let onJump: (SettingPageTarget) -> Void
    var onInstallFSR: (() -> Void)? = nil

    private static let memoryUnlockSearchHaystack =
        "Allow launches over memory limit exceeds GPU RAM limit unsafe testing Advanced"

    var body: some View {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let matches = Settings.searchOptions(query)
        let matchMemoryUnlock = !trimmed.isEmpty && Self.memoryUnlockSearchHaystack.localizedCaseInsensitiveContains(trimmed)
        let totalCount = matches.count + (matchMemoryUnlock ? 1 : 0)
        let active = Set(s.settings.activeOptions(redstoneInstalled: s.redstoneInstalled).map(\.id))

        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("\(totalCount) result\(totalCount == 1 ? "" : "s") for “\(query)”")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Button("Clear search", action: onClear).buttonStyle(.link)
            }
            if totalCount == 0 {
                Panel {
                    Text("No matching settings found. Try searching by name, section, or a HAYT_ variable.")
                        .foregroundStyle(.secondary)
                }
            } else {
                Panel {
                    if matchMemoryUnlock {
                        HStack(alignment: .center, spacing: 14) {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack(spacing: 6) {
                                    Text("Allow launches over memory limit").fontWeight(.medium)
                                    TelemetryChip(text: "Unsafe", icon: "exclamationmark.triangle.fill", tint: coralAlert)
                                    Button {
                                        onJump(.advanced)
                                        onClear()
                                    } label: {
                                        Text("Advanced · Memory safety")
                                            .font(.caption2.weight(.medium))
                                            .foregroundStyle(.secondary)
                                            .padding(.horizontal, 6).padding(.vertical, 2)
                                            .background(basaltRaised, in: Capsule())
                                    }
                                    .buttonStyle(.plain)
                                }
                                Text("Unlocks Play for configurations estimated to exceed your Mac’s GPU memory limit. Intended for testing only.")
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 10)
                            Toggle("Allow launches over memory limit", isOn: $s.settings.allowOverMemoryLaunch)
                                .toggleStyle(.switch)
                                .labelsHidden()
                        }
                        if !matches.isEmpty { Divider() }
                    }
                    ForEach(matches) { item in
                        if item.id != matches.first?.id { Divider() }
                        OptionRow(
                            s: s,
                            opt: item.option,
                            isEnabled: active.contains(item.option.id),
                            contextLabel: "\(item.page.rawValue) · \(item.section)",
                            onJump: {
                                onJump(item.page)
                                onClear()
                            },
                            onInstallFSR: onInstallFSR
                        )
                    }
                }
            }
        }
    }
}
