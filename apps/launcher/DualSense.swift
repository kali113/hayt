import GameController
import SwiftUI

// Discovery is read-only. Leave pairing, engines and actuator selection to the runtime.
struct PadStatus: Equatable {
    var count = 0
    var haptics = false
    var split = false
    var light = false

    @MainActor static func connected() -> PadStatus {
        let pads = GCController.controllers().filter { $0.extendedGamepad is GCDualSenseGamepad }
        guard let first = pads.first else { return PadStatus() }
        let sites = first.haptics?.supportedLocalities ?? []
        return PadStatus(count: pads.count, haptics: !sites.isEmpty,
                         split: sites.contains(.leftHandle) && sites.contains(.rightHandle),
                         light: first.light != nil)
    }

    var title: String {
        if count == 0 { return "No DualSense detected" }
        return count == 1 ? "DualSense connected" : "\(count) DualSense controllers connected"
    }

    var detail: String {
        guard count > 0 else { return "Configure offline or connect via USB or Bluetooth. Other controllers use Wine." }
        let grip = split ? "Split grips" : haptics ? "Haptics reported" : "No haptics reported"
        let bar = light ? "Light bar" : "No light reported"
        let usb = count > 1 ? "Connect just one for USB haptics." : "Check wired audio in F10."
        return "\(grip) · Adaptive triggers · Touchpad · \(bar). \(usb)"
    }
}

// DualSense settings apply across layouts. Opening them must not change KEYMAP.
struct DualSenseControls: View {
    @Binding var settings: Settings
    let seed: Settings
    @ViewState private var showing = false
    @ViewState private var status = PadStatus()

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text("DualSense").fontWeight(.medium)
                    Text(status.count > 0 ? "Connected" : "Not connected")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(status.count > 0 ? ibad : .secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background((status.count > 0 ? ibad : Color.white).opacity(0.10), in: Capsule())
                        .overlay(Capsule().stroke((status.count > 0 ? ibad : Color.white).opacity(0.22), lineWidth: 0.75))
                }
                Text("Input, vibration, adaptive triggers and wired audio.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Button("Configure…") { showing = true }
                .buttonStyle(ControlButton())
                .accessibilityLabel("Configure DualSense")
                .sheet(isPresented: $showing) { DualSenseSettings(settings: $settings, seed: seed) }
        }
        .onAppear { status = PadStatus.connected() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidConnect)) { _ in status = PadStatus.connected() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidDisconnect)) { _ in status = PadStatus.connected() }
    }
}

private struct DualSenseSettings: View {
    @Binding var settings: Settings
    let seed: Settings
    @Environment(\.dismiss) private var dismiss
    @ViewState private var status = PadStatus()
    @ViewState private var expanded = false
    @ViewState private var reset = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("DualSense").font(.title2.bold())
                Spacer()
                Button("Reset DualSense") { reset = true }
                    .buttonStyle(LauncherLink(.accent))
                    .disabled(reset)
            }
            if reset {
                InlineBanner(
                    title: "Reset DualSense launch options?",
                    message: "Restore DualSense defaults and button prompts. Your control layout and saved F10 choices stay unchanged.",
                    icon: "arrow.counterclockwise.circle.fill",
                    tint: coralAlert
                ) {
                    Button("Reset") {
                        reset = false
                        settings.resetPad(to: seed)
                    }
                    .buttonStyle(DestructiveCapsule())
                    Button("Cancel") { reset = false }
                        .buttonStyle(SecondaryCapsule())
                }
            }
            ScrollView {
                PadPanel(settings: $settings, status: status, expanded: $expanded)
                    .padding(.trailing, 12).padding(.vertical, 2)
            }
            Divider()
            HStack {
                Text("Changes apply on the next launch.").foregroundStyle(.secondary)
                Spacer()
                Button("Done") { dismiss() }
                    .buttonStyle(Primary())
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20).frame(width: 720, height: 600)
        .animation(.easeInOut(duration: 0.18), value: reset)
        .onAppear { refresh() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidConnect)) { _ in refresh() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidDisconnect)) { _ in refresh() }
    }

    private func refresh() {
        let next = PadStatus.connected()
        if status != next { status = next }
    }
}

struct PadPanel: View {
    @Binding var settings: Settings
    let status: PadStatus
    @Binding var expanded: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 5) {
                Label(status.title, systemImage: status.count == 0 ? "gamecontroller" : "gamecontroller.fill")
                    .font(.headline).foregroundStyle(status.count == 0 ? Color.secondary : ibad)
                Text(status.detail).foregroundStyle(.secondary)
                if settings.padValue("HAYT_HOST_PADS") == "0" {
                    Label("Return to Controls and turn on Game controllers.", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                } else if settings.padNativeInputEnabled() && settings.padValue("HAYT_DUALSENSE_FEEDBACK") == "0" {
                    Label("Turn on Native feedback under Advanced → Input and prompts.", systemImage: "info.circle")
                }
                if let problem = settings.padProblem {
                    Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
                }
            }.font(.callout).fixedSize(horizontal: false, vertical: true)
            group("Basic", settings.padBasics)
            LauncherSectionDisclosure(isExpanded: $expanded) {
                HStack {
                    Text("Advanced").font(.headline)
                    Spacer()
                    Text("Driving, USB audio, radio and more").font(.callout).foregroundStyle(.secondary)
                }
            } content: {
                advanced
            }
            Text("Saved F10 choices take priority. Choose Default in F10 to use the launcher setting.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var advanced: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Experimental · supported Series build").font(.headline).foregroundStyle(spiceGlow)
            Text("Driving, game effects, map gestures, USB audio and prompt replacement need a supported build. Default follows the launch environment.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ForEach(PadOptions.advanced, id: \.title) { section in
                group(section.title, section.options, live: section.live)
            }
            let colorReason = settings.padDisabledReason(PadOptions.rgb)
            let colorHelp = colorReason ?? "Enter six hexadecimal digits, such as 2864FF. Clear to inherit. Applies on the next launch."
            Panel {
                HStack {
                    Text("Custom light RGB").fontWeight(.medium)
                    Spacer()
                    TextField("RRGGBB", text: Binding(
                        get: { settings.values[PadOptions.rgb] ?? "" },
                        set: { settings.values[PadOptions.rgb] = $0.isEmpty ? nil : $0 }
                    )).haytTextField().frame(width: 215)
                        .accessibilityLabel("Custom light color, six hexadecimal digits")
                        .accessibilityHint(colorHelp)
                        .disabled(colorReason != nil)
                }
                Text(colorHelp)
                    .font(.callout).foregroundStyle(.secondary)
            }.help(colorReason ?? PadOptions.rgb)
        }
    }

    private func hint(_ option: Option) -> String {
        if option.id == "HAYT_DUALSENSE_CONTROLLER_SPEAKER" { return settings.speakerHint }
        if option.id == "HAYT_DUALSENSE_SCANNER" && settings.padValue("HAYT_DUALSENSE_CONTROLLER_SPEAKER") == "0" {
            return "Turn on Controller speaker under Basic to hear the police scanner."
        }
        return option.hint
    }

    private func group(_ title: String, _ options: [Option], live: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title.uppercased()).tracking(1.4).accessibilityAddTraits(.isHeader)
                Spacer()
                if !live || options.contains(where: { settings.padDisabledReason($0.id) == nil }) {
                    Text(live ? "Live in F10" : "Next launch").foregroundStyle(live ? ibad : .secondary)
                }
            }.font(.caption.bold()).foregroundStyle(.secondary)
            Panel {
                ForEach(options) { option in
                    let reason = settings.padDisabledReason(option.id)
                    let help = reason ?? hint(option)
                    if option.id != options.first?.id { Divider() }
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(option.name).fontWeight(.medium)
                            if !help.isEmpty {
                                Text(help).font(.callout).foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .help(reason ?? option.id)
                        Spacer()
                        HaytDropdown(
                            items: [DropdownChoice(nil, settings.padDefault(option))]
                                + option.choices.map { DropdownChoice($0.0, $0.1) },
                            selection: settings.values[option.id],
                            width: 215,
                            separatorAfterFirst: true,
                            accessibilityLabel: option.name,
                            disabledTooltip: reason
                        ) { settings.selectPad(option.id, $0) }
                            .frame(width: 215)
                            .accessibilityHint(help)
                            .disabled(reason != nil)
                    }
                }
            }
        }
    }
}
