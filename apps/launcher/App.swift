import SwiftUI

@main
struct HaytApp: App {
    @StateObject private var session = Session()
    @StateObject private var updater = Updater()
    var body: some Scene {
        Window("Hayt", id: "main") {
            Launcher(s: session, updater: updater)
                .onAppear { if !session.profile.isolated { updater.check() } }
                .frame(minWidth: 890, minHeight: 650)
                .preferredColorScheme(.dark).tint(spice)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in session.cleanUp() }
        }
        .defaultSize(width: 1000, height: 760)
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(after: .appInfo) {
                Button(updater.checking ? "Checking for Updates…" : "Check for Updates…") {
                    updater.check(manual: true)
                    NSApp.windows.first { $0.title == "Hayt" }?.makeKeyAndOrderFront(nil)
                }.disabled(updater.checking || updater.installing)
            }
        }
    }
}

enum Page: String, CaseIterable {
    case play = "Play", graphics = "Graphics", controls = "Controls", performance = "Performance"
    case presets = "Configs"
    case system = "System", session = "Session", advanced = "Advanced", support = "Help"
    var icon: String {
        switch self {
        case .play: "play.fill"
        case .graphics: "display"
        case .controls: "gamecontroller"
        case .performance: "gauge.with.dots.needle.50percent"
        case .presets: "square.grid.2x2"
        case .system: "macwindow"
        case .session: "text.alignleft"
        case .advanced: "slider.horizontal.3"
        case .support: "questionmark.circle"
        }
    }
    var subtitle: String {
        switch self {
        case .play: "Launch with hardware-tuned defaults for your Mac"
        case .graphics: "Resolution, upscaling, prewarming, and visual polish"
        case .controls: "Controllers, DualSense features, and button prompts"
        case .performance: "Runtime selection, memory budgets, and frame pacing"
        case .presets: "Saved configurations, community sets, and JSON import/export"
        case .system: "Runtimes, executable paths, and shared saves folder"
        case .session: "Live process output and reproducible launch command"
        case .advanced: "Curated optional switches and expert overrides"
        case .support: "First-run notes, troubleshooting guides, and issues"
        }
    }
    static let primaryPages: [Page] = [.play, .graphics, .controls, .performance, .presets]
    static let toolPages: [Page] = [.system, .session, .advanced]
}

struct Launcher: View {
    @ObservedObject var s: Session
    @ObservedObject var updater: Updater
    @ViewState private var page = Page.play
    @ViewState private var warn = false
    @ViewState private var reset = false
    @ViewState private var search = ""
    @ViewState private var showRawOverrides = false
    @ViewState private var copied = false
    @ViewState private var copiedManifest = false
    @ViewState private var copiedReport = false
    @ViewState private var showReportPreview = false
    @ViewState private var firstVisit = true
    static let radicleRID = "rad:zGeax8ekE8HBitQ4gYkBPx6ihY3P"
    static let radicleURL = URL(string: "https://radicle.network/nodes/radicle.blackprism.org/rad%3AzGeax8ekE8HBitQ4gYkBPx6ihY3P")!
    static let fluxerURL = URL(string: "https://fluxer.gg/C15r386e")!
    static let switches = Bundle.main.url(forResource: "switches", withExtension: "txt")
        .flatMap { try? String(contentsOf: $0, encoding: .utf8) }?
        .split(separator: "\n").map(String.init) ?? []

    var body: some View {
        HStack(spacing: 0) {
            sidebar
            VStack(spacing: 0) {
                header
                Divider().overlay(Color.white.opacity(0.06))
                if let release = updater.available {
                    HStack(spacing: 10) {
                        if updater.installing {
                            ProgressView().controlSize(.small)
                            Text(release.mirror == nil ? "Installing \(release.tag_name)… Keep Hayt open."
                                 : "Building \(release.tag_name) from the mirror (a few minutes)… Keep Hayt open.")
                        } else {
                            Image(systemName: "arrow.down.circle.fill").foregroundStyle(spiceGlow)
                            Text("Hayt \(release.tag_name) is available.").bold()
                            if release.mirror != nil {
                                Text("From the mirror, as GitHub didn’t answer.").foregroundStyle(.secondary)
                            }
                            Spacer()
                            if release.mirror == nil {
                                Link("Release notes",
                                     destination: URL(string: "https://github.com/dartersfloss/hayt/releases/latest")!)
                            }
                            Button("Later") { updater.available = nil }
                            Button("Update & Restart") { updater.install() }
                                .buttonStyle(.borderedProminent)
                                .disabled(s.profile.isolated || s.running || updater.checking)
                                .help("Finish setup or stop the game before updating.")
                        }
                    }
                    .padding(12)
                    .background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(spice.opacity(0.28), lineWidth: 1))
                    .padding(.horizontal, 32).padding(.top, 14)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        switch page {
                        case .play: play
                        case .graphics:
                            options(display)
                            HStack(spacing: 10) {
                                Button("Prepare all pipelines") {
                                    s.start(prewarmMode: "pipelines")
                                    if s.running { page = .session }
                                }.disabled(s.running || s.needsSetup || s.settings.exe.isEmpty)
                                Button("Prepare recent pipelines") {
                                    s.start(prepareRecent: true)
                                    if s.running { page = .session }
                                }.disabled(s.running || s.needsSetup || s.settings.exe.isEmpty)
                            }
                            Text("Prepare all pipelines prebuilds every graphics and compute pipeline from the shader pack ahead of play; Prepare recent pipelines rebuilds only the pipelines used in earlier sessions. Both leave your Play settings unchanged.")
                                .foregroundStyle(.secondary)
                            heading("World detail")
                            options(world)
                            heading("Visual polish")
                            options(visualPolish)
                            heading("Pro graphics")
                            options(proGraphics)
                            heading("Title graphics quality")
                            options(titleQuality)
                            Text("Impact figures are measured on Apple M4 Max (64 GB, 2560 × 1440, MetalFX Balanced, Frame Generation on, 0 hitches). Leaving a control at Default keeps the active profile’s setting.")
                                .foregroundStyle(.secondary)
                            heading("Screen effects")
                            options(screenEffects)
                            Text("Off leaves an effect out of the shaders that make it. A change takes effect on the next start, which translates those few shaders again.")
                                .foregroundStyle(.secondary)
                        case .controls:
                            Controls(settings: s.settings)
                            options(inputOptions.filter { opt in s.settings.active.contains { $0.id == opt.id } })
                        case .performance: options(memoryOptions)
                        case .presets: CommunityPresets(s: s)
                        case .system: system
                        case .session: session
                        case .advanced: advanced
                        case .support: support
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 32).padding(.top, 20).padding(.bottom, 28)
                }.id(page)
            }
        }
        .background(obsidian).ignoresSafeArea()
        .onAppear {
            if firstVisit && s.needsSetup { page = .system }
            firstVisit = false
        }
        .disabled(updater.installing)
        .alert("Hayt Updates", isPresented: Binding(get: { updater.notice != nil }, set: { if !$0 { updater.notice = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(updater.notice ?? "") }
        .alert("Shader warm-up", isPresented: $warn) {
            Button("Cancel", role: .cancel) {}
            Button("Start game") { s.start() }
        } message: { Text(shaderAdvice) }
        .alert("Hayt", isPresented: Binding(get: { s.error != nil }, set: { if !$0 { s.error = nil } })) {
            Button("View session") { page = .session }
            Button("OK", role: .cancel) {}
        } message: { Text(s.error ?? "") }
        .alert("Reset all launch options?", isPresented: $reset) {
            Button("Cancel", role: .cancel) {}
            Button("Reset", role: .destructive) { s.settings = s.profile.reset(s.settings) }
        } message: { Text("Restore launch defaults on the next start. Paths and saved F10 choices stay unchanged.") }
        .alert("Import saves?", isPresented: Binding(get: { s.pendingSaveImport != nil }, set: { if !$0 { s.pendingSaveImport = nil } })) {
            Button("Cancel", role: .cancel) { s.pendingSaveImport = nil }
            Button("Import") { s.confirmImportSaves() }
        } message: { Text(s.pendingSaveImport?.preview ?? "") }
    }

    var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 11) {
                HaytMark(size: 30)
                VStack(alignment: .leading, spacing: 1) {
                    Text("HAYT").font(.system(size: 18, weight: .bold)).tracking(2.0).foregroundStyle(.white)
                    Text("METAL · ARM64").font(.system(size: 9.5, weight: .semibold, design: .monospaced)).foregroundStyle(spice.opacity(0.88))
                }
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 22)

            navLabel("PLAY")
            ForEach(Page.primaryPages, id: \.self) { navButton($0) }

            navLabel("TOOLS").padding(.top, 14)
            ForEach(Page.toolPages, id: \.self) { navButton($0) }

            Spacer()
            navButton(.support)

            HStack(spacing: 8) {
                let statusColor: Color = s.running ? spice : s.needsSetup ? .orange : ibad
                Circle().fill(statusColor).frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 1) {
                    Text(s.status).font(.caption.weight(.medium)).foregroundStyle(.white.opacity(0.88)).lineLimit(1)
                    if let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String {
                        Text("v" + version).font(.caption2.monospaced()).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                Link(destination: URL(string: "https://github.com/dartersfloss/hayt")!) {
                    Image(systemName: "arrow.up.right.square").font(.callout).foregroundStyle(.white.opacity(0.65))
                }
                .help("View source on GitHub")
            }
            .padding(10)
            .background(basaltRaised, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(.white.opacity(0.06), lineWidth: 1))
            .padding(.top, 8)
        }
        .padding(.horizontal, 12).padding(.top, 42).padding(.bottom, 18)
        .frame(width: 212)
        .background(basalt)
        .overlay(alignment: .trailing) {
            Rectangle().fill(.white.opacity(0.06)).frame(width: 1)
        }
    }

    func navLabel(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 10, weight: .semibold))
            .tracking(1.5)
            .foregroundStyle(.white.opacity(0.36))
            .padding(.horizontal, 12)
            .padding(.bottom, 2)
    }

    func navButton(_ item: Page) -> some View {
        let selected = item == page
        return Button { page = item } label: {
            HStack(spacing: 10) {
                Capsule()
                    .fill(selected ? spice : .clear)
                    .frame(width: 3, height: 18)
                Image(systemName: item.icon)
                    .frame(width: 18)
                    .foregroundStyle(selected ? spiceGlow : .white.opacity(0.62))
                Text(item.rawValue)
                    .fontWeight(selected ? .semibold : .regular)
                    .foregroundStyle(selected ? .white : .white.opacity(0.76))
                Spacer()
            }
            .padding(.trailing, 10).padding(.leading, 4).padding(.vertical, 8)
            .contentShape(Rectangle())
            .background(selected ? spice.opacity(0.12) : .clear, in: RoundedRectangle(cornerRadius: 9))
        }
        .buttonStyle(.plain)
    }

    var header: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 10) {
                    Text(page.rawValue).font(.system(size: 26, weight: .bold))
                    if s.profile.isolated {
                        TelemetryChip(text: "Separate profile", icon: "person.crop.circle", tint: ibad)
                    }
                }
                Text(page.subtitle).font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer()
            if page == .play {
                HStack(spacing: 8) {
                    TelemetryChip(text: "\(ProcessInfo.processInfo.physicalMemory >> 30) GB", icon: "memorychip")
                    TelemetryChip(text: "macOS \(ProcessInfo.processInfo.operatingSystemVersion.majorVersion)", icon: "apple.logo")
                    if let cfg = s.effectiveConfig {
                        let rt = cfg.host.runtime.replacingOccurrences(of: "arm64-", with: "").uppercased()
                        TelemetryChip(text: rt, icon: "bolt.fill", tint: ibad)
                    }
                }
            } else if page != .support && page != .session && page != .presets {
                Button("Reset launch options") { reset = true }.buttonStyle(.link)
            }
        }
        .padding(.top, 34).padding(.horizontal, 32).padding(.bottom, 16)
    }

    func heading(_ text: String) -> some View {
        HStack(spacing: 7) {
            Circle().fill(spice).frame(width: 5, height: 5)
            Text(text.uppercased()).font(.caption.bold()).tracking(1.6).foregroundStyle(.secondary)
        }
        .padding(.top, 6)
    }

    func options(_ list: [Option]) -> some View {
        let active = Set(s.settings.active.map(\.id))
        return Panel {
            ForEach(list) { opt in
                if opt.id != list.first?.id { Divider() }
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(opt.name).fontWeight(.medium)
                        let hint = opt.id == "RAYS" ? s.settings.lightingHint
                            : opt.id == upscaler.id ? s.settings.upscalerHint(fsrInstalled: s.fsrInstalled)
                            : opt.id == wineRuntime.id ? s.settings.runtimeHint(arm64Installed: s.arm64Installed, crossArch: s.arm64CrossArch, mastInstalled: Settings.mastInstalled(root: root))
                            : opt.hint
                        if !hint.isEmpty { Text(hint).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
                    }
                    Spacer()
                    let connected = opt.id == preferredDisplay.id ? Displays.connected() : []
                    Picker(opt.name, selection: Binding<String?>(
                        get: { s.settings.values[opt.id] }, set: { selection in
                            if opt.id == preferredDisplay.id {
                                s.settings.selectDisplay(selection, connected: connected)
                                return
                            }
                            s.settings.values[opt.id] = selection
                            if let size = s.settings.values["HAYT_OUTPUT"], !s.settings.supportsOutput(size) {
                                s.settings.values["HAYT_OUTPUT"] = nil
                            }
                        }
                    )) {
                        let fsr = opt.id != upscaler.id || s.fsrInstalled
                        let grid = opt.id != upscaler.id || s.fsrReducedGrid
                        let label = opt.id == "HAYT_PROMPTS"
                            ? s.settings.padDefault(opt)
                            : (opt.id == "HAYT_METALFX_FG" ? s.settings.frameGenerationDefault() : opt.defaultLabel)
                        Text(opt.id == upscaler.id ? s.settings.upscalerDefault(fsrInstalled: fsr) : label).tag(nil as String?)
                        ForEach(opt.id == upscaler.id ? s.settings.upscalerChoices : opt.id == preferredDisplay.id ? s.settings.displayChoices(connected) : opt.choices, id: \.0) { value, label in
                            let mastOk = Settings.mastInstalled(root: root)
                            let itemLabel = opt.id == wineRuntime.id
                                ? s.settings.runtimeLabel(value, label, arm64Installed: s.arm64Installed, crossArch: s.arm64CrossArch, mastInstalled: mastOk)
                                : s.settings.upscalerLabel(value, label, fsrInstalled: fsr, reducedGrid: grid)
                            let runtimeDisabled = opt.id == wineRuntime.id && (
                                (value == "arm64-crossarch" && (!s.arm64Installed || !s.arm64CrossArch))
                                || (value == "arm64-fex" && !s.arm64Installed)
                                || (value == "arm64-mast" && !mastOk))
                            Text(itemLabel).tag(Optional(value))
                                .disabled((opt.id == "HAYT_OUTPUT" && !s.settings.supportsOutput(value))
                                          || (!fsr && value.hasPrefix("fsr4-"))
                                          || (!grid && Settings.needsReducedGrid(value))
                                          || runtimeDisabled)
                        }
                    }.labelsHidden().frame(width: 175).disabled(!active.contains(opt.id))
                }.help(opt.id)
                if opt.id == "HAYT_KEYMAP" {
                    Divider()
                    DualSenseControls(settings: $s.settings, seed: s.profile.seed)
                }
            }
        }
    }

    var play: some View {
        Group {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Text("ARM64 · DIRECT-AIR 2.7")
                        .font(.system(size: 10, weight: .bold))
                        .tracking(1.6)
                        .foregroundStyle(spiceGlow)
                        .padding(.horizontal, 9).padding(.vertical, 3)
                        .background(obsidian.opacity(0.65), in: Capsule())
                        .overlay(Capsule().stroke(spice.opacity(0.40), lineWidth: 1))
                    if let cfg = s.effectiveConfig {
                        let rt = cfg.host.runtime.replacingOccurrences(of: "arm64-", with: "").uppercased()
                        Text(rt)
                            .font(.system(size: 10, weight: .bold))
                            .tracking(1.2)
                            .foregroundStyle(ibad)
                            .padding(.horizontal, 8).padding(.vertical, 3)
                            .background(ibad.opacity(0.14), in: Capsule())
                            .overlay(Capsule().stroke(ibad.opacity(0.35), lineWidth: 1))
                    }
                    Spacer()
                    Link(destination: Self.fluxerURL) {
                        HStack(spacing: 5) {
                            Image(systemName: "bubble.left.and.bubble.right")
                            Text("FLUXER ↗")
                        }
                        .font(.system(size: 10, weight: .bold))
                        .tracking(1.1)
                        .foregroundStyle(.white.opacity(0.84))
                        .padding(.horizontal, 9).padding(.vertical, 3)
                        .background(obsidian.opacity(0.65), in: Capsule())
                        .overlay(Capsule().stroke(.white.opacity(0.18), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .help("Join the Hayt community on Fluxer")
                    Link(destination: Self.radicleURL) {
                        HStack(spacing: 5) {
                            Image(systemName: "network")
                            Text("RADICLE ↗")
                        }
                        .font(.system(size: 10, weight: .bold))
                        .tracking(1.1)
                        .foregroundStyle(.white.opacity(0.84))
                        .padding(.horizontal, 9).padding(.vertical, 3)
                        .background(obsidian.opacity(0.65), in: Capsule())
                        .overlay(Capsule().stroke(.white.opacity(0.18), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .help("Browse Hayt mirror on Radicle (\(Self.radicleRID))")
                }
                Text(s.settings.exe.isEmpty ? "Choose your game" : URL(fileURLWithPath: s.settings.exe).deletingPathExtension().lastPathComponent)
                    .font(.system(size: 28, weight: .bold))
                    .foregroundStyle(.white)
                    .lineLimit(1).truncationMode(.middle)
                if !s.settings.exe.isEmpty {
                    Text(URL(fileURLWithPath: s.settings.exe).deletingLastPathComponent().lastPathComponent + " / " + URL(fileURLWithPath: s.settings.exe).lastPathComponent)
                        .font(.caption.monospaced())
                        .foregroundStyle(.white.opacity(0.58))
                        .lineLimit(1).truncationMode(.middle)
                }
                HStack(spacing: 12) {
                    Button {
                        if s.running { page = .session }
                        else if s.needsSetup || s.fsrUpdateBlocksPlay { page = .system }
                        else if s.settings.exe.isEmpty { s.choose("exe") }
                        else if let issue = s.settings.problem(root: root) { s.error = issue }
                        else { warn = true }
                    } label: {
                        Label(s.running ? "View session" : s.needsSetup ? "Set up Hayt" : s.fsrUpdateBlocksPlay ? "Update FSR 4 to play" : s.settings.exe.isEmpty ? "Choose .exe" : "Play game",
                              systemImage: s.running ? "waveform" : s.fsrUpdateBlocksPlay ? "arrow.down.circle.fill" : s.settings.exe.isEmpty ? "folder.fill" : "play.fill")
                    }.buttonStyle(Primary())
                    if !s.running && !s.needsSetup && !s.fsrUpdateBlocksPlay && !s.settings.exe.isEmpty {
                        Button {
                            if let issue = s.settings.problem(root: root) { s.error = issue }
                            else {
                                s.startBenchmark()
                                if s.running { page = .session }
                            }
                        } label: {
                            Label("Benchmark (FG Off)", systemImage: "stopwatch")
                        }
                        .buttonStyle(SecondaryCapsule())
                        .help("Launch with Frame Generation off and stats enabled for a text-only native FPS report.")
                    }
                    if !s.settings.exe.isEmpty {
                        Button("Change game…") { s.choose("exe") }.buttonStyle(SecondaryCapsule())
                    }
                }.padding(.top, 8)
            }
            .padding(26)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(DunesHorizon())
            .clipShape(RoundedRectangle(cornerRadius: 18))
            .overlay(RoundedRectangle(cornerRadius: 18).stroke(spice.opacity(0.24), lineWidth: 1))
            .shadow(color: .black.opacity(0.32), radius: 14, x: 0, y: 6)

            if s.fsrUpdateBlocksPlay {
                Panel {
                    VStack(alignment: .leading, spacing: 10) {
                        Label("FSR 4 v5.3 update required", systemImage: "exclamationmark.triangle.fill")
                            .font(.headline).foregroundStyle(spiceGlow)
                        Text("An older FSR 4 runtime (v4.7 or earlier) was detected. Reinstall FSR 4 to update to v5.3 before playing with FSR 4, or switch Graphics → Upscaler to MetalFX temporal.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 10) {
                            Button("Update FSR 4 (v5.3)") { page = .system }
                                .buttonStyle(.borderedProminent)
                            Button("Switch to MetalFX temporal") { s.settings.values[upscaler.id] = "temporal" }
                                .buttonStyle(.bordered)
                        }
                    }
                }
            }

            if let cfg = s.effectiveConfig {
                if !cfg.fallbacks.isEmpty || !cfg.diagnostics.isEmpty {
                    Panel {
                        VStack(alignment: .leading, spacing: 6) {
                            Label("Pre-flight hardware notes", systemImage: "exclamationmark.triangle.fill")
                                .font(.headline).foregroundStyle(spiceGlow)
                            ForEach(cfg.fallbacks) { fb in
                                Text("Fallback: \(fb.key)=\(fb.value) (\(fb.rule))").font(.callout).foregroundStyle(.secondary)
                            }
                            ForEach(cfg.diagnostics) { diag in
                                Text("\(diag.severity.capitalized) [\(diag.key)]: \(diag.message)").font(.callout).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                Panel {
                    let idle = cfg.env["HAYT_IDLE_TEXTURE_MEMORY"].flatMap { $0.isEmpty || $0 == "0" ? nil : $0 }
                    let idleText = idle.map { "Reclaim \($0)s" } ?? "Reclaim off"
                    HStack(spacing: 10) {
                        Label("Tuned for this Mac", systemImage: "cpu")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(ibad)
                        Spacer()
                        TelemetryChip(text: "Apple \(cfg.host.gpu_family)", tint: ibad)
                        TelemetryChip(text: "\(cfg.host.ram_gb) GB")
                        TelemetryChip(text: idleText)
                        if cfg.env["HAYT_SERIES_S_POOLS"] == "fit" {
                            TelemetryChip(text: "Series S: fit", tint: spiceGlow)
                        }
                    }
                    HStack(spacing: 10) {
                        Text(cfg.manifest)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(copiedManifest ? "Copied" : "Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(cfg.manifest, forType: .string)
                            copiedManifest = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedManifest = false }
                        }.buttonStyle(.bordered).controlSize(.small)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 7)
                    .background(obsidian.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(.white.opacity(0.05), lineWidth: 1))
                }
            }
            if s.settings.values["HAYT_SETTINGS_MENU"] != "0" {
                Label("Press F10 (or fn + F10) in game to change quick settings.", systemImage: "keyboard")
                    .font(.callout).foregroundStyle(spiceGlow)
            }
            heading("Launch options")
            options(quick)
            switch s.settings.values["RAYS"] {
            case "compute": options(compute)
            case "1":
                Label("The game's own ray programs, translated to Metal ray queries", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(ibad)
                if s.settings.ignoredOverrides.contains(where: { s.settings.extra[$0] != nil }) {
                    Text("Hardware rays ignores conflicting Advanced overrides for tracing and replacement shaders.").foregroundStyle(.secondary)
                }
            case "hybrid": options(hybrid)
            default: EmptyView()
            }
            Toggle("Keep session log in bench-logs", isOn: $s.settings.keepLog).toggleStyle(.switch)
            Text("Changes save automatically for your next start. Default uses Hayt’s scripts and saved game settings.").foregroundStyle(.secondary)
        }
    }

    func path(_ label: String, _ value: String, _ kind: String) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(label).bold()
                Text(value.isEmpty ? "None selected" : value).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).help(value)
            }
            Spacer()
            if kind == "toml" && !value.isEmpty { Button("Clear") { s.settings.profile = "" } }
            Button("Choose…") { s.choose(kind) }
        }
    }

    var system: some View {
        Group {
            SetupGuide(s: s) { page = .session }
            heading("Game files")
            Panel {
                path("Game executable", s.settings.exe, "exe")
                path("Game folder", s.settings.folder, "folder")
                path("Optional title profile", s.settings.profile, "toml")
                Text("Choosing an executable sets the game folder to its parent. For nested executables, choose the game’s root folder separately.").foregroundStyle(.secondary)
            }
            heading("Saves")
            Panel {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Saves folder").bold()
                        Text(s.savesFolder.path).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).help(s.savesFolder.path)
                    }
                    Spacer()
                    Button("Show in Finder") {
                        try? fm.createDirectory(at: s.savesFolder, withIntermediateDirectories: true)
                        NSWorkspace.shared.open(s.savesFolder)
                    }
                    Button("Import…") { s.importSavesFolder() }.disabled(s.running || !s.savesShared)
                    if !s.savesDefault { Button("Use default") { s.resetSavesFolder() }.disabled(s.running) }
                    Button("Change…") { s.chooseSavesFolder() }.disabled(s.running)
                }
                if let notice = s.savesNotice {
                    HStack {
                        Text(notice).font(.callout)
                        Spacer()
                        Button("OK") { s.savesNotice = nil }.buttonStyle(.link)
                    }
                    .padding(10)
                    .background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                }
                Text(s.savesShared
                     ? "Saves, in-game settings and controls for Hayt, auto-imported once from WinMac, Mast containers and Wine prefixes. Use Import… to pull saves anytime from other launchers, older prefixes or backups—nothing in the source folder is modified, and differing copies are kept in Backups."
                     : "HAYT_DATA_DIR, HAYT_SAVES_FOLDER=0 or data_dir in hayt.toml keeps saves elsewhere, so this folder is not used.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    func openFile(_ name: String) {
        NSWorkspace.shared.open(root.appendingPathComponent(name))
    }

    func saveReportText(_ text: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "hayt-benchmark-report.txt"
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try text.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            s.error = "Could not save benchmark report.\n\n" + error.localizedDescription
        }
    }

    var session: some View {
        Group {
            if s.running, !s.settingUp, let live = s.liveBenchmark {
                Panel {
                    HStack(spacing: 8) {
                        if live.benchmarkMode {
                            TelemetryChip(text: "FG OFF BENCHMARK", icon: "stopwatch", tint: spiceGlow)
                        }
                        TelemetryChip(text: live.elapsedText, icon: "clock")
                        if let fps = live.latestFPS {
                            TelemetryChip(text: String(format: "%.1f FPS", fps), icon: "speedometer", tint: ibad)
                        }
                        TelemetryChip(text: String(format: "Peak RAM %.2f GB", live.peakRAMGB), icon: "memorychip")
                        TelemetryChip(text: live.thermalLabel, icon: "thermometer.medium")
                        TelemetryChip(text: "GPU errors: \(live.gpuErrors)", tint: live.gpuErrors == 0 ? ibad : .red)
                        Spacer()
                    }
                }
            }
            if !s.running, !s.settingUp, let result = s.benchmarkReport {
                switch result {
                case .ready(let report):
                    Panel {
                        HStack {
                            Label("Benchmark Report (Text Only · FG Off)", systemImage: "stopwatch")
                                .font(.headline)
                                .foregroundStyle(spiceGlow)
                            Spacer()
                            TelemetryChip(
                                text: report.warmCache ? "WARM CACHE" : "COLD CACHE",
                                icon: report.warmCache ? "checkmark.circle.fill" : "exclamationmark.triangle.fill",
                                tint: report.warmCache ? ibad : spiceGlow
                            )
                        }
                        HStack(spacing: 8) {
                            TelemetryChip(text: String(format: "%.2f med / %.2f avg FPS", report.fpsMedian, report.fpsMean), tint: ibad)
                            TelemetryChip(text: String(format: "p10 %.1f / min %.1f", report.fpsP10, report.fpsMin))
                            TelemetryChip(text: String(format: "%.1f frame / %.1f GPU / %.1f gap ms", report.frameMsMedian, report.gpuMsMedian, report.cpuGapMsMedian))
                        }
                        HStack(spacing: 8) {
                            TelemetryChip(text: BenchmarkReport.formatDuration(report.sessionDurationSeconds), icon: "clock")
                            if report.telemetry.peakProcessTreeBytes > 0 {
                                let gb = Double(report.telemetry.peakProcessTreeBytes) / 1_073_741_824.0
                                TelemetryChip(text: String(format: "Peak RAM %.2f GB", gb), icon: "memorychip")
                            }
                            TelemetryChip(text: "Thermal \(report.telemetry.peakThermalLevel) (\(TelemetrySnapshot.thermalLabel(report.telemetry.peakThermalLevel)))", icon: "thermometer.medium")
                            TelemetryChip(text: "GPU errors: \(report.gpuErrorsMax)", tint: report.gpuErrorsMax == 0 ? ibad : .red)
                        }
                        Text(report.hardware.oneLine)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                        HStack(spacing: 10) {
                            Button(copiedReport ? "Copied" : "Copy Text Report") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(report.markdown, forType: .string)
                                copiedReport = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedReport = false }
                            }.buttonStyle(.borderedProminent)
                            if let url = report.submitURL() {
                                Button {
                                    NSWorkspace.shared.open(url)
                                } label: {
                                    Label("Submit Benchmark ↗", systemImage: "arrow.up.right.square")
                                }.buttonStyle(.bordered)
                            }
                            Button("Save .txt…") {
                                saveReportText(report.markdown)
                            }.buttonStyle(.bordered)
                        }
                        DisclosureGroup("Preview text report", isExpanded: $showReportPreview) {
                            Text(report.markdown)
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, 6)
                        }
                    }
                case .frameGenEnabled:
                    Panel {
                        Label("Benchmark report skipped: Frame Generation was active", systemImage: "info.circle")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        Text("Use Benchmark (FG Off) on the Play page to capture a clean native FPS text report.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                case .insufficientData(let count):
                    Panel {
                        Label("Not enough gameplay windows for a benchmark report", systemImage: "info.circle")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        Text("Captured \(count) gameplay 5s window\(count == 1 ? "" : "s"). Play in-world for at least ~30 seconds to generate a text-only benchmark report.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Panel {
                HStack {
                    Text(s.status).font(.title3.bold())
                    Spacer()
                    if let log = s.log {
                        Button("Show log in Finder") { NSWorkspace.shared.activateFileViewerSelecting([log]) }
                    }
                }
                Text(s.settingUp ? "Keep Hayt open during setup. When setup completes, return to Play and choose your game." : "Quit from the game menu or close its window. The latest output appears below.").foregroundStyle(.secondary)
                Text(s.output.isEmpty ? "Waiting for output…" : String(s.output.suffix(1600)))
                    .font(.system(.caption, design: .monospaced)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
            }
            if s.profile.isolated {
                Panel { Text("Separate launch profile. Use Play here to keep the wrapper’s Wine environment and permissions.") }
            } else {
                heading("Next launch from the Hayt folder")
                Panel {
                    Text(s.settings.command).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                    Button(copied ? "Copied" : "Copy command") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(s.settings.command, forType: .string)
                        copied = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copied = false }
                    }.disabled(s.settings.exe.isEmpty)
                }
            }
        }
    }

    var advanced: some View {
        let managed = PadOptions.keys.union(allOptions.map(\.id) + ["HAYT_GAME_DIR", "HAYT_TITLE_PROFILE", "HAYT_GPU", "HAYT_GAME_EXE"])
        let known = Set(Self.switches).union(s.settings.extra.keys).subtracting(managed)
        let filtered = known.filter { search.isEmpty || $0.localizedCaseInsensitiveContains(search) }.sorted()
        let custom = search.uppercased()
        return Group {
            heading("Optional & experimental switches")
            Text("Proven stability, visual, and GPU optimizations are enabled automatically for your Mac. Only change the switches below if you want to opt into an experimental feature or override an automatic memory policy.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            options(advancedExperimental)
            if s.settings.hardwareRays {
                Text("Hardware rays controls the replacement pack and tracing settings. Conflicting switches are dimmed.").foregroundStyle(ibad)
            }
            DisclosureGroup(isExpanded: $showRawOverrides) {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Raw registered environment switches for debugging and testing. Enable a switch to send its value, including an empty value.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    HStack {
                        TextField("Search switches", text: $search).textFieldStyle(.roundedBorder)
                        Button("Tuning guide") { openFile("docs/tuning.md") }
                    }
                    if filtered.isEmpty {
                        if Settings.validCustomKey(custom) && !managed.contains(custom) {
                            Button("Add " + custom) { s.settings.extra[custom] = "" }
                        } else {
                            Text("No extra switches found. Use the regular controls for built-in options or type a full HAYT_ name to add a custom switch.").foregroundStyle(.secondary)
                        }
                    }
                    LazyVStack(spacing: 12) {
                        ForEach(filtered, id: \.self) { key in
                            HStack {
                                Toggle(key, isOn: Binding(get: { s.settings.extra[key] != nil }, set: { s.settings.extra[key] = $0 ? "" : nil }))
                                    .font(.system(.callout, design: .monospaced))
                                Spacer()
                                TextField("Value", text: Binding(get: { s.settings.extra[key] ?? "" }, set: { s.settings.extra[key] = $0 }))
                                    .textFieldStyle(.roundedBorder).frame(width: 155).disabled(s.settings.extra[key] == nil)
                            }.disabled(s.settings.ignoredOverrides.contains(key))
                        }
                    }
                }.padding(.top, 10)
            } label: {
                HStack(spacing: 8) {
                    Text("EXPERT ENVIRONMENT OVERRIDES").font(.caption.bold()).tracking(1.6).foregroundStyle(.secondary)
                    if !s.settings.extra.isEmpty {
                        Text("\(s.settings.extra.count) active").font(.caption).foregroundStyle(spiceGlow)
                    }
                }
            }.padding(.top, 8)
        }
    }

    var support: some View {
        Group {
            heading("First start")
            Panel { Text(shaderAdvice).lineSpacing(3).fixedSize(horizontal: false, vertical: true) }
            heading("Troubleshooting")
            Panel {
                Text("Check System for missing components. For a persistent black window, try disabling Retina resolution under Graphics. Keep a session log on Play to investigate crashes.")
                HStack {
                    Button("Mac guide") { openFile("docs/macos.md") }
                    Button("Tuning guide") { openFile("docs/tuning.md") }
                    Button("View session") { page = .session }
                }
            }
            heading("Community & Feedback")
            Panel {
                Text("Join the Hayt community on Fluxer, report bugs, or follow development on GitHub and the Radicle mirror.")
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 14) {
                    Link("Join Fluxer community ↗", destination: Self.fluxerURL)
                    Link("Report an issue on GitHub ↗", destination: URL(string: "https://github.com/dartersfloss/hayt/issues")!)
                    Link("Browse mirror on Radicle ↗", destination: Self.radicleURL)
                }
            }
        }
    }
}
