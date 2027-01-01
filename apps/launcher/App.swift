import SwiftUI

@main
struct HaytApp: App {
    @StateObject private var session = Session()
    @StateObject private var updater = Updater()
    var body: some Scene {
        Window("Hayt", id: "main") {
            Launcher(s: session, updater: updater)
                .onAppear { if !session.profile.isolated { updater.startAutoChecking { session.running } } }
                .frame(minWidth: 890, minHeight: 650)
                .preferredColorScheme(.dark).tint(spice)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in session.cleanUp() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    session.refreshMemorySnapshot()
                    session.refreshInstallState()
                    if !session.profile.isolated { updater.checkIfStale(isPaused: { session.running }) }
                }
                .onChange(of: session.running) { _, isRunning in
                    if !isRunning && !session.profile.isolated {
                        updater.checkIfStale(isPaused: { session.running })
                    }
                }
                .onReceive(NotificationCenter.default.publisher(for: Notification.Name.NSProcessInfoPowerStateDidChange)) { _ in session.refreshMemorySnapshot() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didChangeScreenParametersNotification)) { _ in session.refreshDisplays() }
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
    case play = "Play", graphics = "Graphics", controls = "Controls"
    case presets = "Configs"
    case system = "System", session = "Session", advanced = "Advanced", troubleshoot = "Troubleshoot"
    var icon: String {
        switch self {
        case .play: "play.fill"
        case .graphics: "display"
        case .controls: "gamecontroller"
        case .presets: "square.grid.2x2"
        case .system: "macwindow"
        case .session: "text.alignleft"
        case .advanced: "slider.horizontal.3"
        case .troubleshoot: "stethoscope"
        }
    }
    var subtitle: String {
        switch self {
        case .play: "Launch with hardware-tuned defaults for your Mac"
        case .graphics: "Resolution, upscaling, prewarming, and visual fidelity"
        case .controls: "Controllers, DualSense features, and button prompts"
        case .presets: "Save your own presets locally, or export and import JSON configs"
        case .system: "Runtimes, executable paths, and shared saves folder"
        case .session: "Live process output and reproducible launch command"
        case .advanced: "Display compatibility, memory overrides, experimental, and raw switches"
        case .troubleshoot: "Targeted fixes, Safe Mode, glitch capture, and issue reporting"
        }
    }
    static let primaryPages: [Page] = [.play, .graphics, .controls]
    static let toolPages: [Page] = [.presets, .system, .session, .advanced]
}

struct Launcher: View {
    @ObservedObject var s: Session
    @ObservedObject var updater: Updater
    @ViewState private var page = Page.play
    @ViewState private var warn = false
    @ViewState private var reset = false
    @ViewState private var search = ""
    @ViewState private var globalSearch = ""
    @ViewState private var onlyChangedGraphics = false
    @ViewState private var showMoreControls = false
    @ViewState private var showRawOverrides = false
    @ViewState private var showPreflightTechnicalDetails = false
    @ViewState private var copied = false
    @ViewState private var copiedReport = false
    @ViewState private var showReportPreview = false
    @ViewState private var confirmInlineSetup = false
    @ViewState private var confirmPlayMastUpgrade = false
    @ViewState private var confirmPlayFSR = false
    @ViewState private var confirmPlayRedstone = false
    @AppStorage("dismissedBaseUpgradesV1") private var dismissedBaseUpgrades = false
    @ViewState private var showLaunchActions = false
    @ViewState private var pendingGraphicsCustomScroll = false
    @ViewState private var highlightCoreGraphics = false
    @ViewState private var pendingGraphicsDisplayScroll = false
    @ViewState private var highlightDisplayOptions = false
    @ViewState private var hoveredPage: Page? = nil
    @ViewState private var hoveredCommunity: String? = nil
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
                if let release = updater.available, updater.showsBanner {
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
                            Button("Later") { updater.dismissBanner() }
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
                if reset {
                    InlineBanner(
                        title: "Reset all launch options?",
                        message: "Restore launch defaults on the next start. Paths and saved F10 choices stay unchanged.",
                        icon: "arrow.counterclockwise.circle.fill",
                        tint: coralAlert
                    ) {
                        Button("Reset") {
                            reset = false
                            s.customPresetSelected = false
                            s.savedCustomSnapshot = nil
                            s.settings = s.profile.reset(s.settings)
                        }
                        .buttonStyle(DestructiveCapsule())
                        Button("Cancel") { reset = false }
                            .buttonStyle(SecondaryCapsule())
                    }
                    .padding(.horizontal, 32).padding(.top, 12)
                    .transition(.opacity)
                }
                if let notice = updater.notice {
                    InlineBanner(
                        title: "Hayt Updates",
                        message: notice,
                        icon: "info.circle.fill",
                        tint: ibad
                    ) {
                        Button("Dismiss") { updater.notice = nil }
                            .buttonStyle(SecondaryCapsule())
                    }
                    .padding(.horizontal, 32).padding(.top, 12)
                    .transition(.opacity)
                }
                if let err = s.error {
                    InlineBanner(
                        title: "Hayt",
                        message: err,
                        icon: "exclamationmark.triangle.fill",
                        tint: coralAlert
                    ) {
                        Button("View session") {
                            s.error = nil
                            navigate(to: .session)
                        }
                        .buttonStyle(SecondaryCapsule())
                        Button("Dismiss") { s.error = nil }
                            .buttonStyle(SecondaryCapsule())
                    }
                    .padding(.horizontal, 32).padding(.top, 12)
                    .transition(.opacity)
                }
                ZStack {
                    ScrollViewReader { scrollProxy in
                        ScrollView {
                            VStack(alignment: .leading, spacing: 16) {
                                if !globalSearch.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    SearchResultsView(
                                        s: s,
                                        query: globalSearch,
                                        onClear: { globalSearch = "" },
                                        onJump: { target in
                                            switch target {
                                            case .play: navigate(to: .play)
                                            case .graphics: navigate(to: .graphics)
                                            case .controls: navigate(to: .controls)
                                            case .system: navigate(to: .system)
                                            case .advanced: navigate(to: .advanced)
                                            }
                                        },
                                        onInstallFSR: {
                                            navigate(to: .system)
                                        }
                                    )
                                } else {
                                    switch page {
                                    case .play: play
                                    case .graphics: graphicsPage(scrollProxy)
                                    case .controls:
                                        Controls(settings: s.settings)
                                        OptionSection(s: s, title: "Input & controllers", list: controlsPrimary.filter { opt in s.settings.active.contains { $0.id == opt.id } })
                                        DisclosureGroup(isExpanded: $showMoreControls) {
                                            OptionSection(s: s, title: nil, list: controlsMore.filter { opt in s.settings.active.contains { $0.id == opt.id } })
                                                .padding(.top, 8)
                                        } label: {
                                            HStack(spacing: 8) {
                                                Text("MORE INPUT OPTIONS")
                                                    .font(.caption.bold())
                                                    .tracking(1.6)
                                                    .foregroundStyle(.secondary)
                                                let moreMod = s.settings.modifiedCount(in: controlsMore)
                                                if moreMod > 0 {
                                                    Text("\(moreMod) changed")
                                                        .font(.caption2.weight(.semibold))
                                                        .foregroundStyle(spiceGlow)
                                                        .padding(.horizontal, 7)
                                                        .padding(.vertical, 2)
                                                        .background(spice.opacity(0.14), in: Capsule())
                                                }
                                            }
                                        }
                                        .padding(.top, 4)
                                    case .presets: CommunityPresets(s: s)
                                    case .system: system
                                    case .session: session
                                    case .advanced: advanced
                                    case .troubleshoot:
                                        TroubleshootPage(
                                            s: s,
                                            rootURL: root,
                                            onLaunched: { if s.running { navigate(to: .session) } },
                                            onOpenFile: { openFile($0) }
                                        )
                                    }
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 32).padding(.top, 14).padding(.bottom, 28)
                        }
                    }
                    .id(page)
                    .transition(.opacity)
                }
                .clipped()
                .animation(.easeInOut(duration: 0.18), value: page)
                let showsInlineMemoryCard = globalSearch.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && (page == .play || page == .graphics)
                if !s.running && !s.needsSetup && !showsInlineMemoryCard,
                   let est = s.effectiveConfig?.memory_estimate,
                   est.isExceeds || est.isRisky || s.activeMemoryWarning?.severity == .critical {
                    MemoryCrashBanner(
                        estimate: est,
                        snapshot: s.memorySnapshot,
                        warning: s.activeMemoryWarning,
                        isHardBlocked: s.isMemoryHardBlocked,
                        onSwitchProfile: switchPreset,
                        onOpenAdvanced: { navigate(to: .advanced) }
                    )
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
                if !s.running && !s.needsSetup && !s.settings.exe.isEmpty && !s.prewarmState.showsStatusCard && s.showsFirstRunShaderNote {
                    HStack(alignment: .center, spacing: 10) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(ibad)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Base shaders ready")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.white.opacity(0.95))
                            Text("Visiting a new area or seeing a new effect for the first time may cause some stutters while it saves, then be smooth in future runs. No need to reset your shader cache for first-run hitches.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 8)
                        Button("Got it") { s.acknowledgeFirstRunShaderNote() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                    .padding(.horizontal, 24)
                    .padding(.vertical, 9)
                    .background(basaltRaised)
                    .overlay(alignment: .top) {
                        Rectangle().fill(ibad.opacity(0.32)).frame(height: 1)
                    }
                }
                if warn {
                    let likelyCrash = s.activeMemoryWarning?.isLikelyCrash == true
                        || s.effectiveConfig?.memory_estimate?.isExceeds == true
                    let queued = s.prewarmState.blocksDirectLaunch
                    let warnTitle = likelyCrash
                        ? "Likely to crash — exceeds memory limit"
                        : (s.activeMemoryWarning != nil ? "Low available memory" : "Shader warm-up")
                    let warnMsg: String = {
                        if let memWarn = s.activeMemoryWarning {
                            return queued
                                ? memWarn.message + "\n\nShaders will finish preparing before the game launches."
                                : memWarn.message
                        }
                        return shaderAdvice
                    }()
                    InlineBanner(
                        title: warnTitle,
                        message: warnMsg,
                        icon: likelyCrash ? "exclamationmark.octagon.fill" : "exclamationmark.triangle.fill",
                        tint: likelyCrash ? coralAlert : spice
                    ) {
                        if let memWarn = s.activeMemoryWarning,
                           let fallbackID = memWarn.fallbackProfileID,
                           let fallbackTitle = memWarn.fallbackButtonTitle {
                            Button(fallbackTitle) {
                                warn = false
                                s.selectPreset(fallbackID)
                            }
                            .buttonStyle(Primary())
                        }
                        Button(queued ? "Queue launch anyway" : (s.activeMemoryWarning != nil ? "Launch anyway" : "Start game")) {
                            warn = false
                            if queued {
                                s.armLaunchAfterPrewarm()
                            } else {
                                s.start()
                            }
                        }
                        .buttonStyle(SecondaryCapsule())
                        Button("Cancel") { warn = false }
                            .buttonStyle(SecondaryCapsule())
                    }
                    .padding(.horizontal, 24).padding(.vertical, 10)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
                StickyLaunchBar(
                    s: s,
                    updater: updater,
                    showActionsMenu: $showLaunchActions,
                    isOnPlayPage: page == .play,
                    onPrimaryAction: triggerPrimaryAction
                )
            }
            .overlay(alignment: .bottomTrailing) {
                if showLaunchActions {
                    ZStack(alignment: .bottomTrailing) {
                        Color.black.opacity(0.001)
                            .ignoresSafeArea()
                            .onTapGesture {
                                withAnimation(.easeInOut(duration: 0.14)) {
                                    showLaunchActions = false
                                }
                            }
                        LaunchActionsFlyout(
                            s: s,
                            updater: updater,
                            onDismiss: {
                                withAnimation(.easeInOut(duration: 0.14)) {
                                    showLaunchActions = false
                                }
                            },
                            onBenchmark: {
                                if let issue = s.settings.problem(root: root) { s.error = issue }
                                else {
                                    s.startBenchmark()
                                    if s.running { navigate(to: .session) }
                                }
                            },
                            onTroubleshoot: {
                                navigate(to: .troubleshoot)
                            },
                            onPrewarmAll: {
                                s.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                            },
                            onPrewarmRecent: {
                                s.startBackgroundPrewarm(fullSpeed: true, mode: "recent")
                            },
                            onCopyCommand: {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(s.settings.command, forType: .string)
                            }
                        )
                        .padding(.trailing, 24)
                        .padding(.bottom, 64)
                        .transition(.opacity.combined(with: .offset(y: 6)))
                    }
                }
            }
            .animation(.easeInOut(duration: 0.16), value: showLaunchActions)
            .animation(.easeInOut(duration: 0.18), value: reset)
            .animation(.easeInOut(duration: 0.18), value: warn)
            .animation(.easeInOut(duration: 0.18), value: s.error != nil)
            .animation(.easeInOut(duration: 0.18), value: updater.notice != nil)
            .animation(.easeInOut(duration: 0.18), value: updater.showsBanner)
        }
        .background(obsidian).ignoresSafeArea()
        .disabled(updater.installing)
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
            navButton(.troubleshoot)

            navLabel("COMMUNITY").padding(.top, 10)
            VStack(spacing: 2) {
                sidebarLink(title: "Fluxer", destination: Self.fluxerURL, help: "Join the Hayt community on Fluxer") {
                    FluxerMark(size: 16)
                }
                sidebarLink(title: "GitHub Issues", destination: URL(string: "https://github.com/dartersfloss/hayt/issues")!, help: "Report a bug or request a feature on GitHub") {
                    GitHubMark(size: 16)
                }
                sidebarLink(title: "Radicle Mirror", destination: Self.radicleURL, help: "Browse decentralized mirror on Radicle (\(Self.radicleRID))") {
                    RadicleMark(size: 16)
                }
            }

            HStack(spacing: 8) {
                let statusColor: Color = s.running ? spice : s.needsSetup ? .orange : ibad
                Circle().fill(statusColor).frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 1) {
                    Text(s.status).font(.caption.weight(.medium)).foregroundStyle(.white.opacity(0.88)).lineLimit(1)
                    HStack(spacing: 6) {
                        if let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String {
                            Text("v" + version).font(.caption2.monospaced()).foregroundStyle(.secondary)
                        }
                        if let rel = updater.available {
                            Button {
                                updater.showBanner()
                            } label: {
                                HStack(spacing: 3) {
                                    Image(systemName: "arrow.up.circle.fill")
                                    Text(rel.tag_name)
                                }
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(spiceGlow)
                                .padding(.horizontal, 5).padding(.vertical, 1)
                                .background(spice.opacity(0.16), in: Capsule())
                            }
                            .buttonStyle(.plain)
                            .help("Hayt \(rel.tag_name) is available — click to update")
                        }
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

    func sidebarLink<Icon: View>(
        title: String,
        destination: URL,
        help: String,
        @ViewBuilder icon: () -> Icon
    ) -> some View {
        let hovered = hoveredCommunity == title
        return Link(destination: destination) {
            HStack(spacing: 10) {
                icon()
                    .frame(width: 18)
                Text(title)
                    .font(.callout)
                    .foregroundStyle(.white.opacity(hovered ? 0.96 : 0.78))
                Spacer()
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.white.opacity(hovered ? 0.76 : 0.34))
                    .offset(x: hovered ? 1.5 : 0, y: hovered ? -1.5 : 0)
            }
            .padding(.horizontal, 12)
            .frame(height: 28)
            .contentShape(Rectangle())
            .background(hovered ? Color.white.opacity(0.065) : .clear, in: RoundedRectangle(cornerRadius: 9))
            .animation(.easeInOut(duration: 0.14), value: hovered)
        }
        .buttonStyle(.plain)
        .onHover { inside in
            withAnimation(.easeInOut(duration: 0.14)) {
                hoveredCommunity = inside ? title : (hoveredCommunity == title ? nil : hoveredCommunity)
            }
        }
        .help(help)
    }

    private func navigate(to target: Page) {
        if !globalSearch.isEmpty { globalSearch = "" }
        if reset { reset = false }
        if warn { warn = false }
        if showLaunchActions { showLaunchActions = false }
        if target != .graphics && s.settings.activePresetID != "custom" {
            s.customPresetSelected = false
        }
        guard page != target else { return }
        withAnimation(.easeInOut(duration: 0.18)) {
            page = target
        }
    }

    private func triggerCoreGraphicsHighlight() {
        highlightCoreGraphics = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) {
            withAnimation(.easeOut(duration: 0.45)) {
                highlightCoreGraphics = false
            }
        }
    }

    private func triggerDisplayHighlight() {
        highlightDisplayOptions = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) {
            withAnimation(.easeOut(duration: 0.45)) {
                highlightDisplayOptions = false
            }
        }
    }

    private func openGraphicsCustom() {
        s.customPresetSelected = true
        onlyChangedGraphics = false
        pendingGraphicsCustomScroll = true
        navigate(to: .graphics)
    }

    private func openGraphicsDisplay() {
        onlyChangedGraphics = false
        pendingGraphicsDisplayScroll = true
        navigate(to: .graphics)
    }

    private func focusGraphicsCustom(_ proxy: ScrollViewProxy) {
        s.customPresetSelected = true
        onlyChangedGraphics = false
        withAnimation(.easeInOut(duration: 0.25)) {
            proxy.scrollTo("graphics-core-controls", anchor: .top)
        }
        triggerCoreGraphicsHighlight()
    }

    func navButton(_ item: Page) -> some View {
        let selected = item == page
        let hovered = hoveredPage == item
        return Button { navigate(to: item) } label: {
            HStack(spacing: 10) {
                Capsule()
                    .fill(selected ? spice : (hovered ? spice.opacity(0.45) : .clear))
                    .frame(width: 3, height: 18)
                    .scaleEffect(y: selected ? 1.0 : (hovered ? 0.65 : 0.01), anchor: .center)
                Image(systemName: item.icon)
                    .frame(width: 18)
                    .foregroundStyle(selected ? spiceGlow : (hovered ? .white.opacity(0.88) : .white.opacity(0.62)))
                Text(item.rawValue)
                    .fontWeight(selected ? .semibold : .regular)
                    .foregroundStyle(selected ? .white : (hovered ? .white.opacity(0.95) : .white.opacity(0.76)))
                Spacer()
                if item == .troubleshoot {
                    if s.showsPostExitTriageCard {
                        Circle().fill(coralAlert).frame(width: 6, height: 6)
                    } else if s.showsPostExitSnapCard {
                        Circle().fill(ibad).frame(width: 6, height: 6)
                    } else if !(s.workaroundsState?.workarounds.isEmpty ?? true) {
                        Circle().fill(spiceGlow).frame(width: 6, height: 6)
                    }
                }
            }
            .padding(.trailing, 10).padding(.leading, 4)
            .frame(height: 34)
            .contentShape(Rectangle())
            .background(
                selected ? spice.opacity(0.14) : (hovered ? Color.white.opacity(0.065) : .clear),
                in: RoundedRectangle(cornerRadius: 9)
            )
            .animation(.easeInOut(duration: 0.14), value: hovered)
            .animation(.easeInOut(duration: 0.16), value: selected)
        }
        .buttonStyle(.plain)
        .onHover { inside in
            withAnimation(.easeInOut(duration: 0.14)) {
                hoveredPage = inside ? item : (hoveredPage == item ? nil : hoveredPage)
            }
        }
    }

    var header: some View {
        VStack(alignment: .leading, spacing: 10) {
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
                .id(page)
                .transition(.opacity)
                .animation(.easeInOut(duration: 0.16), value: page)
                Spacer()
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextField("Find a setting", text: $globalSearch)
                        .textFieldStyle(.plain)
                        .font(.callout)
                        .frame(width: 155)
                    if !globalSearch.isEmpty {
                        Button { globalSearch = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(basaltRaised, in: Capsule())
                .overlay(Capsule().stroke(.white.opacity(0.08), lineWidth: 1))
                if page != .troubleshoot && page != .session && page != .presets && page != .play {
                    Button("Reset all") { reset = true }
                        .buttonStyle(.link)
                        .font(.caption)
                }
            }
            if let cfg = s.effectiveConfig {
                Rectangle()
                    .fill(Color.white.opacity(0.07))
                    .frame(height: 0.5)
                HeaderMemoryBar(
                    config: cfg,
                    lastPeakRAMGB: s.lastSessionPeakRAMGB,
                    memorySnapshot: s.memorySnapshot,
                    memoryWarning: s.activeMemoryWarning,
                    isMemoryHardBlocked: s.isMemoryHardBlocked,
                    onSwitchProfile: switchPreset,
                    onOpenAdvanced: { navigate(to: .advanced) }
                )
            }
        }
        .padding(.top, 18).padding(.horizontal, 32).padding(.bottom, 12)
    }

    func triggerPrimaryAction() {
        if s.running { navigate(to: .session) }
        else if s.needsSetup {
            if page != .play { navigate(to: .play) }
            else if s.setupPrerequisitesReady { confirmInlineSetup = true }
        }
        else if s.mastUpgradeBlocksPlay {
            if page != .play { navigate(to: .play) }
            confirmPlayMastUpgrade = true
        }
        else if s.fsrUpdateBlocksPlay { navigate(to: .system) }
        else if s.settings.exe.isEmpty { s.choose("exe") }
        else if let issue = s.settings.problem(root: root) { s.error = issue }
        else if s.isMemoryHardBlocked { return }
        else if s.prewarmState.blocksDirectLaunch {
            if s.launchAfterPrewarm {
                s.cancelLaunchAfterPrewarm()
                return
            }
            s.refreshMemorySnapshot()
            if s.activeMemoryWarning != nil {
                warn = true
            } else {
                s.armLaunchAfterPrewarm()
            }
        }
        else {
            s.refreshMemorySnapshot()
            if s.activeMemoryWarning != nil {
                warn = true
            } else {
                s.start()
            }
        }
    }

    private func switchPreset(_ profileID: String) {
        s.selectPreset(profileID)
    }

    func graphicsPage(_ scrollProxy: ScrollViewProxy) -> some View {
        let allGraphics = coreGraphics + display + overlayOptions + world + visualPolish + proGraphics + titleQuality + screenEffects
        let changedCount = s.settings.modifiedCount(in: allGraphics)
        let screenEffectChanges = s.settings.modifiedCount(in: screenEffects)
        let coreShaderChanges = s.settings.modifiedCount(in: coreGraphics.filter { $0.badges.contains(.retranslatesShaders) })
        let shaderHashChanged = (s.effectiveConfig?.shader_hash != nil
            && s.baselineConfig?.shader_hash != nil
            && s.effectiveConfig?.shader_hash != s.baselineConfig?.shader_hash)
        let shaderCacheSettingChanges = coreShaderChanges + screenEffectChanges
        return Group {
            if let cfg = s.effectiveConfig,
               MemoryFitCard.hasAlert(config: cfg, memoryWarning: s.activeMemoryWarning) {
                MemoryFitCard(
                    config: cfg,
                    lastPeakRAMGB: s.lastSessionPeakRAMGB,
                    memorySnapshot: s.memorySnapshot,
                    memoryWarning: s.activeMemoryWarning,
                    isMemoryHardBlocked: s.isMemoryHardBlocked,
                    compact: true,
                    alertsOnly: true,
                    onSwitchProfile: switchPreset,
                    onOpenAdvanced: { navigate(to: .advanced) }
                )
            }
            PresetStrip(s: s, onSelectCustom: { focusGraphicsCustom(scrollProxy) })
            HStack(spacing: 10) {
                Button {
                    onlyChangedGraphics.toggle()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: onlyChangedGraphics ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                        Text("Show changed (\(changedCount))")
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(onlyChangedGraphics ? obsidian : .white.opacity(0.84))
                    .padding(.horizontal, 11).padding(.vertical, 6)
                    .background(onlyChangedGraphics ? spice : basaltRaised, in: Capsule())
                }
                .buttonStyle(.plain)
                .disabled(changedCount == 0 && !onlyChangedGraphics)
                Spacer()
                Button("Prepare all pipelines") {
                    s.startBackgroundPrewarm(fullSpeed: true, mode: "pipelines")
                }.disabled(s.running || s.needsSetup || s.settings.exe.isEmpty)
                Button("Prepare recent pipelines") {
                    s.startBackgroundPrewarm(fullSpeed: true, mode: "recent")
                }.disabled(s.running || s.needsSetup || s.settings.exe.isEmpty)
            }
            if onlyChangedGraphics && changedCount == 0 {
                Panel {
                    Text("No graphics overrides active. Every setting matches the active profile.")
                        .foregroundStyle(.secondary)
                }
            }
            OptionSection(s: s, title: "Core graphics", list: coreGraphics, onlyChanged: onlyChangedGraphics, highlighted: highlightCoreGraphics)
                .id("graphics-core-controls")
                .onAppear {
                    if pendingGraphicsCustomScroll {
                        pendingGraphicsCustomScroll = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) {
                            withAnimation(.easeInOut(duration: 0.25)) {
                                scrollProxy.scrollTo("graphics-core-controls", anchor: .top)
                            }
                            triggerCoreGraphicsHighlight()
                        }
                    }
                }
            if coreShaderChanges > 0 || shaderHashChanged {
                HStack(spacing: 10) {
                    Image(systemName: "arrow.triangle.2.circlepath.circle.fill")
                        .foregroundStyle(spiceGlow)
                    Text("Changing Console profile, Lighting, or Screen effects refreshes your shader cache. Starter shaders will re-prepare before launch, and a new area or effect may stutter the first time you visit it before staying smooth in future runs.")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.90))
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                }
                .padding(.horizontal, 12).padding(.vertical, 9)
                .background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(spice.opacity(0.32), lineWidth: 1))
            }
            if !onlyChangedGraphics || s.settings.isModified("RAYS") {
                switch s.settings.values["RAYS"] {
                case "compute": OptionSection(s: s, title: nil, list: compute)
                case "1":
                    Label("The game's own ray programs, translated to Metal ray queries", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(ibad)
                    if s.settings.ignoredOverrides.contains(where: { s.settings.extra[$0] != nil }) {
                        Text("Hardware rays ignores conflicting Advanced overrides for tracing and replacement shaders.").foregroundStyle(.secondary)
                    }
                case "hybrid": OptionSection(s: s, title: nil, list: hybrid)
                default: EmptyView()
                }
            }
            OptionSection(s: s, title: "Display & upscaling", list: display, onlyChanged: onlyChangedGraphics, highlighted: highlightDisplayOptions, onInstallFSR: { navigate(to: .system) }, onInstallRedstone: { navigate(to: .system) })
                .id("graphics-display-controls")
                .onAppear {
                    if pendingGraphicsDisplayScroll {
                        pendingGraphicsDisplayScroll = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) {
                            withAnimation(.easeInOut(duration: 0.25)) {
                                scrollProxy.scrollTo("graphics-display-controls", anchor: .top)
                            }
                            triggerDisplayHighlight()
                        }
                    }
                }
            OptionSection(s: s, title: "Overlay & HUD", list: overlayOptions, onlyChanged: onlyChangedGraphics)
            OptionSection(s: s, title: "World detail", list: world, onlyChanged: onlyChangedGraphics)
            OptionSection(s: s, title: "Visual polish", list: visualPolish, onlyChanged: onlyChangedGraphics)
            OptionSection(s: s, title: "Graphics fidelity", list: proGraphics + titleQuality, onlyChanged: onlyChangedGraphics)
            OptionSection(s: s, title: "Screen effects", list: screenEffects, onlyChanged: onlyChangedGraphics)
            if screenEffectChanges > 0 || (shaderCacheSettingChanges > 0 && coreShaderChanges == 0) {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(coralAlert)
                    Text("Changing Console profile, Lighting, or Screen effects refreshes your shader cache. Starter shaders will re-prepare before launch, and a new area or effect may stutter the first time you visit it before staying smooth in future runs.")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.90))
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                }
                .padding(.horizontal, 12).padding(.vertical, 9)
                .background(coralAlert.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(coralAlert.opacity(0.32), lineWidth: 1))
            } else if !onlyChangedGraphics {
                Text("Leaving a control at Default keeps the active profile's setting. Settings marked \"Rebuilds shaders\" refresh your shader cache (base prep before launch, plus one-time caching for new scenes in game).")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
    }

    func heading(_ text: String) -> some View {
        HStack(spacing: 7) {
            Circle().fill(spice).frame(width: 5, height: 5)
            Text(text.uppercased()).font(.caption.bold()).tracking(1.6).foregroundStyle(.secondary)
        }
        .padding(.top, 6)
    }

    var playHeroHeader: some View {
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
                    FluxerMark(size: 11)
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
                    RadicleMark(size: 11)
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
    }

    var play: some View {
        Group {
            if s.needsSetup || s.settingUp {
                PlaySetupCard(
                    s: s,
                    confirmSetup: $confirmInlineSetup,
                    showSession: { navigate(to: .session) }
                ) {
                    playHeroHeader
                }
            } else {
                VStack(alignment: .leading, spacing: 14) {
                let mastBlocked = !s.running && s.mastUpgradeBlocksPlay
                let fsrBlocked = !s.running && !mastBlocked && s.fsrUpdateBlocksPlay
                let updateBlocked = mastBlocked || fsrBlocked
                let memBlocked = !s.running && !updateBlocked && !s.settings.exe.isEmpty && s.isMemoryHardBlocked
                let gated = !s.running && !updateBlocked && !s.settings.exe.isEmpty && !memBlocked && s.prewarmState.showsStatusCard
                if s.setupJustCompleted {
                    SetupCompleteBanner(s: s)
                }
                if s.showsPostExitTriageCard, let diag = s.lastDiagnosis {
                    PostExitTriageCard(s: s, report: diag) {
                        navigate(to: .troubleshoot)
                    }
                }
                if s.showsPostExitSnapCard, let diag = s.lastDiagnosis, let snap = diag.snap_summary {
                    PostExitSnapCard(s: s, snap: snap) {
                        navigate(to: .troubleshoot)
                    }
                }
                ActiveWorkaroundsBanner(s: s) {
                    navigate(to: .troubleshoot)
                }
                VStack(alignment: .leading, spacing: 10) {
                    playHeroHeader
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
                        if mastBlocked {
                            Button {
                                triggerPrimaryAction()
                            } label: {
                                Label("Upgrade Mast to play", systemImage: "arrow.down.circle.fill")
                            }.buttonStyle(Primary())
                        } else if fsrBlocked {
                            Button {
                                triggerPrimaryAction()
                            } label: {
                                Label("Update FSR 4 to play", systemImage: "arrow.down.circle.fill")
                            }.buttonStyle(Primary())
                        } else if memBlocked {
                            Button {} label: {
                                Label("Exceeds memory limit", systemImage: "exclamationmark.octagon.fill")
                            }
                            .buttonStyle(SecondaryCapsule())
                            .disabled(true)
                            .help("Switch to a lower-memory profile, or enable Allow launches over memory limit in Advanced.")
                        } else {
                            let labelTitle: String = gated
                                ? (s.launchAfterPrewarm ? "Launching after prep · Cancel" : "Play game")
                                : (s.running ? "View session" : s.settings.exe.isEmpty ? "Choose .exe" : "Play game")
                            let labelIcon: String = gated
                                ? (s.launchAfterPrewarm ? "xmark.circle.fill" : "play.fill")
                                : (s.running ? "waveform" : s.settings.exe.isEmpty ? "folder.fill" : "play.fill")
                            let helpText: String = gated
                                ? (s.launchAfterPrewarm
                                   ? "Click to cancel automatic launch once shader prep finishes."
                                   : "Shaders are still preparing — click to launch automatically once ready.")
                                : ""
                            Button {
                                triggerPrimaryAction()
                            } label: {
                                Label(labelTitle, systemImage: labelIcon)
                                    .font(.subheadline.weight(.bold))
                                    .foregroundStyle(gated ? .white.opacity(0.86) : obsidian)
                                    .padding(.horizontal, 18)
                                    .padding(.vertical, 10)
                                    .background(
                                        gated
                                            ? LinearGradient(colors: [Color.white.opacity(0.14), Color.white.opacity(0.08)], startPoint: .top, endPoint: .bottom)
                                            : LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom),
                                        in: Capsule()
                                    )
                                    .overlay(Capsule().stroke(gated ? Color.white.opacity(0.16) : Color.white.opacity(0.22), lineWidth: 1))
                            }
                            .buttonStyle(.plain)
                            .help(helpText)
                        }
                        if !s.running && !updateBlocked && !s.settings.exe.isEmpty {
                            Button {
                                if let issue = s.settings.problem(root: root) { s.error = issue }
                                else {
                                    s.startBenchmark()
                                    if s.running { navigate(to: .session) }
                                }
                            } label: {
                                Label("Benchmark (FG Off)", systemImage: "stopwatch")
                            }
                            .buttonStyle(SecondaryCapsule())
                            .disabled(memBlocked || gated)
                            .help("Launch with Frame Generation off and stats enabled for a pure native FPS MetalWatch report (zero game files or screenshots).")
                        }
                        if !s.running && !updateBlocked {
                            Button {
                                navigate(to: .troubleshoot)
                            } label: {
                                Label("Troubleshoot", systemImage: "stethoscope")
                            }
                            .buttonStyle(SecondaryCapsule())
                            .help("Open Troubleshooter, Safe Mode, and Glitch Capture (Shift+F9 / Option+Shift+S).")
                        }
                        if !s.settings.exe.isEmpty {
                            Button("Change game…") { s.choose("exe") }.buttonStyle(SecondaryCapsule())
                        }
                    }.padding(.top, 8)
                    if s.running && !s.settingUp && s.launchPhase.isPreparing {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 10) {
                                ProgressView()
                                    .controlSize(.small)
                                    .tint(spiceGlow)
                                Text(s.launchPhase.title)
                                    .font(.callout.weight(.semibold))
                                    .foregroundStyle(.white)
                                if let badge = s.launchPhase.badgeText {
                                    Text(badge)
                                        .font(.caption.monospacedDigit().weight(.semibold))
                                        .foregroundStyle(spiceGlow)
                                }
                                if !s.launchElapsedText.isEmpty {
                                    Text("· \(s.launchElapsedText)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(.white.opacity(0.62))
                                }
                                Spacer()
                                Button("View live log") { navigate(to: .session) }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                Button("Cancel") { s.cancelPreparingLaunch() }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                            }
                            if let frac = s.launchPhase.progressFraction {
                                ProgressView(value: frac)
                                    .progressViewStyle(.linear)
                                    .tint(spice)
                            } else {
                                ProgressView()
                                    .progressViewStyle(.linear)
                                    .tint(spice)
                            }
                            Text(s.launchPhase.detail)
                                .font(.caption)
                                .foregroundStyle(.white.opacity(0.76))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .background(obsidian.opacity(0.62), in: RoundedRectangle(cornerRadius: 10))
                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(spice.opacity(0.32), lineWidth: 1))
                        .padding(.top, 4)
                    }
                }
                .padding(26)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(DunesHorizon())
                .clipShape(RoundedRectangle(cornerRadius: 18))
                .overlay(RoundedRectangle(cornerRadius: 18).stroke(spice.opacity(0.24), lineWidth: 1))
                .shadow(color: .black.opacity(0.32), radius: 14, x: 0, y: 6)

                if s.mastUpgradeBlocksPlay || (s.settingUp && s.setupKind == .mast) {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            Label("Mast \(Settings.recommendedMastVersion) update required", systemImage: "exclamationmark.triangle.fill")
                                .font(.headline).foregroundStyle(spiceGlow)
                            if s.settingUp && s.setupKind == .mast {
                                SetupProgressPanel(
                                    progress: s.setupProgress ?? SetupProgress.parse(kind: .mast, output: s.output),
                                    showSession: { navigate(to: .session) }
                                )
                            } else {
                                let verNote = s.mastInstalledVersion.map { " (v\($0))" } ?? ""
                                Text("Your installed Mast.app\(verNote) is older than \(Settings.recommendedMastVersion). Upgrade Mast to get the latest compatibility and performance improvements before playing.")
                                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                                HStack(spacing: 10) {
                                    Button("Upgrade Mast to \(Settings.recommendedMastVersion)") { confirmPlayMastUpgrade = true }
                                        .buttonStyle(.borderedProminent)
                                        .disabled(s.running || confirmPlayMastUpgrade)
                                }
                                if confirmPlayMastUpgrade {
                                    InlineSetupConfirmation(
                                        title: "Upgrade Mast to \(Settings.recommendedMastVersion)?",
                                        message: "This runs tools/macos/install-mast.sh --upgrade-mast-only from \(root.path). It downloads and verifies official signed Mast.app \(Settings.recommendedMastVersion) (about 5 seconds, no Homebrew or Xcode required) without touching your saves or shader cache. Quit the game first.",
                                        confirmLabel: "Upgrade Mast",
                                        onCancel: { confirmPlayMastUpgrade = false },
                                        onConfirm: {
                                            confirmPlayMastUpgrade = false
                                            s.upgradeMast()
                                        }
                                    )
                                }
                            }
                        }
                    }
                    .animation(.easeInOut(duration: 0.18), value: confirmPlayMastUpgrade)
                }

                if s.fsrUpdateBlocksPlay {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            Label("FSR 4 v5.3 update required", systemImage: "exclamationmark.triangle.fill")
                                .font(.headline).foregroundStyle(spiceGlow)
                            Text("An older FSR 4 runtime (v4.7 or earlier) was detected. Reinstall FSR 4 to update to v5.3 before playing with FSR 4, or switch Graphics → Upscaler to MetalFX temporal.")
                                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: 10) {
                                Button("Update FSR 4 (v5.3)") { navigate(to: .system) }
                                    .buttonStyle(.borderedProminent)
                                Button("Switch to MetalFX temporal") { s.settings.values[upscaler.id] = "temporal" }
                                    .buttonStyle(.bordered)
                            }
                        }
                    }
                }

                let missingFSR = !s.fsrInstalled && !s.fsrNeedsUpdate
                let missingRedstone = !s.redstoneInstalled
                let installingOptional = s.settingUp && (s.setupKind == .fsr || s.setupKind == .redstone)
                let fsrDefaultOnHost = (s.effectiveConfig?.host.gpu_family).map { $0 >= 9 } ?? Settings.fsrDefaultOnChip
                if !s.fsrUpdateBlocksPlay && Settings.frameGeneration
                    && (installingOptional || (!s.running && !dismissedBaseUpgrades && (missingFSR || missingRedstone))) {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            let bannerTitle: String = {
                                if fsrDefaultOnHost {
                                    if missingFSR && missingRedstone { return "Recommended upgrades: FSR 4 v5.3 & AMD Redstone" }
                                    return missingFSR ? "Recommended upgrade: FSR 4 v5.3" : "Recommended upgrade: AMD Redstone frame generation"
                                }
                                if missingFSR && missingRedstone { return "FSR 4 v5.3 & AMD Redstone available" }
                                return missingFSR ? "FSR 4 v5.3 available" : "AMD Redstone frame generation available"
                            }()
                            Label(bannerTitle, systemImage: "sparkles")
                                .font(.headline).foregroundStyle(spiceGlow)
                            if installingOptional {
                                SetupProgressPanel(
                                    progress: s.setupProgress ?? SetupProgress.parse(kind: s.setupKind ?? .fsr, output: s.output),
                                    showSession: { navigate(to: .session) }
                                )
                            } else {
                                let bannerBody = fsrDefaultOnHost
                                    ? "Strongly recommended — now included and enabled by default on M3, M4, and M5 for sharper upscaling and smoother frame generation. Installs in seconds with no full Xcode needed, and MetalFX stays selectable in Graphics."
                                    : "Now included in Hayt’s base setup (takes seconds, no full Xcode needed). On M1/M2 MetalFX stays the default for best frame rate, and both become selectable in Graphics."
                                Text(bannerBody)
                                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                                HStack(spacing: 10) {
                                    if missingFSR {
                                        Button("Install FSR 4 v5.3") {
                                            confirmPlayRedstone = false
                                            confirmPlayFSR = true
                                        }
                                        .buttonStyle(.borderedProminent)
                                        .disabled(s.running || confirmPlayFSR)
                                    }
                                    if missingRedstone {
                                        if missingFSR {
                                            Button("Install AMD Redstone") {
                                                confirmPlayFSR = false
                                                confirmPlayRedstone = true
                                            }
                                            .buttonStyle(.bordered)
                                            .disabled(s.running || confirmPlayRedstone)
                                        } else {
                                            Button("Install AMD Redstone") {
                                                confirmPlayFSR = false
                                                confirmPlayRedstone = true
                                            }
                                            .buttonStyle(.borderedProminent)
                                            .disabled(s.running || confirmPlayRedstone)
                                        }
                                    }
                                    Button("Not now") {
                                        confirmPlayFSR = false
                                        confirmPlayRedstone = false
                                        dismissedBaseUpgrades = true
                                    }
                                    .buttonStyle(.bordered)
                                }
                                if confirmPlayFSR {
                                    InlineSetupConfirmation(
                                        title: "Install FSR 4 v5.3?",
                                        message: "This runs bridge/fsr4/install.sh from \(root.path). It downloads the v5.3 Metal port release (74 MB, no full Xcode needed), compiles it for this Mac, and builds Hayt’s FSR 4 Metal bridge. Keep Hayt open.",
                                        confirmLabel: "Download and install",
                                        onCancel: { confirmPlayFSR = false },
                                        onConfirm: {
                                            confirmPlayFSR = false
                                            s.installFSR()
                                        }
                                    )
                                }
                                if confirmPlayRedstone {
                                    InlineSetupConfirmation(
                                        title: "Install AMD Redstone?",
                                        message: "This runs bridge/redstone/install.sh from \(root.path). It downloads AMD’s 35 MiB FidelityFX SDK 2.4.0 DLL (no full Xcode needed), converts the model locally into \(Settings.redstoneDirectory.path), runs a GPU smoke test, and deletes the DLL immediately afterward. Keep Hayt open.",
                                        confirmLabel: "Download and install",
                                        onCancel: { confirmPlayRedstone = false },
                                        onConfirm: {
                                            confirmPlayRedstone = false
                                            s.installRedstone()
                                        }
                                    )
                                }
                            }
                        }
                    }
                    .animation(.easeInOut(duration: 0.18), value: confirmPlayFSR)
                    .animation(.easeInOut(duration: 0.18), value: confirmPlayRedstone)
                }

                if s.showsExperimentCard {
                    let eligible = s.eligibleExperiments
                    let activeList = s.settings.activeExperiments(from: eligible)
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 8) {
                                Label(
                                    s.isApple7Or8 ? "Speed Boost Tests (M1 / M2)" : ((s.effectiveConfig?.host.gpu_family == 9) ? "Speed Boost Tests (M3 / M4)" : "Speed Boost Tests"),
                                    systemImage: "flask"
                                )
                                .font(.headline)
                                .foregroundStyle(activeList.isEmpty ? spiceGlow : ibad)
                                if !activeList.isEmpty {
                                    TelemetryChip(
                                        text: "\(activeList.count) active",
                                        tint: ibad
                                    )
                                }
                                Spacer()
                                Button(s.settings.anyExperimentActive ? "Turn All Off" : "Try all recommended") {
                                    if s.settings.anyExperimentActive {
                                        s.disableAllExperiments()
                                    } else {
                                        s.enableRecommendedExperiments()
                                    }
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(s.settings.anyExperimentActive ? Color.white.opacity(0.22) : spice)
                                .controlSize(.small)
                                if !s.settings.anyExperimentActive {
                                    Button("Not now") {
                                        s.dismissExperimentCard()
                                    }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.secondary)
                                    .font(.caption)
                                }
                            }
                            Text("Help improve Hayt by running these tests on your Mac. Afterward, submit your log to GitHub — tests that prove fast and stable can become defaults for everyone. Pick everything you want to try before pressing Play; options marked “Shader refresh” share one setup pass.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)

                            VStack(alignment: .leading, spacing: 10) {
                                ForEach(eligible) { exp in
                                    if exp == .meshPull {
                                        VStack(alignment: .leading, spacing: 6) {
                                            HStack(spacing: 6) {
                                                Text(exp.title)
                                                    .font(.subheadline.weight(.semibold))
                                                TestMetaTag(text: exp.badge, tint: s.settings.isMeshPullEnabled ? ibad : spiceGlow)
                                                TestMetaTag(
                                                    text: exp.requiresShaderPrewarm ? "Shader refresh" : "Instant",
                                                    tint: exp.requiresShaderPrewarm ? spiceGlow : ibad
                                                )
                                                Spacer()
                                            }
                                            Text(exp.summary)
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                                .fixedSize(horizontal: false, vertical: true)
                                            Picker("Faster 3D geometry (Mesh-Pull)", selection: Binding<String>(
                                                get: { s.settings.meshPullStep?.rawValue ?? "off" },
                                                set: { raw in
                                                    s.selectMeshPullStepOrOff(raw == "off" ? nil : Settings.MeshPullStep(rawValue: raw))
                                                }
                                            )) {
                                                Text("Off").tag("off")
                                                ForEach(Settings.MeshPullStep.allCases) { step in
                                                    Text(step.shortLabel).tag(step.rawValue)
                                                }
                                            }
                                            .pickerStyle(.segmented)
                                            .labelsHidden()
                                        }
                                        .help(exp.flagTooltip)
                                    } else {
                                        HStack(alignment: .center, spacing: 10) {
                                            VStack(alignment: .leading, spacing: 3) {
                                                HStack(spacing: 6) {
                                                    Text(exp.title)
                                                        .font(.subheadline.weight(.semibold))
                                                    TestMetaTag(
                                                        text: exp.badge,
                                                        tint: s.settings.isExperimentActive(exp) ? ibad : spiceGlow
                                                    )
                                                    TestMetaTag(
                                                        text: exp.requiresShaderPrewarm ? "Shader refresh" : "Instant",
                                                        tint: exp.requiresShaderPrewarm ? spiceGlow : ibad
                                                    )
                                                }
                                                Text(exp.summary)
                                                    .font(.caption)
                                                    .foregroundStyle(.secondary)
                                                    .fixedSize(horizontal: false, vertical: true)
                                            }
                                            Spacer(minLength: 8)
                                            Toggle("", isOn: Binding<Bool>(
                                                get: { s.settings.isExperimentActive(exp) },
                                                set: { s.setExperiment(exp, enabled: $0) }
                                            ))
                                            .toggleStyle(.switch)
                                            .labelsHidden()
                                        }
                                        .help(exp.flagTooltip)
                                    }
                                    if exp != eligible.last {
                                        Divider().opacity(0.25)
                                    }
                                }
                            }

                            if s.settings.anyExperimentActive {
                                HStack(spacing: 10) {
                                    Button {
                                        if let issue = s.settings.problem(root: root) { s.error = issue }
                                        else {
                                            s.startBenchmark()
                                            if s.running { navigate(to: .session) }
                                        }
                                    } label: {
                                        Label("Benchmark (FG Off)", systemImage: "stopwatch")
                                    }
                                    .buttonStyle(SecondaryCapsule())
                                    .disabled(memBlocked || gated)
                                    Text("Play normally or run a benchmark — afterward, submit a text-only log to GitHub so winning tests can become defaults.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                    }
                }

                if s.showsMetalWatchPostSessionBanner, let report = s.readyBenchmarkReport {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 8) {
                                Label(
                                    report.frameGenMode.isEnabled ? "Session ready for MetalWatch" : "Benchmark ready for MetalWatch",
                                    systemImage: report.frameGenMode.isEnabled ? "speedometer" : "stopwatch"
                                )
                                .font(.headline)
                                .foregroundStyle(spiceGlow)
                                Spacer()
                                TelemetryChip(
                                    text: report.frameGenMode.shortBadge,
                                    tint: report.frameGenMode.isEnabled ? spiceGlow : ibad
                                )
                                TelemetryChip(
                                    text: report.warmCache ? "WARM CACHE" : "COLD CACHE",
                                    icon: report.warmCache ? "checkmark.circle.fill" : "exclamationmark.triangle.fill",
                                    tint: report.warmCache ? ibad : spiceGlow
                                )
                                Button("Dismiss") { s.dismissBenchmarkBanner() }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.secondary)
                                    .font(.caption)
                            }
                            HStack(spacing: 8) {
                                TelemetryChip(
                                    text: String(format: "%.2f med / %.2f avg native FPS", report.fpsMedian, report.fpsMean),
                                    tint: ibad
                                )
                                TelemetryChip(text: BenchmarkReport.formatDuration(report.sessionDurationSeconds), icon: "clock")
                                if report.telemetry.peakProcessTreeBytes > 0 {
                                    let gb = Double(report.telemetry.peakProcessTreeBytes) / 1_073_741_824.0
                                    TelemetryChip(text: String(format: "Peak RAM %.2f GB", gb), icon: "memorychip")
                                }
                                TelemetryChip(
                                    text: "Thermal \(TelemetrySnapshot.thermalLabel(report.telemetry.peakThermalLevel))",
                                    icon: "thermometer.medium"
                                )
                                TelemetryChip(
                                    text: "GPU errors: \(report.gpuErrorsMax)",
                                    tint: report.gpuErrorsMax == 0 ? ibad : .red
                                )
                            }
                            if report.hasActiveExperiments {
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 8) {
                                        if let mp = report.meshPull {
                                            TelemetryChip(text: mp.compactBadge, icon: "cpu", tint: ibad)
                                        }
                                        if let rv = report.rectVertex {
                                            TelemetryChip(text: rv.compactBadge, tint: ibad)
                                        }
                                        if report.noBoundsComputeActive {
                                            TelemetryChip(text: "Bounds: Gfx only", tint: ibad)
                                        }
                                        if let nf = report.noFenceShaders {
                                            TelemetryChip(text: nf > 0 ? "NoFence (\(nf))" : "NoFence", tint: ibad)
                                        }
                                        if let rt = report.rtLaneMode {
                                            TelemetryChip(text: rt == "2" ? "RT Lane (wide)" : "RT Lane", tint: ibad)
                                        }
                                        ForEach(report.activeExperimentTags.filter {
                                            !$0.hasPrefix("mesh-pull")
                                                && $0 != "rect-vertex"
                                                && $0 != "bounds-gfx"
                                                && $0 != "nofence"
                                                && $0 != "rt-lane"
                                        }, id: \.self) { tag in
                                            TelemetryChip(text: tag, tint: ibad)
                                        }
                                    }
                                }
                            }
                            Text(
                                report.frameGenMode.isEnabled
                                    ? "Frame Generation was on — your rendered-only native FPS is pre-filled under MetalWatch’s FG-ON option (text only, zero game files). Want a pure FG-Off score? Use Benchmark (FG Off) above."
                                    : "Text-only native FPS report (zero game files or screenshots) — opens MetalWatch on GitHub pre-filled for this Mac."
                            )
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: 10) {
                                if report.hasActiveExperiments, let expURL = report.experimentIssueURL() {
                                    Button {
                                        NSWorkspace.shared.open(expURL)
                                    } label: {
                                        Label("Report Test Results ↗", systemImage: "ladybug")
                                    }
                                    .buttonStyle(Primary())
                                    if let url = report.submitURL() {
                                        Button {
                                            s.markMetalWatchSubmitted(for: report)
                                            NSWorkspace.shared.open(url)
                                        } label: {
                                            Label("Submit to MetalWatch ↗", systemImage: "arrow.up.right.square")
                                        }
                                        .buttonStyle(SecondaryCapsule())
                                    }
                                } else if let url = report.submitURL() {
                                    Button {
                                        s.markMetalWatchSubmitted(for: report)
                                        NSWorkspace.shared.open(url)
                                    } label: {
                                        Label("Submit to MetalWatch ↗", systemImage: "arrow.up.right.square")
                                    }
                                    .buttonStyle(Primary())
                                }
                                Button(copiedReport ? "Copied" : "Copy Report") {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString(report.markdown, forType: .string)
                                    copiedReport = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedReport = false }
                                }
                                .buttonStyle(SecondaryCapsule())
                                Button("Save .txt…") {
                                    saveReportText(report.markdown)
                                }
                                .buttonStyle(SecondaryCapsule())
                                Spacer()
                                Button("Full details") { navigate(to: .session) }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.secondary)
                                    .font(.caption)
                            }
                        }
                    }
                }

                if let cfg = s.effectiveConfig {
                    let fixPlan = s.preflightFixPlan
                    let notes = cfg.preflightNotes(fixableKeys: Set(fixPlan.keys))
                    if !notes.isEmpty {
                        let notesTitle = cfg.hasPreflightConflict
                            ? "Settings issue detected"
                            : (!fixPlan.isEmpty ? "Settings adjusted for your Mac" : "Adjusted automatically for your Mac")
                        Panel {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack(spacing: 8) {
                                    Label(notesTitle, systemImage: "exclamationmark.triangle.fill")
                                        .font(.headline).foregroundStyle(spiceGlow)
                                    Spacer()
                                    if !fixPlan.isEmpty {
                                        Button("Fix settings") {
                                            s.fixPreflightSettings()
                                        }
                                        .buttonStyle(.borderedProminent)
                                        .controlSize(.small)
                                        .help("Reset \(fixPlan.keys.joined(separator: ", ")) to safe defaults")
                                    }
                                }
                                ForEach(notes) { note in
                                    Text("• \(note.text)")
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                                if !fixPlan.isEmpty {
                                    let n = fixPlan.keys.count
                                    Text("Resets \(n) conflicting \(n == 1 ? "setting" : "settings") to safe defaults.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                if !cfg.technicalPreflightLines.isEmpty {
                                    DisclosureGroup("Technical details", isExpanded: $showPreflightTechnicalDetails) {
                                        VStack(alignment: .leading, spacing: 4) {
                                            ForEach(Array(cfg.technicalPreflightLines.enumerated()), id: \.offset) { _, line in
                                                Text(line)
                                                    .font(.system(.caption, design: .monospaced))
                                                    .foregroundStyle(.secondary)
                                                    .textSelection(.enabled)
                                                    .fixedSize(horizontal: false, vertical: true)
                                            }
                                        }
                                        .padding(.top, 4)
                                    }
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
                if let cfg = s.effectiveConfig,
                   MemoryFitCard.hasAlert(config: cfg, memoryWarning: s.activeMemoryWarning) {
                    MemoryFitCard(
                        config: cfg,
                        lastPeakRAMGB: s.lastSessionPeakRAMGB,
                        memorySnapshot: s.memorySnapshot,
                        memoryWarning: s.activeMemoryWarning,
                        isMemoryHardBlocked: s.isMemoryHardBlocked,
                        compact: true,
                        alertsOnly: true,
                        onSwitchProfile: switchPreset,
                        onOpenAdvanced: { navigate(to: .advanced) }
                    )
                }
                PresetStrip(s: s, compact: true, onSelectCustom: openGraphicsCustom, onMoreGraphics: openGraphicsDisplay)
                if s.showsMetalWatchCallout {
                    Panel {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack {
                                Label("Help map your Mac on MetalWatch", systemImage: "chart.bar.doc.horizontal")
                                    .font(.headline)
                                    .foregroundStyle(spiceGlow)
                                Spacer()
                                Button("Dismiss") { s.dismissMetalWatchCallout() }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(.secondary)
                                    .font(.caption)
                            }
                            Text("Play normally (at least ~30s in-world) or run a pure FG-Off benchmark — Hayt captures rendered-only native FPS, peak RAM, and thermals so you can submit a text-only report to MetalWatch in 2 clicks.")
                                .font(.callout)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: 10) {
                                Button {
                                    if let issue = s.settings.problem(root: root) { s.error = issue }
                                    else {
                                        s.startBenchmark()
                                        if s.running { navigate(to: .session) }
                                    }
                                } label: {
                                    Label("Benchmark (FG Off)", systemImage: "stopwatch")
                                }
                                .buttonStyle(SecondaryCapsule())
                                .disabled(memBlocked || gated)
                                Button {
                                    NSWorkspace.shared.open(BenchmarkReport.trackerHomeURL)
                                } label: {
                                    Label("Open MetalWatch ↗", systemImage: "arrow.up.right.square")
                                }
                                .buttonStyle(SecondaryCapsule())
                            }
                        }
                    }
                }
                HStack(spacing: 12) {
                    Text("Changes save automatically for your next start.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if s.settings.keepLog {
                        Button("Diagnostic logs on") { navigate(to: .troubleshoot) }
                            .buttonStyle(.link)
                            .font(.caption)
                            .foregroundStyle(spiceGlow)
                    }
                    Spacer()
                    if s.settings.values["HAYT_SETTINGS_MENU"] != "0" {
                        Label("Press F10 in game for quick settings", systemImage: "keyboard")
                            .font(.caption).foregroundStyle(spiceGlow)
                    }
                }
                }
            }
        }
        .animation(.easeInOut(duration: 0.25), value: s.needsSetup)
        .animation(.easeInOut(duration: 0.25), value: s.settingUp)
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
            SetupGuide(s: s) { navigate(to: .session) }
            OptionSection(s: s, title: "Active runtime", list: systemRuntimeOptions)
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
                if let pending = s.pendingSaveImport {
                    InlineBanner(
                        title: "Import saves?",
                        message: pending.preview,
                        icon: "square.and.arrow.down",
                        tint: spice
                    ) {
                        Button("Import") { s.confirmImportSaves() }
                            .buttonStyle(Primary())
                        Button("Cancel") { s.pendingSaveImport = nil }
                            .buttonStyle(SecondaryCapsule())
                    }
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
            heading("Storage & cleanup")
            StorageCleanupPanel(s: s)
        }
    }

struct StorageCleanupPanel: View {
    @ObservedObject var s: Session
    @State private var confirmCleanBuild = false
    @State private var confirmRemoveWine = false

    var body: some View {
        Panel {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Build intermediates & optional runtimes").bold()
                    if s.cleaningStorage {
                        Text("Cleaning up files…").foregroundStyle(.secondary)
                    } else if s.scanningStorage && s.storageCleanup == nil {
                        Text("Scanning storage…").foregroundStyle(.secondary)
                    } else if let report = s.storageCleanup {
                        let wineBuildText = Settings.formatByteCount(report.wine_build_bytes)
                        let cargoBuildText = Settings.formatByteCount(report.cargo_build_bytes)
                        Text("Reclaimable build files: \(Settings.formatByteCount(report.build_bytes)) (Wine/FEX: \(wineBuildText) · Rust: \(cargoBuildText))")
                            .foregroundStyle(.secondary)
                        if s.mastReady && s.arm64Installed && report.wine_runtime_bytes > 0 {
                            Text("Optional ARM64 Wine toolchain & runtime: \(Settings.formatByteCount(report.wine_runtime_bytes)) (safe to remove while using Mast)")
                                .font(.callout)
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        Text("Scan to see reclaimable one-time build files.")
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
                Button("Refresh") { s.refreshStorageCleanup() }
                    .disabled(s.scanningStorage || s.cleaningStorage || s.running)
            }

            HStack(spacing: 10) {
                Button("Clean up build files…") {
                    confirmRemoveWine = false
                    confirmCleanBuild = true
                }
                .disabled((s.storageCleanup?.build_bytes ?? 0) == 0 || s.running || s.cleaningStorage)

                if s.mastReady && s.arm64Installed && (s.storageCleanup?.wine_runtime_bytes ?? 0) > 0 {
                    Button("Remove optional ARM64 Wine…") {
                        confirmCleanBuild = false
                        confirmRemoveWine = true
                    }
                    .disabled(s.running || s.cleaningStorage)
                }
            }

            if confirmCleanBuild, let report = s.storageCleanup {
                InlineBanner(
                    title: "Clean up \(Settings.formatByteCount(report.build_bytes)) of build files?",
                    message: "Removes one-time Wine/FEX build directories, downloaded archives, and Rust compiler intermediates. Installed runtimes, Hayt binaries, saves, and shader caches are untouched.",
                    icon: "trash",
                    tint: spice
                ) {
                    Button("Clean up") {
                        confirmCleanBuild = false
                        s.cleanStorage(includeWineRuntime: false)
                    }
                    .buttonStyle(Primary())
                    Button("Cancel") { confirmCleanBuild = false }
                        .buttonStyle(SecondaryCapsule())
                }
            }

            if confirmRemoveWine, let report = s.storageCleanup {
                let total = report.build_bytes + report.wine_runtime_bytes
                InlineBanner(
                    title: "Remove optional ARM64 Wine (\(Settings.formatByteCount(total)))?",
                    message: "Also removes target/wine-arm64, llvm-mingw, arm64ec-pc-windows-msvc, and the cached ARM64EC SDK/loader. Mast Framework stays active, and your saves and Wine prefixes stay untouched.",
                    icon: "trash",
                    tint: spice
                ) {
                    Button("Remove") {
                        confirmRemoveWine = false
                        s.cleanStorage(includeWineRuntime: true)
                    }
                    .buttonStyle(Primary())
                    Button("Cancel") { confirmRemoveWine = false }
                        .buttonStyle(SecondaryCapsule())
                }
            }

            if let notice = s.storageNotice {
                HStack {
                    Text(notice).font(.callout)
                    Spacer()
                    Button("OK") { s.storageNotice = nil }.buttonStyle(.link)
                }
                .padding(10)
                .background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
            }

            Text("Cleanup never touches your game files, Saves folder, shader caches, or Mast Framework.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .task {
            if s.storageCleanup == nil {
                s.refreshStorageCleanup()
            }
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
                        if s.snapArmed {
                            if let snapMsg = s.lastSnapStatus {
                                TelemetryChip(text: snapMsg, icon: "camera.viewfinder", tint: ibad)
                            }
                            Button {
                                s.triggerSnapNow()
                            } label: {
                                Label("Capture Glitch (6f)", systemImage: "camera.shutter.button")
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }
                }
            }
            if s.showsPostExitTriageCard, let diag = s.lastDiagnosis {
                PostExitTriageCard(s: s, report: diag) {
                    navigate(to: .troubleshoot)
                }
            }
            if s.showsPostExitSnapCard, let diag = s.lastDiagnosis, let snap = diag.snap_summary {
                PostExitSnapCard(s: s, snap: snap) {
                    navigate(to: .troubleshoot)
                }
            }
            if !s.running, !s.settingUp, let result = s.benchmarkReport {
                switch result {
                case .ready(let report):
                    Panel {
                        HStack(spacing: 8) {
                            Label(
                                report.frameGenMode.isEnabled
                                    ? "Session Report (Text Only · Rendered-Only Native FPS)"
                                    : "Benchmark Report (Text Only · FG Off)",
                                systemImage: report.frameGenMode.isEnabled ? "speedometer" : "stopwatch"
                            )
                            .font(.headline)
                            .foregroundStyle(spiceGlow)
                            Spacer()
                            TelemetryChip(
                                text: report.frameGenMode.shortBadge,
                                tint: report.frameGenMode.isEnabled ? spiceGlow : ibad
                            )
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
                            if let url = report.submitURL() {
                                Button {
                                    s.markMetalWatchSubmitted(for: report)
                                    NSWorkspace.shared.open(url)
                                } label: {
                                    Label("Submit to MetalWatch ↗", systemImage: "arrow.up.right.square")
                                }.buttonStyle(.borderedProminent)
                            }
                            Button(copiedReport ? "Copied" : "Copy Text Report") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(report.markdown, forType: .string)
                                copiedReport = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedReport = false }
                            }.buttonStyle(.bordered)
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
                case .insufficientData(let count):
                    Panel {
                        Label("Not enough gameplay windows for a MetalWatch report", systemImage: "info.circle")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(spiceGlow)
                        Text("Captured \(count) gameplay 5s window\(count == 1 ? "" : "s"). Play in-world for at least ~30 seconds (normal play or Benchmark FG Off) to generate a text-only MetalWatch report.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            if s.running && !s.settingUp && s.launchPhase.isPreparing {
                Panel {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 10) {
                            ProgressView()
                                .controlSize(.small)
                                .tint(spiceGlow)
                            Text(s.launchPhase.title)
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(.white)
                            if let badge = s.launchPhase.badgeText {
                                Text(badge)
                                    .font(.caption.monospacedDigit().weight(.semibold))
                                    .foregroundStyle(spiceGlow)
                            }
                            if !s.launchElapsedText.isEmpty {
                                Text("· \(s.launchElapsedText)")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Cancel") { s.cancelPreparingLaunch() }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                        if let frac = s.launchPhase.progressFraction {
                            ProgressView(value: frac)
                                .progressViewStyle(.linear)
                                .tint(spice)
                        } else {
                            ProgressView()
                                .progressViewStyle(.linear)
                                .tint(spice)
                        }
                        Text(s.launchPhase.detail)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            Panel {
                HStack {
                    Text(s.status).font(.title3.bold())
                    Spacer()
                    Button("Troubleshoot") { navigate(to: .troubleshoot) }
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
        let displayFixes = advancedDisplayFixes.filter { $0.id != "HAYT_APP" || s.activeTranslator != "mast" }
        return Group {
            Text("Proven stability, visual, and GPU optimizations are enabled automatically for your Mac. Only change the switches below if you are troubleshooting, opting into an experimental feature, or overriding an automatic memory policy.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Panel {
                Toggle(isOn: $s.settings.allowOverMemoryLaunch) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 7) {
                            Text("Allow launches over memory limit")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.white)
                            TelemetryChip(text: "Unsafe", icon: "exclamationmark.triangle.fill", tint: coralAlert)
                        }
                        Text("Unlocks Play for configurations estimated to exceed your Mac’s GPU memory limit. Expect heavy swap, GPU errors, or crashes; intended for testing only.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .toggleStyle(.switch)
            }
            OptionSection(s: s, title: "Display & compatibility", list: displayFixes)
            OptionSection(s: s, title: "Memory & power overrides", list: advancedMemoryOptions)
            OptionSection(s: s, title: "Optional & experimental switches", list: advancedExperimental)
            OptionSection(s: s, title: "Diagnostics", list: advancedDiagnostics)
            if s.settings.hardwareRays {
                Text("Hardware rays controls the replacement pack and tracing settings. Conflicting switches are dimmed.").foregroundStyle(ibad)
            }
            Panel {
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
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            Label("Raw overrides", systemImage: "terminal")
                                .font(.headline)
                                .foregroundStyle(.white)
                            if !s.settings.extra.isEmpty {
                                TelemetryChip(text: "\(s.settings.extra.count) active", tint: spiceGlow)
                            }
                        }
                        Text("Add or edit raw HAYT_* environment switches for debugging and testing.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

private struct MemoryCrashBanner: View {
    let estimate: EffectiveConfig.MemoryEstimate
    let snapshot: HostMemorySnapshot
    let warning: MemoryHeadroomWarning?
    let isHardBlocked: Bool
    let onSwitchProfile: (String) -> Void
    let onOpenAdvanced: () -> Void

    var body: some View {
        let isCritical = estimate.isExceeds || warning?.severity == .critical
        let tint: Color = isCritical ? coralAlert : spice
        let headline: String = {
            if isHardBlocked {
                return String(
                    format: "Play disabled — estimated memory exceeds your %.1f GB GPU limit by +%.1f GB and is likely to crash.",
                    estimate.effectiveBudgetGB, max(0.1, estimate.overflowGB)
                )
            }
            if estimate.isExceeds {
                return String(
                    format: "Likely to crash on this Mac: estimated memory exceeds your %.1f GB GPU limit by +%.1f GB.",
                    estimate.effectiveBudgetGB, max(0.1, estimate.overflowGB)
                )
            }
            if estimate.isRisky {
                return String(
                    format: "May stutter heavily or crash at peak: reaches +%.1f GB over your %.1f GB GPU limit.",
                    max(0.1, estimate.overflowGB), estimate.effectiveBudgetGB
                )
            }
            if snapshot.physicalBytes > 0 && snapshot.usedBytes > 0 {
                return String(
                    format: "Likely to crash: open apps leave ~%.1f GB free for a ~%.1f–%.1f GB configuration.",
                    snapshot.availableGB, estimate.lowGB, estimate.highGB
                )
            }
            return "Likely to crash: macOS reports critical memory pressure right now."
        }()

        HStack(spacing: 10) {
            Image(systemName: isCritical ? "exclamationmark.octagon.fill" : "exclamationmark.triangle.fill")
                .font(.callout)
                .foregroundStyle(tint)
            Text(headline)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.white.opacity(0.95))
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if isHardBlocked {
                Button("Unlock in Advanced…") {
                    onOpenAdvanced()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .foregroundStyle(.white.opacity(0.84))
                .fixedSize()
            }
            if let fallbackID = warning?.fallbackProfileID,
               let fallbackTitle = warning?.fallbackButtonTitle {
                Button(fallbackTitle) {
                    onSwitchProfile(fallbackID)
                }
                .buttonStyle(.borderedProminent)
                .tint(tint)
                .controlSize(.small)
                .fixedSize()
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 9)
        .background(tint.opacity(0.16))
        .overlay(alignment: .top) {
            Rectangle().fill(tint.opacity(0.42)).frame(height: 1)
        }
    }
}

/// Flat, borderless metadata label for Speed Boost Test rows so tags never look like clickable capsule buttons.
private struct TestMetaTag: View {
    let text: String
    let tint: Color

    var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium))
            .foregroundStyle(tint.opacity(0.92))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.11), in: RoundedRectangle(cornerRadius: 4))
            .allowsHitTesting(false)
    }
}
