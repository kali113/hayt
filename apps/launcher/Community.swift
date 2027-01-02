import SwiftUI
import UniformTypeIdentifiers

// The Configs page: locally saved presets and portable JSON graphics configs.
// The persistence and JSON models live in CommunityModel.swift.

@MainActor
final class CommunityStore: ObservableObject {
    @Published var saved: [SavedConfig] = []
    @Published var message: String?
    private let local = SavedConfigs()

    init() { saved = local.items }

    func save(_ config: SavedConfig) {
        local.add(config)
        saved = local.items
    }

    func update(_ config: SavedConfig) {
        local.update(config)
        saved = local.items
    }

    func remove(_ config: SavedConfig) {
        local.remove(config.id)
        saved = local.items
    }
}

struct CommunityPresets: View {
    @ObservedObject var s: Session
    @StateObject private var store = CommunityStore()
    @ViewState private var copiedID: String?
    @ViewState private var undoSettings: Settings?
    @ViewState private var renaming: SavedConfig?
    @ViewState private var newName = ""
    @ViewState private var saveName = ""
    @ViewState private var importText = ""

    private var hw: CommunityConfig.Hardware { MacHardware.hardware }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Panel {
                VStack(alignment: .leading, spacing: 6) {
                    Text(MacHardware.chip.isEmpty ? "Unknown Mac" : MacHardware.chip).font(.headline)
                    Text("\(MacHardware.ramGB) GB · macOS \(MacHardware.macOS) · Apple GPU family \(hw.family.map(String.init) ?? "unknown")")
                        .foregroundStyle(.secondary)
                    Text("Hayt’s built-in Auto presets on Play and Graphics already tune settings for your Mac’s chip, RAM, and cooling. Use Configs to save your own named presets locally (stored in Hayt’s macOS preferences) or export and import portable JSON graphics configurations.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 2)
                }
            }
            if let message = store.message {
                HStack(spacing: 12) {
                    Text(message)
                    Spacer()
                    if let previous = undoSettings, !s.running {
                        Button("Undo") {
                            s.settings = previous
                            undoSettings = nil
                            store.message = "Previous launch options restored."
                        }.buttonStyle(LauncherLink(.accent))
                    }
                    Button("OK") {
                        store.message = nil
                        undoSettings = nil
                    }.buttonStyle(LauncherLink(.accent))
                }.padding(12).background(spice.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }
            mine
        }
    }

    // MARK: Built-in presets

    private struct BuiltinPresetEntry: Identifiable {
        let id: String
        let title: String
        let subtitle: String
        let resolution: String
        let lighting: String
        let isRT: Bool
        let minRAMGB: Int?
    }

    private struct BuiltinPresetGroup: Identifiable {
        let id: String
        let title: String
        let items: [BuiltinPresetEntry]
    }

    private static let builtinPresetGroups: [BuiltinPresetGroup] = [
        BuiltinPresetGroup(
            id: "perf",
            title: "Performance & Lightweight",
            items: [
                .init(id: "default", title: "Auto", subtitle: "Tuned automatically for your Mac’s chip, RAM, and cooling.", resolution: "Mac-tuned", lighting: "", isRT: false, minRAMGB: nil),
                .init(id: "16gb-safe", title: "16 GB Safe", subtitle: "Lowest memory footprint for 16 GB Macs.", resolution: "720p / 1080p", lighting: "No RT", isRT: false, minRAMGB: nil),
                .init(id: "max-fps-720p", title: "Max FPS 720p", subtitle: "Highest frame rates for lightweight and fanless Macs.", resolution: "720p", lighting: "No RT", isRT: false, minRAMGB: nil),
                .init(id: "max-fps-1080p", title: "Max FPS 1080p", subtitle: "High frame rates at 1080p with stand-in lighting.", resolution: "1080p", lighting: "No RT", isRT: false, minRAMGB: nil),
                .init(id: "performance-1080p-rt", title: "Performance 1080p RT", subtitle: "Lower world density and render scale while keeping hardware RT.", resolution: "1080p", lighting: "HW RT", isRT: true, minRAMGB: nil),
            ]
        ),
        BuiltinPresetGroup(
            id: "balanced",
            title: "Balanced & Ray Tracing",
            items: [
                .init(id: "series-s-1080p-rt", title: "Balanced RT", subtitle: "Series S 1080p with hardware ray tracing.", resolution: "1080p", lighting: "HW RT", isRT: true, minRAMGB: nil),
                .init(id: "seriesx-1440p-rt", title: "1440p RT", subtitle: "Validated Series X 1440p with hardware ray tracing.", resolution: "1440p", lighting: "HW RT", isRT: true, minRAMGB: 24),
                .init(id: "seriesx-1440p-high-rt", title: "1440p High RT", subtitle: "High reflections, GI, RT directional shadows, and 1024×512 water.", resolution: "1440p", lighting: "High RT", isRT: true, minRAMGB: 24),
            ]
        ),
        BuiltinPresetGroup(
            id: "high",
            title: "High & 4K Fidelity",
            items: [
                .init(id: "seriesx-1440p-pro-rt", title: "Pro Quality", subtitle: "Raised title tiers and full-resolution RT reflections.", resolution: "1440p", lighting: "Pro RT", isRT: true, minRAMGB: 32),
                .init(id: "seriesx-4k-rt", title: "4K RT", subtitle: "Native 4K Series X output with hardware ray tracing.", resolution: "4K", lighting: "HW RT", isRT: true, minRAMGB: 32),
                .init(id: "seriesx-4k-pro-rt", title: "4K Pro RT", subtitle: "Native 4K output with Pro title tiers and full-res RT reflections.", resolution: "4K", lighting: "Pro RT", isRT: true, minRAMGB: 32),
            ]
        ),
    ]

    private var builtinPresetsSection: some View {
        let hostRamGB = s.effectiveConfig?.host.ram_gb ?? MacHardware.ramGB
        let activeProfile = s.settings.selectedProfile
        return Panel {
            HStack(spacing: 8) {
                Text("Built-in Presets").font(.headline)
                Spacer()
                Text("One-click profiles for every tier")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            ForEach(Self.builtinPresetGroups) { group in
                VStack(alignment: .leading, spacing: 6) {
                    Text(group.title.uppercased())
                        .font(.system(size: 10.5, weight: .bold))
                        .tracking(1.1)
                        .foregroundStyle(.secondary)
                        .padding(.top, 4)
                    ForEach(group.items) { item in
                        let isActive = activeProfile == item.id && s.settings.modifiedOptionIDs.isEmpty
                        let overRAM = item.minRAMGB.map { hostRamGB > 0 && hostRamGB < $0 } ?? false
                        HStack(spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text(item.title)
                                        .font(.subheadline.weight(.semibold))
                                    if !item.resolution.isEmpty {
                                        Text(item.resolution)
                                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                            .padding(.horizontal, 6).padding(.vertical, 2)
                                            .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 4))
                                    }
                                    if !item.lighting.isEmpty {
                                        Text(item.lighting)
                                            .font(.system(size: 10, weight: .medium))
                                            .foregroundStyle(item.isRT ? ibad : .secondary)
                                            .padding(.horizontal, 6).padding(.vertical, 2)
                                            .background((item.isRT ? ibad : Color.white).opacity(0.10), in: RoundedRectangle(cornerRadius: 4))
                                    }
                                    if let minRAM = item.minRAMGB, overRAM {
                                        Text("Needs \(minRAM)+ GB")
                                            .font(.system(size: 10, weight: .medium))
                                            .foregroundStyle(coralAlert)
                                            .padding(.horizontal, 6).padding(.vertical, 2)
                                            .background(coralAlert.opacity(0.12), in: RoundedRectangle(cornerRadius: 4))
                                    }
                                    if isActive {
                                        Text("Active")
                                            .font(.system(size: 10, weight: .medium))
                                            .foregroundStyle(spiceGlow)
                                            .padding(.horizontal, 6).padding(.vertical, 2)
                                            .background(spice.opacity(0.14), in: RoundedRectangle(cornerRadius: 4))
                                    }
                                }
                                Text(item.subtitle)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer(minLength: 8)
                            Button(isActive ? "Active" : "Apply") {
                                let previous = s.settings
                                s.selectPreset(item.id)
                                undoSettings = previous
                                store.message = "Applied preset “\(item.title)”."
                            }
                            .buttonStyle(SecondaryCapsule())
                            .disabled(s.running || isActive)
                        }
                        .padding(.vertical, 3)
                    }
                }
            }
        }
    }

    // MARK: Saved presets

    private var mine: some View {
        VStack(alignment: .leading, spacing: 16) {
            builtinPresetsSection
            ConfigFiles(s: s)
            Panel {
                Text("Save the current launch options").font(.headline)
                HStack {
                    TextField("Name, e.g. Quiet 720p for travel", text: $saveName).haytTextField()
                    Button("Save") {
                        store.save(SavedConfig(name: saveName.trimmingCharacters(in: .whitespaces), from: s.settings))
                        saveName = ""
                    }
                    .buttonStyle(ControlPrimary(accent: .spice))
                    .disabled(saveName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                Divider()
                Text("Or paste a line of switches").font(.headline)
                Text("Updates only the switches you paste and keeps your other settings intact. Accepts HAYT_* switches and prefixed switches from other launchers.")
                    .font(.caption).foregroundStyle(.secondary)
                TextField("RAYS='1' HAYT_OUTPUT='1920x1080' …", text: $importText, axis: .vertical)
                    .lineLimit(1...4)
                    .haytTextField(minHeight: 34)
                    .font(.system(.caption, design: .monospaced))
                let importEmpty = importText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                HStack(spacing: 8) {
                    Button("Merge into Current") { importSwitchLine(mergeNow: true) }
                        .buttonStyle(ControlPrimary(accent: .spice))
                        .disabled(importEmpty || s.running)
                    Button("Save as Preset") { importSwitchLine(mergeNow: false) }
                        .buttonStyle(ControlButton())
                        .disabled(importEmpty)
                }
            }
            if store.saved.isEmpty {
                Panel { Text("No saved presets yet.").foregroundStyle(.secondary) }
            }
            ForEach(store.saved) { savedCard($0) }
        }
    }

    private func importSwitchLine(mergeNow: Bool) {
        let parsed = SwitchLine.parseDetailed(importText)
        guard !parsed.switches.isEmpty else {
            undoSettings = nil
            if !parsed.skipped.isEmpty {
                store.message = "No matching Hayt switches found. Skipped unrecognized: \(parsed.skippedSummary)."
            } else {
                store.message = "No switches found. Paste KEY='value' pairs such as RAYS='1'."
            }
            return
        }
        let name = "Imported " + Date().formatted(date: .abbreviated, time: .shortened)
        var notes: [String] = []
        if !parsed.remapped.isEmpty {
            let n = parsed.remapped.count
            notes.append("remapped \(n) \(n == 1 ? "switch" : "switches") to HAYT_*")
        }
        if !parsed.skipped.isEmpty {
            notes.append("skipped unrecognized: \(parsed.skippedSummary)")
        }
        let suffix = notes.isEmpty ? "" : " (\(notes.joined(separator: "; ")))"
        if mergeNow {
            let previous = s.settings
            let (merged, appliedCount) = ConfigMapping.merge(parsed.switches, into: previous)
            guard appliedCount > 0 else {
                undoSettings = nil
                store.message = "None of the pasted switches can be merged (paths and controller settings stay local)\(suffix)."
                return
            }
            let backupLabel = "Before Merged " + Date().formatted(date: .abbreviated, time: .shortened)
            store.save(SavedConfig(name: backupLabel, from: previous, backup: true))
            s.settings = merged
            undoSettings = previous
            store.message = "Merged \(appliedCount) \(appliedCount == 1 ? "switch" : "switches") into your current settings\(suffix). Your previous settings were backed up below."
        } else {
            undoSettings = nil
            let shareableSwitches = parsed.switches.filter { ConfigMapping.shareable($0.key) || $0.key == "HAYT_RAYS" }
            guard !shareableSwitches.isEmpty else {
                store.message = "Only local-only switches (such as HAYT_MODS) were found — use Merge into Current to apply them directly\(suffix)."
                return
            }
            let preset = SavedConfig(name: name, switches: shareableSwitches)
            store.save(preset)
            store.message = "Saved \(shareableSwitches.count) \(shareableSwitches.count == 1 ? "switch" : "switches") as a preset\(suffix)."
        }
        importText = ""
    }

    private func savedCard(_ c: SavedConfig) -> some View {
        let line = SwitchLine.format(c.switches)
        return Panel {
            HStack(spacing: 8) {
                Text(c.name).font(.title3.bold())
                if c.backup { pill("Backup", color: .orange) }
                Spacer()
                Text(c.created.formatted(date: .abbreviated, time: .shortened)).foregroundStyle(.secondary)
            }
            lineBox(line.isEmpty ? "Launcher defaults" : line)
            HStack(spacing: 10) {
                Button("Apply") {
                    renaming = nil
                    let previous = s.settings
                    store.save(SavedConfig(name: "Before \(c.name)", from: previous, backup: true))
                    s.settings = c.apply(to: previous)
                    undoSettings = previous
                    store.message = "Applied “\(c.name)”. Your previous settings were backed up below."
                }
                .buttonStyle(ControlPrimary(accent: .spice))
                .disabled(s.running)
                copyButton(id: c.id.uuidString, text: line).disabled(line.isEmpty)
                Spacer()
                Menu {
                    Button("Rename…") {
                        newName = c.name
                        renaming = c
                    }
                    Button("Delete", role: .destructive) { store.remove(c) }
                } label: { Image(systemName: "ellipsis.circle") }
                    .menuStyle(.borderlessButton).fixedSize()
            }
            if renaming?.id == c.id {
                HStack(spacing: 8) {
                    TextField("Preset name", text: $newName)
                        .haytTextField()
                    Button("Save") {
                        let trimmed = newName.trimmingCharacters(in: .whitespaces)
                        if !trimmed.isEmpty {
                            var updated = c
                            updated.name = trimmed
                            updated.backup = false
                            store.update(updated)
                        }
                        renaming = nil
                    }
                    .buttonStyle(Primary())
                    .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                    Button("Cancel") { renaming = nil }
                        .buttonStyle(SecondaryCapsule())
                }
                .padding(12)
                .background(obsidian.opacity(0.75), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(spice.opacity(0.32), lineWidth: 1))
            }
        }
    }

    // MARK: Pieces

    private func lineBox(_ text: String) -> some View {
        Text(text)
            .font(.system(.caption, design: .monospaced))
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(obsidian.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
    }

    private func copyButton(id: String, text: String) -> some View {
        Button(copiedID == id ? "Copied" : "Copy line") {
            copy(text)
            copiedID = id
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { if copiedID == id { copiedID = nil } }
        }
        .buttonStyle(ControlButton())
    }

    private func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    private func pill(_ text: String, color: Color) -> some View {
        Text(text).font(.caption.bold())
            .padding(.horizontal, 9).padding(.vertical, 4)
            .foregroundStyle(color)
            .background(color.opacity(0.15), in: Capsule())
            .overlay(Capsule().stroke(color.opacity(0.4)))
    }
}

// File imports never go through the community switch parser or restore a whole saved config.
private struct ConfigFiles: View {
    @ObservedObject var s: Session
    @ViewState private var pending: ConfigFile.Preview?
    @ViewState private var error: String?
    @ViewState private var exported = false

    var body: some View {
        Panel {
            Text(configText("Graphics configuration", "图形配置")).font(.headline)
            Text(configText("Share the current graphics options as JSON. Paths, controls, Wine and custom switches stay on this Mac.",
                            "通过 JSON 分享当前图形选项。路径、控制设置、Wine 和自定义开关仅保留在本机。"))
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button { exportFile() } label: {
                    Label(configText("Export Configuration…", "导出配置…"), systemImage: "square.and.arrow.up")
                }
                .buttonStyle(ControlButton())
                Button { importFile() } label: {
                    Label(configText("Import Configuration…", "导入配置…"), systemImage: "square.and.arrow.down")
                }
                .buttonStyle(ControlButton())
                .disabled(s.running)
                if exported {
                    Label(configText("Exported", "已导出"), systemImage: "checkmark").foregroundStyle(ibad)
                }
            }
            if let err = error {
                InlineBanner(
                    title: configText("Configuration error", "配置错误"),
                    message: err,
                    icon: "exclamationmark.triangle.fill",
                    tint: coralAlert
                ) {
                    Button(configText("OK", "好")) { error = nil }
                        .buttonStyle(SecondaryCapsule())
                }
            }
        }
        .sheet(item: $pending) { preview in
            VStack(alignment: .leading, spacing: 16) {
                Text(configText("Preview Changes", "预览更改")).font(.title2.bold())
                Text(configText("Only these graphics options will change. Cancel to keep your current settings.",
                                "仅更改以下图形选项。取消将保留当前设置。"))
                    .foregroundStyle(.secondary)
                if preview.changes.isEmpty {
                    Text(configText("No changes to apply.", "没有需要应用的更改。"))
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            ForEach(preview.changes) { option in
                                Divider()
                                Text(configText(option.name, Self.names[option.id] ?? option.name)).bold()
                                HStack {
                                    Text(label(option, s.settings)).foregroundStyle(.secondary)
                                    Image(systemName: "arrow.right").foregroundStyle(.secondary)
                                    Text(label(option, preview.settings)).foregroundStyle(spiceGlow)
                                }.fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }.frame(height: min(350, CGFloat(preview.changes.count) * 72))
                }
                HStack {
                    Spacer()
                    Button(configText("Cancel", "取消"), role: .cancel) { pending = nil }
                        .buttonStyle(SecondaryCapsule())
                        .keyboardShortcut(.cancelAction)
                    Button(configText("Apply Changes", "应用更改")) {
                        pending = nil
                        do { try s.apply(preview) } catch { self.error = error.localizedDescription }
                    }.buttonStyle(Primary()).disabled(s.running || preview.changes.isEmpty)
                }
            }.padding(24).frame(width: 500).background(basalt)
        }
    }

    private func exportFile() {
        exported = false
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = "Hayt.json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try ConfigFile.export(s.settings, to: url)
            exported = true
        } catch { self.error = error.localizedDescription }
    }

    private func importFile() {
        exported = false
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            pending = try ConfigFile.read(url).preview(s.settings, fsrInstalled: s.fsrInstalled, reducedGrid: s.fsrReducedGrid)
        } catch { self.error = error.localizedDescription }
    }

    private static let names = [
        "HAYT_CONSOLE": "主机型号", "HAYT_OUTPUT": "输出分辨率", "RAYS": "光照",
        "HAYT_UPSCALER_MODE": "渲染质量", "HAYT_FIDELITYFX_METALFX": "超分辨率",
        "HAYT_METALFX_FG": "帧生成", "HAYT_METALFX_FG_CLEAN": "运动修正", "HAYT_FPS_CAP": "帧率上限", "HAYT_METAL_ASPECT_16_9": "宽高比",
        "HAYT_METAL_PRESENT_FILTER": "缩放滤镜", "HAYT_METAL_RETINA": "视网膜分辨率",
        "HAYT_METAL_INIT_PROBE_RAYS": "反射噪点修复", "HAYT_WAIT_FOR_CULL": "场景闪烁修复",
        "HAYT_CROWD_DENSITY": "人群密度", "HAYT_TRAFFIC_DENSITY": "车流密度", "HAYT_DRAW_SCALE": "绘制距离",
        "HAYT_DEPTH_OF_FIELD": "景深", "HAYT_DARK_EDGES": "屏幕暗边", "HAYT_VIGNETTE": "暗角",
        "HAYT_HEAT_HAZE": "热浪", "HAYT_METAL_TEX_MIP_DROP": "跳过的纹理层级"
    ]

    private func label(_ option: Option, _ settings: Settings) -> String {
        guard let value = settings.values[option.id] else {
            let name = option.id == upscaler.id ? settings.upscalerDefault(fsrInstalled: s.fsrInstalled) : option.defaultLabel
            let defaults = ["Series S (default)": "Series S（默认）", "Automatic (default)": "自动（默认）", "Fit 16:9 (default)": "适应 16:9（默认）",
                            "Balanced (58%)": "均衡（58%）", "FSR 4 Lite (default)": "FSR 4 Lite（默认）",
                            "MetalFX temporal (default)": "MetalFX 时域（默认）", "Game default": "游戏默认", "Automatic": "自动"]
            return configText(name, defaults[name] ?? "默认")
        }
        let name = option.choices.first { $0.0 == value }?.1 ?? value
        if option.id == "HAYT_OUTPUT" {
            return configText(name, name.replacingOccurrences(of: "(16:10, fills a MacBook screen)", with: "（16:10，铺满 MacBook 屏幕）"))
        }
        return configText(name, ["FSR 4 Lite + pixel fix": "FSR 4 Lite + 像素修正", "FSR 4.1.1 full model": "FSR 4.1.1 完整模型",
                                 "FSR 4.1.1 full, exact math": "FSR 4.1.1 完整模型（精确）", "FSR 4.1.1 full, lossy": "FSR 4.1.1 完整模型（有损）",
                                 "FSR 4 Lite, reduced grid": "FSR 4 Lite（缩小网格）", "FSR 4.1.1 full, reduced grid": "FSR 4.1.1 完整模型（缩小网格）",
                                 "MetalFX temporal": "MetalFX 时域", "MetalFX spatial": "MetalFX 空域",
                                 "On": "开启", "Off": "关闭", "Quality": "质量", "No rays (fill)": "无光追（补光）",
                                 "Hardware rays": "硬件光追", "Compute rays": "计算光追", "Hybrid (experimental)": "混合（实验性）",
                                 "Series X (not tested)": "Series X（未经测试）", "Stretch to fill": "拉伸填满",
                                 "Nearest": "最近邻", "Linear": "线性", "Bilinear": "双线性", "Game": "游戏原生"][name] ?? name)
    }
}
