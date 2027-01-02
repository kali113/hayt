import Darwin
import Foundation

// Community configs: launch settings that players share, with the Mac they measured them on. The list lives on
// the community server (tools/community); the built-in sets below are shown when it cannot be reached.

// MARK: - Hardware

/// The Mac the launcher runs on, used to match community configs.
enum MacHardware {
    /// The full chip name macOS reports, e.g. "Apple M1 Max".
    static let chip: String = {
        // Process.waitUntilExit pumps the main run loop and can reenter this initializer from SwiftUI.
        let key = "machdep.cpu.brand_string"
        var size = 0
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, size > 0 else { return "" }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(key, &bytes, &size, nil, 0) == 0 else { return "" }
        return String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }()

    /// The chip name without the "Apple " prefix, e.g. "M1 Max".
    static var chipName: String { chip.replacingOccurrences(of: "Apple ", with: "") }

    /// Apple GPU family number: M1 = 7, M2 = 8, M3/M4 = 9, M5 and later = 10.
    static func family(of chip: String) -> Int? {
        guard let range = chip.range(of: #"M[0-9]+"#, options: .regularExpression),
              let n = Int(chip[range].dropFirst()) else { return nil }
        return n == 1 ? 7 : n == 2 ? 8 : n <= 4 ? 9 : 10
    }

    static var familyNumber: Int? { family(of: chipName) }

    /// Installed memory in whole gigabytes, matching what the Play page shows.
    static var ramGB: Int { Int(ProcessInfo.processInfo.physicalMemory >> 30) }

    static var macOS: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion)"
    }

    static var hardware: CommunityConfig.Hardware {
        .init(chip: chipName.isEmpty ? nil : chipName, family: familyNumber, ramGB: ramGB, macos: macOS)
    }
}

// MARK: - Config

struct CommunityConfig: Codable, Identifiable, Equatable {
    struct Hardware: Codable, Equatable {
        var chip: String?
        var family: Int?
        var ramGB: Int?
        var macos: String?
    }

    var id: String
    var name: String
    var author: String = ""
    var note: String = ""
    var hardware: Hardware
    var fps: Double?
    var switches: [String: String]
    var prefers: Int = 0
    var verified: Bool = false
    var createdAt: String = ""
    var preferred: Bool = false
    var mine: Bool = false

    var line: String { SwitchLine.format(switches) }
    var chipTag: String { hardware.chip ?? "All Macs" }
    var ramTag: String { hardware.ramGB.map { "\($0) GB" } ?? "Any RAM" }

    var created: Date? {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f.date(from: createdAt) ?? ISO8601DateFormatter().date(from: createdAt)
    }

    /// Shared in the last three days: the suggestions change often, so recent ones are marked.
    func isNew(now: Date = Date()) -> Bool {
        created.map { now.timeIntervalSince($0) < 3 * 86400 } ?? false
    }

    /// How well the config fits a Mac, the same order as the server's "match" sort.
    func matchScore(chip: String, family: Int?, ram: Int) -> Int {
        let chipScore: Int
        if let c = hardware.chip { chipScore = c == chip ? 8 : (hardware.family != nil && hardware.family == family ? 4 : 0) }
        else { chipScore = 2 }
        let ramScore = hardware.ramGB.map { $0 == ram ? 3 : 0 } ?? 1
        return chipScore + ramScore
    }

    /// Whether the config was measured on this kind of Mac: same GPU family (or any Mac) and same memory (or any).
    func fits(family: Int?, ram: Int) -> Bool {
        (hardware.family == nil || hardware.family == family) && (hardware.ramGB == nil || hardware.ramGB == ram)
    }

    private enum CodingKeys: String, CodingKey {
        case id, name, author, note, hardware, fps, switches, prefers, verified, createdAt, preferred, mine
    }

    init(id: String, name: String, author: String = "", note: String = "", hardware: Hardware, fps: Double? = nil,
         switches: [String: String], prefers: Int = 0, verified: Bool = false, createdAt: String = "") {
        self.id = id; self.name = name; self.author = author; self.note = note; self.hardware = hardware
        self.fps = fps; self.switches = switches; self.prefers = prefers; self.verified = verified; self.createdAt = createdAt
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        author = try c.decodeIfPresent(String.self, forKey: .author) ?? ""
        note = try c.decodeIfPresent(String.self, forKey: .note) ?? ""
        hardware = try c.decodeIfPresent(Hardware.self, forKey: .hardware) ?? Hardware()
        fps = try c.decodeIfPresent(Double.self, forKey: .fps)
        switches = try c.decode([String: String].self, forKey: .switches)
        prefers = try c.decodeIfPresent(Int.self, forKey: .prefers) ?? 0
        verified = try c.decodeIfPresent(Bool.self, forKey: .verified) ?? false
        createdAt = try c.decodeIfPresent(String.self, forKey: .createdAt) ?? ""
        preferred = try c.decodeIfPresent(Bool.self, forKey: .preferred) ?? false
        mine = try c.decodeIfPresent(Bool.self, forKey: .mine) ?? false
    }
}

// MARK: - The KEY='value' line

/// The one-line form players paste in front of a launch script, and paste back into the launcher.
enum SwitchLine {
    struct ParseResult: Equatable {
        var switches: [String: String]
        /// Original prefixed key mapped to the accepted Hayt key (e.g. `ALT_OUTPUT` -> `HAYT_OUTPUT`).
        var remapped: [String: String]
        /// Unique unrecognized `KEY=value` assignments ignored during import, in first-seen order.
        var skipped: [String]

        var skippedSummary: String {
            let shown = skipped.prefix(6).joined(separator: ", ")
            return skipped.count > 6 ? "\(shown) (+\(skipped.count - 6) more)" : shown
        }
    }

    private static let fallbackKnownKeys: Set<String> = [
        "HAYT_AGX_FAST_VALU", "HAYT_ALPHA_LIGHT", "HAYT_AMBIENT", "HAYT_AMBIENT_FLOOR", "HAYT_AMBIENT_REFLECT_FLOOR",
        "HAYT_AMBIENT_SETTLE", "HAYT_AMBIENT_SKY", "HAYT_APU_ASYNC", "HAYT_AUDIO_CUSHION_MS",
        "HAYT_AUDIO_DIAG", "HAYT_AUDIO_PRIORITY", "HAYT_AUDIO_STEADY", "HAYT_DIRECT_TEXTURES", "HAYT_DSP_ASYNC",
        "HAYT_DSTORAGE_BATCH", "HAYT_DSTORAGE_MEMCACHE", "HAYT_DSTORAGE_MEMCACHE_CHECK",
        "HAYT_DSTORAGE_MEMCACHE_MB", "HAYT_DSTORAGE_MEMCACHE_ZLIB", "HAYT_DSTORAGE_MEMCACHE_ZLIB_MB",
        "HAYT_DSTORAGE_ZLIB", "HAYT_FPS_CAP", "HAYT_FRAME_RATE", "HAYT_FSR4", "HAYT_FSR4_MODE",
        "HAYT_HDR_PAPER_WHITE", "HAYT_HDR_SHADOWS", "HAYT_LOW_LATENCY", "HAYT_METAL4_CMD",
        "HAYT_METALFX_FG_PROJECT", "HAYT_METALFX_FG_SETTLE", "HAYT_METALFX_FG_SPACING",
        "HAYT_METALFX_SHARPNESS", "HAYT_METAL_BOUNDS", "HAYT_METAL_BUDGET_GB", "HAYT_METAL_COLORSPACE",
        "HAYT_METAL_DIRECT_INDIRECT_COMPUTE", "HAYT_METAL_DISPLAY_SYNC", "HAYT_METAL_F16_RNE", "HAYT_METAL_FPS_OVERLAY",
        "HAYT_METAL_GOVERNOR", "HAYT_METAL_GOVERNOR_GB", "HAYT_METAL_HUD_SCALE",
        "HAYT_METAL_INIT_PROBE_RAYS", "HAYT_METAL_MESH_PULL", "HAYT_METAL_MESH_PULL_AB",
        "HAYT_METAL_MESH_PULL_AHEAD", "HAYT_METAL_MESH_PULL_MB", "HAYT_METAL_MESH_PULL_MORE",
        "HAYT_METAL_MTL4_COMPILER", "HAYT_METAL_NATIVE_LOD_BIAS", "HAYT_METAL_NO_APP_NAP", "HAYT_METAL_NULL_GUARD",
        "HAYT_METAL_PULL_LEAN", "HAYT_METAL_PULL_ONCE", "HAYT_METAL_PULL_ONE_ENC", "HAYT_METAL_RECT_VERTEX",
        "HAYT_METAL_SINGLE_CLAMP", "HAYT_METAL_STATS", "HAYT_METAL_TARGET_EVICT_ANY", "HAYT_MTL4_CLAMP_BARRIER",
        "HAYT_MTL4_FX", "HAYT_MTL4_RT_LANE", "HAYT_NATIVE_F16", "HAYT_NOFENCE", "HAYT_NO_HANG_WATCHDOG",
        "HAYT_PREWARM_PIPELINES", "HAYT_RAYS", "HAYT_RAY_SKIP", "HAYT_SERIES_S_POOLS",
        "HAYT_SHADOW_26", "HAYT_SPATIAL_QUEUE", "HAYT_WAIT_FOR_CULL", "HAYT_WIRE_OVERLAY",
    ]

    /// Registered `HAYT_*` keys known to this launcher build (never references `builtinConfigs` to avoid init cycles).
    static let knownKeys: Set<String> = {
        var keys = fallbackKnownKeys
        for option in allOptions {
            keys.insert(option.id)
        }
        if let url = Bundle.main.url(forResource: "switches", withExtension: "txt"),
           let text = try? String(contentsOf: url, encoding: .utf8) {
            for line in text.split(whereSeparator: \.isNewline) {
                let key = line.trimmingCharacters(in: .whitespaces)
                if !key.isEmpty { keys.insert(key) }
            }
        }
        return keys
    }()

    /// Common toolchain, OS, and runtime prefixes that must never be rewritten to `HAYT_*`.
    private static let blockedForeignPrefixes: Set<String> = [
        "APPLE", "AWS", "CARGO", "CC", "CF", "CG", "CI", "CLANG", "CMAKE", "CONDA",
        "CXX", "DEVELOPER", "DXVK", "DYLD", "GH", "GIT", "GITHUB", "HOMEBREW", "LC",
        "LD", "MACOS", "MALLOC", "MESA", "MTL", "NS", "OBJC", "PTHREAD", "PY", "PYTHON",
        "RUST", "SDK", "SHELL", "SSH", "SWIFT", "TERM", "TMP", "USER", "VK", "VKD3D",
        "WINE", "XDG",
    ]

    static func validKey(_ key: String) -> Bool {
        key == "RAYS" || key == "RAYS_PLUS" || key == "WINEMSYNC" || Settings.validCustomKey(key)
    }

    private static func isUpperEnvToken(_ key: String) -> Bool {
        guard let first = key.utf8.first, (65...90).contains(first) else { return false }
        return key.utf8.allSatisfy { (65...90).contains($0) || (48...57).contains($0) || $0 == 95 }
    }

    /// Maps an unrecognized prefixed key (e.g. `ALT_OUTPUT` or `MY_PORT_METAL_RETINA`) onto a known
    /// shareable Hayt switch. Returns `nil` for native keys, blocked toolchain prefixes, or unknown suffixes.
    static func remapKey(_ key: String, knownKeys: Set<String> = SwitchLine.knownKeys) -> String? {
        if validKey(key) || !isUpperEnvToken(key) { return nil }
        guard let firstSep = key.firstIndex(of: "_") else { return nil }
        let p1 = String(key[..<firstSep])
        let rest1 = String(key[key.index(after: firstSep)...])
        guard !p1.isEmpty, !rest1.isEmpty, !blockedForeignPrefixes.contains(p1) else { return nil }

        func accept(_ candidate: String) -> String? {
            if candidate == "HAYT_RAYS" || candidate == "RAYS" { return "RAYS" }
            guard validKey(candidate), knownKeys.contains(candidate), ConfigMapping.shareable(candidate) else {
                return nil
            }
            return candidate
        }

        if let match = accept("HAYT_" + rest1) { return match }

        // Support two-word foreign prefixes only when the remaining suffix is multi-word.
        if let secondSep = rest1.firstIndex(of: "_") {
            let p2 = String(rest1[..<secondSep])
            let rest2 = String(rest1[rest1.index(after: secondSep)...])
            if !p2.isEmpty, rest2.contains("_"), !blockedForeignPrefixes.contains(p2),
               let match = accept("HAYT_" + rest2) {
                return match
            }
        }
        return nil
    }

    /// Values the community server accepts: safe to paste into a shell without quoting problems.
    static func safeValue(_ value: String) -> Bool {
        value.count <= 64 && value.unicodeScalars.allSatisfy {
            CharacterSet.alphanumerics.contains($0) && $0.isASCII || "._%:,+-".unicodeScalars.contains($0)
        }
    }

    static func format(_ switches: [String: String]) -> String {
        switches.keys.sorted().map { "\($0)='\(switches[$0]!)'" }.joined(separator: " ")
    }

    /// Reads KEY='value', KEY="value" and KEY=value pairs separated by spaces or new lines, with or without
    /// `export`. Foreign-prefixed switches matching known shareable Hayt keys are remapped automatically;
    /// unrecognized assignments are returned in `skipped`, while non-assignment shell tokens are ignored.
    static func parseDetailed(_ text: String, knownKeys: Set<String> = SwitchLine.knownKeys) -> ParseResult {
        var result: [String: String] = [:]
        var remapped: [String: String] = [:]
        var skipped: [String] = []
        var skippedSeen: Set<String> = []
        var nativeKeys: Set<String> = []
        var i = text.startIndex
        func skipSpace() { while i < text.endIndex, text[i].isWhitespace || text[i] == ";" || text[i] == "\\" { i = text.index(after: i) } }
        while i < text.endIndex {
            skipSpace()
            guard i < text.endIndex else { break }
            var word = ""
            var key: String?
            var value = ""
            while i < text.endIndex, !text[i].isWhitespace, text[i] != ";" {
                let ch = text[i]
                if key == nil, ch == "=" {
                    key = word
                    i = text.index(after: i)
                    continue
                }
                if key != nil, ch == "'" || ch == "\"" {
                    let quote = ch
                    i = text.index(after: i)
                    while i < text.endIndex, text[i] != quote { value.append(text[i]); i = text.index(after: i) }
                    if i < text.endIndex { i = text.index(after: i) }
                    continue
                }
                if key == nil { word.append(ch) } else { value.append(ch) }
                i = text.index(after: i)
            }
            guard let key else { continue }
            if validKey(key) {
                result[key] = value
                nativeKeys.insert(key)
                remapped = remapped.filter { $0.value != key }
            } else if let mapped = remapKey(key, knownKeys: knownKeys) {
                if !nativeKeys.contains(mapped) {
                    result[mapped] = value
                    remapped[key] = mapped
                }
            } else if !key.isEmpty, skippedSeen.insert(key).inserted {
                skipped.append(key)
            }
        }
        return ParseResult(switches: result, remapped: remapped, skipped: skipped)
    }

    static func parse(_ text: String) -> [String: String] {
        parseDetailed(text).switches
    }
}

// MARK: - Mapping to the launcher's options

enum ConfigMapping {
    /// The player's own controls: a shared config neither carries nor changes them.
    static let personal: Set<String> = Set(inputOptions.map(\.id)).union(PadOptions.keys)
        .union(["HAYT_DUALSENSE_SWIPES", "HAYT_KEYS", "HAYT_MOUSE_PAD", "HAYT_STEER_RAMP"])

    /// Switches that describe one machine's install or session, or that the launcher adds by itself.
    static let machine: Set<String> = [
        "HAYT_TITLE_PROFILE", "HAYT_GAME_DIR", "HAYT_WINE_ARM64", "HAYT_ARM64_TRANSLATOR",
        "HAYT_METAL_HITCH_MS", "HAYT_GPU", "HAYT_MODS", "RAYS_PLUS", "HAYT_RAYS_PLUS", "BRIDGE_DIR", runtimeKey,
    ]

    /// The ARM64 Wine translator choice (CrossArch or FEX) depends on what this Mac has installed: kept on apply.
    static let runtimeKey = "HAYT_WINE_RUNTIME"

    static func shareable(_ key: String) -> Bool {
        !personal.contains(key) && !machine.contains(key) && validKeyForSharing(key)
    }

    private static func validKeyForSharing(_ key: String) -> Bool {
        SwitchLine.validKey(key) && key.range(of: #"_(DIR|PATH|FILE|ROOT|LOG|URL|EXE)$"#, options: .regularExpression) == nil
    }

    /// The switches of the current launch options that make sense on another Mac.
    static func switches(from settings: Settings) -> [String: String] {
        var out: [String: String] = [:]
        for (rawKey, value) in settings.environment {
            let key = rawKey == "HAYT_RAYS" ? "RAYS" : rawKey
            if shareable(key) && SwitchLine.safeValue(value) {
                out[key] = value
            }
        }
        return out
    }

    static func mergeable(_ key: String) -> Bool {
        shareable(key) || key == "HAYT_RAYS" || key == "HAYT_MODS"
    }

    private static func applyNormalized(_ switches: [String: String], to out: inout Settings) {
        var rest = switches
        if let haytRays = rest.removeValue(forKey: "HAYT_RAYS"), rest["RAYS"] == nil {
            rest["RAYS"] = haytRays
        }

        // The launcher runs FSR 4 through the temporal path: HAYT_FSR4 and its mode become one Upscaler choice.
        let fsr = rest.removeValue(forKey: "HAYT_FSR4")
        let mode = rest.removeValue(forKey: "HAYT_FSR4_MODE")
        let path = rest.removeValue(forKey: upscaler.id)
        let known = Set(upscaler.choices.map(\.0))
        if let fsr, fsr != "0" {
            if let mode {
                let choice = "fsr4-" + mode
                if choice == Settings.defaultFsrChoice && Settings.fsrDefaultOnChip {
                    out.values[upscaler.id] = nil
                } else if known.contains(choice) {
                    out.values[upscaler.id] = choice
                }
            } else {
                out.values[upscaler.id] = nil
            }
        } else if let path, known.contains(path), !path.hasPrefix("fsr4-") {
            out.values[upscaler.id] = path
        } else if fsr == "0" {
            out.values[upscaler.id] = "temporal"
        }

        if let quality = rest.removeValue(forKey: renderQuality.id) {
            out.values[renderQuality.id] = ["balanced", "58%"].contains(quality) ? nil : quality
        }

        let options = Set(allOptions.map(\.id))
        for (key, value) in rest {
            if options.contains(key) { out.values[key] = value } else { out.extra[key] = value }
        }
    }

    /// Settings with a config's switches in place of the current launch options. The game, its folder, the Wine
    /// runtime, local mod activation, and the player's controls stay as they are.
    static func apply(_ switches: [String: String], to current: Settings) -> Settings {
        var out = current
        out.values = current.values.filter { !shareable($0.key) }
        out.extra = current.extra.filter { !shareable($0.key) }
        let rest = switches.filter { shareable($0.key) || $0.key == "HAYT_RAYS" }
        applyNormalized(rest, to: &out)
        return out
    }

    /// Merges only the supplied switches into `current`, keeping all untouched settings intact.
    /// Accepts local `HAYT_MODS` in addition to shareable switches, while still leaving personal
    /// controls and machine paths unchanged.
    static func merge(_ switches: [String: String], into current: Settings) -> (settings: Settings, appliedCount: Int) {
        let filtered = switches.filter { mergeable($0.key) }
        guard !filtered.isEmpty else { return (current, 0) }
        var out = current
        applyNormalized(filtered, to: &out)
        return (out, filtered.count)
    }
}

// MARK: - Configs saved on this Mac

struct SavedConfig: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String
    var created = Date()
    var values: [String: String]
    var extra: [String: String]
    /// The copy kept before a community config was applied, so that it can be restored.
    var backup = false
    /// The community id once it was shared.
    var sharedID: String?

    init(name: String, from settings: Settings, backup: Bool = false) {
        self.name = name
        values = settings.values
        extra = settings.extra
        self.backup = backup
    }

    init(name: String, switches: [String: String]) {
        let applied = ConfigMapping.apply(switches, to: Settings())
        self.name = name
        values = applied.values
        extra = applied.extra
    }

    /// Restores these launch options; the game and its folder stay as they are.
    func apply(to current: Settings) -> Settings {
        var out = current
        out.values = values
        // Folders, paths and other switches no shared config carries stay this Mac's.
        out.extra = current.extra.filter { !ConfigMapping.shareable($0.key) }.merging(extra) { _, saved in saved }
        out.values[ConfigMapping.runtimeKey] = current.values[ConfigMapping.runtimeKey]
        return out
    }

    var settings: Settings {
        var s = Settings()
        s.values = values
        s.extra = extra
        return s
    }

    var switches: [String: String] { ConfigMapping.switches(from: settings) }
}

final class SavedConfigs {
    static let key = "communitySavedConfigs"
    private let defaults: UserDefaults
    private(set) var items: [SavedConfig]

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        items = defaults.data(forKey: Self.key).flatMap { try? JSONDecoder().decode([SavedConfig].self, from: $0) } ?? []
    }

    private func store() { defaults.set(try? JSONEncoder().encode(items), forKey: Self.key) }

    func add(_ config: SavedConfig) {
        // One backup is enough: the newest replaces the one before.
        if config.backup { items.removeAll(where: \.backup) }
        items.insert(config, at: 0)
        store()
    }

    func update(_ config: SavedConfig) {
        guard let i = items.firstIndex(where: { $0.id == config.id }) else { return }
        items[i] = config
        store()
    }

    func remove(_ id: UUID) {
        items.removeAll { $0.id == id }
        store()
    }
}

// MARK: - Local configuration files

// Upstream has no localization bundle yet. Keep these strings local to file exchange.
func configText(_ english: String, _ chinese: String) -> String {
    let languages = Bundle.preferredLocalizations(from: ["en", "zh-Hans"], forPreferences: Locale.preferredLanguages)
    return languages.first == "zh-Hans" ? chinese : english
}

/// A patch to Settings.values. Missing keys stay local, null explicitly restores a launcher default.
/// No paths, controls, personal preferences, runtime, Advanced overrides or future options by default.
struct ConfigFile: Encodable {
    private static let allowed: Set<String> = [
        "HAYT_CONSOLE", "HAYT_OUTPUT", "RAYS", "HAYT_UPSCALER_MODE", "HAYT_FIDELITYFX_METALFX",
        "HAYT_METALFX_FG", "HAYT_METALFX_FG_CLEAN", "HAYT_FPS_CAP", "HAYT_METAL_ASPECT_16_9", "HAYT_METAL_PRESENT_FILTER",
        "HAYT_METAL_RETINA", "HAYT_METAL_INIT_PROBE_RAYS", "HAYT_WAIT_FOR_CULL", "HAYT_CROWD_DENSITY",
        "HAYT_TRAFFIC_DENSITY", "HAYT_DRAW_SCALE", "HAYT_DEPTH_OF_FIELD", "HAYT_DARK_EDGES",
        "HAYT_VIGNETTE", "HAYT_HEAT_HAZE", "HAYT_METAL_TEX_MIP_DROP"
    ]
    private static let options = allOptions.filter { allowed.contains($0.id) }
    private let version = 1
    private let values: [String: String?]

    private static func validate(_ value: String?, for option: Option) throws {
        if let value, !option.choices.contains(where: { $0.0 == value }) {
            throw CommunityError(message: configText("Invalid choice for ", "选项值无效：") + option.id)
        }
    }

    static func export(_ settings: Settings, to url: URL) throws {
        var values: [String: String?] = [:]
        // The launcher keeps dormant frame-generation choices when their controls are disabled.
        for option in settings.active where allowed.contains(option.id) {
            let saved = settings.values[option.id]
            let defaultValue = (option.id == upscaler.id && Settings.fsrDefaultOnChip) ? Settings.defaultFsrChoice : nil
            let value = (defaultValue != nil && saved == defaultValue) ? nil : saved
            try validate(value, for: option)
            values.updateValue(value, forKey: option.id)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(ConfigFile(values: values)).write(to: url, options: .atomic)
    }

    static func read(_ url: URL) throws -> ConfigFile {
        let invalid = CommunityError(message: configText("Invalid configuration JSON. Expected version and values.",
                                                         "配置 JSON 无效。需要 version 和 values 字段。"))
        guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { throw invalid }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let limit = 64 * 1024
        let data = try handle.read(upToCount: limit + 1) ?? Data()
        guard data.count <= limit else {
            throw CommunityError(message: configText("Configuration exceeds 64 KB.", "配置文件超过 64 KB。"))
        }
        guard let json = String(data: data, encoding: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let version = object["version"] as? NSNumber, CFGetTypeID(version) != CFBooleanGetTypeID(),
              let fields = object["values"] as? [String: Any] else { throw invalid }
        guard !CFNumberIsFloatType(version), version == 1 else {
            throw CommunityError(message: configText("Unsupported configuration version. Expected version 1.",
                                                      "不兼容的配置版本。仅支持版本 1。"))
        }
        let unknown = Set(object.keys).subtracting(["version", "values"]).union(Set(fields.keys).subtracting(allowed))
        if let key = unknown.sorted().first {
            throw CommunityError(message: configText("Unknown or protected field: ", "未知或受保护的字段：") + key.prefix(64))
        }
        // Foundation tolerates trailing commas and collapses duplicate keys. No valid key or choice contains ':'.
        guard json.filter({ $0 == ":" }).count == fields.count + 2,
              json.range(of: #",\s*}"#, options: .regularExpression) == nil else { throw invalid }
        var values: [String: String?] = [:]
        for option in options {
            guard let field = fields[option.id] else { continue }
            guard field is String || field is NSNull else { throw invalid }
            let value = field as? String
            try validate(value, for: option)
            values.updateValue(value, forKey: option.id)
        }
        return ConfigFile(values: values)
    }

    struct Preview: Identifiable {
        let id = UUID()
        let file: ConfigFile
        let before: [String: String]
        let settings: Settings
        let changes: [Option]

        // Merge into the live settings again on confirmation. Never restore a snapshot of private fields.
        func confirmed(_ current: Settings, fsrInstalled: Bool, reducedGrid: Bool) throws -> Preview {
            guard current.values == before else {
                throw CommunityError(message: configText("Settings changed. Open the file again.", "设置已更改，请重新打开文件。"))
            }
            return try file.preview(current, fsrInstalled: fsrInstalled, reducedGrid: reducedGrid)
        }

        // UserDefaults.set has no error result. Check the flush and read-back before publishing to Session.
        func save(to defaults: UserDefaults, key: String, flush: (() -> Bool)? = nil) throws {
            let data = try JSONEncoder().encode(settings)
            let previous = defaults.data(forKey: key)
            defaults.set(data, forKey: key)
            guard (flush ?? defaults.synchronize)(), defaults.data(forKey: key) == data else {
                defaults.set(previous, forKey: key)
                defaults.synchronize()
                throw CommunityError(message: configText("Could not save settings. Check write permissions and free space.",
                                                          "无法保存设置。请检查写入权限和可用空间。"))
            }
        }
    }

    func preview(_ current: Settings, fsrInstalled: Bool, reducedGrid: Bool) throws -> Preview {
        var next = current
        for (key, value) in values { next.values[key] = value }
        let changes = Self.options.filter { next.values[$0.id] != current.values[$0.id] }
        if let size = next.values["HAYT_OUTPUT"], !next.supportsOutput(size) {
            throw CommunityError(message: configText("This output size requires Series X.", "此输出分辨率需要 Series X。"))
        }
        let active = Set(next.active.map(\.id))
        for option in changes {
            guard active.contains(option.id) else {
                throw CommunityError(message: configText("Unavailable with these settings: ", "当前组合无法使用：") + option.id)
            }
            if let value = next.values[option.id], value.hasPrefix("fsr4-") && (!fsrInstalled || (Settings.needsReducedGrid(value) && !reducedGrid)) {
                throw CommunityError(message: configText("Install or update FSR 4 in System first.", "请先在系统页面安装或更新 FSR 4。"))
            }
        }
        return Preview(file: self, before: current.values, settings: next, changes: changes)
    }
}

// MARK: - Server

enum CommunitySort: String, CaseIterable, Identifiable {
    case match, preferred, new
    var id: String { rawValue }
    var label: String {
        switch self {
        case .match: "For this Mac"
        case .preferred: "Preferred by people"
        case .new: "Newest"
        }
    }
}

struct CommunityError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

struct CommunityClient {
    var base: URL? = ProcessInfo.processInfo.environment["HAYT_COMMUNITY_URL"].flatMap(URL.init(string:))
    var defaults: UserDefaults = .standard
    var session: URLSession = .shared

    /// A random id for this install: it lets the server count one prefer per install and lets the uploader
    /// remove their own configs. Nothing else about the player is sent.
    var installID: String {
        if let id = defaults.string(forKey: "communityInstallID") { return id }
        let id = UUID().uuidString.lowercased()
        defaults.set(id, forKey: "communityInstallID")
        return id
    }

    private func request(_ path: String, method: String = "GET", query: [URLQueryItem] = [], body: Data? = nil) throws -> URLRequest {
        guard let base else {
            throw CommunityError(message: "Community server is not configured (set HAYT_COMMUNITY_URL).")
        }
        var components = URLComponents(url: base.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { components.queryItems = query }
        var r = URLRequest(url: components.url!, timeoutInterval: 12)
        r.httpMethod = method
        r.cachePolicy = .reloadIgnoringLocalCacheData
        r.setValue(installID, forHTTPHeaderField: "X-Hayt-Install")
        r.setValue("Hayt-launcher", forHTTPHeaderField: "User-Agent")
        if let body {
            r.httpBody = body
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        return r
    }

    private struct Failure: Decodable { let error: String }

    private func send<T: Decodable>(_ r: URLRequest, as type: T.Type) async throws -> T {
        let (data, response) = try await session.data(for: r)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let message = (try? JSONDecoder().decode(Failure.self, from: data))?.error ?? "The server answered \(status)."
            throw CommunityError(message: message.prefix(1).uppercased() + message.dropFirst())
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    func list(sort: CommunitySort, onlyThisMac: Bool, mine: Bool = false) async throws -> [CommunityConfig] {
        struct Page: Decodable { let configs: [CommunityConfig] }
        let hw = MacHardware.hardware
        var q = [URLQueryItem(name: "sort", value: sort.rawValue), URLQueryItem(name: "limit", value: "100"),
                 URLQueryItem(name: "chip", value: hw.chip ?? ""), URLQueryItem(name: "ram", value: String(MacHardware.ramGB))]
        if let family = hw.family { q.append(URLQueryItem(name: "family", value: String(family))) }
        if onlyThisMac { q += [URLQueryItem(name: "onlyFamily", value: "1"), URLQueryItem(name: "onlyRam", value: "1")] }
        if mine { q.append(URLQueryItem(name: "mine", value: "1")) }
        return try await send(try request("v1/configs", query: q), as: Page.self).configs
    }

    struct Upload: Encodable {
        var name: String
        var author: String
        var note: String
        var fps: Double?
        var hardware: CommunityConfig.Hardware
        var switches: [String: String]
    }

    struct Uploaded: Decodable {
        let id: String
        let dropped: [String]?
    }

    func upload(_ config: Upload) async throws -> Uploaded {
        try await send(try request("v1/configs", method: "POST", body: try JSONEncoder().encode(config)), as: Uploaded.self)
    }

    struct Preference: Decodable { let prefers: Int; let preferred: Bool }

    func prefer(_ id: String, _ on: Bool) async throws -> Preference {
        try await send(try request("v1/configs/\(id)/prefer", method: on ? "PUT" : "DELETE"), as: Preference.self)
    }

    func report(_ id: String, reason: String) async throws {
        struct Done: Decodable { let reported: Bool }
        _ = try await send(try request("v1/configs/\(id)/report", method: "POST",
                                       body: try JSONEncoder().encode(["reason": reason])), as: Done.self)
    }

    func delete(_ id: String) async throws {
        struct Done: Decodable { let deleted: String }
        _ = try await send(try request("v1/configs/\(id)", method: "DELETE"), as: Done.self)
    }

    func link(_ id: String) -> URL? { base.flatMap { URL(string: $0.absoluteString + "/#" + id) } }
}

// MARK: - Built-in sets

/// Shown when the server cannot be reached: the first configs, as in tools/community/seed.sql.
let builtinConfigs: [CommunityConfig] = [
    CommunityConfig(
        id: "c_m5prorays1", name: "1080p Balanced, FSR 4 Lite, hardware rays", author: "Hayt default",
        note: "Reference Apple M5 Pro setup: 1920 × 1080 output, Balanced render scale (58%), FSR 4 Lite upscaling and hardware rays. Measured with frame generation off, then on.",
        hardware: .init(chip: "M5 Pro", family: 10, ramGB: 24, macos: "27.2"),
        switches: ["RAYS": "1", "HAYT_FIDELITYFX_METALFX": "temporal", "HAYT_FSR4": "412", "HAYT_FSR4_MODE": "lite",
                   "HAYT_OUTPUT": "1920x1080", "HAYT_UPSCALER_MODE": "balanced"],
        verified: true),
    CommunityConfig(
        id: "c_m1max32bal", name: "Balanced 1080p, no rays", author: "Community (PR #390)",
        note: "Measured on an M1 Max with 32 GB. Fill lighting (RAYS=0), FSR 4 Lite temporal upscaling at 1920 × 1080, frame generation off.",
        hardware: .init(chip: "M1 Max", family: 7, ramGB: 32),
        switches: SwitchLine.parse("""
            RAYS='0' HAYT_APU_ASYNC='1' HAYT_AUDIO_CUSHION_MS='20' HAYT_AUDIO_DIAG='0' HAYT_AUDIO_PRIORITY='1'
            HAYT_AUDIO_STEADY='1' HAYT_CROWD_DENSITY='0.2' HAYT_DEPTH_OF_FIELD='0' HAYT_DRAW_SCALE='0.5'
            HAYT_DSP_ASYNC='1' HAYT_DSTORAGE_MEMCACHE='1' HAYT_DSTORAGE_MEMCACHE_CHECK='1'
            HAYT_DSTORAGE_MEMCACHE_MB='256' HAYT_DSTORAGE_MEMCACHE_ZLIB='1' HAYT_DSTORAGE_MEMCACHE_ZLIB_MB='128'
            HAYT_DSTORAGE_ZLIB='1' HAYT_FIDELITYFX_METALFX='temporal' HAYT_FSR4='412' HAYT_FSR4_MODE='lite'
            HAYT_GPU='metal' HAYT_LOW_LATENCY='on' HAYT_METALFX_FG_CLEAN='0' HAYT_METALFX_FG_SPACING='2'
            HAYT_METALFX_SHARPNESS='0' HAYT_METAL_F16_RNE='1' HAYT_METAL_FPS_OVERLAY='1'
            HAYT_METAL_INIT_PROBE_RAYS='0' HAYT_METAL_NO_APP_NAP='1' HAYT_METAL_SINGLE_CLAMP='1'
            HAYT_METAL_TEX_MIP_DROP='1' HAYT_NO_HANG_WATCHDOG='1' HAYT_OUTPUT='1920x1080'
            HAYT_PREWARM_PIPELINES='0' HAYT_SHADOW_26='1' HAYT_SPATIAL_QUEUE='0' HAYT_TRAFFIC_DENSITY='0.2'
            HAYT_UPSCALER_MODE='55%' HAYT_WAIT_FOR_CULL='0'
            """)),
    CommunityConfig(
        id: "c_16gb1080bl", name: "1080p Balanced", author: "Community (PR #390)",
        note: "16 GB base set. Keeps the shader cache, FG_PROJECT=1 and the QOL defaults: 1080p output with balanced upscaling and FSR 4 off.",
        hardware: .init(ramGB: 16),
        switches: SwitchLine.parse("""
            RAYS='0' HAYT_AUDIO_CUSHION_MS='20' HAYT_CROWD_DENSITY='0.2' HAYT_DEPTH_OF_FIELD='0'
            HAYT_DRAW_SCALE='0.5' HAYT_DSTORAGE_BATCH='1' HAYT_FSR4='0' HAYT_METALFX_SHARPNESS='0'
            HAYT_METAL_F16_RNE='1' HAYT_METAL_GOVERNOR='0' HAYT_METAL_RETINA='0' HAYT_METAL_SINGLE_CLAMP='1'
            HAYT_METAL_TEX_MIP_DROP='1' HAYT_SET='16gb' HAYT_SHADOW_26='1' HAYT_TRAFFIC_DENSITY='0.2'
            HAYT_UPSCALER_MODE='balanced'
            """)),
    CommunityConfig(
        id: "c_16gb720fps", name: "720p Max FPS", author: "Community (PR #390)",
        note: "16 GB base set. 720p output with quality upscaling and frame-generation projection off for the biggest GPU and heat drop on a 10-core fanless Air.",
        hardware: .init(ramGB: 16),
        switches: SwitchLine.parse("""
            RAYS='0' HAYT_AUDIO_CUSHION_MS='20' HAYT_CROWD_DENSITY='0.2' HAYT_DEPTH_OF_FIELD='0'
            HAYT_DRAW_SCALE='0.5' HAYT_DSTORAGE_BATCH='1' HAYT_FSR4='0' HAYT_METALFX_FG_PROJECT='0'
            HAYT_METALFX_SHARPNESS='0' HAYT_METAL_F16_RNE='1' HAYT_METAL_GOVERNOR='0' HAYT_METAL_RETINA='0'
            HAYT_METAL_SINGLE_CLAMP='1' HAYT_METAL_TEX_MIP_DROP='1' HAYT_OUTPUT='1280x720' HAYT_SET='16gb'
            HAYT_SHADOW_26='1' HAYT_TRAFFIC_DENSITY='0.2' HAYT_UPSCALER_MODE='quality'
            """)),
]
