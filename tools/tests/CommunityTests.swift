// swiftc apps/launcher/{Launch,CommunityModel}.swift tools/tests/CommunityTests.swift -o target/test-community && target/test-community
import Foundation

@main
struct CommunityTests {
    static func fileTests() throws {
        let frameGeneration = Settings.frameGeneration
        Settings.frameGeneration = true
        defer { Settings.frameGeneration = frameGeneration }
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let file = dir.appendingPathComponent("graphics.json")
        let suite = "hayt.test." + UUID().uuidString
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let profile = try LaunchProfile()
        let output = "HAYT_OUTPUT"
        let fg = "HAYT_METALFX_FG"
        var local = Settings(exe: "/private/game.exe", folder: "/private", profile: "/private/game.toml", keepLog: true)
        local.values = [wineRuntime.id: "arm64-fex", "HAYT_KEYMAP": "xbox", "HAYT_MOUSE_SENS": "2",
                        "HAYT_DUALSENSE": "1", "HAYT_SETTINGS_MENU": "0", "HAYT_PRIVATE": "secret", fg: "0"]
        local.extra = ["HAYT_WINE_PATH": "/private/wine", "HAYT_HOTKEY": "F2", "HAYT_SECRET": "secret"]
        let original = try JSONEncoder().encode(local)
        defaults.set(original, forKey: profile.key)
        var source = Settings()
        source.values = [output: "1728x1080", upscaler.id: "fsr4-full", "RAYS": "compute", renderQuality.id: "55%"]
        var expected = local
        expected.values[fg] = nil
        expected.values.merge(source.values) { _, v in v }
        try ConfigFile.export(expected, to: file)
        let data = try Data(contentsOf: file)
        try ConfigFile.export(source, to: file)
        let clean = try Data(contentsOf: file)
        precondition(data == clean, "private settings leaked")
        let doc = try ConfigFile.read(file)
        func preview(_ doc: ConfigFile, fsr: Bool = true, grid: Bool = true) throws -> ConfigFile.Preview {
            try doc.preview(local, fsrInstalled: fsr, reducedGrid: grid)
        }
        let plan = try preview(doc)
        precondition(Set(plan.changes.map(\.id)) == Set(source.values.keys).union([fg]))
        // Cancelling discards this value. Opening a file and computing the diff have no side effects.
        precondition(defaults.data(forKey: profile.key) == original)
        func fails(_ block: () throws -> Void) {
            do { try block(); preconditionFailure("unexpected success") } catch {}
        }
        fails { _ = try preview(doc, fsr: false) }
        func parse(_ json: String) throws -> ConfigFile {
            try Data(json.utf8).write(to: file)
            return try ConfigFile.read(file)
        }
        func patch(_ values: String) throws -> ConfigFile {
            try parse(#"{"version":1,"values":{\#(values)}}"#)
        }
        // Disabled choices can still have old values in Settings, but cannot be set by a file.
        var dormant = local
        dormant.values["HAYT_METALFX_FG_CLEAN"] = "1"
        dormant.values[upscaler.id] = Settings.defaultFsrChoice
        try ConfigFile.export(dormant, to: file)
        let active = try preview(ConfigFile.read(file))
        precondition(active.changes.isEmpty)
        for bad in [String(repeating: " ", count: 65536) + #"{"version":1,"values":{}}"#,
                    #"{"version":1,"version":1,"values":{}}"#, #"{"version":1,"values":{},}"#,
                    #"{"version":1.0000000000000000000001,"values":{}}"#, "{", "[]", "{}", #"{"version":1}"#, #"{"values":{}}"#, #"{"version":2,"values":{}}"#,
                    #"{"version":true,"values":{}}"#, #"{"version":1,"values":{},"exe":"x"}"#] {
            fails { _ = try parse(bad) }
        }
        for key in ConfigMapping.personal.union(ConfigMapping.machine).union(local.extra.keys)
            .union(["HAYT_PRIVATE", "HAYT_DIAGNOSTICS", "HAYT_SETTINGS_MENU", "extra", "folder", "profile", "keepLog"]) {
            fails { _ = try patch("\"RAYS\":\"0\",\"\(key)\":null") }
        }
        for bad in [#""HAYT_FIDELITYFX_METALFX":"fsr4-unknown""#, #""RAYS":"0","RAYS":"1""#,
                    #""RAYS":"$(touch malicious)""#, #""RAYS":1"#, #""HAYT_OUTPUT":"4000x1""#,
                    #""HAYT_OUTPUT":"3840x2160""#, #""HAYT_METALFX_FG_CLEAN":"1""#,
                    #""HAYT_FIDELITYFX_METALFX":"fsr4-full-rg""#] {
            fails { _ = try preview(patch(bad), grid: false) }
        }
        let partial = try preview(patch(#""HAYT_OUTPUT":"1280x720""#))
        precondition(partial.changes.map(\.id) == [output] && partial.settings.values[fg] == "0")
        var newer = local
        newer.folder = "/new/location"
        newer.extra["HAYT_PRIVATE"] = "new"
        let checked = try plan.confirmed(newer, fsrInstalled: true, reducedGrid: true)
        precondition(checked.settings.folder == newer.folder && checked.settings.extra == newer.extra)
        newer.values[output] = "1280x720"
        fails { _ = try plan.confirmed(newer, fsrInstalled: true, reducedGrid: true) }
        fails { _ = try plan.confirmed(local, fsrInstalled: false, reducedGrid: false) }
        // Simulate a preference flush failure after setting the value.
        fails { try plan.save(to: defaults, key: profile.key, flush: { false }) }
        precondition(defaults.data(forKey: profile.key) == original)
        try plan.save(to: defaults, key: profile.key)
        let restored = profile.restore(defaults.data(forKey: profile.key))
        precondition(restored.values == expected.values && restored.extra == local.extra)
        precondition(restored.exe == local.exe && restored.folder == local.folder && restored.profile == local.profile && restored.keepLog)
        try ConfigFile.export(restored, to: file)
        let roundTrip = try Data(contentsOf: file)
        precondition(roundTrip == data)
        try fm.setAttributes([.posixPermissions: 0], ofItemAtPath: file.path)
        fails { _ = try ConfigFile.read(file) }
        try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        try fm.setAttributes([.posixPermissions: 0o500], ofItemAtPath: dir.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path) }
        fails { try ConfigFile.export(local, to: file) }
        let unchanged = try Data(contentsOf: file)
        precondition(unchanged == data)
        print("Configuration file tests passed")
    }

    static func main() throws {
        // The expectations below are those of an M3 or newer, where FSR 4 Lite is the default upscaler:
        // say so, whatever chip the test runs on (a CI Mac is an older one).
        Settings.fsrDefaultOnChip = true
        try fileTests()
        // The built-in sets mirror tools/community/seed.sql: ids unique, every switch shareable and shell-safe.
        precondition(!builtinConfigs.isEmpty, "built-in configs are missing")
        precondition(Set(builtinConfigs.map(\.id)).count == builtinConfigs.count, "duplicate config id")
        for config in builtinConfigs {
            precondition(!config.name.isEmpty, "\(config.id) has no name")
            precondition(config.switches.count > 3, "\(config.id) lost its switches")
            for (key, value) in config.switches {
                precondition(SwitchLine.validKey(key), "\(config.id) has an invalid key \(key)")
                precondition(SwitchLine.safeValue(value), "\(config.id) has an unsafe value for \(key)")
                precondition(!ConfigMapping.personal.contains(key), "\(config.id) carries the player's control \(key)")
            }
            precondition(!config.line.contains(where: \.isNewline), "\(config.id) line is not one line")
        }

        // The line round-trips, and pasted text with export, double quotes and a script path still reads.
        let sample = ["RAYS": "1", "HAYT_OUTPUT": "1920x1080", "HAYT_UPSCALER_MODE": "55%", "HAYT_KEYS": ""]
        precondition(SwitchLine.format(sample) == "HAYT_KEYS='' HAYT_OUTPUT='1920x1080' HAYT_UPSCALER_MODE='55%' RAYS='1'")
        precondition(SwitchLine.parse(SwitchLine.format(sample)) == sample, "line does not round-trip")
        let pasted = SwitchLine.parse("export RAYS=1 \\\n HAYT_OUTPUT=\"1280x720\"; FOO=bar hayt run game.exe")
        precondition(pasted == ["RAYS": "1", "HAYT_OUTPUT": "1280x720"], "pasted line: \(pasted)")
        precondition(!SwitchLine.safeValue("$(id)") && !SwitchLine.safeValue("a b") && !SwitchLine.safeValue("x'y"))
        precondition(SwitchLine.safeValue("0.5") && SwitchLine.safeValue("55%") && SwitchLine.safeValue("1920x1080"))

        // Foreign-prefixed switch lines remap known shareable keys to HAYT_* and report unrecognized keys.
        let foreignLine = """
            export RAYS='0' ALT_AUDIO_CUSHION_MS='20' ALT_CROWD_DENSITY='0.3' ALT_DARK_EDGES='0'
            ALT_DEPTH_OF_FIELD='0' ALT_DRAW_SCALE='0.3' ALT_DSTORAGE_BATCH='1'
            ALT_FIDELITYFX_METALFX='temporal' ALT_FRAME_RATE='15' ALT_HEAT_HAZE='0'
            ALT_METALFX_FG_PROJECT='0' ALT_METALFX_SHARPNESS='0' ALT_METAL_F16_RNE='1'
            ALT_METAL_GOVERNOR='1' ALT_METAL_RETINA='0' ALT_METAL_SINGLE_CLAMP='1'
            ALT_METAL_TEX_MIP_DROP='1' ALT_OUTPUT='1280x720' ALT_SET='16gb' ALT_SHADOW_26='1'
            ALT_TRAFFIC_DENSITY='0.3' ALT_UPSCALER_MODE='44%' ALT_VIGNETTE='0' hayt run game.exe
            """
        let foreign = SwitchLine.parseDetailed(foreignLine)
        precondition(foreign.switches.count == 22, "expected 22 switches, got \(foreign.switches.count): \(foreign.switches.keys.sorted())")
        precondition(foreign.remapped.count == 21, "expected 21 remapped, got \(foreign.remapped.count): \(foreign.remapped)")
        precondition(foreign.switches["RAYS"] == "0" && foreign.switches["HAYT_OUTPUT"] == "1280x720")
        precondition(foreign.switches["HAYT_UPSCALER_MODE"] == "44%" && foreign.switches["HAYT_FRAME_RATE"] == "15")
        precondition(foreign.switches["HAYT_METAL_TEX_MIP_DROP"] == "1" && foreign.switches["HAYT_DRAW_SCALE"] == "0.3")
        precondition(foreign.remapped["ALT_OUTPUT"] == "HAYT_OUTPUT")
        precondition(foreign.skipped == ["ALT_SET"], "expected [ALT_SET] skipped, got \(foreign.skipped)")

        let raysRemap = SwitchLine.parseDetailed("ALT_RAYS='1'")
        precondition(raysRemap.switches == ["RAYS": "1"] && raysRemap.remapped == ["ALT_RAYS": "RAYS"] && raysRemap.skipped.isEmpty)

        // Two-word prefixes only remap multi-word suffixes to avoid accidental collisions.
        let twoWord = SwitchLine.parseDetailed("MY_PORT_METAL_TEX_MIP_DROP='1' MY_PORT_OUTPUT='1280x720'")
        precondition(twoWord.switches == ["HAYT_METAL_TEX_MIP_DROP": "1"], "unexpected two-word switches: \(twoWord.switches)")
        precondition(twoWord.remapped == ["MY_PORT_METAL_TEX_MIP_DROP": "HAYT_METAL_TEX_MIP_DROP"])
        precondition(twoWord.skipped == ["MY_PORT_OUTPUT"])

        // System/toolchain env vars are never remapped into HAYT_*.
        let sysVars = SwitchLine.parseDetailed("RUST_LOG=debug CARGO_PROFILE=release WINE_PREFIX=/tmp SSH_CONFIG=/etc/ssh")
        precondition(sysVars.switches.isEmpty && sysVars.remapped.isEmpty)
        precondition(sysVars.skipped == ["RUST_LOG", "CARGO_PROFILE", "WINE_PREFIX", "SSH_CONFIG"])

        // Native HAYT_* always wins over foreign-prefixed equivalents regardless of order.
        let nativeLast = SwitchLine.parseDetailed("ALT_OUTPUT='1280x720' HAYT_OUTPUT='1920x1080'")
        let nativeFirst = SwitchLine.parseDetailed("HAYT_OUTPUT='1920x1080' ALT_OUTPUT='1280x720'")
        precondition(nativeLast.switches == ["HAYT_OUTPUT": "1920x1080"] && nativeLast.remapped.isEmpty && nativeLast.skipped.isEmpty)
        precondition(nativeFirst.switches == ["HAYT_OUTPUT": "1920x1080"] && nativeFirst.remapped.isEmpty && nativeFirst.skipped.isEmpty)

        // Non-assignment tokens are ignored rather than reported as skipped.
        let shellTokens = SwitchLine.parseDetailed("export HAYT_OUTPUT='1280x720' hayt run game.exe")
        precondition(shellTokens.switches == ["HAYT_OUTPUT": "1280x720"] && shellTokens.skipped.isEmpty)

        // GPU families follow Apple's: M1 = 7, M2 = 8, M3/M4 = 9, M5 = 10.
        precondition(MacHardware.family(of: "M1 Max") == 7 && MacHardware.family(of: "M2") == 8)
        precondition(MacHardware.family(of: "M3 Pro") == 9 && MacHardware.family(of: "M4") == 9)
        precondition(MacHardware.family(of: "M5 Pro") == 10 && MacHardware.family(of: "Intel") == nil)

        // Matching: the same chip first, then the family, then sets for any Mac.
        let m5 = builtinConfigs.first { $0.id == "c_m5prorays1" }!
        let m1 = builtinConfigs.first { $0.id == "c_m1max32bal" }!
        let any16 = builtinConfigs.first { $0.id == "c_16gb1080bl" }!
        precondition(m5.fits(family: 10, ram: 24) && !m5.fits(family: 9, ram: 24) && !m5.fits(family: 10, ram: 16))
        precondition(any16.fits(family: 8, ram: 16) && !any16.fits(family: 8, ram: 32))
        let onM5 = builtinConfigs.sorted { $0.matchScore(chip: "M5 Pro", family: 10, ram: 24) > $1.matchScore(chip: "M5 Pro", family: 10, ram: 24) }
        precondition(onM5.first?.id == "c_m5prorays1")
        let onM1 = builtinConfigs.sorted { $0.matchScore(chip: "M1 Max", family: 7, ram: 32) > $1.matchScore(chip: "M1 Max", family: 7, ram: 32) }
        precondition(onM1.first?.id == "c_m1max32bal")
        precondition(m1.matchScore(chip: "M2", family: 8, ram: 16) < any16.matchScore(chip: "M2", family: 8, ram: 16))

        // Applying the maintainer's set: FSR 4 Lite and Balanced are the launcher's defaults, so they stay unset.
        var mine = Settings()
        mine.exe = "/game.exe"
        mine.folder = "/games"
        mine.values["HAYT_MOUSE_SENS"] = "2"
        mine.values["HAYT_DEPTH_OF_FIELD"] = "0"
        mine.extra["HAYT_SOMETHING_OLD"] = "1"
        let applied = ConfigMapping.apply(m5.switches, to: mine)
        precondition(applied.exe == "/game.exe" && applied.folder == "/games", "the game must stay")
        precondition(applied.values["HAYT_MOUSE_SENS"] == "2", "the player's controls must stay")
        precondition(applied.values["HAYT_DEPTH_OF_FIELD"] == nil && applied.extra["HAYT_SOMETHING_OLD"] == nil,
                     "the old launch options must go")
        precondition(applied.values["RAYS"] == "1" && applied.values["HAYT_OUTPUT"] == "1920x1080")
        let expectedLite = Settings.defaultFsrChoice == "fsr4-lite" ? nil : "fsr4-lite"
        precondition(applied.values[upscaler.id] == expectedLite && applied.values[renderQuality.id] == nil,
                     "explicit lite must stay explicit when chip default differs")
        precondition(applied.extra.isEmpty, "unexpected custom switches: \(applied.extra)")
        let env = applied.environment
        precondition(env["HAYT_FSR4"] == "412" && env["HAYT_FSR4_MODE"] == "lite" && env[upscaler.id] == "temporal")

        let appliedDefault = ConfigMapping.apply(["HAYT_FSR4": "1"], to: mine)
        precondition(appliedDefault.values[upscaler.id] == nil, "bare HAYT_FSR4=1 must use chip default")

        // FSR 4 off becomes MetalFX temporal; unknown switches become Advanced overrides; controls are ignored.
        let off = ConfigMapping.apply(any16.switches.merging(["HAYT_PROMPTS": "xbox"]) { $1 }, to: Settings())
        precondition(off.values[upscaler.id] == "temporal" && off.environment["HAYT_FSR4"] == nil)
        precondition(off.extra["HAYT_SET"] == "16gb" && off.extra["HAYT_SHADOW_26"] == "1")
        precondition(off.values["HAYT_PROMPTS"] == nil, "a shared config must not change controls")
        let full = ConfigMapping.apply(["HAYT_FSR4": "1", "HAYT_FSR4_MODE": "full"], to: Settings())
        precondition(full.values[upscaler.id] == "fsr4-full")

        // Sharing the current options leaves out the game folder, the controls and what the launcher adds itself.
        var current = applied
        current.profile = "x"
        current.keepLog = true
        current.extra["HAYT_SHADERS_DIR"] = "/Users/me/shaders"
        let shared = ConfigMapping.switches(from: current)
        for key in ["HAYT_GAME_DIR", "HAYT_TITLE_PROFILE", "HAYT_METAL_HITCH_MS", "HAYT_GPU", "RAYS_PLUS",
                    "HAYT_SHADERS_DIR", "HAYT_MOUSE_SENS"] {
            precondition(shared[key] == nil, "\(key) must not be shared")
        }
        precondition(shared["RAYS"] == "1" && shared["HAYT_OUTPUT"] == "1920x1080" && shared["HAYT_FSR4"] == "412")
        // ...and applying what was shared gives the same launch options back.
        let again = ConfigMapping.apply(shared, to: mine)
        precondition(again.values.filter { $0.key != "HAYT_MOUSE_SENS" } == applied.values.filter { $0.key != "HAYT_MOUSE_SENS" })

        // Saved configs: several, one backup at a time, restored as saved.
        let suite = "hayt.community.tests.\(getpid())"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let store = SavedConfigs(defaults: defaults)
        store.add(SavedConfig(name: "Mine", from: applied))
        store.add(SavedConfig(name: "Before A", from: mine, backup: true))
        store.add(SavedConfig(name: "Before B", from: mine, backup: true))
        store.add(SavedConfig(name: "Imported", switches: any16.switches))
        let reloaded = SavedConfigs(defaults: defaults)
        precondition(reloaded.items.map(\.name) == ["Imported", "Before B", "Mine"], "\(reloaded.items.map(\.name))")
        precondition(reloaded.items[2].apply(to: mine).values == applied.values)
        precondition(reloaded.items[0].switches["HAYT_SET"] == "16gb")
        reloaded.remove(reloaded.items[1].id)
        precondition(SavedConfigs(defaults: defaults).items.count == 2)

        // The server's JSON decodes, with optional fields missing.
        let json = #"{"id":"c_abcdefghij","name":"x","hardware":{"chip":null,"ramGB":16},"switches":{"RAYS":"0"},"createdAt":"2026-12-19T10:00:00.000Z"}"#
        let decoded = try! JSONDecoder().decode(CommunityConfig.self, from: Data(json.utf8))
        precondition(decoded.chipTag == "All Macs" && decoded.ramTag == "16 GB" && decoded.prefers == 0)
        precondition(decoded.isNew(now: decoded.created!.addingTimeInterval(86400)))
        precondition(!decoded.isNew(now: decoded.created!.addingTimeInterval(5 * 86400)))

        // Local folder/path switches (_DIR/_PATH) and HAYT_MODS survive applying shared and saved configs (#640).
        var withPaths = mine
        withPaths.extra["HAYT_DATA_DIR"] = "/opt/local/data"
        withPaths.extra["HAYT_SHADERS_DIR"] = "/opt/local/shaders"
        withPaths.extra["HAYT_MODS"] = "1"
        precondition(ConfigMapping.switches(from: withPaths)["HAYT_MODS"] == nil, "HAYT_MODS must not be exported in shared configs")
        let appliedPaths = ConfigMapping.apply(m5.switches, to: withPaths)
        precondition(appliedPaths.extra["HAYT_DATA_DIR"] == "/opt/local/data"
                     && appliedPaths.extra["HAYT_SHADERS_DIR"] == "/opt/local/shaders"
                     && appliedPaths.extra["HAYT_MODS"] == "1",
                     "shared config apply must keep local _DIR/_PATH switches and HAYT_MODS")
        let savedPaths = SavedConfig(name: "Saved", from: applied).apply(to: withPaths)
        precondition(savedPaths.extra["HAYT_DATA_DIR"] == "/opt/local/data"
                     && savedPaths.extra["HAYT_SHADERS_DIR"] == "/opt/local/shaders"
                     && savedPaths.extra["HAYT_MODS"] == "1",
                     "saved config apply must keep local _DIR/_PATH switches and HAYT_MODS")

        // Switch-line merge preserves existing graphics overrides, RT, controls, and HAYT_MODS.
        var mergeBase = applied
        mergeBase.values["HAYT_MOUSE_SENS"] = "2"
        mergeBase.values[upscaler.id] = "fsr4-full"
        mergeBase.extra["HAYT_MODS"] = "1"
        let (mergedMovie, movieCount) = ConfigMapping.merge(["HAYT_SKIP_MOVIES": "log"], into: mergeBase)
        precondition(movieCount == 1)
        precondition(mergedMovie.values["HAYT_SKIP_MOVIES"] == "log")
        precondition(mergedMovie.values["RAYS"] == "1" && mergedMovie.values["HAYT_OUTPUT"] == "1920x1080",
                     "merge must preserve existing graphics overrides and RT")
        precondition(mergedMovie.values["HAYT_MOUSE_SENS"] == "2" && mergedMovie.extra["HAYT_MODS"] == "1",
                     "merge must preserve controls and HAYT_MODS")

        let (mergedMods, modsCount) = ConfigMapping.merge(["HAYT_MODS": "1"], into: applied)
        precondition(modsCount == 1 && mergedMods.extra["HAYT_MODS"] == "1" && mergedMods.values["RAYS"] == "1",
                     "merging HAYT_MODS must enable mods without wiping graphics overrides")

        let defaultMode = String(Settings.defaultFsrChoice.dropFirst(5))
        let (mergedDefaultFsr, fsrCount) = ConfigMapping.merge(["HAYT_FSR4": "1", "HAYT_FSR4_MODE": defaultMode], into: mergeBase)
        precondition(fsrCount == 2 && mergedDefaultFsr.values[upscaler.id] == nil,
                     "merging chip default FSR 4 mode must clear previous fsr4-full override")
        if Settings.defaultFsrChoice != "fsr4-lite" {
            let (mergedLite, liteCount) = ConfigMapping.merge(["HAYT_FSR4": "1", "HAYT_FSR4_MODE": "lite"], into: mergeBase)
            precondition(liteCount == 2 && mergedLite.values[upscaler.id] == "fsr4-lite",
                         "merging explicit fsr4-lite must preserve lite when chip default is \(Settings.defaultFsrChoice)")
        }

        let (mergedIgnored, ignoredCount) = ConfigMapping.merge(["HAYT_PROMPTS": "xbox", "HAYT_GAME_DIR": "/tmp/evil"], into: mergeBase)
        precondition(ignoredCount == 0
                     && mergedIgnored.values == mergeBase.values
                     && mergedIgnored.extra == mergeBase.extra,
                     "merge must ignore personal controls and machine path switches")

        // Verify RunConfigBridge decodes live `hayt config --effective --format json` cleanly.
        let repoRoot = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let profiles = RunConfigBridge.availableProfiles(root: repoRoot)
        precondition(profiles.contains("default") && profiles.contains("seriesx-1440p-rt"),
                     "expected built-in profiles, got \(profiles)")
        if RunConfigBridge.cliBinary(root: repoRoot) != nil {
            let eff = RunConfigBridge.resolve(
                root: repoRoot,
                profile: "seriesx-1440p-rt",
                hostOverride: "gpu=apple9,ram=64,macos=26,runtime=crossarch"
            )
            precondition(eff != nil, "RunConfigBridge.resolve returned nil")
            precondition(eff!.profile == "seriesx-1440p-rt")
            precondition(eff!.env["HAYT_METAL_MTL4_COMPILER"] == "0", "macOS 26 fallback must force MTL4_COMPILER=0")
            precondition(!eff!.fallbacks.isEmpty, "macOS 26 fallback must be surfaced in UI banner")
            precondition(eff!.manifest.hasPrefix("hayt-run: profile=seriesx-1440p-rt"))
        }

        // HAYT_METAL_RECT_VERTEX is accepted cleanly by SwitchLine.parseDetailed.
        let rvParsed = SwitchLine.parseDetailed("HAYT_METAL_RECT_VERTEX='1'")
        precondition(rvParsed.switches == ["HAYT_METAL_RECT_VERTEX": "1"] && rvParsed.skipped.isEmpty)

        // HAYT_METAL_BOUNDS=nobounds_compute and HAYT_METAL_NULL_GUARD=1 are accepted cleanly by SwitchLine.parseDetailed.
        let nbParsed = SwitchLine.parseDetailed("HAYT_METAL_BOUNDS='nobounds_compute' HAYT_METAL_NULL_GUARD='1'")
        precondition(
            nbParsed.switches == ["HAYT_METAL_BOUNDS": "nobounds_compute", "HAYT_METAL_NULL_GUARD": "1"]
                && nbParsed.skipped.isEmpty
        )

        // HAYT_NOFENCE is accepted cleanly by SwitchLine.parseDetailed.
        let nfParsed = SwitchLine.parseDetailed("HAYT_NOFENCE='1'")
        precondition(nfParsed.switches == ["HAYT_NOFENCE": "1"] && nfParsed.skipped.isEmpty)

        // Mesh-pull switches are recognized directly and remapped from foreign prefixes.
        let mpParsed = SwitchLine.parseDetailed("HAYT_METAL_MESH_PULL=all HAYT_METAL_PULL_LEAN=reads")
        precondition(mpParsed.switches["HAYT_METAL_MESH_PULL"] == "all")
        precondition(mpParsed.switches["HAYT_METAL_PULL_LEAN"] == "reads")
        precondition(mpParsed.skipped.isEmpty, "unexpected skipped keys: \(mpParsed.skipped)")
        let mpRemapped = SwitchLine.parseDetailed("OTHER_METAL_MESH_PULL=all")
        precondition(mpRemapped.switches["HAYT_METAL_MESH_PULL"] == "all")
        precondition(mpRemapped.remapped["OTHER_METAL_MESH_PULL"] == "HAYT_METAL_MESH_PULL")

        // HAYT_MTL4_RT_LANE is accepted cleanly by SwitchLine.parseDetailed.
        let rtLaneParsed = SwitchLine.parseDetailed("HAYT_MTL4_RT_LANE='1'")
        precondition(rtLaneParsed.switches == ["HAYT_MTL4_RT_LANE": "1"] && rtLaneParsed.skipped.isEmpty)

        print("Community tests passed")
    }
}
