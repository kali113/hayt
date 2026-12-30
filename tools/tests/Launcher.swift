// swiftc apps/launcher/{RunConfig,Launch}.swift tools/tests/Launcher.swift -o target/test-launcher && target/test-launcher
import Foundation

@main
struct LauncherTests {
    static func peHeader(
        offset: Int = 0x80,
        machine: UInt16 = 0x8664,
        optionalSize: UInt16 = 0xf0,
        magic: UInt16 = 0x020b
    ) -> Data {
        var bytes = Data(count: max(offset + 24 + Int(optionalSize), 0x200))
        func put(_ v: UInt16, at i: Int) {
            bytes[i] = UInt8(v & 0xff)
            bytes[i + 1] = UInt8((v >> 8) & 0xff)
        }
        put(0x5a4d, at: 0)
        put(UInt16(offset), at: 0x3c)
        bytes.replaceSubrange(offset..<(offset + 4), with: [0x50, 0x45, 0, 0])
        put(machine, at: offset + 4)
        put(optionalSize, at: offset + 20)
        put(magic, at: offset + 24)
        return bytes
    }

    static func main() throws {
        // 1. Custom key validation
        precondition(Settings.validCustomKey("HAYT_OVERRIDE_2"))
        precondition(!Settings.validCustomKey("HAYT_BAD; echo"))
        precondition(!Settings.validCustomKey("PATH"))

        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appendingPathComponent("hayt-launcher-test-" + UUID().uuidString)
        let repo = temp.appendingPathComponent("TestRepo")
        let cliDir = repo.appendingPathComponent("target/debug")
        try fm.createDirectory(at: cliDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: temp) }

        // Stub `hayt` CLI binary for process/problem checks
        let stubCli = cliDir.appendingPathComponent("hayt")
        try "#!/bin/sh\nprintf '%s\\n' \"$@\"\n".write(to: stubCli, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stubCli.path)

        // 2. PE executable header validation (valid AMD64 PE32+ vs invalid PE32/ARM64/corrupt)
        let exe = temp.appendingPathComponent("Title.exe")
        try peHeader().write(to: exe)
        var settings = Settings(exe: exe.path, folder: temp.path)
        precondition(settings.problem(root: repo) == nil, "valid exe rejected: \(settings.problem(root: repo) ?? "")")

        let pe32 = temp.appendingPathComponent("pe32.exe")
        try peHeader(machine: 0x014c, optionalSize: 96, magic: 0x010b).write(to: pe32)
        var bad = settings
        bad.exe = pe32.path
        precondition(bad.problem(root: repo)?.contains("32-bit") == true)

        let armExe = temp.appendingPathComponent("arm64.exe")
        try peHeader(machine: 0xaa64).write(to: armExe)
        bad.exe = armExe.path
        precondition(bad.problem(root: repo)?.contains("ARM64") == true)

        let inside = repo.appendingPathComponent("inside.exe")
        try peHeader().write(to: inside)
        bad.exe = inside.path
        precondition(bad.problem(root: repo)?.contains("outside the Hayt folder") == true)

        // 3. ARM64/Mast runtime selection & declarative profile routing
        precondition(settings.wineArm64, "Hayt is ARM64-only")
        precondition(settings.arm64Translator == "mast")
        precondition(settings.selectedProfile == "default")
        precondition(settings.arguments == ["hayt", "run", "--profile", "default", exe.path])
        precondition(settings.environment["HAYT_WINE_ARM64"] == "1")
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "mast")

        settings.values[wineRuntime.id] = "arm64-crossarch"
        precondition(settings.arm64Translator == "crossarch")
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "crossarch")

        settings.values[runProfile.id] = "seriesx-1440p-rt"
        settings.values[wineRuntime.id] = "arm64-fex"
        precondition(settings.selectedProfile == "seriesx-1440p-rt")
        precondition(settings.arm64Translator == "fex")
        precondition(settings.arguments == ["hayt", "run", "--profile", "seriesx-1440p-rt", exe.path])
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "fex")

        settings.values[wineRuntime.id] = "arm64-mast"
        precondition(settings.arm64Translator == "mast")
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "mast")
        settings.values[wineRuntime.id] = "arm64-fex"

        // 3b. HAYT_RAYS emitted (never bare RAYS), FSR4 omitted when not installed, Series X profile enables 1440p/4K
        settings.values["RAYS"] = "1"
        let raysEnv = settings.environment
        precondition(raysEnv["HAYT_RAYS"] == "1" && raysEnv["RAYS"] == nil, "expected HAYT_RAYS=1 without bare RAYS")
        precondition(raysEnv["HAYT_RAYS_PLUS"] == "1" && raysEnv["RAYS_PLUS"] == nil, "expected HAYT_RAYS_PLUS=1 without bare RAYS_PLUS")
        let noFsrEnv = settings.launchEnvironment(fsrInstalled: false)
        precondition(noFsrEnv["HAYT_FSR4"] == nil && noFsrEnv["HAYT_FSR4_MODE"] == nil, "FSR4 must be omitted when not installed")
        precondition(settings.supportsOutput("2560x1440"), "seriesx-1440p-rt must unlock 1440p even when console is unset")
        precondition(settings.supportsOutput("3840x2160"), "seriesx-1440p-rt must unlock 4K even when console is unset")
        var defaultProf = Settings(exe: exe.path, folder: temp.path)
        precondition(!defaultProf.supportsOutput("2560x1440"), "default Series S profile must disable 1440p")
        defaultProf.values["HAYT_CONSOLE"] = "series-x"
        precondition(defaultProf.supportsOutput("2560x1440"), "explicit series-x console must unlock 1440p")

        // 4. Process invocation targets native `hayt` CLI binary (`run` vs `prewarm`)
        let proc = settings.process(root: repo)
        precondition(proc.executableURL?.path == stubCli.path)
        precondition(proc.arguments == ["run", "--profile", "seriesx-1440p-rt", exe.path])
        precondition(proc.environment?["HAYT_REPO_ROOT"] == repo.path)
        precondition(proc.environment?["HAYT_GPU"] == "metal")
        let preProc = settings.process(root: repo, prewarmMode: "pipelines")
        precondition(preProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "pipelines", exe.path])
        let recProc = settings.process(root: repo, prepareRecent: true)
        precondition(recProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "recent", exe.path])

        // 5. ARM64 Wine + CrossArchitecture + bridge install detection
        let arm64Cache = temp.appendingPathComponent("arm64-cache")
        precondition(
            Settings.preferredDefaultTranslator(root: repo, cache: arm64Cache, hasDevSigning: false, systemMastRoots: []) == "mast",
            "Clean machine with neither Mast nor ARM64 Wine must default to mast"
        )
        precondition(!Settings.arm64Installed(root: repo, cache: arm64Cache))
        let arm64Wine = arm64Cache.appendingPathComponent("target/wine-arm64")
        for exeRel in ["bin/wine", "lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine"] {
            let f = arm64Wine.appendingPathComponent(exeRel)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try "#!/bin/sh\n".write(to: f, atomically: true, encoding: .utf8)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: f.path)
        }
        precondition(!Settings.arm64Installed(root: repo, cache: arm64Cache))
        for part in ["aarch64-windows/hayt_metal.dll", "aarch64-unix/hayt_metal.so"] {
            let f = repo.appendingPathComponent("target/metal-arm64/" + part)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(Settings.arm64Installed(root: repo, cache: arm64Cache))
        precondition(!Settings.arm64CrossArchInstalled(root: repo, cache: arm64Cache))
        precondition(
            Settings.preferredDefaultTranslator(root: repo, cache: arm64Cache, hasDevSigning: false, systemMastRoots: []) == "fex",
            "FEX-only ARM64 Wine without Mast or CrossArch must default to fex"
        )
        try fm.createDirectory(
            at: arm64Wine.appendingPathComponent("lib/external/CrossArchitecture.framework"),
            withIntermediateDirectories: true
        )
        for part in ["lib/wine/aarch64-unix/libcrossarchitecture.so", "lib/wine/aarch64-windows/libcrossarchitecture.dll"] {
            let f = arm64Wine.appendingPathComponent(part)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(Settings.arm64CrossArchInstalled(root: repo, cache: arm64Cache))
        precondition(
            Settings.preferredDefaultTranslator(root: repo, cache: arm64Cache, hasDevSigning: false, systemMastRoots: []) == "crossarch",
            "ARM64 Wine with CrossArch staged without Mast must default to crossarch"
        )

        // 5b. Mast bridge readiness detection (freshness checked without Wine DLL)
        precondition(!Settings.mastBridgesInstalled(root: repo))
        for rel in [
            "target/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib",
            "target/metal-arm64/mast-bridges/hayt-metal/bridge.conf",
            "target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib",
            "target/metal-arm64/mast-bridges/hayt-native/bridge.conf",
        ] {
            let f = repo.appendingPathComponent(rel)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(Settings.mastBridgesInstalled(root: repo))

        // 5c. Local target/mast enables external bridge support, and Mast-only FSR 4 bridge satisfies fsrInstalled
        precondition(Settings.entitlementsAllowDisableLibraryValidation("<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<true/>\n</dict>"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<false/>\n</dict>"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("<dict>\n<key>com.apple.security.cs.allow-jit</key>\n<true/>\n</dict>"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("<dict>\n<key>com.apple.security.cs.disable-library-validation</key>\n<false/>\n<key>com.apple.security.cs.allow-jit</key>\n<true/>\n</dict>"))
        precondition(Settings.entitlementsAllowDisableLibraryValidation("[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] true\n"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] false\n"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("[Dict]\n\t[Key] com.apple.security.cs.allow-jit\n\t[Value]\n\t\t[Bool] true\n"))
        precondition(!Settings.entitlementsAllowDisableLibraryValidation("[Dict]\n\t[Key] com.apple.security.cs.disable-library-validation\n\t[Value]\n\t\t[Bool] false\n\t[Key] com.apple.security.cs.allow-jit\n\t[Value]\n\t\t[Bool] true\n"))
        precondition(!Settings.mastSupportsExternalBridges(root: repo, systemFrameworkRoots: []))
        let fakeMastHelper = repo.appendingPathComponent("target/mast/mast.framework/Versions/Current/Helpers/mast")
        try fm.createDirectory(at: fakeMastHelper.deletingLastPathComponent(), withIntermediateDirectories: true)
        try "#!/bin/sh\n".write(to: fakeMastHelper, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeMastHelper.path)
        precondition(Settings.mastSupportsExternalBridges(root: repo, systemFrameworkRoots: []))
        precondition(Settings.mastReady(root: repo, systemFrameworkRoots: []))
        precondition(
            Settings.preferredDefaultTranslator(root: repo, cache: arm64Cache, hasDevSigning: false, systemMastRoots: []) == "mast",
            "Usable Mast must default to mast"
        )

        let fakeFsrV47 = temp.appendingPathComponent("fsr4-native-macos-v4.7")
        try fm.createDirectory(at: fakeFsrV47.appendingPathComponent("build/fsr412_native_1080"), withIntermediateDirectories: true)
        try fm.createDirectory(at: fakeFsrV47.appendingPathComponent("src/fsr41x/shaders"), withIntermediateDirectories: true)
        let fakeFsrRuntime = temp.appendingPathComponent("fsr4-native-macos-v5.3")
        try fm.createDirectory(at: fakeFsrRuntime.appendingPathComponent("build/fsr412_native_1080"), withIntermediateDirectories: true)
        try fm.createDirectory(at: fakeFsrRuntime.appendingPathComponent("src/fsr41x/shaders"), withIntermediateDirectories: true)
        try Data().write(to: fakeFsrRuntime.appendingPathComponent("src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal"))
        precondition(!Settings.fsrInstalled(root: repo, runtime: fakeFsrRuntime))
        precondition(Settings.fsrNeedsUpdate(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "v4.7 install must require update to v5.3")
        var fsrGateSettings = Settings(exe: exe.path, folder: temp.path)
        precondition(fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "default FSR 4 upscaler must block Play until v5.3 update")
        fsrGateSettings.values[upscaler.id] = "fsr4-lite"
        precondition(fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "explicit FSR 4 choice must block Play until v5.3 update")
        fsrGateSettings.values[upscaler.id] = "temporal"
        precondition(!fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "MetalFX temporal choice must unlock Play even with legacy v4.7 present")
        for rel in [
            "target/metal-arm64-fsr4/mast-bridges/hayt-metal/libhayt_metal_mast.dylib",
            "target/metal-arm64-fsr4/mast-bridges/hayt-metal/bridge.conf",
        ] {
            let f = repo.appendingPathComponent(rel)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(!Settings.fsrInstalled(root: repo, runtime: fakeFsrV47), "legacy v4.7 must not satisfy fsrInstalled")
        precondition(Settings.fsrInstalled(root: repo, runtime: fakeFsrRuntime), "Mast-only FSR 4 v5.3 bridge must satisfy fsrInstalled")
        precondition(!Settings.fsrNeedsUpdate(root: repo, runtime: fakeFsrRuntime, legacyDirs: [fakeFsrV47]), "v5.3 install must clear fsrNeedsUpdate even if old v4.7 folder remains on disk")
        fsrGateSettings.values[upscaler.id] = nil
        precondition(!fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrRuntime, legacyDirs: [fakeFsrV47]), "v5.3 install must unlock Play")
        let savedFsrDefaultOnChip = Settings.fsrDefaultOnChip
        Settings.fsrDefaultOnChip = false
        var m1Settings = Settings(exe: exe.path, folder: temp.path)
        precondition(m1Settings.upscalerDefault(fsrInstalled: true) == "MetalFX temporal (default)", "M1/M2 must default to MetalFX temporal even when FSR 4 is installed")
        precondition(m1Settings.fsrMode == nil, "M1/M2 default fsrMode must be nil")
        precondition(m1Settings.upscalerChoices.contains { $0.0 == "fsr4-lite" }, "M1/M2 picker must keep FSR 4 Lite selectable")
        m1Settings.values[upscaler.id] = "fsr4-lite"
        precondition(m1Settings.fsrMode == "lite", "M1/M2 explicit FSR 4 Lite choice must still work")
        Settings.fsrDefaultOnChip = savedFsrDefaultOnChip
        let savedRsDefaultOnChip = Settings.redstoneDefaultOnChip
        let rsSettings = Settings(exe: exe.path, folder: temp.path)
        Settings.redstoneDefaultOnChip = true
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: true) == "AMD Redstone (default)")
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: false) == "MetalFX (default)")
        Settings.redstoneDefaultOnChip = false
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: true) == "MetalFX (default)")
        Settings.redstoneDefaultOnChip = savedRsDefaultOnChip

        // 6. Live RunConfigBridge JSON decode against real workspace profiles & hayt CLI
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        if RunConfigBridge.cliBinary(root: cwd) != nil {
            let resolved = RunConfigBridge.resolve(
                root: cwd,
                profile: "16gb-safe",
                hostOverride: "gpu=apple7,ram=16,macos=15,runtime=fex"
            )
            precondition(resolved != nil)
            precondition(resolved!.env["HAYT_METAL_GOVERNOR"] == "1")
            precondition(resolved!.env["HAYT_METAL_BOUNDS"] == "1")
            precondition(resolved!.env["HAYT_METALFX_FG"] == "0")
            precondition(resolved!.fallbacks.contains { $0.key == "HAYT_METALFX_FG" })
        }

        // 7. Visual polish & title quality composition into HAYT_TITLE_SET
        var gfx = Settings(exe: exe.path, folder: temp.path)
        gfx.values["HAYT_HAIR_BLUR"] = "0.35"
        gfx.values["HAYT_METALFX_UNCOVERED"] = "1"
        gfx.values["HAYT_TITLE_FIELD_reflection_quality"] = "2"
        gfx.values["HAYT_TITLE_FIELD_global_illumination_quality"] = "2"
        gfx.values["HAYT_TITLE_FIELD_rt_directional_shadows"] = "2"
        gfx.values["HAYT_TITLE_FIELD_water_res"] = "1024x512"
        let gfxEnv = gfx.environment
        precondition(gfxEnv["HAYT_HAIR_BLUR"] == "0.35")
        precondition(gfxEnv["HAYT_METALFX_UNCOVERED"] == "1")
        precondition(
            gfxEnv["HAYT_TITLE_SET"] == "global_illumination_quality=2,reflection_quality=2,rt_directional_shadows=2,water_reflection_res_x=1024,water_reflection_res_y=512",
            "unexpected HAYT_TITLE_SET: \(gfxEnv["HAYT_TITLE_SET"] ?? "nil")"
        )
        precondition(!gfxEnv.keys.contains { $0.hasPrefix("HAYT_TITLE_FIELD_") }, "synthetic key leaked")
        // Explicit Advanced HAYT_TITLE_SET merges and wins on duplicates
        gfx.extra["HAYT_TITLE_SET"] = "reflection_quality=1,sharpen_intensity=0.5"
        precondition(
            gfx.environment["HAYT_TITLE_SET"] == "global_illumination_quality=2,reflection_quality=1,rt_directional_shadows=2,sharpen_intensity=0.5,water_reflection_res_x=1024,water_reflection_res_y=512",
            "unexpected merged HAYT_TITLE_SET: \(gfx.environment["HAYT_TITLE_SET"] ?? "nil")"
        )

        // 8. Pro graphics live on Graphics; curated Advanced switches all carry explanations and emit cleanly
        precondition(proGraphics.count == 2, "expected 2 pro graphics switches, got \(proGraphics.count)")
        precondition(proGraphics.map(\.id) == ["HAYT_PRO_LOOK", "HAYT_FULL_REFLECTIONS"])
        for opt in proGraphics {
            precondition(!opt.hint.isEmpty, "missing hint for \(opt.id)")
        }
        precondition(advancedExperimental.count == 6, "expected 6 curated advanced switches, got \(advancedExperimental.count)")
        for opt in advancedExperimental {
            precondition(!opt.hint.isEmpty, "missing hint for \(opt.id)")
        }
        var adv = Settings(exe: exe.path, folder: temp.path)
        adv.values["HAYT_DIRECT_TEXTURES"] = "1"
        adv.values["HAYT_PRO_LOOK"] = "1"
        adv.values["HAYT_FULL_REFLECTIONS"] = "1"
        adv.values["HAYT_IDLE_TEXTURE_MEMORY"] = "30"
        adv.values["HAYT_SERIES_S_POOLS"] = "fit"
        let advEnv = adv.environment
        precondition(advEnv["HAYT_DIRECT_TEXTURES"] == "1")
        precondition(advEnv["HAYT_PRO_LOOK"] == "1")
        precondition(advEnv["HAYT_FULL_REFLECTIONS"] == "1")
        precondition(advEnv["HAYT_IDLE_TEXTURE_MEMORY"] == "30")
        precondition(advEnv["HAYT_SERIES_S_POOLS"] == "fit")
        for proProfile in ["seriesx-1440p-pro-rt", "seriesx-4k-pro-rt"] {
            var p = Settings(exe: exe.path, folder: temp.path)
            p.values[runProfile.id] = proProfile
            precondition(runProfile.choices.contains { $0.0 == proProfile }, "missing launcher profile \(proProfile)")
            precondition(p.supportsOutput("2560x1440"), "\(proProfile) must unlock 1440p")
            precondition(p.supportsOutput("3840x2160"), "\(proProfile) must unlock 4K")
        }

        // 9. Display mode & preferred display UUID choices
        let hp = ConnectedDisplay(uuid: "4A1B2C3D-0000-1111-2222-333344445555", name: "HP 24es", builtin: false)
        let builtinScreen = ConnectedDisplay(uuid: "10000000-0000-4000-8000-000000000001", name: "Built-in Retina Display", builtin: true)
        var disp = Settings(exe: exe.path, folder: temp.path)
        precondition(display.contains { $0.id == displayMode.id })
        precondition(display.contains { $0.id == preferredDisplay.id })
        precondition(displayMode.choices.map(\.0) == ["windowed", "borderless", "native"])
        precondition(preferredDisplay.defaultLabel == "Automatic — Prefer External (default)")
        precondition(disp.environment[displayMode.id] == nil)
        precondition(disp.environment["HAYT_DISPLAY_MODE_EXPLICIT"] == nil)
        precondition(disp.environment[preferredDisplay.id] == nil)
        precondition(disp.environment["HAYT_PREFERRED_DISPLAY_EXPLICIT"] == nil)
        for choice in ["windowed", "borderless", "native"] {
            disp.values[displayMode.id] = choice
            precondition(disp.environment[displayMode.id] == choice)
            precondition(disp.environment["HAYT_DISPLAY_MODE_EXPLICIT"] == "1")
            precondition(disp.environment["HAYT_OUTPUT"] == nil, "display mode sets no output size")
        }
        disp.values[displayMode.id] = nil
        let ids = disp.displayChoices([builtinScreen, hp]).map(\.0)
        precondition(ids == ["auto", "builtin", "primary", hp.uuid, builtinScreen.uuid], "\(ids)")
        disp.selectDisplay(hp.uuid, connected: [builtinScreen, hp])
        precondition(disp.environment[preferredDisplay.id] == hp.uuid)
        precondition(disp.environment["HAYT_PREFERRED_DISPLAY_EXPLICIT"] == "1")
        precondition(disp.environment[preferredDisplayName] == "HP 24es")
        let savedDisp = try JSONDecoder().decode(Settings.self, from: JSONEncoder().encode(disp))
        precondition(savedDisp.values[preferredDisplay.id] == hp.uuid)
        let offline = savedDisp.displayChoices([builtinScreen])
        precondition(offline.last! == (hp.uuid, "HP 24es (not connected)"), "\(offline)")
        precondition(offline.filter { $0.0 == hp.uuid }.count == 1)
        disp.selectDisplay("builtin", connected: [builtinScreen, hp])
        precondition(disp.environment[preferredDisplay.id] == "builtin")
        precondition(disp.environment["HAYT_PREFERRED_DISPLAY_EXPLICIT"] == "1")
        precondition(disp.environment[preferredDisplayName] == nil)
        disp.selectDisplay(nil, connected: [])
        precondition(disp.environment[preferredDisplay.id] == nil)
        precondition(disp.environment["HAYT_PREFERRED_DISPLAY_EXPLICIT"] == nil)
        precondition(isDisplayUUID(hp.uuid) && isDisplayUUID(hp.uuid.lowercased()))
        precondition(!isDisplayUUID("2") && !isDisplayUUID("HP 24es") && !isDisplayUUID("4A1B2C3D-0000-1111-2222-33334444555G"))

        print("Launcher tests passed (ARM64-only + RunConfig JSON)")
    }
}
