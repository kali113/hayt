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
        precondition(Settings.validCustomKey("HAYT_FG"))
        precondition(Settings.validCustomKey("HAYT_X"))
        precondition(!Settings.validCustomKey("HAYT_"))
        precondition(!Settings.validCustomKey("HAYT_a"))
        precondition(!Settings.validCustomKey("HAYT_!!X"))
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
        let savedFsrDefaultOnChip = Settings.fsrDefaultOnChip
        Settings.fsrDefaultOnChip = true
        var fsrGateSettings = Settings(exe: exe.path, folder: temp.path)
        precondition(fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "Apple 9+ default FSR 4 upscaler must block Play until v5.3 update")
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
        // Stale bridge headers after a git pull must NOT cause false FSR 4 missing/update prompts (hayt run rebuilds automatically).
        let staleHeader = repo.appendingPathComponent("bridge/metal/bridge-pipelines.h")
        try fm.createDirectory(at: staleHeader.deletingLastPathComponent(), withIntermediateDirectories: true)
        try "// updated header\n".write(to: staleHeader, atomically: true, encoding: .utf8)
        try fm.setAttributes([.modificationDate: Date().addingTimeInterval(60)], ofItemAtPath: staleHeader.path)
        precondition(Settings.fsrInstalled(root: repo, runtime: fakeFsrRuntime), "newer bridge/metal/*.h must not invalidate installed FSR 4 v5.3")
        precondition(Settings.fsrBridgeNeedsRebuild(root: repo, runtime: fakeFsrRuntime), "stale bridge header must still be detectable via fsrBridgeNeedsRebuild")
        precondition(!Settings.fsrNeedsUpdate(root: repo, runtime: fakeFsrRuntime, legacyDirs: [fakeFsrV47]), "stale bridge header + leftover v4.7 must not trigger fsrNeedsUpdate")
        precondition(!fsrGateSettings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrRuntime, legacyDirs: [fakeFsrV47]), "stale bridge header + leftover v4.7 must not block Play")
        Settings.fsrDefaultOnChip = false
        var m1Settings = Settings(exe: exe.path, folder: temp.path)
        precondition(!m1Settings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "M1/M2 default MetalFX must not block Play on leftover legacy v4.7 folder")
        precondition(m1Settings.upscalerDefault(fsrInstalled: true) == "MetalFX temporal (default)", "M1/M2 must default to MetalFX temporal even when FSR 4 is installed")
        precondition(m1Settings.fsrMode == nil, "M1/M2 default fsrMode must be nil")
        precondition(m1Settings.upscalerChoices.contains { $0.0 == "fsr4-lite" }, "M1/M2 picker must keep FSR 4 Lite selectable")
        m1Settings.values[upscaler.id] = "fsr4-lite"
        precondition(m1Settings.fsrMode == "lite", "M1/M2 explicit FSR 4 Lite choice must still work")
        precondition(m1Settings.fsrUpdateBlocksPlay(root: repo, runtime: fakeFsrV47, legacyDirs: [fakeFsrV47]), "M1/M2 explicit FSR 4 choice must block Play on legacy v4.7")
        let savedFsrNative = Settings.fsrNative
        Settings.fsrDefaultOnChip = true
        Settings.fsrNative = false
        let m4Settings = Settings(exe: exe.path, folder: temp.path)
        precondition(m4Settings.fsrMode == "lite-rg", "Apple 9 default fsrMode must be lite-rg")
        precondition(m4Settings.upscalerDefault(fsrInstalled: true) == "FSR 4 Lite, reduced grid (default)")
        precondition(m4Settings.upscalerChoices.contains { $0.0 == "fsr4-lite" }, "Apple 9 picker must keep FSR 4 Lite selectable")
        precondition(!m4Settings.upscalerChoices.contains { $0.0 == "fsr4-lite-rg" }, "Apple 9 picker must omit default lite-rg choice")
        precondition(m4Settings.recipeSummary(effective: nil, fsrInstalled: true, redstoneInstalled: false).contains("FSR 4 Lite (RG)"))
        Settings.fsrNative = savedFsrNative
        Settings.fsrDefaultOnChip = savedFsrDefaultOnChip

        let savedRsDefaultOnChip = Settings.redstoneDefaultOnChip
        let savedFgSupport = Settings.frameGeneration
        Settings.frameGeneration = true
        let rsSettings = Settings(exe: exe.path, folder: temp.path)
        Settings.redstoneDefaultOnChip = true
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: true) == "AMD Redstone (default)")
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: false) == "MetalFX (default)")
        precondition(rsSettings.isRedstoneActive(redstoneInstalled: true))
        precondition(!rsSettings.isRedstoneActive(redstoneInstalled: false))
        precondition(!rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_METALFX_FG_CLEAN" }, "Redstone default on Apple 9+ must hide MetalFX FG clean-up option")
        precondition(rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_MULTIPLIER" }, "Redstone default on Apple 9+ must show Frame multiplier")
        precondition(rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_REDSTONE_NEURAL" }, "Redstone default on Apple 9+ must show Redstone Neural Engine")
        precondition(rsSettings.activeOptions(redstoneInstalled: false).contains { $0.id == "HAYT_METALFX_FG_CLEAN" }, "MetalFX FG default must keep FG clean-up option visible")
        precondition(!rsSettings.activeOptions(redstoneInstalled: false).contains { $0.id == "HAYT_FG_MULTIPLIER" }, "MetalFX FG default must hide Frame multiplier")
        precondition(!rsSettings.activeOptions(redstoneInstalled: false).contains { $0.id == "HAYT_REDSTONE_NEURAL" }, "MetalFX FG default must hide Redstone Neural Engine")
        var rsMultSettings = rsSettings
        rsMultSettings.values["HAYT_FG_MULTIPLIER"] = "3"
        rsMultSettings.values["HAYT_REDSTONE_NEURAL"] = "worker"
        precondition(rsMultSettings.environment["HAYT_FG_MULTIPLIER"] == "3", "Redstone multiplier must pass through environment")
        precondition(rsMultSettings.environment["HAYT_REDSTONE_NEURAL"] == "worker", "Redstone ANE mode must pass through environment")
        precondition(rsMultSettings.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("Redstone FG · ANE"), "Recipe summary must show ANE when active")
        rsMultSettings.values["HAYT_METALFX_FG"] = "1"
        precondition(!rsMultSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_MULTIPLIER" }, "MetalFX FG must hide Frame multiplier")
        precondition(!rsMultSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_REDSTONE_NEURAL" }, "MetalFX FG must hide Redstone Neural Engine")
        precondition(rsMultSettings.environment["HAYT_FG_MULTIPLIER"] == nil, "MetalFX FG must omit HAYT_FG_MULTIPLIER")
        precondition(rsMultSettings.environment["HAYT_REDSTONE_NEURAL"] == nil, "MetalFX FG must omit HAYT_REDSTONE_NEURAL")
        Settings.redstoneDefaultOnChip = false
        precondition(rsSettings.frameGenerationDefault(redstoneInstalled: true) == "MetalFX (default)")
        precondition(!rsSettings.isRedstoneActive(redstoneInstalled: true))
        precondition(rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_METALFX_FG_CLEAN" })
        precondition(!rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_MULTIPLIER" })
        precondition(!rsSettings.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_REDSTONE_NEURAL" })
        Settings.redstoneDefaultOnChip = savedRsDefaultOnChip
        Settings.frameGeneration = savedFgSupport

        // 5b. Mast 1.0.40 fail-open version gating & dual-app resolution
        precondition(Settings.mastVersionLessThan("1.0.3", "1.0.40"))
        precondition(Settings.mastVersionLessThan("1.0.39", "1.0.40"))
        precondition(!Settings.mastVersionLessThan("1.0.40", "1.0.40"))
        precondition(!Settings.mastVersionLessThan("1.0.41", "1.0.40"))
        precondition(!Settings.mastVersionLessThan("1.1.0", "1.0.40"))
        precondition(!Settings.mastVersionLessThan("2.0.0", "1.0.40"))
        precondition(!Settings.mastVersionLessThan("", "1.0.40"), "empty version must fail open")
        precondition(!Settings.mastVersionLessThan("1.0.40-beta", "1.0.40"), "non-numeric version must fail open")
        precondition(!Settings.mastVersionLessThan("dev", "1.0.40"), "custom dev version must fail open")

        func makeFakeMastApp(_ name: String, version: String?) throws -> String {
            let app = temp.appendingPathComponent(name)
            let fw = app.appendingPathComponent("Contents/Frameworks/mast.framework")
            let helper = fw.appendingPathComponent("Versions/Current/Helpers/mast")
            try fm.createDirectory(at: helper.deletingLastPathComponent(), withIntermediateDirectories: true)
            try "#!/bin/sh\n".write(to: helper, atomically: true, encoding: .utf8)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helper.path)
            if let version {
                let plist = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>CFBundleShortVersionString</key><string>\(version)</string></dict></plist>"
                try plist.write(to: app.appendingPathComponent("Contents/Info.plist"), atomically: true, encoding: .utf8)
            }
            return fw.path
        }
        let cleanRepo = temp.appendingPathComponent("clean-repo")
        try fm.createDirectory(at: cleanRepo, withIntermediateDirectories: true)
        let oldMastFw = try makeFakeMastApp("OldMast.app", version: "1.0.3")
        let newMastFw = try makeFakeMastApp("NewMast.app", version: "1.0.40")
        let noPlistFw = try makeFakeMastApp("NoPlistMast.app", version: nil)
        precondition(Settings.stockMastAppVersion(root: cleanRepo, systemFrameworkRoots: [oldMastFw]) == "1.0.3")
        precondition(Settings.mastNeedsUpgrade(root: cleanRepo, systemFrameworkRoots: [oldMastFw]), "stock Mast 1.0.3 must require upgrade")
        precondition(!Settings.mastNeedsUpgrade(root: cleanRepo, systemFrameworkRoots: [newMastFw]), "stock Mast 1.0.40 must not require upgrade")
        precondition(!Settings.mastNeedsUpgrade(root: cleanRepo, systemFrameworkRoots: [noPlistFw]), "missing Info.plist must fail open")
        precondition(!Settings.mastNeedsUpgrade(root: cleanRepo, systemFrameworkRoots: [oldMastFw, newMastFw]), "newer Mast 1.0.40 alongside older 1.0.3 must satisfy version gate")
        precondition(!Settings.mastNeedsUpgrade(root: repo, systemFrameworkRoots: [oldMastFw]), "local target/mast/mast.framework dev build must bypass stock Mast.app gate")
        let bumpedRepo = temp.appendingPathComponent("bumped-repo")
        try fm.createDirectory(at: bumpedRepo.appendingPathComponent("tools/macos"), withIntermediateDirectories: true)
        try "#!/bin/zsh\nMAST_VERSION=\"1.0.45\"\n".write(
            to: bumpedRepo.appendingPathComponent("tools/macos/install-mast.sh"),
            atomically: true,
            encoding: .utf8
        )
        precondition(Settings.readPinnedMastVersion(root: bumpedRepo) == "1.0.45", "pinned Mast version must be read dynamically from install-mast.sh")
        precondition(Settings.mastNeedsUpgrade(root: bumpedRepo, systemFrameworkRoots: [newMastFw]), "1.0.40 must require upgrade when install-mast.sh bumps MAST_VERSION to 1.0.45")

        // 5c. /Applications/Hayt.app symlink & moved-copy root resolution
        let fakeRoot = temp.appendingPathComponent("HaytRoot")
        let fakeAppInRoot = fakeRoot.appendingPathComponent("Hayt.app")
        try fm.createDirectory(at: fakeAppInRoot.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        try Data().write(to: fakeRoot.appendingPathComponent(".hayt-root"))
        try "#!/bin/zsh\n".write(to: fakeRoot.appendingPathComponent("setup.sh"), atomically: true, encoding: .utf8)
        let fakeAppsDir = temp.appendingPathComponent("FakeApplications")
        try fm.createDirectory(at: fakeAppsDir, withIntermediateDirectories: true)
        let fakeSavedRoot = temp.appendingPathComponent("saved-root-path.txt")
        let symlinkApp = fakeAppsDir.appendingPathComponent("Hayt.app")
        try fm.createSymbolicLink(at: symlinkApp, withDestinationURL: fakeAppInRoot)
        precondition(
            Settings.resolveRoot(bundleURL: symlinkApp, savedRootFile: fakeSavedRoot, persist: false).path == fakeRoot.resolvingSymlinksInPath().path,
            "Symlinked /Applications/Hayt.app must resolve to real Hayt root"
        )
        precondition(
            Settings.isLinkedInApplications(root: fakeRoot, searchDirs: [fakeAppsDir], savedRootFile: fakeSavedRoot),
            "Symlinked /Applications/Hayt.app must report inApplications=true"
        )
        try fm.removeItem(at: symlinkApp)
        precondition(
            !Settings.isLinkedInApplications(root: fakeRoot, searchDirs: [fakeAppsDir], savedRootFile: fakeSavedRoot),
            "Missing /Applications/Hayt.app must report inApplications=false"
        )
        let copiedApp = fakeAppsDir.appendingPathComponent("Hayt.app")
        try fm.createDirectory(at: copiedApp.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        let appPlist = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>CFBundleIdentifier</key><string>dev.hayt.launcher</string></dict></plist>"
        try appPlist.write(to: copiedApp.appendingPathComponent("Contents/Info.plist"), atomically: true, encoding: .utf8)
        precondition(Settings.saveRootPath(fakeRoot, to: fakeSavedRoot))
        precondition(
            Settings.resolveRoot(bundleURL: copiedApp, savedRootFile: fakeSavedRoot, persist: false).path == fakeRoot.resolvingSymlinksInPath().path,
            "Moved standalone /Applications/Hayt.app must resolve via saved root-path.txt"
        )
        precondition(
            Settings.isLinkedInApplications(root: fakeRoot, searchDirs: [fakeAppsDir], savedRootFile: fakeSavedRoot),
            "Moved standalone /Applications/Hayt.app pointing at root must report inApplications=true"
        )
        let translocatedApp = URL(fileURLWithPath: "/private/var/folders/xx/AppTranslocation/12345/d/Hayt.app")
        precondition(
            Settings.resolveRoot(bundleURL: translocatedApp, savedRootFile: fakeSavedRoot, persist: false).path.contains("/AppTranslocation/"),
            "AppTranslocation path must stay translocated so quarantine guidance still renders"
        )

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
        precondition(advancedExperimental.count == 11, "expected 11 curated advanced switches, got \(advancedExperimental.count)")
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

        // 10. Memory estimate decoding across simulated hosts
        if RunConfigBridge.cliBinary(root: cwd) != nil {
            let safe16 = RunConfigBridge.resolve(
                root: cwd, profile: "16gb-safe",
                hostOverride: "gpu=apple10,ram=16,macos=27,runtime=mast"
            )
            let sx16 = RunConfigBridge.resolve(
                root: cwd, profile: "seriesx-1440p-rt",
                hostOverride: "gpu=apple10,ram=16,macos=27,runtime=mast"
            )
            let sx64 = RunConfigBridge.resolve(
                root: cwd, profile: "seriesx-1440p-rt",
                hostOverride: "gpu=apple9,ram=64,macos=27,runtime=mast"
            )
            precondition(safe16?.memory_estimate?.isComfortable == true, "16gb-safe on 16 GB must be comfortable")
            precondition(sx16?.memory_estimate?.isExceeds == true, "seriesx-1440p-rt on 16 GB must exceed budget")
            precondition(sx64?.memory_estimate?.isComfortable == true, "seriesx-1440p-rt on 64 GB must be comfortable")
            precondition((sx16?.memory_estimate?.breakdown.count ?? 0) >= 3)
            precondition(sx16?.memory_estimate?.fitHeadline(chipName: "M5", ramGB: 16).contains("M5") == true)
        }

        // 11. Intent presets, modified tracking, section reset, global search, and recipe summary
        var presetSet = Settings(exe: exe.path, folder: temp.path)
        presetSet.values[wineRuntime.id] = "arm64-fex"
        presetSet.values["HAYT_KEYMAP"] = "pc"
        presetSet.selectPreset("seriesx-1440p-rt")
        precondition(presetSet.activePresetID == "seriesx-1440p-rt")
        precondition(presetSet.selectedProfile == "seriesx-1440p-rt")
        precondition(presetSet.values[wineRuntime.id] == "arm64-fex", "selectPreset must preserve runtime")
        precondition(presetSet.values["HAYT_KEYMAP"] == "pc", "selectPreset must preserve controls")
        precondition(presetSet.exe == exe.path && presetSet.folder == temp.path, "selectPreset must preserve paths")

        presetSet.values["HAYT_DRAW_SCALE"] = "1"
        precondition(presetSet.activePresetID == "custom", "graphics override must switch preset to custom")
        precondition(presetSet.isModified("HAYT_DRAW_SCALE"))
        precondition(presetSet.modifiedCount(in: world) == 1)
        presetSet.resetSection(world)
        precondition(presetSet.modifiedCount(in: world) == 0)
        precondition(presetSet.activePresetID == "seriesx-1440p-rt")

        let foundMip = Settings.searchOptions("mip")
        precondition(foundMip.contains { $0.option.id == "HAYT_METAL_TEX_MIP_DROP" })
        let foundKey = Settings.searchOptions("HAYT_HEAT_HAZE")
        precondition(foundKey.count == 1 && foundKey.first?.page == .graphics)
        precondition(Settings.searchOptions("   ").isEmpty)

        let summary = presetSet.recipeSummary(effective: nil, fsrInstalled: false)
        precondition(summary.contains("1440p RT") && summary.contains("FEX"), "unexpected recipeSummary: \(summary)")

        // 12. SetupProgress parsing (ANSI stripping, monotonic steps, empty fallback)
        let mastEmpty = SetupProgress.parse(kind: .mast, output: "")
        precondition(mastEmpty.stepIndex == 0 && mastEmpty.totalSteps == 6 && mastEmpty.fraction == 0.06)
        precondition(mastEmpty.stageLabel == "Starting Mast setup…")

        let mastLog = """
        \u{001B}[36m==>\u{001B}[0m installing rustup with Homebrew
        ==> building x86_64 runtime (hayt-rt.exe)
        ==> verified Mast.app signature (TeamID TQK8H7V7RP)
           Compiling hayt-runtime v0.1.0
        """
        let mastParsed = SetupProgress.parse(kind: .mast, output: mastLog)
        precondition(mastParsed.stepIndex == 5, "expected monotonic step 5, got \(mastParsed.stepIndex)")
        precondition(mastParsed.totalSteps == 6)
        precondition(mastParsed.stageLabel == "Verified Mast.app signature (TeamID TQK8H7V7RP)", "got: \(mastParsed.stageLabel)")
        precondition(mastParsed.detailLine == "Compiling hayt-runtime v0.1.0")
        precondition(mastParsed.fraction > 0.8)

        let armLog = """
        ==> downloading llvm-mingw 20261202 (~120 MB)
        ==> configuring CrossArchitecture Wine prefix (target/wineprefix-arm64-play-crossarch)
        ==> building Hayt.app launcher
        """
        let armParsed = SetupProgress.parse(kind: .arm64, output: armLog)
        precondition(armParsed.stepIndex == 7 && armParsed.totalSteps == 7 && armParsed.fraction == 1.0)

        let fsrLog = "Downloading release v4.7\nCompiling shaders\nBuilding bridge\nFSR 4 ready\n"
        let fsrParsed = SetupProgress.parse(kind: .fsr, output: fsrLog)
        precondition(fsrParsed.stepIndex == 4 && fsrParsed.totalSteps == 4 && fsrParsed.fraction == 1.0)

        // 13. Setup action button copy & default Auto preset summary
        precondition(Settings.setupActionTitle(activeTranslator: "mast", mastInstalled: false, mastExternalBridgesOK: false) == "Install Mast")
        precondition(Settings.setupActionTitle(activeTranslator: "mast", mastInstalled: true, mastExternalBridgesOK: false) == "Upgrade Mast")
        precondition(Settings.setupActionTitle(activeTranslator: "mast", mastInstalled: true, mastExternalBridgesOK: true) == "Finish setup")
        precondition(Settings.setupActionTitle(activeTranslator: "crossarch", mastInstalled: false, mastExternalBridgesOK: false) == "Run ARM64 setup")

        let autoDefault = Settings(exe: exe.path, folder: temp.path)
        precondition(autoDefault.activePresetID == "default", "fresh default settings must select Auto preset")
        precondition(autoDefault.recipeSummary(effective: nil, fsrInstalled: false).hasPrefix("Auto · Series S"))

        // 14. Hardware-adaptive default profile & live open-apps memory headroom warnings
        let gb: UInt64 = 1_073_741_824
        let est24SX = EffectiveConfig.MemoryEstimate(
            low_mb: 11_960, high_mb: 14_594, working_set_mb: 18_240, effective_budget_mb: 18_240,
            host_ram_mb: 24 * 1024, status: "comfortable", headline: "", advice: "", breakdown: []
        )
        let clean24 = HostMemorySnapshot(physicalBytes: 24 * gb, usedBytes: 6 * gb, pressure: .normal)
        precondition(
            MemoryHeadroomWarning.evaluate(snapshot: clean24, estimate: est24SX, isSeriesX: true, raysOn: true, hostRamGB: 24) == nil,
            "clean 24 GB Mac should not show open-apps warning"
        )
        let busy24 = HostMemorySnapshot(physicalBytes: 24 * gb, usedBytes: 10 * gb, pressure: .normal)
        let warn24 = MemoryHeadroomWarning.evaluate(snapshot: busy24, estimate: est24SX, isSeriesX: true, raysOn: true, hostRamGB: 24)
        precondition(warn24?.severity == .warning && warn24?.fallbackProfileID == "series-s-1080p-rt" && warn24?.fallbackButtonTitle == "Switch to Series S")
        let crit24 = HostMemorySnapshot(physicalBytes: 24 * gb, usedBytes: 13 * gb, pressure: .normal)
        let warnCrit24 = MemoryHeadroomWarning.evaluate(snapshot: crit24, estimate: est24SX, isSeriesX: true, raysOn: true, hostRamGB: 24)
        precondition(warnCrit24?.severity == .critical && warnCrit24?.fallbackProfileID == "series-s-1080p-rt")

        let clean64 = HostMemorySnapshot(physicalBytes: 64 * gb, usedBytes: 34 * gb, pressure: .normal)
        let est64SX = EffectiveConfig.MemoryEstimate(
            low_mb: 14_100, high_mb: 18_100, working_set_mb: 53_000, effective_budget_mb: 53_000,
            host_ram_mb: 64 * 1024, status: "comfortable", headline: "", advice: "", breakdown: []
        )
        precondition(
            MemoryHeadroomWarning.evaluate(snapshot: clean64, estimate: est64SX, isSeriesX: true, raysOn: true, hostRamGB: 64) == nil,
            "64 GB Mac with ~30 GB free must not warn"
        )

        let est16RT = EffectiveConfig.MemoryEstimate(
            low_mb: 7_600, high_mb: 10_000, working_set_mb: 10_928, effective_budget_mb: 10_928,
            host_ram_mb: 16 * 1024, status: "tight", headline: "", advice: "", breakdown: []
        )
        let busy16 = HostMemorySnapshot(physicalBytes: 16 * gb, usedBytes: 8 * gb, pressure: .normal)
        let warn16RT = MemoryHeadroomWarning.evaluate(snapshot: busy16, estimate: est16RT, isSeriesX: false, raysOn: true, hostRamGB: 16)
        precondition(warn16RT?.fallbackProfileID == "16gb-safe" && warn16RT?.fallbackButtonTitle == "Switch to 16 GB Safe")
        let warn16Safe = MemoryHeadroomWarning.evaluate(snapshot: busy16, estimate: est16RT, isSeriesX: false, raysOn: false, hostRamGB: 16)
        precondition(warn16Safe != nil && warn16Safe?.fallbackProfileID == nil)

        if RunConfigBridge.cliBinary(root: cwd) != nil {
            let defM1Max = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple7,ram=32,macos=27,runtime=mast,tier=max,fanless=0")
            let defM5Air16 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple10,ram=16,macos=27,runtime=mast,tier=base,fanless=1")
            let defM5Air24 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple10,ram=24,macos=27,runtime=mast,tier=base,fanless=1")
            let defM4Pro24 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple9,ram=24,macos=27,runtime=mast,tier=pro,fanless=0")
            let defM5Pro24 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple10,ram=24,macos=27,runtime=mast,tier=pro,fanless=0")
            let defM4Max64 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple9,ram=64,macos=27,runtime=mast,tier=max,fanless=0")
            precondition(defM1Max?.env["HAYT_CONSOLE"] == "series-s" && defM1Max?.env["HAYT_RAYS"] == "0")
            precondition(defM1Max?.env["HAYT_CROWD_DENSITY"] == "0.3" && defM1Max?.env["HAYT_TRAFFIC_DENSITY"] == "0.3" && defM1Max?.env["HAYT_DRAW_SCALE"] == "0.5")
            precondition(defM5Air16?.env["HAYT_OUTPUT"] == "1280x720" && defM5Air16?.env["HAYT_RAYS"] == "0")
            precondition(defM5Air16?.env["HAYT_CROWD_DENSITY"] == "0.3" && defM5Air16?.env["HAYT_TRAFFIC_DENSITY"] == "0.3" && defM5Air16?.env["HAYT_DRAW_SCALE"] == "0.5")
            precondition(defM5Air24?.env["HAYT_OUTPUT"] == "1280x720" && defM5Air24?.env["HAYT_RAYS"] == "1")
            precondition(defM5Air24?.env["HAYT_CROWD_DENSITY"] == "0.5" && defM5Air24?.env["HAYT_TRAFFIC_DENSITY"] == "0.5" && defM5Air24?.env["HAYT_DRAW_SCALE"] == "0.7")
            precondition(defM4Pro24?.env["HAYT_CONSOLE"] == "series-s" && defM4Pro24?.env["HAYT_RAYS"] == "1")
            precondition(defM4Pro24?.env["HAYT_CROWD_DENSITY"] == "0.5" && defM4Pro24?.env["HAYT_TRAFFIC_DENSITY"] == "0.5" && defM4Pro24?.env["HAYT_DRAW_SCALE"] == "0.7")
            precondition(defM5Pro24?.env["HAYT_CONSOLE"] == "series-x" && defM5Pro24?.env["HAYT_OUTPUT"] == "1920x1080" && defM5Pro24?.env["HAYT_RAYS"] == "1")
            precondition(defM5Pro24?.env["HAYT_CROWD_DENSITY"] == "0.5" && defM5Pro24?.env["HAYT_TRAFFIC_DENSITY"] == "0.5" && defM5Pro24?.env["HAYT_DRAW_SCALE"] == "0.7")
            precondition(defM4Max64?.env["HAYT_CONSOLE"] == "series-x" && defM4Max64?.env["HAYT_OUTPUT"] == "2560x1440" && defM4Max64?.env["HAYT_RAYS"] == "1")
            precondition(defM4Max64?.env["HAYT_CROWD_DENSITY"] == "1.0" && defM4Max64?.env["HAYT_TRAFFIC_DENSITY"] == "1.0" && defM4Max64?.env["HAYT_DRAW_SCALE"] == "1.0")
            precondition(defM4Max64?.host.chip_tier == "max" && defM4Max64?.host.fanless == false)
            precondition(autoDefault.supportsOutput("2560x1440", effective: defM4Max64), "default Series X must unlock 1440p")
            precondition(autoDefault.recipeSummary(effective: defM4Max64, fsrInstalled: false).hasPrefix("Auto · Series X"))
        }

        // 15. Skip movies picker, Low Power Mode snapshot field, and reorganized page targets
        guard let skipOpt = quick.first(where: { $0.id == "HAYT_SKIP_MOVIES" }) else {
            fatalError("missing HAYT_SKIP_MOVIES in quick")
        }
        precondition(skipOpt.defaultLabel == "Off (default)")
        var movieSet = Settings(exe: exe.path, folder: temp.path)
        movieSet.values["HAYT_SKIP_MOVIES"] = "intro"
        precondition(movieSet.environment["HAYT_SKIP_MOVIES"] == "intro")
        movieSet.values["HAYT_SKIP_MOVIES"] = "all"
        precondition(movieSet.environment["HAYT_SKIP_MOVIES"] == "all")
        movieSet.selectPreset("seriesx-1440p-rt")
        precondition(movieSet.values["HAYT_SKIP_MOVIES"] == "all", "selectPreset must preserve HAYT_SKIP_MOVIES")
        precondition(Settings.searchOptions("intro").contains { $0.option.id == "HAYT_SKIP_MOVIES" && $0.page == .play })
        let skipByKey = Settings.searchOptions("HAYT_SKIP_MOVIES")
        precondition(skipByKey.count == 1 && skipByKey.first?.page == .play)
        guard let keysOpt = quick.first(where: { $0.id == "HAYT_KEYS" }) else {
            fatalError("missing HAYT_KEYS in quick")
        }
        precondition(keysOpt.defaultLabel == "Off (default)")
        precondition(keysOpt.choices.first?.0 == "menu:Enter")
        movieSet.values["HAYT_KEYS"] = "menu:Enter"
        precondition(movieSet.environment["HAYT_KEYS"] == "menu:Enter")
        movieSet.selectPreset("seriesx-1440p-rt")
        precondition(movieSet.values["HAYT_KEYS"] == "menu:Enter", "selectPreset must preserve HAYT_KEYS")
        let keysByKey = Settings.searchOptions("HAYT_KEYS")
        precondition(keysByKey.count == 1 && keysByKey.first?.page == .play)
        precondition(Settings.searchOptions("HAYT_WINE_RUNTIME").first?.page == .system)
        precondition(Settings.searchOptions("HAYT_METAL_TEX_MIP_DROP").first?.page == .advanced)
        precondition(Settings.searchOptions("HAYT_METAL_HUD_SCALE").first?.page == .graphics)
        precondition(Settings.searchOptions("HAYT_WAIT_FOR_CULL").first?.page == .advanced)
        precondition(!quick.contains { $0.id == "HAYT_APP" }, "HAYT_APP must not appear on Play")
        precondition(!quick.contains { ["HAYT_CONSOLE", "HAYT_OUTPUT", "RAYS", "HAYT_PROFILE"].contains($0.id) }, "quick must only contain Play launch preferences")
        precondition(coreGraphics.map(\.id) == ["HAYT_CONSOLE", "HAYT_OUTPUT", "RAYS"], "coreGraphics must hold Console, Output, and Lighting")
        precondition(Settings.searchOptions("HAYT_CONSOLE").first?.page == .graphics)
        precondition(Settings.searchOptions("HAYT_OUTPUT").first?.page == .graphics)
        precondition(Settings.searchOptions("RAYS").first { $0.option.id == "RAYS" }?.page == .graphics)
        let allIDs = allOptions.map(\.id)
        precondition(Set(allIDs).count == allIDs.count, "duplicate option IDs in allOptions")
        precondition(allIDs.contains("HAYT_PROFILE"), "missing HAYT_PROFILE from allOptions")
        for opt in coreGraphics + overlayOptions + controlsPrimary + controlsMore + advancedDisplayFixes + advancedMemoryOptions + advancedDiagnostics {
            precondition(allIDs.contains(opt.id), "missing \(opt.id) from allOptions")
        }
        for key in ["HAYT_PREWARM", "HAYT_PRO_LOOK", "HAYT_WAIT_FOR_CULL", "HAYT_HDR"] {
            let opt = allOptions.first { $0.id == key }
            precondition(opt != nil && !opt!.detail.isEmpty, "missing detail popover text for \(key)")
        }
        precondition(!HostMemorySnapshot(physicalBytes: 24 * gb, usedBytes: 6 * gb, pressure: .normal).lowPowerMode)
        precondition(HostMemorySnapshot(physicalBytes: 24 * gb, usedBytes: 6 * gb, pressure: .normal, lowPowerMode: true).lowPowerMode)

        // 16. Auto-prewarm progress parsing, gate states, settings, and EffectiveConfig.shader_hash
        let sProg = PrewarmProgress.parse(line: "hayt-prewarm: stage=shaders done=1240 total=2500 pct=49 elapsed_s=17")
        precondition(sProg?.stage == "shaders" && sProg?.done == 1240 && sProg?.total == 2500 && sProg?.pct == 49 && sProg?.elapsedSeconds == 17)
        precondition(sProg?.fraction != nil && abs((sProg?.fraction ?? 0) - 0.496) < 0.001)
        precondition(sProg?.stageTitle == "Preparing base shaders & Metal IR")

        let pProg = PrewarmProgress.parse(line: "hayt-prewarm: stage=pipelines done=100 total=200 pct=50 elapsed_s=8")
        precondition(pProg?.stage == "pipelines" && pProg?.stageTitle == "Building Metal pipelines")

        let dProg = PrewarmProgress.parse(line: "hayt-prewarm: stage=done warm=1")
        precondition(dProg?.stage == "done" && dProg?.pct == 100 && dProg?.fraction == 1.0)
        precondition(dProg?.stageTitle == "Base shaders ready")
        precondition(dProg?.detailLine.contains("first sight") == true)
        precondition(PrewarmProgress.parse(line: "unrelated stderr output") == nil)

        for key in ["HAYT_CONSOLE", "RAYS"] {
            let opt = coreGraphics.first { $0.id == key }
            precondition(opt?.badges.contains(.retranslatesShaders) == true, "expected .retranslatesShaders badge on \(key)")
        }

        precondition(!PrewarmGateState.idle.blocksDirectLaunch)
        precondition(!PrewarmGateState.warm.blocksDirectLaunch)
        precondition(PrewarmGateState.checking.blocksDirectLaunch)
        precondition(PrewarmGateState.coldPending(secondsRemaining: 5).blocksDirectLaunch)
        precondition(PrewarmGateState.warming(sProg).blocksDirectLaunch && PrewarmGateState.warming(sProg).isWarming)
        precondition(PrewarmGateState.failed("boom").blocksDirectLaunch)
        precondition(!PrewarmGateState.idle.showsStatusCard)
        precondition(!PrewarmGateState.warm.showsStatusCard)
        precondition(!PrewarmGateState.checking.showsStatusCard)
        precondition(PrewarmGateState.coldPending(secondsRemaining: 5).showsStatusCard)
        precondition(PrewarmGateState.warming(sProg).showsStatusCard)
        precondition(PrewarmGateState.failed("boom").showsStatusCard)

        var pwSet = Settings(exe: exe.path, folder: temp.path)
        precondition(!pwSet.prewarmDisabled)
        pwSet.values["HAYT_PREWARM"] = "auto"
        precondition(!pwSet.prewarmDisabled)
        pwSet.values["HAYT_PREWARM"] = "full"
        precondition(!pwSet.prewarmDisabled)
        for offVal in ["0", "off", "OFF", "false", "no", "skip"] {
            pwSet.values["HAYT_PREWARM"] = offVal
            precondition(pwSet.prewarmDisabled, "expected prewarmDisabled for \(offVal)")
        }
        pwSet.values["HAYT_PREWARM"] = nil
        pwSet.values[runProfile.id] = "seriesx-1440p-rt"
        let autoProc = pwSet.autoPrewarmProcess(root: repo, backgroundJobs: 6)
        precondition(autoProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "auto", "--jobs", "6", "--runtime", "mast", exe.path])
        precondition(autoProc.environment?["HAYT_PREWARM"] == "auto")
        let fullProc = pwSet.autoPrewarmProcess(root: repo, backgroundJobs: nil)
        precondition(fullProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "auto", "--runtime", "mast", exe.path])
        let pipeProc = pwSet.prewarmProcess(root: repo, mode: "pipelines", backgroundJobs: nil)
        precondition(pipeProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "pipelines", "--runtime", "mast", exe.path])
        let recentProc = pwSet.prewarmProcess(root: repo, mode: "recent", backgroundJobs: 4)
        precondition(recentProc.arguments == ["prewarm", "--profile", "seriesx-1440p-rt", "--mode", "recent", "--jobs", "4", "--runtime", "mast", exe.path])

        if RunConfigBridge.cliBinary(root: cwd) != nil {
            let baseCfg = RunConfigBridge.resolve(root: cwd, profile: "seriesx-1440p-rt", overrides: ["HAYT_OUTPUT": "1920x1080"])
            let wideCfg = RunConfigBridge.resolve(root: cwd, profile: "seriesx-1440p-rt", overrides: ["HAYT_OUTPUT": "2304x1440"])
            precondition(baseCfg?.shader_hash != nil && baseCfg?.shader_hash?.count == 8)
            precondition(baseCfg?.shader_hash == wideCfg?.shader_hash, "shader_hash must ignore HAYT_OUTPUT")

            // 17. 24 GB guardrails and exceeds crash tier
            let m5Pro24 = RunConfigBridge.resolve(root: cwd, profile: "default", hostOverride: "gpu=apple10,ram=24,macos=27,runtime=mast,tier=pro,fanless=0")
            precondition(m5Pro24?.env["HAYT_METAL_GOVERNOR"] == "1")
            precondition(m5Pro24?.env["HAYT_LEAN_SHADERS"] == "1")
            precondition(m5Pro24?.env["HAYT_SPILL_SHADERS"] == "1")
            precondition(m5Pro24?.env["HAYT_DIRECT_TEXTURES"] == "1")

            let sx16 = RunConfigBridge.resolve(root: cwd, profile: "seriesx-1440p-rt", hostOverride: "gpu=apple10,ram=16,macos=27,runtime=mast,tier=base,fanless=1")
            precondition(sx16?.memory_estimate?.isExceeds == true, "Series X 1440p RT on 16 GB must be exceeds")
            precondition((sx16?.memory_estimate?.overflowMB ?? 0) > 0)
            precondition(sx16?.memory_estimate?.fitHeadline(chipName: "M5", ramGB: 16).contains("likely to crash") == true)
        }

        let estExceeds16 = EffectiveConfig.MemoryEstimate(
            low_mb: 11_800, high_mb: 14_400, overflow_mb: 3_472, working_set_mb: 10_928, effective_budget_mb: 10_928,
            host_ram_mb: 16 * 1024, status: "exceeds", headline: "", advice: "", breakdown: []
        )
        let clean16 = HostMemorySnapshot(physicalBytes: 16 * gb, usedBytes: 3 * gb, pressure: .normal)
        let crashWarn = MemoryHeadroomWarning.evaluate(snapshot: clean16, estimate: estExceeds16, isSeriesX: true, raysOn: true, hostRamGB: 16)
        precondition(crashWarn?.severity == .critical && crashWarn?.isLikelyCrash == true)
        precondition(crashWarn?.fallbackProfileID == "16gb-safe" && crashWarn?.fallbackButtonTitle == "Switch to 16 GB Safe")

        // 18. Settings backward-compatible decoding, allowOverMemoryLaunch, and preset RAM requirements
        let legacyJSON = #"{"exe":"/tmp/Title.exe","folder":"/tmp","profile":"","keepLog":false,"values":{},"extra":{}}"#
        let decodedLegacy = try JSONDecoder().decode(Settings.self, from: Data(legacyJSON.utf8))
        precondition(!decodedLegacy.allowOverMemoryLaunch, "legacy settings JSON must default allowOverMemoryLaunch to false")

        let unlocked = Settings(exe: exe.path, folder: temp.path, allowOverMemoryLaunch: true)
        let roundTrip = try JSONDecoder().decode(Settings.self, from: try JSONEncoder().encode(unlocked))
        precondition(roundTrip.allowOverMemoryLaunch)
        precondition(!roundTrip.environment.keys.contains { $0.contains("OVER_MEMORY") })

        precondition(Settings.recommendedMinRAMGB(forProfile: "default") == nil)
        precondition(Settings.recommendedMinRAMGB(forProfile: "16gb-safe") == nil)
        precondition(Settings.recommendedMinRAMGB(forProfile: "series-s-1080p-rt") == nil)
        precondition(Settings.recommendedMinRAMGB(forProfile: "seriesx-1440p-rt") == 24)
        precondition(Settings.recommendedMinRAMGB(forProfile: "seriesx-1440p-pro-rt") == 32)
        precondition(Settings.recommendedMinRAMGB(forProfile: "seriesx-4k-pro-rt") == 32)
        precondition(curatedPresets.first { $0.id == "seriesx-1440p-rt" }?.minRAMGB == 24)
        precondition(curatedPresets.first { $0.id == "seriesx-1440p-pro-rt" }?.minRAMGB == 32)

        // 19. AMD Redstone FG defaults, recipe summary, installer process, and progress parser
        let savedRedstoneDefault = Settings.redstoneDefaultOnChip
        Settings.redstoneDefaultOnChip = true
        var rsSet = Settings(exe: exe.path, folder: temp.path)
        precondition(rsSet.frameGenerationDefault(redstoneInstalled: false) == "MetalFX (default)")
        precondition(rsSet.frameGenerationDefault(redstoneInstalled: true) == "AMD Redstone (default)")
        Settings.redstoneDefaultOnChip = false
        precondition(rsSet.frameGenerationDefault(redstoneInstalled: true) == "MetalFX (default)")
        Settings.redstoneDefaultOnChip = savedRedstoneDefault

        rsSet.values["HAYT_METALFX_FG"] = "redstone"
        precondition(rsSet.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("Redstone FG"))
        let rsProc = Settings.redstoneProcess(root: repo)
        precondition(rsProc.arguments == [repo.appendingPathComponent("bridge/redstone/install.sh").path])
        let rsProg = SetupProgress.parse(kind: .redstone, output: "redstone: downloading AMD FidelityFX SDK 2.4.0\nredstone: running GPU smoke test (smoke.sh --json)\n")
        precondition(rsProg.stepIndex == 3 && rsProg.totalSteps == 4)

        // 20. Target frame-rate cap (HAYT_FPS_CAP), FG multiplier copy, and new built-in profiles
        let fpsCapOpt = allOptions.first { $0.id == "HAYT_FPS_CAP" }
        precondition(fpsCapOpt != nil, "HAYT_FPS_CAP option must be exposed in Graphics")
        precondition(fpsCapOpt?.defaultLabel == "Game default (30 native)")
        precondition(fpsCapOpt?.choices.contains { $0.0 == "uncapped" } == true, "HAYT_FPS_CAP must expose uncapped choice")
        precondition(!Settings.presetControlledKeys.contains("HAYT_FPS_CAP"), "HAYT_FPS_CAP must survive preset switching")

        var uncapSet = Settings(exe: exe.path, folder: temp.path)
        uncapSet.values["HAYT_METALFX_FG"] = "redstone"
        uncapSet.values["HAYT_FPS_CAP"] = "uncapped"
        precondition(uncapSet.fpsCapUncapped)
        precondition(!uncapSet.fgPausedByFpsCap)
        precondition(uncapSet.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("Uncapped FPS"))

        // 20b. Legacy SDK loader parsing and CrossArch guard copy
        let legacyOtool = """
        Load command 10
              cmd LC_BUILD_VERSION
          cmdsize 32
         platform 1
            minos 12.0
              sdk 12.3
        Load command 11
        """
        let modernOtool = """
        Load command 11
              cmd LC_BUILD_VERSION
          cmdsize 32
         platform 1
            minos 27.2
              sdk 27.2
        Load command 12
        """
        precondition(Settings.parseLoaderSdkMajor(otoolOutput: legacyOtool) == 12)
        precondition(Settings.parseLoaderSdkMajor(otoolOutput: modernOtool) == 27)
        precondition(Settings.parseLoaderSdkMajor(otoolOutput: "is not an object file\n") == nil)
        precondition(
            uncapSet.runtimeLabel("arm64-crossarch", "Apple CrossArch", arm64Installed: true, crossArch: true, mastInstalled: true, legacyLoader: true).contains("SDK 13+"),
            "legacy loader must label CrossArch as needing SDK 13+ loader"
        )
        precondition(
            uncapSet.runtimeHint(arm64Installed: true, crossArch: true, mastInstalled: false, legacyLoader: true).contains("FEX-darwin"),
            "legacy loader hint must explain FEX-only support"
        )
        precondition(
            uncapSet.runtimeLabel("arm64-fex", "FEX-darwin", arm64Installed: true, crossArch: false, mastInstalled: true).contains("not recommended"),
            "installed FEX runtime label must indicate not recommended"
        )
        precondition(
            uncapSet.runtimeLabel("arm64-crossarch", "Apple CrossArch", arm64Installed: true, crossArch: true, mastInstalled: true, legacyLoader: false).contains("not recommended"),
            "installed CrossArch runtime label must indicate not recommended"
        )
        precondition(
            uncapSet.runtimeHint(arm64Installed: false, crossArch: false, mastInstalled: true).lowercased().contains("not recommended"),
            "Mast-ready runtime hint must mark Native ARM64 Wine as not recommended"
        )

        // 20c. Storage cleanup report decoding and byte formatting
        precondition(Settings.formatByteCount(0) == "0 MB")
        precondition(Settings.formatByteCount(512 * 1_048_576) == "512 MB")
        precondition(Settings.formatByteCount(12_884_901_888) == "12.0 GB")
        let cleanJSON = """
        {"applied":false,"mast_ready":true,"build_bytes":1073741824,"wine_build_bytes":536870912,"cargo_build_bytes":536870912,"wine_runtime_bytes":2147483648,"freed_bytes":0,"items":[{"category":"wine_build","label":"Wine build dir","path":"/tmp/x","bytes":536870912,"removed":false}],"errors":[]}
        """.data(using: .utf8)!
        let decodedClean = try JSONDecoder().decode(StorageCleanupReport.self, from: cleanJSON)
        precondition(decodedClean.build_bytes == 1_073_741_824 && decodedClean.wine_runtime_bytes == 2_147_483_648 && decodedClean.items.count == 1)

        let fgMultOpt = allOptions.first { $0.id == "HAYT_FG_MULTIPLIER" }
        precondition(fgMultOpt != nil)
        precondition(fgMultOpt!.choices.contains { $0.0 == "2" && $0.1.contains("Recommended") })
        precondition(fgMultOpt!.choices.contains { $0.0 == "auto" && $0.1.contains("Auto (Match display Hz)") })
        precondition(!fgMultOpt!.choices.contains { $0.1.localizedCaseInsensitiveContains("experimental") })
        precondition(!fgMultOpt!.hint.localizedCaseInsensitiveContains("experimental"))

        var autoMultSet = Settings(exe: exe.path, folder: temp.path)
        precondition(autoMultSet.values["HAYT_FG_MULTIPLIER"] == nil && autoMultSet.environment["HAYT_FG_MULTIPLIER"] == nil, "Auto multiplier must remain opt-in")
        autoMultSet.values["HAYT_METALFX_FG"] = "redstone"
        autoMultSet.values["HAYT_FG_MULTIPLIER"] = "auto"
        precondition(autoMultSet.environment["HAYT_FG_MULTIPLIER"] == "auto")
        precondition(autoMultSet.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("Redstone FG · Auto"))
        autoMultSet.values["HAYT_METALFX_FG"] = "1"
        precondition(autoMultSet.environment["HAYT_FG_MULTIPLIER"] == nil, "MetalFX FG must omit HAYT_FG_MULTIPLIER=auto")
        autoMultSet.values["HAYT_METALFX_FG"] = "redstone"
        autoMultSet.values["HAYT_FPS_CAP"] = "40"
        precondition(!autoMultSet.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_MULTIPLIER" })

        let fgExtrapOpt = allOptions.first { $0.id == "HAYT_FG_EXTRAPOLATE" }
        precondition(fgExtrapOpt != nil)
        precondition(fgExtrapOpt!.badges.contains(.experimental))
        var extrapSet = Settings(exe: exe.path, folder: temp.path)
        precondition(extrapSet.values["HAYT_FG_EXTRAPOLATE"] == nil && extrapSet.environment["HAYT_FG_EXTRAPOLATE"] == nil, "Extrapolation must remain off by default")
        extrapSet.values["HAYT_METALFX_FG"] = "redstone"
        precondition(extrapSet.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_EXTRAPOLATE" })
        extrapSet.values["HAYT_FG_EXTRAPOLATE"] = "1"
        precondition(extrapSet.environment["HAYT_FG_EXTRAPOLATE"] == "1")
        precondition(extrapSet.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("Redstone FG · Extrap"))
        extrapSet.values["HAYT_METALFX_FG"] = "1"
        precondition(!extrapSet.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_EXTRAPOLATE" })
        precondition(extrapSet.environment["HAYT_FG_EXTRAPOLATE"] == nil, "MetalFX FG must omit HAYT_FG_EXTRAPOLATE")
        extrapSet.values["HAYT_METALFX_FG"] = "redstone"
        extrapSet.values["HAYT_FPS_CAP"] = "40"
        precondition(!extrapSet.activeOptions(redstoneInstalled: true).contains { $0.id == "HAYT_FG_EXTRAPOLATE" })

        var capSet = Settings(exe: exe.path, folder: temp.path)
        capSet.values["HAYT_METALFX_FG"] = "redstone"
        capSet.values["HAYT_FG_MULTIPLIER"] = "3"
        capSet.values["HAYT_REDSTONE_NEURAL"] = "worker"
        capSet.values["HAYT_FPS_CAP"] = "40"
        precondition(capSet.fgPausedByFpsCap)
        let capActiveIDs = Set(capSet.activeOptions(redstoneInstalled: true).map(\.id))
        precondition(capActiveIDs.contains("HAYT_METALFX_FG"), "FG row must stay visible (paused) below 60 FPS")
        precondition(!capActiveIDs.contains("HAYT_FG_MULTIPLIER"))
        precondition(!capActiveIDs.contains("HAYT_REDSTONE_NEURAL"))
        precondition(capSet.recipeSummary(effective: nil, fsrInstalled: false, redstoneInstalled: true).contains("40 FPS cap"))
        let benchProc = capSet.process(root: repo, benchmarkMode: true)
        precondition(benchProc.environment?["HAYT_FPS_CAP"] == "0", "benchmark mode must clear HAYT_FPS_CAP")
        capSet.selectPreset("performance-1080p-rt")
        precondition(capSet.values["HAYT_FPS_CAP"] == "40", "selectPreset must preserve HAYT_FPS_CAP")

        for profID in ["max-fps-720p", "max-fps-1080p", "performance-1080p-rt"] {
            precondition(runProfile.choices.contains { $0.0 == profID }, "missing runProfile choice \(profID)")
            precondition(Settings.recommendedMinRAMGB(forProfile: profID) == nil)
        }

        // 21. Non-destructive Custom preset snapshot capture and restore
        var customSet = Settings(exe: exe.path, folder: temp.path)
        precondition(customSet.captureCustomSnapshot() == nil, "clean Auto preset must not capture a Custom snapshot")
        customSet.selectPreset("seriesx-1440p-rt")
        precondition(customSet.captureCustomSnapshot() == nil, "clean curated preset must not capture a Custom snapshot")
        customSet.values["HAYT_PROFILE"] = "seriesx-1440p-high-rt"
        customSet.values["HAYT_OUTPUT"] = "2304x1440"
        customSet.values["HAYT_CROWD_DENSITY"] = "0.8"
        customSet.values["HAYT_FPS_CAP"] = "60"
        customSet.values["HAYT_KEYMAP"] = "xbox"
        let snap = customSet.captureCustomSnapshot()
        precondition(snap != nil, "Custom settings must produce a snapshot")
        precondition(snap?.profile == "seriesx-1440p-high-rt")
        precondition(snap?.overrides["HAYT_OUTPUT"] == "2304x1440")
        precondition(snap?.overrides["HAYT_CROWD_DENSITY"] == "0.8")
        precondition(snap?.overrides["HAYT_FPS_CAP"] == nil, "non-preset choices stay outside the Custom snapshot")

        // Switch away to Auto, then to 1440p RT, then restore Custom.
        customSet.selectPreset("default")
        precondition(customSet.captureCustomSnapshot() == nil)
        customSet.selectPreset("seriesx-1440p-rt")
        customSet.values["HAYT_FPS_CAP"] = "40"
        customSet.restoreCustomSnapshot(snap!)
        precondition(customSet.activePresetID == "custom")
        precondition(customSet.selectedProfile == "seriesx-1440p-high-rt")
        precondition(customSet.values["HAYT_OUTPUT"] == "2304x1440")
        precondition(customSet.values["HAYT_CROWD_DENSITY"] == "0.8")
        precondition(customSet.values["HAYT_FPS_CAP"] == "40", "restoreCustomSnapshot must preserve non-preset choices")
        precondition(customSet.values["HAYT_KEYMAP"] == "xbox")

        // 22. Multi-step prewarm progress labeling
        let shProg = PrewarmProgress(stage: "shaders", done: 1200, total: 25000, pct: 5, elapsedSeconds: 9)
        let shScan = PrewarmProgress(stage: "shaders", done: 0, total: 0, pct: 0, elapsedSeconds: 2)
        let plIndex = PrewarmProgress(stage: "pipelines", done: 0, total: 0, pct: 0, elapsedSeconds: 4)
        let plBuild = PrewarmProgress(stage: "pipelines", done: 50, total: 100, pct: 50, elapsedSeconds: 12)
        precondition(shProg.stepInfo(mode: "auto", hasEarlyPipelines: false) == nil)
        precondition(shProg.stepInfo(mode: "auto", hasEarlyPipelines: true).map { $0 == (1, 2) } == true)
        precondition(plIndex.stepInfo(mode: "auto", hasEarlyPipelines: true).map { $0 == (2, 2) } == true)
        precondition(plBuild.stepInfo(mode: "auto", hasEarlyPipelines: false).map { $0 == (2, 2) } == true)
        precondition(shProg.stepInfo(mode: "pipelines", hasEarlyPipelines: false).map { $0 == (1, 2) } == true)
        precondition(plBuild.stepInfo(mode: "pipelines", hasEarlyPipelines: false).map { $0 == (2, 2) } == true)
        precondition(plBuild.stepInfo(mode: "recent", hasEarlyPipelines: true) == nil)
        precondition(plIndex.detailLine == "Indexing pipelines… · 4s")
        precondition(shScan.detailLine == "Scanning shaders… · 2s")

        // 23. HAYT_METAL_RECT_VERTEX toggle isolation (zero baseline env leak)
        var rvSet = Settings(exe: exe.path, folder: temp.path)
        precondition(!rvSet.isRectVertexEnabled)
        precondition(rvSet.environment["HAYT_METAL_RECT_VERTEX"] == nil, "unset rect-vertex must not leak into env")
        rvSet.setRectVertexTestEnabled(true)
        precondition(rvSet.isRectVertexEnabled)
        precondition(rvSet.environment["HAYT_METAL_RECT_VERTEX"] == "1")
        rvSet.setRectVertexTestEnabled(false)
        precondition(!rvSet.isRectVertexEnabled)
        precondition(rvSet.environment["HAYT_METAL_RECT_VERTEX"] == nil, "disabled rect-vertex must be omitted from env")

        // 24. HAYT_METAL_BOUNDS=nobounds_compute + HAYT_METAL_NULL_GUARD isolation (zero baseline env leak)
        var nbSet = Settings(exe: exe.path, folder: temp.path)
        precondition(!nbSet.isNoBoundsComputeEnabled)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == nil, "unset bounds must not leak into env")
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == nil, "unset null guard must not leak into env")
        nbSet.setNoBoundsComputeTestEnabled(true)
        precondition(nbSet.isNoBoundsComputeEnabled)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == "nobounds_compute")
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == "1")
        nbSet.setNoBoundsComputeTestEnabled(false)
        precondition(!nbSet.isNoBoundsComputeEnabled)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == nil)
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == nil)
        // Manual HAYT_METAL_BOUNDS=0 in extra must not be clobbered when toggle is off.
        nbSet.extra["HAYT_METAL_BOUNDS"] = "0"
        precondition(!nbSet.isNoBoundsComputeEnabled)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == "0")
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == nil)
        // Stepped "All stages" mode emits HAYT_METAL_BOUNDS=0 + HAYT_METAL_NULL_GUARD=1 cleanly.
        nbSet.selectBoundsTestStep(.all)
        precondition(nbSet.boundsTestStep == .all && nbSet.isNoBoundsComputeEnabled)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == "0")
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == "1")
        precondition(nbSet.activeExperimentTags.contains("bounds-all"))
        nbSet.selectBoundsTestStep(nil)
        precondition(!nbSet.isNoBoundsComputeEnabled && nbSet.boundsTestStep == nil)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == nil)
        precondition(nbSet.environment["HAYT_METAL_NULL_GUARD"] == nil)
        // Turning off stepped bounds preserves unrelated manual HAYT_METAL_BOUNDS=0.
        nbSet.extra["HAYT_METAL_BOUNDS"] = "0"
        nbSet.selectBoundsTestStep(nil)
        precondition(nbSet.environment["HAYT_METAL_BOUNDS"] == "0")

        // 25. HAYT_NOFENCE toggle isolation (zero baseline env leak)
        var nfSet = Settings(exe: exe.path, folder: temp.path)
        precondition(!nfSet.isNoFenceEnabled)
        precondition(nfSet.environment["HAYT_NOFENCE"] == nil, "unset nofence must not leak into env")
        nfSet.setNoFenceTestEnabled(true)
        precondition(nfSet.isNoFenceEnabled && nfSet.noFenceStep == .fog)
        precondition(nfSet.environment["HAYT_NOFENCE"] == "1")
        precondition(nfSet.activeExperimentTags.contains("nofence"))
        nfSet.selectNoFenceStep(.all)
        precondition(nfSet.isNoFenceEnabled && nfSet.noFenceStep == .all)
        precondition(nfSet.environment["HAYT_NOFENCE"] == "all")
        precondition(nfSet.activeExperimentTags.contains("nofence-all"))
        nfSet.setNoFenceTestEnabled(false)
        precondition(!nfSet.isNoFenceEnabled && nfSet.noFenceStep == nil)
        precondition(nfSet.environment["HAYT_NOFENCE"] == nil, "disabled nofence must be omitted from env")

        // 26. Compute mesh-pull opt-in detection, companion flags, and zero-leak off state
        let savedApple7Or8 = Settings.isApple7Or8
        Settings.isApple7Or8 = true
        precondition(Settings.isApple7Or8)
        Settings.isApple7Or8 = false
        precondition(!Settings.isApple7Or8)
        Settings.isApple7Or8 = savedApple7Or8

        var mpSet = Settings(exe: exe.path, folder: temp.path)
        let mpKeys = [
            "HAYT_METAL_MESH_PULL", "HAYT_METAL_MESH_PULL_MORE", "HAYT_METAL_PULL_LEAN",
            "HAYT_METAL_PULL_ONCE", "HAYT_METAL_PULL_ONE_ENC", "HAYT_METAL_MESH_PULL_AHEAD",
            "HAYT_METAL_MESH_PULL_AB", "HAYT_METAL_MESH_PULL_MB",
        ]
        let baseEnv = mpSet.environment
        for k in mpKeys {
            precondition(baseEnv[k] == nil, "mesh-pull key \(k) leaked into default environment")
        }
        precondition(!mpSet.isMeshPullEnabled && mpSet.meshPullMode == nil)

        mpSet.setMeshPullTestEnabled(true)
        precondition(mpSet.isMeshPullEnabled && mpSet.meshPullMode == "all")
        let mpOnEnv = mpSet.environment
        precondition(mpOnEnv["HAYT_METAL_MESH_PULL"] == "all")
        precondition(mpOnEnv["HAYT_METAL_MESH_PULL_MORE"] == "clip,linked")
        precondition(mpOnEnv["HAYT_METAL_PULL_LEAN"] == "reads,f16")
        precondition(mpOnEnv["HAYT_METAL_PULL_ONCE"] == "1")
        precondition(mpOnEnv["HAYT_METAL_PULL_ONE_ENC"] == "1")
        precondition(mpOnEnv["HAYT_METAL_MESH_PULL_AHEAD"] == "1")

        // All 4 incremental step presets emit valid runtime flags (never synthetic UI tokens).
        mpSet.selectMeshPullStep(.lowRAM)
        let mp256Env = mpSet.environment
        precondition(mp256Env["HAYT_METAL_MESH_PULL"] == "all")
        precondition(mp256Env["HAYT_METAL_MESH_PULL_MORE"] == "clip,linked")
        precondition(mp256Env["HAYT_METAL_PULL_LEAN"] == "reads,f16")
        precondition(mp256Env["HAYT_METAL_PULL_ONCE"] == "1")
        precondition(mp256Env["HAYT_METAL_PULL_ONE_ENC"] == "1")
        precondition(mp256Env["HAYT_METAL_MESH_PULL_AHEAD"] == nil)
        precondition(mp256Env["HAYT_METAL_MESH_PULL_MB"] == "256")

        mpSet.selectMeshPullStep(.safeFull)
        let mpSafeEnv = mpSet.environment
        precondition(mpSafeEnv["HAYT_METAL_MESH_PULL"] == "all")
        precondition(mpSafeEnv["HAYT_METAL_MESH_PULL_MORE"] == nil)
        precondition(mpSafeEnv["HAYT_METAL_PULL_LEAN"] == "reads")
        precondition(mpSafeEnv["HAYT_METAL_PULL_ONCE"] == nil)
        precondition(mpSafeEnv["HAYT_METAL_PULL_ONE_ENC"] == "1")
        precondition(mpSafeEnv["HAYT_METAL_MESH_PULL_AHEAD"] == nil)
        precondition(mpSafeEnv["HAYT_METAL_MESH_PULL_MB"] == nil)

        mpSet.selectMeshPullStep(.depthOnly)
        let mpDepthEnv = mpSet.environment
        precondition(mpDepthEnv["HAYT_METAL_MESH_PULL"] == "depth")
        precondition(mpDepthEnv["HAYT_METAL_MESH_PULL_MORE"] == nil)
        precondition(mpDepthEnv["HAYT_METAL_PULL_LEAN"] == "reads,f16")
        precondition(mpDepthEnv["HAYT_METAL_PULL_ONCE"] == "1")
        precondition(mpDepthEnv["HAYT_METAL_PULL_ONE_ENC"] == "1")
        precondition(mpDepthEnv["HAYT_METAL_MESH_PULL_AHEAD"] == nil)
        precondition(mpDepthEnv["HAYT_METAL_MESH_PULL_MB"] == nil)

        mpSet.selectMeshPullStep(.full)
        precondition(mpSet.meshPullStep == .full)

        // Explicit extra overrides take precedence over companion defaults.
        mpSet.extra["HAYT_METAL_PULL_ONE_ENC"] = "0"
        mpSet.extra["HAYT_METAL_MESH_PULL_AHEAD"] = "0"
        mpSet.extra["HAYT_METAL_PULL_ONCE"] = "0"
        mpSet.extra["HAYT_METAL_MESH_PULL_MB"] = "256"
        let mpOverrideEnv = mpSet.environment
        precondition(mpOverrideEnv["HAYT_METAL_PULL_ONE_ENC"] == "0")
        precondition(mpOverrideEnv["HAYT_METAL_MESH_PULL_AHEAD"] == "0")
        precondition(mpOverrideEnv["HAYT_METAL_PULL_ONCE"] == "0")
        precondition(mpOverrideEnv["HAYT_METAL_MESH_PULL_MB"] == "256")

        mpSet.extra.removeValue(forKey: "HAYT_METAL_PULL_ONE_ENC")
        mpSet.extra.removeValue(forKey: "HAYT_METAL_MESH_PULL_AHEAD")
        mpSet.extra.removeValue(forKey: "HAYT_METAL_PULL_ONCE")
        mpSet.extra.removeValue(forKey: "HAYT_METAL_MESH_PULL_MB")
        mpSet.setMeshPullTestEnabled(false)
        precondition(!mpSet.isMeshPullEnabled && mpSet.meshPullMode == nil)
        let mpOffEnv = mpSet.environment
        for k in mpKeys {
            precondition(mpOffEnv[k] == nil, "mesh-pull key \(k) remained after turning off")
        }

        // Play-screen invite predicate strictly gates to Apple 7–8 and never spams Apple 9+/enabled/dismissed users.
        func invite(
            gpuFamily: Int?,
            fallback: Bool = false,
            needsSetup: Bool = false,
            running: Bool = false,
            settingUp: Bool = false,
            hasExe: Bool = true,
            enabled: Bool = false,
            dismissed: Bool = false
        ) -> Bool {
            Settings.shouldShowMeshPullInvite(
                gpuFamily: gpuFamily,
                fallbackApple7Or8: fallback,
                needsSetup: needsSetup,
                running: running,
                settingUp: settingUp,
                hasExe: hasExe,
                meshPullEnabled: enabled,
                dismissed: dismissed
            )
        }
        precondition(invite(gpuFamily: 7), "Apple 7 (M1) should see mesh-pull invite")
        precondition(invite(gpuFamily: 8), "Apple 8 (M2) should see mesh-pull invite")
        precondition(!invite(gpuFamily: 9), "Apple 9 (M3/M4) must never see mesh-pull invite")
        precondition(!invite(gpuFamily: 10), "Apple 10 (M5) must never see mesh-pull invite")
        precondition(!invite(gpuFamily: 7, enabled: true), "invite must hide once enabled")
        precondition(!invite(gpuFamily: 7, dismissed: true), "invite must hide once dismissed")
        precondition(!invite(gpuFamily: 7, needsSetup: true))
        precondition(!invite(gpuFamily: 7, running: true))
        precondition(!invite(gpuFamily: 7, settingUp: true))
        precondition(!invite(gpuFamily: 7, hasExe: false))
        precondition(invite(gpuFamily: nil, fallback: true))
        precondition(!invite(gpuFamily: nil, fallback: false))

        // 27. Pre-flight hardware notes deduplication and one-click Fix settings
        func makePreflightConfig(
            fallbacks: [EffectiveConfig.Fallback] = [],
            diagnostics: [EffectiveConfig.Diagnostic] = []
        ) -> EffectiveConfig {
            EffectiveConfig(
                profile: "default",
                intent_hash: "11111111",
                effective_hash: "22222222",
                shader_hash: "33333333",
                manifest: "hayt-run: profile=default",
                host: EffectiveConfig.Host(
                    gpu_family: 7,
                    ram_gb: 16,
                    macos_major: 26,
                    runtime: "arm64-mast",
                    fsr4_installed: false,
                    redstone_installed: false,
                    fanless: false,
                    chip_tier: "base"
                ),
                env: [:],
                sources: [:],
                fallbacks: fallbacks,
                diagnostics: diagnostics,
                memory_estimate: nil
            )
        }
        let hostOnlyCfg = makePreflightConfig(
            fallbacks: [EffectiveConfig.Fallback(key: "HAYT_METAL_MTL4_COMPILER", value: "0", rule: "macos26-mtl4-compiler-crash")],
            diagnostics: [EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_METAL_MTL4_COMPILER", message: "forced to 0 on macOS 26")]
        )
        precondition(hostOnlyCfg.deduplicatedFallbacks.isEmpty, "fallback with matching diagnostic key must be deduplicated")
        var pfSet = Settings(exe: exe.path, folder: temp.path)
        precondition(pfSet.preflightFixPlan(for: hostOnlyCfg, processEnv: [:]).isEmpty, "purely host-forced fallback must not offer Fix settings")

        pfSet.extra["HAYT_STALE_FLAG"] = "1"
        pfSet.values["HAYT_FG_MULTIPLIER"] = "4"
        pfSet.values[upscaler.id] = "fsr4-lite"
        pfSet.values["HAYT_FPS_CAP"] = "60"
        pfSet.extra["HAYT_FRAME_RATE"] = "40"
        pfSet.values["HAYT_METAL_BOUNDS"] = "0"
        let conflictedCfg = makePreflightConfig(
            fallbacks: [
                EffectiveConfig.Fallback(key: "HAYT_FG_MULTIPLIER", value: "2", rule: "fg-multiplier-requires-redstone"),
                EffectiveConfig.Fallback(key: "HAYT_UPSCALER", value: "metalfx", rule: "fsr4-not-installed"),
                EffectiveConfig.Fallback(key: "HAYT_METAL_MTL4_COMPILER", value: "0", rule: "macos26-mtl4-compiler-crash"),
            ],
            diagnostics: [
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_STALE_FLAG", message: "unknown variable 'HAYT_STALE_FLAG'"),
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_FG_MULTIPLIER", message: "requires AMD Redstone FG"),
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_FPS_CAP", message: "explicit HAYT_FRAME_RATE takes precedence over HAYT_FPS_CAP"),
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_METAL_BOUNDS", message: "HAYT_METAL_BOUNDS=0 on Apple family 7/8 risks GPU hangs"),
            ]
        )
        let fixPlan = pfSet.preflightFixPlan(for: conflictedCfg, processEnv: [:])
        precondition(
            fixPlan.keys == ["HAYT_FG_MULTIPLIER", "HAYT_FIDELITYFX_METALFX", "HAYT_FRAME_RATE", "HAYT_METAL_BOUNDS", "HAYT_STALE_FLAG"],
            "unexpected preflight fix keys: \(fixPlan.keys)"
        )
        precondition(fixPlan.shellKeys.isEmpty)
        let clearedCount = pfSet.applyPreflightFix(for: conflictedCfg)
        precondition(clearedCount == 5, "expected 5 cleared keys, got \(clearedCount)")
        precondition(pfSet.extra["HAYT_STALE_FLAG"] == nil)
        precondition(pfSet.values["HAYT_FG_MULTIPLIER"] == nil)
        precondition(pfSet.values[upscaler.id] == nil)
        precondition(pfSet.extra["HAYT_FRAME_RATE"] == nil)
        precondition(pfSet.values["HAYT_FPS_CAP"] == "60", "fixing HAYT_FRAME_RATE precedence must preserve user's HAYT_FPS_CAP")
        precondition(pfSet.values["HAYT_METAL_BOUNDS"] == nil)
        precondition(pfSet.preflightFixPlan(for: conflictedCfg, processEnv: [:]).isEmpty)

        // Rule-level deduplication & plain-language PreflightNote rendering
        let linkedFsrCfg = makePreflightConfig(
            fallbacks: [
                EffectiveConfig.Fallback(key: "HAYT_FSR4", value: "0", rule: "fallback:fsr4-apple7-8-fallback"),
                EffectiveConfig.Fallback(key: "HAYT_UPSCALER", value: "metalfx", rule: "fallback:fsr4-apple7-8-fallback"),
            ],
            diagnostics: [
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_UPSCALER", message: "FSR 4 is slower than MetalFX temporal on Apple 7-8; fell back to MetalFX temporal"),
            ]
        )
        precondition(linkedFsrCfg.deduplicatedFallbacks.isEmpty, "linked fallbacks sharing a rule with a diagnostic must deduplicate: \(linkedFsrCfg.deduplicatedFallbacks)")
        precondition(linkedFsrCfg.preflightNotes.count == 1, "expected 1 plain-language note, got \(linkedFsrCfg.preflightNotes)")
        precondition(linkedFsrCfg.preflightNotes[0].text.contains("MetalFX Temporal"))
        precondition(!linkedFsrCfg.preflightNotes[0].text.contains("HAYT_FSR4"))
        precondition(!linkedFsrCfg.preflightNotes[0].text.contains("Fallback:"))
        precondition(linkedFsrCfg.technicalPreflightLines.count == 1 && linkedFsrCfg.technicalPreflightLines[0].contains("HAYT_UPSCALER"))

        let pre26AndConflictCfg = makePreflightConfig(
            fallbacks: [
                EffectiveConfig.Fallback(key: "HAYT_METALFX_FG", value: "0", rule: "fallback:macos-pre26-no-mtl4"),
                EffectiveConfig.Fallback(key: "HAYT_METAL4_CMD", value: "0", rule: "fallback:macos-pre26-no-mtl4"),
            ],
            diagnostics: [
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_METALFX_FG", message: "disabled on macOS 15 (requires macOS 26+)"),
                EffectiveConfig.Diagnostic(severity: "warning", key: "HAYT_METAL4_CMD", message: "disabled on macOS 15 (requires macOS 26+)"),
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_TYPO_KEY", message: "unknown variable 'HAYT_TYPO_KEY' (pass --allow-var HAYT_TYPO_KEY or HAYT_ALLOW_UNKNOWN=HAYT_TYPO_KEY for opt-in experiments)"),
            ]
        )
        precondition(pre26AndConflictCfg.hasPreflightConflict)
        precondition(pre26AndConflictCfg.preflightNotes.count == 2, "multi-key macos-pre26-no-mtl4 must collapse to 1 note + 1 conflict note: \(pre26AndConflictCfg.preflightNotes)")
        let shellPlan = pfSet.preflightFixPlan(for: pre26AndConflictCfg, processEnv: ["HAYT_TYPO_KEY": "1"])
        precondition(shellPlan.keys.isEmpty && shellPlan.shellKeys == ["HAYT_TYPO_KEY"] && !shellPlan.isEmpty, "shell-inherited conflict must be fixable via shellKeys: \(shellPlan)")
        let conflictNoteShell = pre26AndConflictCfg.preflightNotes(fixableKeys: [], shellKeys: ["HAYT_TYPO_KEY"]).first { $0.isConflict }
        precondition(
            conflictNoteShell != nil
                && !conflictNoteShell!.text.contains("HAYT_TYPO_KEY")
                && !conflictNoteShell!.text.lowercased().contains("shell")
                && conflictNoteShell!.text.contains("Fix settings")
                && !conflictNoteShell!.text.contains("--allow-var"),
            "unexpected plain-language shell conflict note: \(String(describing: conflictNoteShell))"
        )
        let conflictNoteFixable = pre26AndConflictCfg.preflightNotes(fixableKeys: ["HAYT_TYPO_KEY"], shellKeys: []).first { $0.isConflict }
        precondition(
            conflictNoteFixable != nil
                && !conflictNoteFixable!.text.contains("HAYT_TYPO_KEY")
                && conflictNoteFixable!.text.contains("Fix settings")
                && !conflictNoteFixable!.text.contains("--allow-var"),
            "unexpected plain-language saved conflict note: \(String(describing: conflictNoteFixable))"
        )
        let conflictNoteExternal = pre26AndConflictCfg.preflightNotes(fixableKeys: [], shellKeys: []).first { $0.isConflict }
        precondition(
            conflictNoteExternal != nil
                && !conflictNoteExternal!.text.contains("HAYT_TYPO_KEY")
                && conflictNoteExternal!.text.contains("Reset to Auto")
                && !conflictNoteExternal!.text.contains("--allow-var"),
            "unexpected plain-language external conflict note: \(String(describing: conflictNoteExternal))"
        )
        let twoShellCfg = makePreflightConfig(
            diagnostics: [
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_SHELL_ONE", message: "unknown variable 'HAYT_SHELL_ONE'"),
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_SHELL_TWO", message: "unknown variable 'HAYT_SHELL_TWO'"),
            ]
        )
        precondition(
            twoShellCfg.preflightNotes(fixableKeys: [], shellKeys: ["HAYT_SHELL_ONE", "HAYT_SHELL_TWO"]).count == 1,
            "multiple unknown shell vars must collapse to 1 plain-language bullet"
        )
        precondition(
            twoShellCfg.technicalPreflightLines.contains { $0.contains("HAYT_SHELL_ONE") }
                && twoShellCfg.technicalPreflightLines.contains { $0.contains("HAYT_SHELL_TWO") },
            "technical details must retain every ignored key"
        )
        pfSet.extra["HAYT_LOCAL_BAD"] = "1"
        let mixedCfg = makePreflightConfig(
            diagnostics: [
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_LOCAL_BAD", message: "unknown variable 'HAYT_LOCAL_BAD'"),
                EffectiveConfig.Diagnostic(severity: "conflict", key: "HAYT_SHELL_BAD", message: "unknown variable 'HAYT_SHELL_BAD'"),
            ]
        )
        let mixedPlan = pfSet.preflightFixPlan(for: mixedCfg, processEnv: ["HAYT_SHELL_BAD": "1"])
        precondition(mixedPlan.keys == ["HAYT_LOCAL_BAD"] && mixedPlan.shellKeys == ["HAYT_SHELL_BAD"] && mixedPlan.allKeys == ["HAYT_LOCAL_BAD", "HAYT_SHELL_BAD"])
        precondition(pre26AndConflictCfg.technicalPreflightLines.count == 3 && pre26AndConflictCfg.technicalPreflightLines.contains { $0.contains("HAYT_TYPO_KEY") })

        // 28. Unified hardware-gated Help Improve Hayt catalog & zero-leak incremental toggles
        let m1_16 = ExperimentCatalog.eligible(gpuFamily: 7, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false)
        precondition(
            m1_16 == [.meshPull, .rectVertex, .noBoundsCompute, .nativeF16Valu, .directIndirectCompute, .clampBarrier, .nativeLodBias, .noFence, .directTextures, .targetEvictAny, .firstLevel],
            "unexpected M1 16 GB experiments: \(m1_16)"
        )
        let m1_16_pre26 = ExperimentCatalog.eligible(gpuFamily: 7, fallbackApple7Or8: false, ramGB: 16, macosMajor: 15, raysEnabled: false)
        precondition(
            m1_16_pre26 == [.meshPull, .rectVertex, .noBoundsCompute, .nativeF16Valu, .directIndirectCompute, .noFence, .directTextures, .targetEvictAny, .firstLevel],
            "macOS <26 M1 must omit Metal 4 clampBarrier/nativeLodBias: \(m1_16_pre26)"
        )
        let m2_36 = ExperimentCatalog.eligible(gpuFamily: 8, fallbackApple7Or8: false, ramGB: 36, macosMajor: 27, raysEnabled: false)
        precondition(
            m2_36 == [.meshPull, .rectVertex, .noBoundsCompute, .nativeF16Valu, .directIndirectCompute, .clampBarrier, .nativeLodBias, .noFence, .m1m2Rays],
            "36 GB M2 on macOS 26+ must include m1m2Rays and omit <=24GB tests: \(m2_36)"
        )
        let m2_24 = ExperimentCatalog.eligible(gpuFamily: 8, fallbackApple7Or8: false, ramGB: 24, macosMajor: 26, raysEnabled: false)
        precondition(m2_24.contains(.m1m2Rays), "24 GB M2 on macOS 26+ must include m1m2Rays: \(m2_24)")
        let m2_32_pre26 = ExperimentCatalog.eligible(gpuFamily: 8, fallbackApple7Or8: false, ramGB: 32, macosMajor: 15, raysEnabled: false)
        precondition(!m2_32_pre26.contains(.m1m2Rays), "macOS <26 M2 must omit m1m2Rays: \(m2_32_pre26)")
        precondition(!m1_16.contains(.m1m2Rays), "16 GB M1 must omit m1m2Rays: \(m1_16)")
        let m4_64_rt = ExperimentCatalog.eligible(gpuFamily: 9, fallbackApple7Or8: false, ramGB: 64, macosMajor: 27, raysEnabled: true)
        precondition(m4_64_rt == [.noFence, .rtLane], "M4 64 GB RT must never show Apple 7-8 or <=24GB experiments: \(m4_64_rt)")
        let m4_24_rt = ExperimentCatalog.eligible(gpuFamily: 9, fallbackApple7Or8: false, ramGB: 24, macosMajor: 27, raysEnabled: true)
        precondition(m4_24_rt == [.noFence, .rtLane, .directTextures, .targetEvictAny, .firstLevel], "M4 24 GB RT mismatch: \(m4_24_rt)")
        let m4_16_nort = ExperimentCatalog.eligible(gpuFamily: 9, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false)
        precondition(m4_16_nort == [.noFence, .directTextures, .targetEvictAny, .firstLevel], "M4 16 GB No-RT must omit rtLane: \(m4_16_nort)")
        let m5_16_nort = ExperimentCatalog.eligible(gpuFamily: 10, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false)
        precondition(m5_16_nort == [.noFence, .firstLevel], "M5 16 GB must not show M5 defaults directTextures/targetEvictAny: \(m5_16_nort)")
        let m5_24_rt = ExperimentCatalog.eligible(gpuFamily: 10, fallbackApple7Or8: false, ramGB: 24, macosMajor: 27, raysEnabled: true)
        precondition(m5_24_rt == [.noFence, .rtLane, .firstLevel], "M5 24 GB RT mismatch: \(m5_24_rt)")
        let m4_old_os = ExperimentCatalog.eligible(gpuFamily: 9, fallbackApple7Or8: false, ramGB: 64, macosMajor: 15, raysEnabled: true)
        precondition(m4_old_os == [.noFence], "macOS <26 must omit Metal 4 rtLane: \(m4_old_os)")

        // Hardware gating for v0.5.1 Help Improve Hayt additions (fgAuto, fgExtrap, fsr4LiteRg)
        let m5_air_60hz = ExperimentCatalog.eligible(
            gpuFamily: 10, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false,
            maxDisplayHz: 60, redstoneActive: true, fsrInstalled: true, fsrReducedGrid: true
        )
        precondition(m5_air_60hz == [.noFence, .fgExtrap, .firstLevel], "60 Hz M5 Air must include fgExtrap and omit fgAuto & fsr4LiteRg: \(m5_air_60hz)")
        let m4_studio_120hz = ExperimentCatalog.eligible(
            gpuFamily: 9, fallbackApple7Or8: false, ramGB: 64, macosMajor: 27, raysEnabled: true,
            maxDisplayHz: 120, redstoneActive: true, fsrInstalled: true, fsrReducedGrid: true
        )
        precondition(m4_studio_120hz == [.noFence, .rtLane, .fgAuto, .fgExtrap], "120 Hz M4 Studio with Redstone must include fgAuto + fgExtrap and omit fsr4LiteRg: \(m4_studio_120hz)")
        let m4_120hz_no_rs = ExperimentCatalog.eligible(
            gpuFamily: 9, fallbackApple7Or8: false, ramGB: 64, macosMajor: 27, raysEnabled: true,
            maxDisplayHz: 120, redstoneActive: false, fsrInstalled: true, fsrReducedGrid: true
        )
        precondition(m4_120hz_no_rs == [.noFence, .rtLane], "Redstone inactive must omit fgAuto & fgExtrap: \(m4_120hz_no_rs)")
        let m1_fsr_rg = ExperimentCatalog.eligible(
            gpuFamily: 7, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false,
            maxDisplayHz: 60, redstoneActive: false, fsrInstalled: true, fsrReducedGrid: true
        )
        precondition(m1_fsr_rg.contains(.fsr4LiteRg) && !m1_fsr_rg.contains(.fgAuto) && !m1_fsr_rg.contains(.fgExtrap), "M1 with FSR4 RG must include fsr4LiteRg only: \(m1_fsr_rg)")
        let m1_fsr_no_rg = ExperimentCatalog.eligible(
            gpuFamily: 7, fallbackApple7Or8: false, ramGB: 16, macosMajor: 27, raysEnabled: false,
            maxDisplayHz: 60, redstoneActive: false, fsrInstalled: true, fsrReducedGrid: false
        )
        precondition(!m1_fsr_no_rg.contains(.fsr4LiteRg), "M1 without reduced-grid FSR4 must omit fsr4LiteRg: \(m1_fsr_no_rg)")

        precondition(ExperimentCatalog.shouldShowCard(eligible: m1_16, needsSetup: false, running: false, settingUp: false, hasExe: true, anyActive: false, dismissed: false))
        precondition(!ExperimentCatalog.shouldShowCard(eligible: m1_16, needsSetup: false, running: false, settingUp: false, hasExe: true, anyActive: false, dismissed: true))
        precondition(ExperimentCatalog.shouldShowCard(eligible: m1_16, needsSetup: false, running: false, settingUp: false, hasExe: true, anyActive: true, dismissed: true), "active experiments must stay visible even if invite was dismissed")
        precondition(ExperimentCatalog.shouldShowCard(eligible: [], needsSetup: false, running: false, settingUp: false, hasExe: true, anyActive: false, dismissed: true, pgoActiveOrBusy: true), "active PGO tuning must keep card visible even when dismissed")
        precondition(!ExperimentCatalog.shouldShowCard(eligible: m1_16, needsSetup: true, running: false, settingUp: false, hasExe: true, anyActive: true, dismissed: false))
        precondition(!ExperimentCatalog.shouldShowCard(eligible: [], needsSetup: false, running: false, settingUp: false, hasExe: true, anyActive: false, dismissed: false))

        let savedFsrDefault = Settings.fsrDefaultOnChip
        defer { Settings.fsrDefaultOnChip = savedFsrDefault }
        Settings.fsrDefaultOnChip = false
        var expSet = Settings(exe: exe.path, folder: temp.path)
        precondition(!expSet.anyExperimentActive && expSet.activeExperimentTags.isEmpty)
        for exp in ExperimentID.allCases {
            expSet.setExperiment(exp, enabled: true)
            precondition(expSet.isExperimentActive(exp), "expected \(exp) active")
        }
        precondition(expSet.anyExperimentActive)
        precondition(expSet.environment["HAYT_MTL4_RT_LANE"] == "1")
        precondition(expSet.environment["HAYT_RAYS"] == "1" && expSet.environment["HAYT_MTL4_RT_M3"] == "2")
        precondition(expSet.activeExperimentTags.contains("m1-m2-rays"))
        precondition(expSet.environment["HAYT_FG_EXTRAPOLATE"] == "1")
        precondition(expSet.environment["HAYT_FG_MULTIPLIER"] == nil, "fgExtrap enabled after fgAuto must mutually exclude fgAuto")
        precondition(expSet.environment["HAYT_FSR4"] == "412" && expSet.environment["HAYT_FSR4_MODE"] == "lite-rg")
        precondition(expSet.environment["HAYT_FIRST_LEVEL"] == "1")
        precondition(expSet.environment["HAYT_METAL_RECT_VERTEX"] == "1")
        precondition(expSet.environment["HAYT_METAL_BOUNDS"] == "nobounds_compute")
        precondition(expSet.environment["HAYT_METAL_NULL_GUARD"] == "1")
        precondition(expSet.environment["HAYT_NATIVE_F16"] == "1")
        precondition(expSet.environment["HAYT_AGX_FAST_VALU"] == "1")
        precondition(expSet.environment["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] == "3")
        precondition(expSet.environment["HAYT_MTL4_CLAMP_BARRIER"] == "1")
        precondition(expSet.environment["HAYT_METAL_NATIVE_LOD_BIAS"] == "1")
        precondition(expSet.environment["HAYT_DIRECT_TEXTURES"] == "1")
        precondition(expSet.environment["HAYT_METAL_TARGET_EVICT_ANY"] == "1")
        precondition(expSet.environment["HAYT_NOFENCE"] == "1")
        precondition(expSet.environment["HAYT_METAL_MESH_PULL"] == "all")

        // Mutual exclusion & preservation of non-experiment user values
        expSet.setExperiment(.fgAuto, enabled: true)
        precondition(expSet.isFgAutoEnabled && !expSet.isFgExtrapEnabled && expSet.environment["HAYT_FG_MULTIPLIER"] == "auto" && expSet.environment["HAYT_FG_EXTRAPOLATE"] == nil)
        expSet.setExperiment(.fgExtrap, enabled: true)
        precondition(expSet.isFgExtrapEnabled && !expSet.isFgAutoEnabled && expSet.environment["HAYT_FG_EXTRAPOLATE"] == "1" && expSet.environment["HAYT_FG_MULTIPLIER"] == nil)
        expSet.values["HAYT_FG_MULTIPLIER"] = "3"
        expSet.setExperiment(.fgAuto, enabled: false)
        precondition(expSet.values["HAYT_FG_MULTIPLIER"] == "3", "turning off fgAuto must not clobber explicit 3x multiplier")
        expSet.values.removeValue(forKey: "HAYT_FG_MULTIPLIER")
        expSet.values[upscaler.id] = "spatial"
        expSet.setExperiment(.fsr4LiteRg, enabled: false)
        precondition(expSet.values[upscaler.id] == "spatial", "turning off fsr4LiteRg must not clobber explicit spatial upscaler")
        expSet.values.removeValue(forKey: upscaler.id)
        expSet.values["RAYS"] = "compute"
        expSet.setExperiment(.m1m2Rays, enabled: false)
        precondition(expSet.values["RAYS"] == "compute" && expSet.values["HAYT_MTL4_RT_M3"] == nil, "turning off m1m2Rays must not clobber explicit compute rays")
        expSet.values.removeValue(forKey: "RAYS")

        expSet.disableAllExperiments()
        precondition(!expSet.anyExperimentActive && expSet.activeExperimentTags.isEmpty)
        let expOffEnv = expSet.environment
        for k in ["HAYT_MTL4_RT_LANE", "HAYT_MTL4_RT_M3", "HAYT_FG_MULTIPLIER", "HAYT_FG_EXTRAPOLATE", "HAYT_FSR4", "HAYT_FSR4_MODE", "HAYT_FIRST_LEVEL", "HAYT_METAL_RECT_VERTEX", "HAYT_METAL_BOUNDS", "HAYT_METAL_NULL_GUARD", "HAYT_NATIVE_F16", "HAYT_AGX_FAST_VALU", "HAYT_METAL_DIRECT_INDIRECT_COMPUTE", "HAYT_MTL4_CLAMP_BARRIER", "HAYT_METAL_NATIVE_LOD_BIAS", "HAYT_DIRECT_TEXTURES", "HAYT_METAL_TARGET_EVICT_ANY", "HAYT_NOFENCE", "HAYT_METAL_MESH_PULL", "HAYT_METAL_MESH_PULL_MORE", "HAYT_METAL_PULL_LEAN", "HAYT_METAL_PULL_ONCE", "HAYT_METAL_PULL_ONE_ENC", "HAYT_METAL_MESH_PULL_AHEAD", "HAYT_METAL_MESH_PULL_MB"] {
            precondition(expOffEnv[k] == nil, "experiment key \(k) leaked after disableAllExperiments()")
        }
        var raysOnlySet = Settings(exe: exe.path, folder: temp.path)
        raysOnlySet.values["RAYS"] = "1"
        precondition(!raysOnlySet.isM1M2RaysEnabled && !raysOnlySet.anyExperimentActive, "RAYS=1 alone must not mark m1m2Rays active")

        // Default M3/M4 FSR 4 chip default must never trip isFsr4LiteRgEnabled when upscaler value is unset.
        Settings.fsrDefaultOnChip = true
        let defaultM4Set = Settings(exe: exe.path, folder: temp.path)
        precondition(!defaultM4Set.isFsr4LiteRgEnabled && !defaultM4Set.anyExperimentActive, "chip default FSR4 must not mark fsr4LiteRg active")
        Settings.fsrDefaultOnChip = false

        // Shader pre-warm tagging & 1-click "Try all recommended" sizing
        precondition(ExperimentID.allCases.filter(\.requiresShaderPrewarm) == [.meshPull, .rectVertex, .noBoundsCompute, .nativeF16Valu, .noFence, .m1m2Rays])
        precondition(ExperimentID.allCases.filter { !$0.requiresShaderPrewarm } == [.directIndirectCompute, .clampBarrier, .nativeLodBias, .rtLane, .fgAuto, .fgExtrap, .fsr4LiteRg, .directTextures, .targetEvictAny, .firstLevel])
        var recM1 = Settings(exe: exe.path, folder: temp.path)
        recM1.enableRecommendedExperiments(from: m1_fsr_rg, ramGB: 16)
        precondition(recM1.meshPullStep == .lowRAM, "16 GB M1 recommended must pick 256M ring")
        precondition(recM1.boundsTestStep == .compute && recM1.noFenceStep == .fog, "recommended batch must stay conservative on compute-only bounds and fog nofence")
        precondition(recM1.isRectVertexEnabled && recM1.isNoBoundsComputeEnabled && recM1.isNativeF16ValuEnabled && recM1.isDirectIndirectComputeEnabled && recM1.isClampBarrierEnabled && recM1.isNativeLodBiasEnabled && recM1.isNoFenceEnabled && recM1.isDirectTexturesEnabled && recM1.isTargetEvictAnyEnabled)
        precondition(!recM1.isFirstLevelEnabled && !recM1.isFsr4LiteRgEnabled, "recommended batch must leave optional pop-in firstLevel and fsr4LiteRg off")
        var recM2 = Settings(exe: exe.path, folder: temp.path)
        recM2.enableRecommendedExperiments(from: m2_36, ramGB: 36)
        precondition(recM2.meshPullStep == .full, "36 GB M2 recommended must pick Full ring")
        precondition(!recM2.isDirectTexturesEnabled && !recM2.isTargetEvictAnyEnabled && !recM2.isM1M2RaysEnabled, "recommended batch must leave opt-in m1m2Rays off on 36 GB M2")
        var recM4 = Settings(exe: exe.path, folder: temp.path)
        recM4.enableRecommendedExperiments(from: m4_studio_120hz, ramGB: 64)
        precondition(recM4.isNoFenceEnabled && recM4.isRtLaneEnabled && !recM4.isFgAutoEnabled && !recM4.isFgExtrapEnabled && !recM4.isMeshPullEnabled && !recM4.isRectVertexEnabled && !recM4.isNativeF16ValuEnabled, "recommended batch must exclude fgAuto and fgExtrap")

        // 28b. PGO progress line parser, status JSON parser, and Play-gating invariants
        let prog = PgoProgressLine.parse("HAYT_PGO_PROGRESS pct=65 step=3/4 label=Building tuned Metal bridge")
        precondition(prog == PgoProgressLine(pct: 65, step: "3/4", label: "Building tuned Metal bridge"))
        precondition(abs((prog?.fraction ?? 0) - 0.65) < 0.0001)
        precondition(PgoProgressLine.parse("regular log line") == nil)

        func pgoJson(_ state: String, available: Bool = true, guest: Bool = false) -> Data {
            Data("""
            {"state":"\(state)","available":\(available),"missing_tools":[],"git_head":"abc123","version":"0.5.0","saved_head":"abc123","saved_version":"0.5.0","recorded_profiles":{"guest":\(guest),"bridge":false,"native":true},"recorded_count":\(guest ? 2 : 1),"started_at":100,"completed_at":0}
            """.utf8)
        }
        precondition(Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("idle"), stderr: Data()) == .idle)
        precondition(Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("idle", available: false), stderr: Data()) == .unavailable)
        let recState = Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("recording"), stderr: Data())
        precondition(recState == .recording && !recState.isBuilding && recState.keepsCardVisible, "recording must NOT gate Play")
        let readyState = Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("ready_to_finish", guest: true), stderr: Data())
        precondition(readyState == .readyToFinish(profiles: PgoRecordedProfiles(guest: true, bridge: false, native: true)) && !readyState.isBuilding)
        precondition(Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("optimized"), stderr: Data()) == .optimized)
        precondition(Settings.parsePgoStatusOutput(exitCode: 0, stdout: pgoJson("stale"), stderr: Data()) == .stale)
        precondition(PgoTuningState.buildingTrain(label: "Building", fraction: 0.4).isBuilding)
        precondition(PgoTuningState.buildingOptimized(label: "Building", fraction: 0.6).isBuilding)
        precondition(PgoTuningState.reverting(label: "Rebuilding", fraction: 0.5).isBuilding)

        // bypassExperiments: true strips active experiments from Process without mutating Settings.
        let bypassProc = recM4.process(root: repo, bypassExperiments: true)
        precondition(bypassProc.environment?["HAYT_NOFENCE"] == nil, "bypassExperiments must strip HAYT_NOFENCE")
        precondition(bypassProc.environment?["HAYT_MTL4_RT_LANE"] == nil, "bypassExperiments must strip HAYT_MTL4_RT_LANE")
        precondition(recM4.isNoFenceEnabled && recM4.isRtLaneEnabled, "bypassExperiments must not mutate caller settings")

        // 29. Storage cleanup JSON output parsing (including exit 1 with partial warnings)
        let cleanOkJson = Data(#"{"applied":true,"mast_ready":true,"build_bytes":0,"wine_build_bytes":0,"cargo_build_bytes":0,"wine_runtime_bytes":0,"freed_bytes":2097152,"items":[],"errors":[]}"#.utf8)
        let cleanOk = Settings.parseStorageCleanupOutput(exitCode: 0, stdout: cleanOkJson, stderr: Data())
        precondition(cleanOk.ok && cleanOk.message.contains("Freed 2 MB"), "unexpected clean ok result: \(cleanOk)")

        let cleanEmptyJson = Data(#"{"applied":true,"mast_ready":true,"build_bytes":0,"wine_build_bytes":0,"cargo_build_bytes":0,"wine_runtime_bytes":0,"freed_bytes":0,"items":[],"errors":[]}"#.utf8)
        let cleanEmpty = Settings.parseStorageCleanupOutput(exitCode: 0, stdout: cleanEmptyJson, stderr: Data())
        precondition(cleanEmpty.ok && cleanEmpty.message.contains("Already clean"), "unexpected clean empty result: \(cleanEmpty)")

        let partialJson = Data(#"{"applied":true,"mast_ready":true,"build_bytes":100,"wine_build_bytes":100,"cargo_build_bytes":0,"wine_runtime_bytes":0,"freed_bytes":1048576,"items":[],"errors":["refused unsafe path: /tmp/x"]}"#.utf8)
        let partial = Settings.parseStorageCleanupOutput(exitCode: 1, stdout: partialJson, stderr: Data())
        precondition(partial.ok && partial.message.contains("warning(s)") && partial.message.contains("refused unsafe path: /tmp/x"), "unexpected partial warning result: \(partial)")

        let failedJson = Data(#"{"applied":true,"mast_ready":true,"build_bytes":100,"wine_build_bytes":100,"cargo_build_bytes":0,"wine_runtime_bytes":0,"freed_bytes":0,"items":[],"errors":["permission denied"]}"#.utf8)
        let failed = Settings.parseStorageCleanupOutput(exitCode: 1, stdout: failedJson, stderr: Data())
        precondition(!failed.ok && failed.message.contains("Cleanup failed:") && failed.message.contains("permission denied"), "unexpected failed JSON result: \(failed)")

        let stderrFallback = Settings.parseStorageCleanupOutput(exitCode: 1, stdout: Data("not json".utf8), stderr: Data("refusing to remove Wine".utf8))
        precondition(!stderrFallback.ok && stderrFallback.report == nil && stderrFallback.message == "refusing to remove Wine", "unexpected stderr fallback result: \(stderrFallback)")

        // 30. DualSense default-on Native input & unlock gating
        var ds = Settings(exe: exe.path, folder: temp.path)
        precondition(ds.padNativeInputEnabled(parent: [:]))
        precondition(ds.padDefault(PadOptions.byKey["HAYT_DUALSENSE"]!, parent: [:]) == "Default · On")
        precondition(ds.padDefault(PadOptions.byKey["HAYT_PROMPTS"]!, parent: [:]) == "Default · Follow input")
        precondition(ds.padActive("HAYT_DUALSENSE_NOTCH", parent: [:]))
        precondition(ds.padDisabledReason("HAYT_DUALSENSE_NOTCH", parent: [:]) == nil)
        precondition(!ds.padActive("HAYT_DUALSENSE_BRAKE", parent: [:]))

        ds.values["HAYT_DUALSENSE_NOTCH"] = "1"
        precondition(ds.environment["HAYT_DUALSENSE_NOTCH"] == "1")
        precondition(ds.padActive("HAYT_DUALSENSE_BRAKE", parent: [:]))
        precondition(ds.padActive("HAYT_DUALSENSE_EFFECTS", parent: [:]))
        precondition(ds.padActive("HAYT_DUALSENSE_RESISTANCE", parent: [:]))

        ds.values["HAYT_DUALSENSE"] = "0"
        precondition(!ds.padNativeInputEnabled(parent: [:]))
        precondition(!ds.padActive("HAYT_DUALSENSE_NOTCH", parent: [:]))
        precondition(ds.padDisabledReason("HAYT_DUALSENSE_NOTCH", parent: [:]) == "Turn on Native input under Basic.")
        precondition(ds.padDefault(PadOptions.byKey["HAYT_PROMPTS"]!, parent: [:]) == "Default · Keyboard")
        precondition(ds.environment["HAYT_DUALSENSE_NOTCH"] == nil)

        let dsInheritedOff = Settings(exe: exe.path, folder: temp.path)
        precondition(!dsInheritedOff.padActive("HAYT_DUALSENSE_NOTCH", parent: ["HAYT_DUALSENSE": "0"]))
        precondition(dsInheritedOff.padDefault(PadOptions.byKey["HAYT_DUALSENSE"]!, parent: ["HAYT_DUALSENSE": "0"]) == "Inherited · Off")

        // The quiet preparation runs only when the base is ready and nothing else wants the Mac.
        let rest = { (ready: Bool, running: Bool, blocked: Bool, off: Bool, done: Bool, low: Bool, free: Int64?) in
            RestPreparation.shouldRun(ready: ready, running: running, blocked: blocked, prewarmDisabled: off, alreadyPrepared: done, lowPower: low, freeBytes: free)
        }
        precondition(rest(true, false, false, false, false, false, 100 << 30))
        precondition(!rest(false, false, false, false, false, false, 100 << 30))
        precondition(!rest(true, true, false, false, false, false, 100 << 30))
        precondition(!rest(true, false, true, false, false, false, 100 << 30))
        precondition(!rest(true, false, false, true, false, false, 100 << 30))
        precondition(!rest(true, false, false, false, true, false, 100 << 30))
        precondition(!rest(true, false, false, false, false, true, 100 << 30))
        precondition(!rest(true, false, false, false, false, false, 10 << 30))
        precondition(!rest(true, false, false, false, false, false, nil))
        precondition([1, 8, 12, 18, 32].map(RestPreparation.jobs) == [2, 2, 4, 6, 8])
        let restLine = RestPreparation.statusText(PrewarmProgress.parse(line: "hayt-prewarm: stage=pipelines done=519 total=900 pct=57 elapsed_s=9"))
        precondition(restLine.contains("519 of 900"))
        precondition(!RestPreparation.statusText(nil).contains(" of "))

        // 31. Play hero PreparePipelinesPrompt visibility & RAM/warmness timing estimates
        for visibleState in [
            PrewarmGateState.idle,
            .warm,
            .coldPending(secondsRemaining: 5),
            .failed("boom"),
        ] {
            precondition(
                PreparePipelinesPrompt.shouldShow(
                    needsSetup: false,
                    settingUp: false,
                    running: false,
                    updateBlocked: false,
                    memBlocked: false,
                    hasExe: true,
                    prewarmDisabled: false,
                    prewarmState: visibleState,
                    prewarmMode: "auto",
                    alreadyPrepared: false,
                    dismissed: false
                ),
                "expected prompt visible for \(visibleState)"
            )
        }
        precondition(PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warming(nil), prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warming(nil), prewarmMode: "recent", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: true, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: true, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: true, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: true, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: true, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: false, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: true, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warming(nil), prewarmMode: "pipelines", alreadyPrepared: false, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: true, dismissed: false))
        precondition(!PreparePipelinesPrompt.shouldShow(needsSetup: false, settingUp: false, running: false, updateBlocked: false, memBlocked: false, hasExe: true, prewarmDisabled: false, prewarmState: .warm, prewarmMode: "auto", alreadyPrepared: false, dismissed: true))

        precondition(PreparePipelinesPrompt.timeEstimate(ramGB: 16, baseWarm: true) == "~8–9 min once")
        precondition(PreparePipelinesPrompt.timeEstimate(ramGB: 16, baseWarm: false) == "~14 min once")
        precondition(PreparePipelinesPrompt.timeEstimate(ramGB: 64, baseWarm: true) == "~3–4 min once")
        precondition(PreparePipelinesPrompt.timeEstimate(ramGB: 64, baseWarm: false) == "~8–9 min once")

        print("Launcher tests passed (ARM64-only + RunConfig JSON + MemoryEstimate + UX + SetupProgress + HardwareDefault + AutoPrewarm + CrashGate + Redstone + FpsCap + CustomRestore + PrewarmSteps + RectVertex + NoBoundsCompute + NoFence + MeshPull + PreflightFix + ExperimentCard + StorageCleanup + DualSenseDefaults + PreparePipelinesPrompt)")
    }
}
