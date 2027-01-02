import Foundation

@main
struct BenchmarkReportTests {
    static func approx(_ a: Double, _ b: Double, tol: Double = 0.01) -> Bool {
        abs(a - b) <= tol
    }

    static func sampleHardware() -> BenchmarkHardware {
        BenchmarkHardware(
            model: "Mac16,9",
            chip: "Apple M4 Max",
            gpuCores: 40,
            ramGB: 64,
            macOSVersion: "27.3",
            macOSBuild: "26C91",
            powerSource: "AC power"
        )
    }

    static func sampleTelemetry(duration: TimeInterval = 180) -> TelemetrySnapshot {
        let start = Date(timeIntervalSince1970: 1_700_000_000)
        return TelemetrySnapshot(
            startedAt: start,
            endedAt: start.addingTimeInterval(duration),
            peakProcessTreeBytes: 15_000_000_000,
            initialSwapBytes: 0,
            peakSwapBytes: 0,
            peakThermalLevel: 1,
            powerSource: "AC power",
            sampleCount: 90
        )
    }

    static func sampleBuild(dirty: Bool = false) -> BuildMeta {
        BuildMeta(appVersion: "0.1.0", gitShortSHA: "9dd285d0", gitDirty: dirty)
    }

    static func summaryLine(
        sec: Int,
        fps: Double,
        frameMs: Double,
        gpuMs: Double,
        worstMs: Double = 32,
        hitches: Int = 0,
        gpuErrors: Int = 0,
        skipped: Int = 0,
        wrappedMiB: Int = 9800,
        physicalMiB: Int = 2900
    ) -> String {
        let ts = String(format: "2026-12-28T06:%02d:%02d.000Z", sec / 60, sec % 60)
        return "\u{001B}[2m\(ts)\u{001B}[0m INFO hayt_gpu::metal: metal frame summary "
            + String(format: "frame=%d fps=%.2f frame_ms=%.1f gpu_ms=%.1f worst_ms=%.0f ", sec * 8, fps, frameMs, gpuMs, worstMs)
            + "hitches=\(hitches) gpu_errors=\(gpuErrors) skipped=\(skipped) "
            + "wrapped_mib=\(wrappedMiB) physical_mib=\(physicalMiB)"
    }

    static func cpuLine(sec: Int, p99Ms: Double, over100Ms: Int = 0) -> String {
        let ts = String(format: "2026-12-28T06:%02d:%02d.000Z", sec / 60, sec % 60)
        return "\(ts) INFO hayt_gpu::metal: metal cpu breakdown frame=\(sec * 8) p50_ms=25.0 p95_ms=28.0 "
            + String(format: "p99_ms=%.1f max_ms=33.0 over_100ms=%d", p99Ms, over100Ms)
    }

    static func main() throws {
        // 1. ANSI stripping & path/exe sanitization
        let rawAnsi = "\u{001B}[2m2026-12-28T06:00:00Z\u{001B}[0m \u{001B}[32mINFO\u{001B}[0m hello"
        precondition(BenchmarkReport.stripANSI(rawAnsi) == "2026-12-28T06:00:00Z INFO hello")

        let dirtyText = "exe=/Users/alice/Games/Title.exe win=Z:\\Users\\bob\\Demo\\game.exe other=Z:\\Folder\\mod.dll"
        let cleaned = BenchmarkReport.sanitize(dirtyText)
        precondition(!cleaned.contains("/Users/"), "mac user path leaked: \(cleaned)")
        precondition(!cleaned.contains("Z:\\"), "wine Z: path leaked: \(cleaned)")
        precondition(!cleaned.contains(".exe"), "exe name leaked: \(cleaned)")

        // 2a. Normal interactive play session with MetalFX FG ON -> .ready with FG-ON rendered-only MetalWatch option
        let fgLog = """
        hayt-run: profile=seriesx-1440p-rt intent=11112222 effective=33334444 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=1 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0
        \(summaryLine(sec: 10, fps: 40.0, frameMs: 25.0, gpuMs: 24.0))
        \(summaryLine(sec: 15, fps: 42.0, frameMs: 23.8, gpuMs: 23.0))
        """
        let fgResult = BenchmarkReport.parse(
            logText: fgLog,
            telemetry: sampleTelemetry(),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: false
        )
        guard case .ready(let fgReport) = fgResult else {
            fatalError("expected .ready for MetalFX FG session, got \(fgResult)")
        }
        precondition(fgReport.frameGenMode == .metalfx, "expected .metalfx, got \(fgReport.frameGenMode)")
        precondition(fgReport.markdown.contains("MetalFX FG ON"), "markdown missing MetalFX FG note: \(fgReport.markdown)")
        let fgSubmit = fgReport.submitURL(overrideBase: nil)
        precondition(fgSubmit != nil)
        let fgItems = URLComponents(url: fgSubmit!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func fq(_ name: String) -> String? { fgItems.first(where: { $0.name == name })?.value }
        precondition(fq("fg_mode") == "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)")
        precondition(fq("title")?.contains("(FG on)") == true)
        precondition(fq("track") == nil, "track must remain un-prefilled under clean-room policy")

        // 2b. Normal interactive play session with AMD Redstone FG ON -> .ready with FG-ON rendered-only MetalWatch option
        let rsLog = """
        hayt-run: profile=seriesx-1440p-rt intent=11112222 effective=33334444 | console=series-x out=2560x1440 up=fsr4/balanced rays=1 fg=redstone hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0
        \(summaryLine(sec: 10, fps: 38.0, frameMs: 26.3, gpuMs: 25.0))
        \(summaryLine(sec: 15, fps: 40.0, frameMs: 25.0, gpuMs: 24.0))
        """
        let rsResult = BenchmarkReport.parse(
            logText: rsLog,
            telemetry: sampleTelemetry(),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: false
        )
        guard case .ready(let rsReport) = rsResult else {
            fatalError("expected .ready for Redstone FG session, got \(rsResult)")
        }
        precondition(rsReport.frameGenMode == .redstone, "expected .redstone, got \(rsReport.frameGenMode)")
        precondition(rsReport.markdown.contains("AMD Redstone FG ON"), "markdown missing Redstone FG note: \(rsReport.markdown)")
        let rsItems = URLComponents(url: rsReport.submitURL(overrideBase: nil)!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        precondition(rsItems.first(where: { $0.name == "fg_mode" })?.value == "FG ON during run, reporting rendered-only native FPS (includes FG GPU cost)")

        // 2c. Redstone variant matrix (2x default, 3x, 4x, auto, extrap, ANE worker) + MW_BENCH_V22 extended.fg_mode
        for (fgToken, expectedVariant, expectedV22Mode) in [
            ("redstone", "2x", "redstone/2x"),
            ("redstone/2x", "2x", "redstone/2x"),
            ("redstone/3x", "3x", "redstone/3x"),
            ("redstone/4x", "4x", "redstone/4x"),
            ("redstone/auto", "Auto", "redstone/auto"),
            ("redstone/extrap", "6-DOF Extrap", "redstone/extrap"),
            ("redstone/ane-worker", "2x, ANE Worker", "redstone/2x/ane-worker"),
            ("redstone/3x/ane-worker", "3x, ANE Worker", "redstone/3x/ane-worker"),
            ("redstone/auto/ane-worker", "Auto, ANE Worker", "redstone/auto/ane-worker"),
        ] {
            let varLog = """
            hayt-run: profile=default intent=11112222 effective=33334444 | console=series-s out=1920x1080 up=fsr4/balanced rays=1 fg=\(fgToken) hdr=0 | host=apple10/16g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0
            \(summaryLine(sec: 10, fps: 22.0, frameMs: 45.4, gpuMs: 40.0))
            \(cpuLine(sec: 10, p99Ms: 48.0, over100Ms: 0))
            \(summaryLine(sec: 15, fps: 24.0, frameMs: 41.6, gpuMs: 38.0))
            \(cpuLine(sec: 15, p99Ms: 44.0, over100Ms: 0))
            """
            let varResult = BenchmarkReport.parse(
                logText: varLog,
                telemetry: sampleTelemetry(),
                hardware: sampleHardware(),
                build: sampleBuild(),
                benchmarkModeLaunch: false
            )
            guard case .ready(let varReport) = varResult else {
                fatalError("expected .ready for \(fgToken), got \(varResult)")
            }
            precondition(varReport.frameGenMode == .redstone, "expected .redstone for \(fgToken), got \(varReport.frameGenMode)")
            precondition(varReport.markdown.contains("AMD Redstone FG ON (\(expectedVariant);"), "missing variant '\(expectedVariant)' in: \(varReport.markdown)")
            let varV22 = try! JSONSerialization.jsonObject(
                with: Data(varReport.mwBenchV22Line!.dropFirst("MW_BENCH_V22 ".count).utf8)
            ) as! [String: Any]
            precondition((varV22["fg"] as? Int) == 1)
            precondition(((varV22["extended"] as? [String: Any])?["fg_mode"] as? String) == expectedV22Mode, "expected extended.fg_mode=\(expectedV22Mode) for \(fgToken)")
            if fgToken.contains("/auto") {
                precondition(varReport.activeExperimentTags.contains("fg-auto"), "missing fg-auto tag for \(fgToken)")
                precondition(!varReport.isEligibleBaseline, "fg-auto run must not be eligible baseline")
            }
            if fgToken.contains("/extrap") {
                precondition(varReport.activeExperimentTags.contains("fg-extrap"), "missing fg-extrap tag for \(fgToken)")
                precondition(!varReport.isEligibleBaseline, "fg-extrap run must not be eligible baseline")
            }
        }

        // 2d. Runtime log fallback for bare fg=redstone (multiplier=auto and 6-DOF extrap override)
        let autoHintLog = """
        hayt-run: profile=default intent=11112222 effective=33334444 | console=series-x out=2560x1440 up=fsr4/balanced rays=1 fg=redstone hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0
        hayt_metal: AMD Redstone frame generation enabled (multiplier=auto, pacing=even)
        \(summaryLine(sec: 10, fps: 38.0, frameMs: 26.3, gpuMs: 25.0))
        \(cpuLine(sec: 10, p99Ms: 30.0, over100Ms: 0))
        \(summaryLine(sec: 15, fps: 40.0, frameMs: 25.0, gpuMs: 24.0))
        \(cpuLine(sec: 15, p99Ms: 28.0, over100Ms: 0))
        """
        guard case .ready(let autoHintReport) = BenchmarkReport.parse(
            logText: autoHintLog, telemetry: sampleTelemetry(), hardware: sampleHardware(), build: sampleBuild(), benchmarkModeLaunch: false
        ) else { fatalError("expected .ready for autoHintLog") }
        precondition(autoHintReport.redstoneModeHint == "auto")
        precondition(autoHintReport.markdown.contains("AMD Redstone FG ON (Auto;"))
        precondition(autoHintReport.activeExperimentTags.contains("fg-auto"))
        let autoHintV22 = try! JSONSerialization.jsonObject(
            with: Data(autoHintReport.mwBenchV22Line!.dropFirst("MW_BENCH_V22 ".count).utf8)
        ) as! [String: Any]
        precondition(((autoHintV22["extended"] as? [String: Any])?["fg_mode"] as? String) == "redstone/auto")

        let extrapHintLog = """
        hayt-run: profile=default intent=11112222 effective=33334444 | console=series-x out=2560x1440 up=fsr4/balanced rays=1 fg=redstone hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0
        hayt_metal: AMD Redstone frame generation enabled (multiplier=2x, pacing=even)
        hayt_metal: AMD Redstone 6-DOF extrapolation enabled (HAYT_FG_EXTRAPOLATE=1, 0-frame holdback)
        \(summaryLine(sec: 10, fps: 38.0, frameMs: 26.3, gpuMs: 25.0))
        \(cpuLine(sec: 10, p99Ms: 30.0, over100Ms: 0))
        \(summaryLine(sec: 15, fps: 40.0, frameMs: 25.0, gpuMs: 24.0))
        \(cpuLine(sec: 15, p99Ms: 28.0, over100Ms: 0))
        """
        guard case .ready(let extrapHintReport) = BenchmarkReport.parse(
            logText: extrapHintLog, telemetry: sampleTelemetry(), hardware: sampleHardware(), build: sampleBuild(), benchmarkModeLaunch: false
        ) else { fatalError("expected .ready for extrapHintLog") }
        precondition(extrapHintReport.redstoneModeHint == "extrap")
        precondition(extrapHintReport.markdown.contains("AMD Redstone FG ON (6-DOF Extrap;"))
        precondition(extrapHintReport.activeExperimentTags.contains("fg-extrap"))
        let extrapHintV22 = try! JSONSerialization.jsonObject(
            with: Data(extrapHintReport.mwBenchV22Line!.dropFirst("MW_BENCH_V22 ".count).utf8)
        ) as! [String: Any]
        precondition(((extrapHintV22["extended"] as? [String: Any])?["fg_mode"] as? String) == "redstone/extrap")

        // 3. Insufficient data when only menu/loading windows are present
        let menuLog = """
        hayt-run: profile=bench-seriesx-1440p-nofg intent=11112222 effective=33334444 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0
        \(summaryLine(sec: 5, fps: 120.0, frameMs: 8.3, gpuMs: 1.1))
        \(summaryLine(sec: 10, fps: 165.0, frameMs: 6.0, gpuMs: 3.0))
        \(summaryLine(sec: 15, fps: 38.0, frameMs: 26.3, gpuMs: 25.0))
        """
        let menuResult = BenchmarkReport.parse(
            logText: menuLog,
            telemetry: sampleTelemetry(),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: true
        )
        precondition(menuResult == .insufficientData(gameplayWindows: 1), "expected insufficientData(1), got \(menuResult)")

        // 4. Medium run (8 gameplay windows -> drops first 2 warmup windows, measures 6)
        var medLines: [String] = [
            "hayt-run: profile=bench-seriesx-1440p-nofg intent=aaaa1111 effective=bbbb2222 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0",
            "hayt_metal: shader cache /Users/alice/Library/Caches/hayt/metal-cache (compiler=metal4, 180 shards read, req_tpg=1)",
            "2026-12-28T06:00:02.000Z INFO shaders from the cache and translated so far hits=4800 misses=2",
            summaryLine(sec: 5, fps: 118.0, frameMs: 8.4, gpuMs: 0.9),   // menu: filtered out
            summaryLine(sec: 10, fps: 150.0, frameMs: 6.6, gpuMs: 4.0),  // >140 fps: filtered out
            summaryLine(sec: 15, fps: 20.0, frameMs: 50.0, gpuMs: 40.0), // warmup #1: trimmed
            summaryLine(sec: 20, fps: 22.0, frameMs: 45.0, gpuMs: 39.0), // warmup #2: trimmed
        ]
        let measuredFPS = [30.0, 35.0, 40.0, 42.0, 44.0, 45.0]
        let measuredFM  = [33.3, 28.6, 25.0, 23.8, 22.7, 22.2]
        let measuredGM  = [30.0, 28.0, 24.8, 23.7, 22.7, 22.2]
        for i in 0..<measuredFPS.count {
            let sec = 25 + i * 5
            medLines.append(summaryLine(
                sec: sec,
                fps: measuredFPS[i],
                frameMs: measuredFM[i],
                gpuMs: measuredGM[i],
                worstMs: i == 0 ? 55 : 33,
                hitches: i == 2 ? 1 : 0,
                gpuErrors: i == 4 ? 2 : (i == 5 ? 2 : 0),
                skipped: i == 1 ? 3 : 0,
                wrappedMiB: 9000 + i * 100,
                physicalMiB: 2500 + i * 50
            ))
            medLines.append(cpuLine(sec: sec, p99Ms: 29.0 + Double(i), over100Ms: i == 0 ? 1 : 0))
        }
        medLines.append("2026-12-28T06:00:55.000Z INFO shaders from the cache and translated so far hits=4834 misses=4")

        let parsedMed = BenchmarkReport.parse(
            logText: medLines.joined(separator: "\n"),
            telemetry: sampleTelemetry(duration: 95),
            hardware: sampleHardware(),
            build: sampleBuild(dirty: false),
            benchmarkModeLaunch: true
        )
        guard case .ready(let report) = parsedMed else {
            fatalError("expected .ready report, got \(parsedMed)")
        }
        precondition(report.frameGenMode == .off)
        precondition(report.totalGameplayWindows == 8)
        precondition(report.trimmedWarmupWindows == 2)
        precondition(report.measuredWindows == 6)
        precondition(approx(report.fpsMedian, 41.0), "fpsMedian=\(report.fpsMedian)")
        precondition(approx(report.fpsMean, 39.333), "fpsMean=\(report.fpsMean)")
        precondition(approx(report.fpsP10, 32.5), "fpsP10=\(report.fpsP10)")
        precondition(approx(report.fpsMin, 30.0), "fpsMin=\(report.fpsMin)")
        precondition(approx(report.worstMsMax, 55.0))
        precondition(report.hitchesTotal == 1)
        precondition(report.over100MsTotal == 1)
        precondition(report.gpuErrorsMax == 2, "cumulative gpu_errors must use max, got \(report.gpuErrorsMax)")
        precondition(report.skippedTotal == 3)
        precondition(report.peakWrappedMiB == 9500)
        precondition(report.peakPhysicalMiB == 2750)
        precondition(report.warmCache)
        precondition(report.p99MsMedian != nil && approx(report.p99MsMedian!, 31.5))

        // Markdown must never contain local paths or .exe names
        precondition(report.metricsLine.contains("1 frames >100 ms"), "metricsLine missing >100 ms count: \(report.metricsLine)")
        precondition(report.stabilityLine.contains("30s measured / 1m 35s total crash-free"), "stabilityLine missing measured/total: \(report.stabilityLine)")
        precondition(report.stabilityLine.contains("1 frames >100 ms"), "stabilityLine missing >100 ms count: \(report.stabilityLine)")

        let md = report.markdown
        precondition(!md.contains("/Users/"), "markdown leaked /Users/: \(md)")
        precondition(!md.contains(".exe"), "markdown leaked .exe: \(md)")
        precondition(md.contains("WARM"))
        precondition(md.contains("hayt-run:"))
        precondition(md.contains("1 frames >100 ms"), "markdown missing >100 ms format: \(md)")
        precondition(md.contains("Zero Wine / Zero Rosetta"), "markdown missing runtime annotation: \(md)")

        // 5. Long run (>= 30 gameplay windows -> drops first 12 warmup windows)
        var longLines: [String] = [
            "hayt-run: profile=bench-seriesx-1440p-nofg intent=aaaa1111 effective=bbbb2222 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
            "hayt_metal: shader cache /tmp/cache (compiler=metal4, 10 shards read, req_tpg=1)",
            "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=100 misses=80",
        ]
        for i in 0..<32 {
            let fps = i < 12 ? 15.0 : 40.0
            longLines.append(summaryLine(sec: 5 + i * 5, fps: fps, frameMs: 1000.0 / fps, gpuMs: 22.0))
        }
        let parsedLong = BenchmarkReport.parse(
            logText: longLines.joined(separator: "\n"),
            telemetry: sampleTelemetry(duration: 200),
            hardware: sampleHardware(),
            build: sampleBuild(dirty: true),
            benchmarkModeLaunch: true
        )
        guard case .ready(let longReport) = parsedLong else {
            fatalError("expected .ready longReport, got \(parsedLong)")
        }
        precondition(longReport.totalGameplayWindows == 32)
        precondition(longReport.trimmedWarmupWindows == 12)
        precondition(longReport.measuredWindows == 20)
        precondition(approx(longReport.fpsMedian, 40.0))
        precondition(!longReport.warmCache, "high misses (80) must mark cache COLD")

        // 6. submitURL query parameters & override support
        let submit = report.submitURL(overrideBase: nil)
        precondition(submit != nil)
        let items = URLComponents(url: submit!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func q(_ name: String) -> String? { items.first(where: { $0.name == name })?.value }
        precondition(submit!.absoluteString.hasPrefix(BenchmarkReport.defaultSubmitBaseURL))
        precondition(q("template") == "benchmark_report.yml")
        precondition(q("project") == "Hayt")
        precondition(q("track") == nil, "track must remain un-prefilled under clean-room policy")
        precondition(q("fg_mode") == "Frame Generation OFF (preferred - pure native FPS)")
        precondition(q("metrics")?.contains("1 frames >100 ms") == true)
        precondition(q("stability")?.contains("measured /") == true)
        precondition(q("stability")?.contains("1 frames >100 ms") == true)
        precondition(q("notes")?.contains("/Users/") != true)
        precondition(submit!.absoluteString.contains("delta%3D%2B2"), "expected '+' encoded as %2B in submitURL: \(submit!.absoluteString)")
        precondition(URLComponents(url: submit!, resolvingAgainstBaseURL: false)?.percentEncodedQuery?.contains("+") == false, "raw '+' left unescaped in submitURL query")

        let customSubmit = report.submitURL(overrideBase: "https://example.org/issues/new")
        precondition(customSubmit?.absoluteString.hasPrefix("https://example.org/issues/new?") == true)
        precondition(report.submitURL(overrideBase: "http://insecure.example/new") == nil)

        // 7. latestFrameSummary parses ANSI tail cleanly
        let tail = "noise\n" + summaryLine(sec: 30, fps: 38.75, frameMs: 25.8, gpuMs: 25.1, gpuErrors: 1) + "\nmore"
        let live = BenchmarkReport.latestFrameSummary(fromTail: tail)
        precondition(live != nil && approx(live!.fps, 38.75) && live!.gpuErrors == 1)

        // 8. Settings.process(..., benchmarkMode: true) overrides env without mutating saved values
        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appendingPathComponent("hayt-bench-mode-test-" + UUID().uuidString)
        let repo = temp.appendingPathComponent("Repo")
        try fm.createDirectory(at: repo.appendingPathComponent("target/debug"), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: temp) }
        var settings = Settings(exe: temp.appendingPathComponent("title.exe").path, folder: temp.path)
        settings.values["HAYT_METALFX_FG"] = "1"
        let benchProc = settings.process(root: repo, benchmarkMode: true)
        precondition(benchProc.environment?["HAYT_METALFX_FG"] == "0")
        precondition(benchProc.environment?["HAYT_METAL_STATS"] == "1")
        precondition(benchProc.environment?["HAYT_METAL_HITCH_MS"] == "100")
        precondition(benchProc.environment?["HAYT_FRAME_RATE"] == "120", "benchmarkMode must lift default 30 FPS cap to 120")
        precondition(settings.values["HAYT_METALFX_FG"] == "1", "benchmarkMode must not mutate saved settings")
        precondition(settings.extra["HAYT_FRAME_RATE"] == nil, "benchmarkMode must not mutate saved HAYT_FRAME_RATE")

        settings.extra["HAYT_FRAME_RATE"] = "0"
        let benchProcZero = settings.process(root: repo, benchmarkMode: true)
        precondition(benchProcZero.environment?["HAYT_FRAME_RATE"] == "120", "benchmarkMode must lift HAYT_FRAME_RATE=0 to 120")

        settings.extra["HAYT_FRAME_RATE"] = "60"
        let benchProcExplicit = settings.process(root: repo, benchmarkMode: true)
        precondition(benchProcExplicit.environment?["HAYT_FRAME_RATE"] == "60", "benchmarkMode must preserve explicit HAYT_FRAME_RATE")

        // 9. submissionKey tracks build + profile and falls back to appVersion when gitShortSHA is nil
        let keyA = BenchmarkReport.submissionKey(build: sampleBuild(), profile: "seriesx-1440p-rt")
        let keyB = BenchmarkReport.submissionKey(build: BuildMeta(appVersion: "0.1.0", gitShortSHA: "deadbeef", gitDirty: false), profile: "seriesx-1440p-rt")
        let keyC = BenchmarkReport.submissionKey(build: sampleBuild(), profile: "16gb-safe")
        let keyNoGit = BenchmarkReport.submissionKey(build: BuildMeta(appVersion: "0.2.0", gitShortSHA: nil, gitDirty: false), profile: "")
        precondition(keyA == "9dd285d0::seriesx-1440p-rt", "keyA=\(keyA)")
        precondition(keyA != keyB && keyA != keyC)
        precondition(keyNoGit == "0.2.0::default", "keyNoGit=\(keyNoGit)")
        precondition(fgReport.submissionKey == keyA, "fgReport.submissionKey=\(fgReport.submissionKey)")

        // 10. Long warm session scales allowed skipped draws per window (52 total -> 12 warmup, 40 measured -> max 240)
        func longSession(skippedPerWindow: Int) -> BenchmarkReport {
            var lines: [String] = [
                "hayt-run: profile=default intent=aaaa1111 effective=bbbb2222 | console=series-s out=1920x1080 up=metalfx/balanced rays=0 fg=0 hdr=0 | host=apple7/32g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                "hayt_metal: shader cache /tmp/cache (compiler=metal4, 119 shards read, req_tpg=1)",
                "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=3600 misses=1",
            ]
            for i in 0..<52 {
                lines.append(summaryLine(sec: 5 + i * 5, fps: 12.0, frameMs: 83.3, gpuMs: 80.0, skipped: skippedPerWindow))
            }
            let parsed = BenchmarkReport.parse(
                logText: lines.joined(separator: "\n"),
                telemetry: sampleTelemetry(duration: 270),
                hardware: sampleHardware(),
                build: sampleBuild(),
                benchmarkModeLaunch: true
            )
            guard case .ready(let r) = parsed else {
                fatalError("expected .ready long session, got \(parsed)")
            }
            return r
        }
        let longWarm = longSession(skippedPerWindow: 5)
        precondition(longWarm.measuredWindows == 40 && longWarm.skippedTotal == 200)
        precondition(longWarm.warmCache, "long warm session (200 skips <= 240 ceiling) must be WARM")
        let longStorm = longSession(skippedPerWindow: 10)
        precondition(longStorm.measuredWindows == 40 && longStorm.skippedTotal == 400)
        precondition(!longStorm.warmCache, "heavy skip storm (400 skips > 240 ceiling) must be COLD")

        // 10b. Metal 3 cache lines log "pipeline archives read" (with optional stale-removal suffix)
        func metal3Session(cacheLine: String) -> BenchmarkReport {
            var lines: [String] = [
                "hayt-run: profile=16gb-safe intent=aaaa1111 effective=bbbb2222 | console=series-s out=1280x720 up=metalfx/50% rays=0 fg=0 hdr=0 | host=apple7/16g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
                cacheLine,
                "2026-12-28T06:00:01.000Z INFO shaders from the cache and translated so far hits=3000 misses=1",
            ]
            for i in 0..<5 {
                lines.append(summaryLine(sec: 5 + i * 5, fps: 22.0, frameMs: 45.4, gpuMs: 40.0, skipped: 0))
            }
            let parsed = BenchmarkReport.parse(
                logText: lines.joined(separator: "\n"),
                telemetry: sampleTelemetry(duration: 45),
                hardware: sampleHardware(),
                build: sampleBuild(),
                benchmarkModeLaunch: true
            )
            guard case .ready(let r) = parsed else {
                fatalError("expected .ready metal3 session, got \(parsed)")
            }
            return r
        }
        let m3Warm = metal3Session(cacheLine: "hayt_metal: shader cache /tmp/cache (compiler=metal3, 42 pipeline archives read)")
        precondition(m3Warm.metalCompiler == "metal3", "expected compiler=metal3, got \(String(describing: m3Warm.metalCompiler))")
        precondition(m3Warm.metalShardsRead == 42, "expected 42 pipeline archives read, got \(String(describing: m3Warm.metalShardsRead))")
        precondition(m3Warm.warmCache, "warm Metal 3 session must be marked WARM")
        precondition(m3Warm.markdown.contains("Cache Status:** WARM (42 Metal shards read, metal3)"), "unexpected markdown: \(m3Warm.markdown)")

        let m3StalePruned = metal3Session(cacheLine: "hayt_metal: shader cache /tmp/cache (compiler=metal3, 18 pipeline archives read, some made by another macOS removed)")
        precondition(m3StalePruned.metalCompiler == "metal3")
        precondition(m3StalePruned.metalShardsRead == 18)
        precondition(m3StalePruned.warmCache, "Metal 3 session with stale-removal suffix must still be marked WARM")

        let m3Cold = metal3Session(cacheLine: "hayt_metal: shader cache /tmp/cache (compiler=metal3, 0 pipeline archives read)")
        precondition(m3Cold.metalCompiler == "metal3")
        precondition(m3Cold.metalShardsRead == 0)
        precondition(!m3Cold.warmCache, "0 pipeline archives read must remain COLD")

        // 11. processTreeBytes traverses single-child multi-level process trees (matching hayt -> mast -> mast-host)
        let shell = Process()
        shell.executableURL = URL(fileURLWithPath: "/bin/sh")
        shell.arguments = [
            "-c",
            #"/usr/bin/perl -e 'my $x = "a" x (24*1024*1024); select(undef,undef,undef,10)' & child=$!; trap 'kill $child 2>/dev/null; exit 0' TERM INT; wait $child"#,
        ]
        shell.standardOutput = FileHandle.nullDevice
        shell.standardError = FileHandle.nullDevice
        try shell.run()
        defer {
            if shell.isRunning {
                shell.terminate()
                shell.waitUntilExit()
            }
        }
        var peakTree: UInt64 = 0
        for _ in 0..<40 {
            let bytes = LiveTelemetrySampler.processTreeBytes(rootPid: shell.processIdentifier)
            if bytes > peakTree { peakTree = bytes }
            if peakTree >= 16 * 1024 * 1024 { break }
            usleep(50_000)
        }
        precondition(peakTree >= 16 * 1024 * 1024, "expected grandchild footprint >= 16 MiB, got \(peakTree) bytes")

        // 12. HAYT_METAL_RECT_VERTEX telemetry scraping and markdown output
        let rvLog = [
            "hayt-run: profile=16gb-safe intent=abcd1234 effective=ef567890 | console=series-s out=1280x720 up=metalfx/50% rays=0 fg=0 hdr=0 | host=apple7/16g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0",
            "\u{001B}[32mINFO\u{001B}[0m hayt_gpu::mac_switches: HAYT_METAL_RECT_VERTEX=1: rectangle lists are completed by their vertex programs and drawn as triangles",
            "\u{001B}[32mINFO\u{001B}[0m hayt_gpu::pipeline::metal: HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles shaders=[vertex a, pixel b] why=\"made\"",
            "\u{001B}[32mINFO\u{001B}[0m hayt_gpu::pipeline::metal: HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles shaders=[vertex c, pixel d] why=\"made\"",
            "\u{001B}[32mINFO\u{001B}[0m hayt_gpu::pipeline::metal: HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles shaders=[vertex e, pixel f] why=\"not a program for it\"",
            "\u{001B}[32mINFO\u{001B}[0m hayt_gpu::pipeline::metal: HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles shaders=[vertex g, pixel h] why=\"missing Direct-AIR HAIR payload\"",
            summaryLine(sec: 5, fps: 30.0, frameMs: 33.3, gpuMs: 30.0),
            summaryLine(sec: 10, fps: 32.0, frameMs: 31.2, gpuMs: 29.0),
            summaryLine(sec: 15, fps: 31.0, frameMs: 32.2, gpuMs: 29.5),
            summaryLine(sec: 20, fps: 31.5, frameMs: 31.7, gpuMs: 29.2),
            summaryLine(sec: 25, fps: 30.5, frameMs: 32.8, gpuMs: 29.8),
        ].joined(separator: "\n")
        let rvParsed = BenchmarkReport.parse(
            logText: rvLog,
            telemetry: sampleTelemetry(duration: 25),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: true
        )
        guard case .ready(let rvReport) = rvParsed else {
            fatalError("expected .ready rect-vertex report, got \(rvParsed)")
        }
        precondition(rvReport.rectVertex == BenchmarkReport.RectVertexSummary(made: 2, skipped: 1, errors: 1))
        precondition(rvReport.rectVertex?.compactBadge == "Rect-Vertex: made=2 · skipped=1 · err=1")
        precondition(rvReport.markdown.contains("- **Rectangle Vertex Path:** active (made=2, skipped=1, errors=1)"))

        // 13. Compute mesh-pull telemetry parsing & pre-filled GitHub issue URL
        precondition(m3Warm.meshPull == nil, "non-mesh-pull report must leave meshPull nil")
        let m1Hardware = BenchmarkHardware(
            model: "MacBookPro17,1",
            chip: "Apple M1",
            gpuCores: 8,
            ramGB: 16,
            macOSVersion: "27.3.1",
            macOSBuild: "26C91",
            powerSource: "AC power"
        )
        let mpLog = """
        hayt-run: profile=16gb-safe intent=11112222 effective=33334444 | console=series-s out=1280x720 up=metalfx/44% rays=0 fg=0 hdr=0 | host=apple7/16g/macos27/arm64-mast | overrides=4 fallbacks=0 warnings=0
        2026-12-31T10:00:00.000Z INFO hayt_gpu::pipeline: HAYT_METAL_MESH_PULL enabled (adapted from earlier GPL-3.0-or-later projects; see NOTICE) mode="all" lean_reads=true clip=true linked=true
        hayt_metal: shader cache /Users/tester/Library/Caches/hayt/metal-cache (compiler=metal4, 90 shards read, req_tpg=1)
        hayt_metal: HAYT_METAL_MESH_PULL ring=384 MiB ahead=0 one_enc=1
        2026-12-31T10:00:02.000Z INFO shaders from the cache and translated so far hits=3100 misses=1
        \(summaryLine(sec: 10, fps: 22.0, frameMs: 45.4, gpuMs: 42.0))
        hayt_metal: mesh-pull (5 s): draws=4100 groups=82000 peak=84.5/384 MiB dropped=0
        \(summaryLine(sec: 15, fps: 24.0, frameMs: 41.7, gpuMs: 38.5))
        hayt_metal: mesh-pull (5 s): draws=4900 groups=98000 peak=112.2/384 MiB dropped=2
        """
        let mpParsed = BenchmarkReport.parse(
            logText: mpLog,
            telemetry: sampleTelemetry(),
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: true
        )
        guard case .ready(let mpReport) = mpParsed else {
            fatalError("expected .ready mesh-pull report, got \(mpParsed)")
        }
        guard let mp = mpReport.meshPull else {
            fatalError("expected non-nil meshPull summary")
        }
        precondition(mp.mode == "all", "expected mode=all, got \(String(describing: mp.mode))")
        precondition(mp.ringCapacityMiB == 384, "expected ringCapacityMiB=384, got \(String(describing: mp.ringCapacityMiB))")
        precondition(approx(mp.peakRingMiB ?? 0, 112.2), "expected peakRingMiB=112.2, got \(String(describing: mp.peakRingMiB))")
        precondition(mp.totalDraws == 9000, "expected totalDraws=9000, got \(mp.totalDraws)")
        precondition(mp.totalGroups == 180_000, "expected totalGroups=180000, got \(mp.totalGroups)")
        precondition(mp.totalDropped == 2, "expected totalDropped=2, got \(mp.totalDropped)")
        precondition(mp.windows == 2, "expected windows=2, got \(mp.windows)")
        precondition(mp.leanReads == true && mp.clip == true && mp.linked == true && mp.oneEnc == true)
        precondition(mp.stepTag == "full", "expected stepTag=full, got \(mp.stepTag)")
        precondition(mpReport.markdown.contains("- **Compute Mesh-Pull:** active (mode=all, step=full, more=clip,linked, lean=reads, one_enc=1, peak 112.2 / 384 MiB, draws=9000, dropped=2)"),
                     "unexpected mesh-pull markdown: \(mpReport.markdown)")
        precondition(!mpReport.markdown.contains("/Users/"), "user path leaked in mesh-pull markdown")

        // Verify stepTag classification for all step-down presets.
        precondition(BenchmarkReport.MeshPullSummary(mode: "all", ringCapacityMiB: 256, peakRingMiB: 90, totalDraws: 1, totalGroups: 1, totalDropped: 0, windows: 1, leanReads: true, clip: true, linked: true, oneEnc: true).stepTag == "full-256m")
        precondition(BenchmarkReport.MeshPullSummary(mode: "all", ringCapacityMiB: 384, peakRingMiB: 90, totalDraws: 1, totalGroups: 1, totalDropped: 0, windows: 1, leanReads: true, clip: false, linked: false, oneEnc: true).stepTag == "safe-full")
        precondition(BenchmarkReport.MeshPullSummary(mode: "depth", ringCapacityMiB: 384, peakRingMiB: 40, totalDraws: 1, totalGroups: 1, totalDropped: 0, windows: 1, leanReads: true, clip: false, linked: false, oneEnc: true).stepTag == "depth")

        guard let issueURL = mpReport.meshPullIssueURL() else {
            fatalError("expected valid meshPullIssueURL")
        }
        precondition(issueURL.absoluteString.hasPrefix("https://github.com/dartersfloss/hayt/issues/new?"))
        precondition(issueURL.query?.contains("%2B") == true, "literal '+' must be percent-encoded as %2B in GitHub issue URL")
        let issueItems = URLComponents(url: issueURL, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func iq(_ name: String) -> String? { issueItems.first(where: { $0.name == name })?.value }
        precondition(iq("title")?.contains("[M1/M2 Mesh-Pull Test]") == true, "unexpected title: \(String(describing: iq("title")))")
        precondition(iq("labels") == "mesh-pull,benchmark", "unexpected labels: \(String(describing: iq("labels")))")
        precondition(iq("body")?.contains("Compute Mesh-Pull:") == true, "missing Compute Mesh-Pull line in issue body")
        precondition(iq("body")?.contains("/Users/") == false, "user path leaked in issue body")

        // 13b. Mesh-pull reads,f16 and once=1 scraping
        let f16Log = mpLog.replacingOccurrences(
            of: "lean_reads=true clip=true linked=true",
            with: "lean_reads=true lean_f16=true once=true clip=true linked=true"
        )
        let f16Parsed = BenchmarkReport.parse(
            logText: f16Log,
            telemetry: sampleTelemetry(),
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: true
        )
        guard case .ready(let f16Report) = f16Parsed, let f16Mp = f16Report.meshPull else {
            fatalError("expected .ready f16 mesh-pull report")
        }
        precondition(f16Mp.leanReads == true && f16Mp.leanF16 == true && f16Mp.once == true)
        precondition(f16Report.markdown.contains("lean=reads,f16, once=1"), "unexpected f16 markdown: \(f16Report.markdown)")

        // 14. Combined multi-experiment scraping & sanitized experimentIssueURL
        let multiExpLog = [
            "hayt-run: profile=default intent=11111111 effective=22222222 | console=series-x out=2560x1440 up=fsr4/58% rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=3 fallbacks=0 warnings=0",
            "INFO hayt_gpu::mac_switches: HAYT_METAL_BOUNDS: Direct-AIR bounds checks kept on graphics stages and selective shaders, disabled on regular compute shaders",
            "INFO hayt_gpu::mac_switches: HAYT_NOFENCE: compute pre-write heap UAV texture loads use read-only views (access::read)",
            "INFO hayt_gpu::shader_cache: HAYT_NOFENCE: own_reads pass enabled for compute shader hash=8bbcbda6008eaa37",
            "INFO hayt_gpu::shader_cache: HAYT_NOFENCE: own_reads pass enabled for compute shader hash=0184869d6e47e5fa",
            "hayt_metal: ray tracing structures build beside drawing (HAYT_MTL4_RT_LANE=1)",
            "hayt_metal: shader cache /Users/tester/cache (compiler=metal4, 40 shards read)",
            summaryLine(sec: 10, fps: 38.0, frameMs: 26.3, gpuMs: 25.9),
            summaryLine(sec: 15, fps: 38.8, frameMs: 25.8, gpuMs: 25.4),
            summaryLine(sec: 20, fps: 38.6, frameMs: 25.9, gpuMs: 25.5),
            summaryLine(sec: 25, fps: 38.9, frameMs: 25.7, gpuMs: 25.3),
        ].joined(separator: "\n")
        let multiParsed = BenchmarkReport.parse(
            logText: multiExpLog,
            telemetry: sampleTelemetry(),
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: true,
            launchedExperiments: ["native-f16", "direct-textures", "first-level"]
        )
        guard case .ready(let multiReport) = multiParsed else {
            fatalError("expected .ready multi-experiment report, got \(multiParsed)")
        }
        precondition(multiReport.noBoundsComputeActive)
        precondition(multiReport.noFenceShaders == 2, "expected 2 nofence shaders, got \(String(describing: multiReport.noFenceShaders))")
        precondition(multiReport.rtLaneMode == "1")
        precondition(multiReport.hasActiveExperiments)
        precondition(multiReport.activeExperimentTags == ["bounds-gfx", "nofence", "rt-lane", "native-f16", "direct-textures", "first-level"], "unexpected tags: \(multiReport.activeExperimentTags)")
        precondition(multiReport.markdown.contains("- **Active Experiments:** bounds-gfx, nofence (2 shaders), rt-lane, native-f16, direct-textures, first-level"))
        guard let expURL = multiReport.experimentIssueURL() else {
            fatalError("expected valid experimentIssueURL")
        }
        let expItems = URLComponents(url: expURL, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func eq(_ name: String) -> String? { expItems.first(where: { $0.name == name })?.value }
        precondition(eq("template") == "experiment-test.yml", "expected experiment-test.yml template")
        precondition(eq("title")?.contains("[Experiment Test]") == true)
        precondition(eq("title")?.contains("nofence") == true)
        precondition(eq("labels") == "experiment,benchmark")
        precondition(eq("source_card")?.contains("Hayt.app Help Improve Hayt") == true)
        precondition(eq("report")?.contains("<!-- hayt-experiment-card: apple9 -->") == true)
        precondition(eq("report")?.contains("Active Experiments:") == true)
        precondition(eq("report")?.contains("/Users/") == false, "user path leaked in experiment issue body")

        // 14b. Mesh-pull ahead=1, HAYT_NOFENCE=all, and bounds-all scraping
        let track3Log = [
            "hayt-run: profile=default intent=11111111 effective=22222222 | console=series-s out=1920x1080 up=metalfx/50% rays=0 fg=0 hdr=0 | host=apple7/64g/macos27/arm64-mast | overrides=5 fallbacks=0 warnings=0",
            "2026-12-31T10:00:00.000Z INFO hayt_gpu::pipeline: HAYT_METAL_MESH_PULL enabled (adapted from earlier GPL-3.0-or-later projects; see NOTICE) mode=\"all\" lean_reads=true clip=true linked=true",
            "hayt_metal: HAYT_METAL_MESH_PULL ring=1024 MiB ahead=1 one_enc=1",
            "INFO hayt_gpu::mac_switches: HAYT_NOFENCE: compute pre-write heap UAV texture loads use read-only views (access::read) all=true programs=0",
            "INFO hayt_gpu::shader_cache: HAYT_NOFENCE: own_reads pass enabled for compute shader hash=8bbcbda6008eaa37",
            "INFO hayt_gpu::shader_cache: HAYT_NOFENCE: own_reads pass enabled for compute shader hash=0184869d6e47e5fa",
            "INFO hayt_gpu::shader_cache: HAYT_NOFENCE: own_reads pass enabled for compute shader hash=1111111122222222",
            "hayt_metal: shader cache /Users/tester/cache (compiler=metal4, 40 shards read)",
            summaryLine(sec: 10, fps: 40.0, frameMs: 25.0, gpuMs: 24.0),
            "hayt_metal: mesh-pull (5 s): draws=4100 groups=82000 peak=84.5/512 MiB dropped=0",
            summaryLine(sec: 15, fps: 41.0, frameMs: 24.4, gpuMs: 23.4),
            summaryLine(sec: 20, fps: 41.5, frameMs: 24.1, gpuMs: 23.1),
            summaryLine(sec: 25, fps: 42.0, frameMs: 23.8, gpuMs: 22.8),
        ].joined(separator: "\n")
        let track3Parsed = BenchmarkReport.parse(
            logText: track3Log,
            telemetry: sampleTelemetry(),
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: true,
            launchedExperiments: ["bounds-all", "nofence-all"]
        )
        guard case .ready(let track3Report) = track3Parsed else {
            fatalError("expected .ready track3 report, got \(track3Parsed)")
        }
        precondition(track3Report.meshPull?.ahead == true, "expected ahead=true")
        precondition(track3Report.meshPull?.oneEnc == true, "expected oneEnc=true")
        precondition(track3Report.noFenceAll, "expected noFenceAll=true")
        precondition(track3Report.noFenceShaders == 3, "expected 3 nofence shaders")
        precondition(track3Report.activeExperimentTags == ["mesh-pull full", "nofence-all", "bounds-all"], "unexpected track3 tags: \(track3Report.activeExperimentTags)")
        precondition(track3Report.markdown.contains("one_enc=1, ahead=1"), "expected ahead=1 in markdown: \(track3Report.markdown)")

        // 14c. FG Auto, FG Extrap, and M1/M2 FSR 4 Lite RG tags flow into report markdown
        let fgExpLog = [
            "hayt-run: profile=default intent=11111111 effective=22222222 | console=series-x out=2560x1440 up=fsr4/58% rays=1 fg=redstone hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=HAYT_FG_MULTIPLIER=auto fallbacks=0 warnings=0",
            "hayt_metal: shader cache /Users/tester/cache (compiler=metal4, 40 shards read)",
            summaryLine(sec: 10, fps: 30.0, frameMs: 33.3, gpuMs: 28.0),
            summaryLine(sec: 15, fps: 30.0, frameMs: 33.3, gpuMs: 28.1),
            summaryLine(sec: 20, fps: 30.0, frameMs: 33.3, gpuMs: 28.2),
            summaryLine(sec: 25, fps: 30.0, frameMs: 33.3, gpuMs: 28.0),
        ].joined(separator: "\n")
        let fgExpParsed = BenchmarkReport.parse(
            logText: fgExpLog,
            telemetry: sampleTelemetry(),
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: false,
            launchedExperiments: ["fg-auto", "fg-extrap", "fsr4-lite-rg"]
        )
        guard case .ready(let fgExpReport) = fgExpParsed else {
            fatalError("expected .ready fgExp report, got \(fgExpParsed)")
        }
        precondition(fgExpReport.activeExperimentTags == ["fg-auto", "fg-extrap", "fsr4-lite-rg"], "unexpected fgExp tags: \(fgExpReport.activeExperimentTags)")
        precondition(fgExpReport.markdown.contains("- **Active Experiments:** fg-auto, fg-extrap, fsr4-lite-rg"))
        precondition(track3Report.markdown.contains("nofence-all (3 shaders)"), "expected nofence-all shader count in markdown: \(track3Report.markdown)")

        // 15. Matching baseline store, deltas, 30-cap detection, mismatch rejection, and feedback prefill
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("hayt-baseline-test-\(UUID().uuidString)")
        let storeURL = tmpDir.appendingPathComponent("baselines.json")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let baseLog = [
            "hayt-run: profile=default intent=11111111 effective=22222222 | console=series-x out=2560x1440 up=fsr4/58% rays=1 fg=0 hdr=0 | host=apple9/64g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
            "hayt_metal: shader cache /Users/tester/cache (compiler=metal4, 40 shards read)",
            summaryLine(sec: 10, fps: 34.0, frameMs: 29.4, gpuMs: 28.0),
            summaryLine(sec: 15, fps: 35.0, frameMs: 28.6, gpuMs: 27.0),
            summaryLine(sec: 20, fps: 35.0, frameMs: 28.6, gpuMs: 27.0),
            summaryLine(sec: 25, fps: 36.0, frameMs: 27.8, gpuMs: 26.0),
        ].joined(separator: "\n")
        let baseTel = TelemetrySnapshot(
            startedAt: Date(timeIntervalSince1970: 1_700_000_000),
            endedAt: Date(timeIntervalSince1970: 1_700_000_060),
            peakProcessTreeBytes: 15 * 1_073_741_824,
            initialSwapBytes: 0,
            peakSwapBytes: 0,
            peakThermalLevel: 0,
            powerSource: "AC power",
            sampleCount: 10
        )
        let baseParsed = BenchmarkReport.parse(
            logText: baseLog,
            telemetry: baseTel,
            hardware: m1Hardware,
            build: sampleBuild(),
            benchmarkModeLaunch: false,
            launchedExperiments: []
        )
        guard case .ready(let baseReport) = baseParsed else { fatalError("expected ready baseline report") }
        precondition(baseReport.isEligibleBaseline)
        precondition(!multiReport.isEligibleBaseline, "experiment report must never be saved as a baseline")
        precondition(BaselineStore.record(multiReport, at: storeURL) == nil)
        let recorded = BaselineStore.record(baseReport, at: storeURL, now: Date(timeIntervalSince1970: 1_700_001_000))
        precondition(recorded != nil)

        let matched = BaselineStore.matching(for: multiReport, at: storeURL)
        precondition(matched == recorded)
        guard let comp = multiReport.compare(against: matched!, now: Date(timeIntervalSince1970: 1_700_002_000)) else {
            fatalError("expected matched experiment comparison")
        }
        precondition(comp.fpsDelta > 3.0 && comp.gpuMsDelta < -1.0 && !comp.fpsCappedNear30)
        precondition(comp.markdownTable.contains("### Baseline vs Experiments (Matched Warm Cache)"))
        precondition(comp.baselineAgeLabel == "<1h ago")

        // Cold run or mismatched output must NOT compare.
        var coldExp = multiReport
        coldExp.warmCache = false
        precondition(coldExp.compare(against: matched!) == nil)
        var diffOut = multiReport
        diffOut.manifest?.output = "1920x1080"
        precondition(diffOut.compare(against: matched!) == nil)

        // 30-fps cap mode reports GPU ms headroom.
        var capBase = matched!
        capBase.fpsMedian = 30.0
        capBase.gpuMsMedian = 30.0
        var capExp = multiReport
        capExp.fpsMedian = 30.0
        capExp.gpuMsMedian = 25.0
        let capComp = capExp.compare(against: capBase)!
        precondition(capComp.fpsCappedNear30)
        precondition(capComp.titleSummary.contains("30-cap"))
        precondition(capComp.compactBannerSummary.contains("30 fps cap"))

        // Feedback + baseline prefill & sanitization + '+' encoding.
        let fb = ExperimentFeedback(
            visuals: .clean,
            stability: .smooth,
            notes: "Tested downtown at /Users/alice/secret with title.exe"
        )
        guard let fbURL = multiReport.experimentIssueURL(baseline: matched, feedback: fb, now: Date(timeIntervalSince1970: 1_700_002_000)) else {
            fatalError("expected valid feedback issue URL")
        }
        precondition(fbURL.query?.contains("%2B") == true, "expected literal '+' escaped as %2B")
        let fbItems = URLComponents(url: fbURL, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func fbq(_ name: String) -> String? { fbItems.first(where: { $0.name == name })?.value }
        precondition(fbq("visuals") == ExperimentFeedback.VisualsRating.clean.rawValue)
        precondition(fbq("stability") == ExperimentFeedback.StabilityRating.smooth.rawValue)
        precondition(fbq("notes")?.contains("/Users/") == false && fbq("notes")?.contains("title.exe") == false)
        precondition(fbq("report")?.contains("### Baseline vs Experiments (Matched Warm Cache)") == true)
        precondition(fbq("title")?.contains("→") == true)

        // 7. Long-session WARM classification (5h 37m, 5242 hits / 66 misses -> WARM)
        precondition(BenchmarkReport.isWarmIRCache(measuredWindows: 4017, irHits: 5242, irMisses: 66, irMissesDelta: 66))
        precondition(!BenchmarkReport.isWarmIRCache(measuredWindows: 10, irHits: 500, irMisses: 66, irMissesDelta: 66), "short session with 66 misses must remain COLD")
        precondition(!BenchmarkReport.isWarmIRCache(measuredWindows: 200, irHits: 400, irMisses: 200, irMissesDelta: 200), "high miss ratio long session must remain COLD")

        // 8. Clean line-boundary truncation preserves fenced code blocks
        let longBody = String(repeating: "line content here\n", count: 90) + "```text\nhayt-run: profile=default host=apple9\n```"
        let truncated = BenchmarkReport.truncateCleanly(longBody, maxLength: 1650)
        precondition(truncated.count <= 1654)
        precondition((truncated.components(separatedBy: "```").count - 1) % 2 == 0, "code fence must be closed")
        precondition(BenchmarkReport.truncateCleanly(longBody, maxLength: 2400) == longBody)

        // 9. res_in->res_out extraction and reduced-RT dropdown detection
        var fsrLogLines: [String] = [
            "2026-12-28T06:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=fsr4/quality rays=1 fg=redstone/ane-worker hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=1 fallbacks=0 warnings=0",
            "2026-12-28T06:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 144 shards read)",
            "2026-12-28T06:00:02.000Z INFO hayt_metal: first FSR 4 frame encoded 1280x720 -> 1920x1080",
            "2026-12-28T06:00:03.000Z INFO hayt_gpu::alpha_light_set: HAYT_ALPHA_LIGHT: the ray-traced alpha light volume is cleared after each dispatch of CS_SpatialFilterAlpha",
            "2026-12-28T06:00:04.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=5",
        ]
        for i in 0..<10 {
            fsrLogLines.append(summaryLine(sec: 10 + i * 5, fps: 24.0, frameMs: 41.6, gpuMs: 40.0))
        }
        let fsrParsed = BenchmarkReport.parse(
            logText: fsrLogLines.joined(separator: "\n"),
            telemetry: TelemetrySnapshot(
                startedAt: Date(timeIntervalSince1970: 1_700_000_000),
                endedAt: Date(timeIntervalSince1970: 1_700_000_050),
                peakProcessTreeBytes: 0,
                initialSwapBytes: 0,
                peakSwapBytes: 0,
                peakThermalLevel: 0,
                powerSource: "AC power",
                sampleCount: 0
            ),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: false
        )
        guard case .ready(let fsrRep) = fsrParsed else { fatalError("expected ready fsr report") }
        precondition(fsrRep.renderResolution == "1280x720")
        precondition(fsrRep.visualsLine.contains("1280x720->1920x1080"))
        precondition(fsrRep.reducedRTSwitches)
        precondition(!fsrRep.stabilityLine.contains("swap delta"), "disk/un-sampled log must omit fabricated swap delta")
        precondition(!fsrRep.stabilityLine.contains("thermal level"), "disk/un-sampled log must omit fabricated thermal level")
        let fsrSubmit = fsrRep.submitURL()!
        let fsrItems = URLComponents(url: fsrSubmit, resolvingAgainstBaseURL: false)?.queryItems ?? []
        precondition(fsrItems.first(where: { $0.name == "ray_tracing" })?.value == "Reduced switches (RT distance, cadence or alpha)")
        let fsrNotes = fsrItems.first(where: { $0.name == "notes" })?.value ?? ""
        precondition(fsrNotes.contains("host=apple9/24g/macos27/arm64-mast"), "full manifest line must not be truncated")

        // 10. SessionHistoryStore & PastSessionDiscovery
        let discDir = tmpDir.appendingPathComponent("discovery-\(UUID().uuidString)")
        let benchLogsDir = discDir.appendingPathComponent("bench-logs")
        let histFile = discDir.appendingPathComponent("session-history.json")
        let cliLog = discDir.appendingPathComponent("last-session.log")
        let runDir = discDir.appendingPathComponent("bench-run")
        try! FileManager.default.createDirectory(at: benchLogsDir, withIntermediateDirectories: true)
        try! FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)

        let savedRec = SessionHistoryStore.record(report: baseReport, source: .launcherHistory, at: histFile, now: Date(timeIntervalSince1970: 1_700_005_000))
        precondition(SessionHistoryStore.load(from: histFile).count == 1)
        SessionHistoryStore.markSubmitted(savedRec, at: histFile, now: Date(timeIntervalSince1970: 1_700_005_100))
        precondition(SessionHistoryStore.load(from: histFile).first?.submittedToMetalWatch == true)

        // Setup log (no metal frame summary) must be skipped.
        let setupLog = benchLogsDir.appendingPathComponent("hayt-setup.log")
        try! String(repeating: "installing things...\n", count: 60).write(to: setupLog, atomically: true, encoding: .utf8)

        // Gameplay log in bench-logs (different FPS/window count so not deduped with baseReport).
        let diskLog = benchLogsDir.appendingPathComponent("hayt-play.log")
        try! fsrLogLines.joined(separator: "\n").write(to: diskLog, atomically: true, encoding: .utf8)

        // Duplicate gameplay log in cliLastSessionLog must be deduped.
        try! fsrLogLines.joined(separator: "\n").write(to: cliLog, atomically: true, encoding: .utf8)

        // Run dir with hayt.log works via parseFromLogFile.
        try! fsrLogLines.joined(separator: "\n").write(to: runDir.appendingPathComponent("hayt.log"), atomically: true, encoding: .utf8)
        guard case .success(let fromDir) = PastSessionDiscovery.parseFromLogFile(url: runDir, hardware: sampleHardware(), build: sampleBuild()) else {
            fatalError("expected parseFromLogFile to succeed on run directory")
        }
        precondition(fromDir.report.renderResolution == "1280x720")

        let discovered = PastSessionDiscovery.discover(
            historyURL: histFile,
            benchLogsDir: benchLogsDir,
            cliLastSessionLog: cliLog,
            hardware: sampleHardware(),
            build: sampleBuild()
        )
        precondition(discovered.count == 2, "expected 1 saved history + 1 deduped disk log, got \(discovered.count)")
        precondition(discovered.contains(where: { $0.submittedToMetalWatch }))
        precondition(discovered.contains(where: { $0.source == .benchLogs }))

        let afterRemove = SessionHistoryStore.remove(id: savedRec.id, at: histFile)
        precondition(afterRemove.isEmpty)

        // 11. Net improvement thresholds & PostSessionCTAState transitions
        var winBase = matched!
        winBase.fpsMedian = 25.0
        winBase.gpuMsMedian = 38.0
        var winReport = baseReport
        winReport.warmCache = true
        winReport.gpuErrorsMax = 0
        winReport.measuredWindows = 10
        winReport.fpsMedian = 26.2
        winReport.gpuMsMedian = 36.2
        precondition(winReport.isNetImprovement(against: winBase), "clear FPS+GPU win must count as net improvement")
        precondition(!winReport.isNetImprovement(against: nil), "nil baseline must not count as net improvement")

        // Noise (tiny delta) rejected.
        var noiseReport = winReport
        noiseReport.fpsMedian = 25.2
        noiseReport.gpuMsMedian = 37.8
        precondition(!noiseReport.isNetImprovement(against: winBase), "small noise delta must not pulse")

        // Regression rejected.
        var regReport = winReport
        regReport.fpsMedian = 23.0
        regReport.gpuMsMedian = 41.0
        precondition(!regReport.isNetImprovement(against: winBase), "regression must not pulse")

        // GPU error rejected.
        var errReport = winReport
        errReport.gpuErrorsMax = 1
        precondition(!errReport.isNetImprovement(against: winBase), "run with GPU errors must not pulse")

        // Cold cache rejected.
        var coldWin = winReport
        coldWin.warmCache = false
        precondition(!coldWin.isNetImprovement(against: winBase), "cold cache run must not pulse")

        // 30-fps cap GPU ms win accepted.
        precondition(capExp.isNetImprovement(against: capBase), "30-fps cap GPU ms drop must count as net improvement")

        // Flat FPS within -0.3 with >= 1.0 ms lower GPU time accepted.
        var flatGpuWin = winReport
        flatGpuWin.fpsMedian = 24.8
        flatGpuWin.gpuMsMedian = 36.8
        precondition(flatGpuWin.isNetImprovement(against: winBase), "flat FPS with lower GPU ms must count as net improvement")

        // Step 1 / Step 2 CTA state machine
        let s1 = PostSessionCTAState(showExperimentStep: true, experimentReported: false, metalWatchSubmitted: false, isNetImprovement: true)
        precondition(s1.pulseExperimentButton && !s1.pulseMetalWatchButton)
        precondition(s1.experimentButtonTitle == "1. Report to Hayt ↗" && s1.metalWatchButtonTitle.hasPrefix("2."))

        let s2 = PostSessionCTAState(showExperimentStep: true, experimentReported: true, metalWatchSubmitted: false, isNetImprovement: true)
        precondition(!s2.pulseExperimentButton && s2.pulseMetalWatchButton)
        precondition(s2.experimentButtonTitle == "1. Reported to Hayt")

        let s2NoWin = PostSessionCTAState(showExperimentStep: true, experimentReported: true, metalWatchSubmitted: false, isNetImprovement: false)
        precondition(!s2NoWin.pulseExperimentButton && !s2NoWin.pulseMetalWatchButton)

        let sDone = PostSessionCTAState(showExperimentStep: true, experimentReported: true, metalWatchSubmitted: true, isNetImprovement: true)
        precondition(!sDone.pulseExperimentButton && !sDone.pulseMetalWatchButton)
        precondition(sDone.metalWatchButtonTitle == "2. Submitted to MetalWatch")

        // Standalone normal run CTA
        let soloWin = PostSessionCTAState(showExperimentStep: false, experimentReported: false, metalWatchSubmitted: false, isNetImprovement: true)
        precondition(!soloWin.pulseExperimentButton && soloWin.pulseMetalWatchButton)
        precondition(!soloWin.metalWatchButtonTitle.hasPrefix("2."))

        let soloNoWin = PostSessionCTAState(showExperimentStep: false, experimentReported: false, metalWatchSubmitted: false, isNetImprovement: false)
        precondition(!soloNoWin.pulseMetalWatchButton)

        // Issue feedback suppresses Step 2 pulse even on net improvement.
        let s2Issue = PostSessionCTAState(showExperimentStep: true, experimentReported: true, metalWatchSubmitted: false, isNetImprovement: true, hasIssueFeedback: true)
        precondition(!s2Issue.pulseMetalWatchButton, "issue feedback must suppress Step 2 pulse")

        // 12. ExperimentRecoveryAdvice evaluation & Mesh-Pull step-down chain
        precondition(
            ExperimentRecoveryAdvice.evaluate(
                report: winReport,
                comparison: winReport.compare(against: winBase),
                exitCode: 0,
                feedback: ExperimentFeedback(visuals: .clean, stability: .smooth, notes: ""),
                currentMeshPull: nil
            ) == nil,
            "clean improvement must not show recovery advice"
        )
        let gpuErrAdv = ExperimentRecoveryAdvice.evaluate(
            report: errReport,
            comparison: nil,
            exitCode: 0,
            feedback: nil,
            currentMeshPull: nil
        )
        precondition(gpuErrAdv != nil && gpuErrAdv?.primaryAction == .turnAllOff)

        let mpFull = ExperimentRecoveryAdvice.evaluate(
            report: errReport,
            comparison: nil,
            exitCode: 0,
            feedback: nil,
            currentMeshPull: .full
        )
        precondition(mpFull?.primaryAction == .stepDownMeshPull(.lowRAM))

        let mp256 = ExperimentRecoveryAdvice.evaluate(
            report: errReport,
            comparison: nil,
            exitCode: 0,
            feedback: nil,
            currentMeshPull: .lowRAM
        )
        precondition(mp256?.primaryAction == .stepDownMeshPull(.safeFull))

        let mpSafe = ExperimentRecoveryAdvice.evaluate(
            report: errReport,
            comparison: nil,
            exitCode: 0,
            feedback: nil,
            currentMeshPull: .safeFull
        )
        precondition(mpSafe?.primaryAction == .stepDownMeshPull(.depthOnly))

        let badVisAdv = ExperimentRecoveryAdvice.evaluate(
            report: multiReport,
            comparison: nil,
            exitCode: 0,
            feedback: ExperimentFeedback(visuals: .minorGlitches, stability: .smooth, notes: ""),
            currentMeshPull: nil
        )
        precondition(badVisAdv?.primaryAction == .turnAllOff && badVisAdv?.secondaryAction == .openTroubleshoot)

        // 13. MetalWatch v2.2: 1% low, multi-upscaler res_in->res_out, world_density, MW_BENCH_V22, legacy decode
        precondition(report.fpsLow1 != nil && approx(report.fpsLow1!, 1000.0 / 31.5), "expected fpsLow1=1000/p99")
        precondition(report.metricsLine.contains("1% low 31.7, p10 "), "metricsLine missing 1% low next to p10: \(report.metricsLine)")
        precondition(report.markdown.contains("Frame pacing: 1% low 31.7 FPS (p99 31.5 ms)"), "markdown missing 1% low frame pacing line")
        precondition(report.visualsLine.contains("2560x1440->2560x1440"), "native visualsLine must include explicit res_in->res_out: \(report.visualsLine)")
        guard let v22 = report.mwBenchV22Line else { fatalError("expected MW_BENCH_V22 line") }
        precondition(v22.hasPrefix("MW_BENCH_V22 "), "bad MW_BENCH_V22 prefix")
        precondition(report.markdown.contains(v22), "markdown must include MW_BENCH_V22 line")
        let v22Data = Data(v22.dropFirst("MW_BENCH_V22 ".count).utf8)
        let v22Obj = try! JSONSerialization.jsonObject(with: v22Data) as! [String: Any]
        for k in ["hardware", "fps_avg", "fps_median", "low1", "res_in", "rt", "duration_s", "fg", "world_density", "extended"] {
            precondition(v22Obj[k] != nil, "MW_BENCH_V22 missing key \(k)")
        }
        precondition((v22Obj["fg"] as? Int) == 0)
        precondition((v22Obj["extended"] as? [String: Any])?["fg_mode"] == nil, "FG off must omit extended.fg_mode")
        precondition((v22Obj["world_density"] as? String) == "full")
        precondition((v22Obj["low1"] as? Double).map { approx($0, 31.7, tol: 0.1) } == true)

        // MetalFX FG emits extended.fg_mode == "metalfx"
        let mfxFgLog = """
        hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=metalfx/balanced rays=1 fg=1 hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0
        \(summaryLine(sec: 10, fps: 30.0, frameMs: 33.3, gpuMs: 28.0))
        \(cpuLine(sec: 10, p99Ms: 40.0, over100Ms: 0))
        \(summaryLine(sec: 15, fps: 32.0, frameMs: 31.2, gpuMs: 27.0))
        \(cpuLine(sec: 15, p99Ms: 38.0, over100Ms: 0))
        """
        guard case .ready(let mfxFgRep) = BenchmarkReport.parse(
            logText: mfxFgLog, telemetry: sampleTelemetry(), hardware: sampleHardware(), build: sampleBuild(), benchmarkModeLaunch: false
        ) else { fatalError("expected ready mfxFg report") }
        let mfxFgV22Obj = try! JSONSerialization.jsonObject(
            with: Data(mfxFgRep.mwBenchV22Line!.dropFirst("MW_BENCH_V22 ".count).utf8)
        ) as! [String: Any]
        precondition((mfxFgV22Obj["fg"] as? Int) == 1)
        precondition(((mfxFgV22Obj["extended"] as? [String: Any])?["fg_mode"] as? String) == "metalfx")

        var mfxLines: [String] = [
            "2026-12-28T06:00:00.000Z INFO hayt-run: profile=default intent=a1 effective=b2 | console=series-s out=1920x1080 up=metalfx/balanced rays=1 fg=0 hdr=0 | host=apple9/24g/macos27/arm64-mast | overrides=0 fallbacks=0 warnings=0",
            "2026-12-28T06:00:01.000Z INFO hayt_metal: shader cache /tmp/c (compiler=metal4, 48 shards read)",
            "2026-12-28T06:00:02.000Z INFO hayt_metal: MetalFX temporal scaler created 1280x720 -> 1920x1080 (cfmt=1 dfmt=1 mfmt=1 rfmt=1 auto_exp=1 dyn=0)",
            "2026-12-28T06:00:03.000Z INFO hayt_hle::population: draw distance: the world detail scale set to 0.7 (the title had stored 1)",
            "2026-12-28T06:00:04.000Z INFO hayt_gpu::shaders: shaders from the cache and translated so far hits=1000 misses=2",
        ]
        for i in 0..<10 {
            let sec = 10 + i * 5
            mfxLines.append(summaryLine(sec: sec, fps: 30.0, frameMs: 33.3, gpuMs: 28.0))
            mfxLines.append(cpuLine(sec: sec, p99Ms: 40.0, over100Ms: 0))
        }
        guard case .ready(let mfxRep) = BenchmarkReport.parse(
            logText: mfxLines.joined(separator: "\n"),
            telemetry: TelemetrySnapshot(
                startedAt: Date(timeIntervalSince1970: 1_700_000_000),
                endedAt: Date(timeIntervalSince1970: 1_700_000_050),
                peakProcessTreeBytes: 15_000_000_000,
                initialSwapBytes: 0,
                peakSwapBytes: 0,
                peakThermalLevel: 0,
                powerSource: "Battery",
                sampleCount: 10
            ),
            hardware: sampleHardware(),
            build: sampleBuild(),
            benchmarkModeLaunch: true
        ) else { fatalError("expected ready mfx report") }
        precondition(mfxRep.renderResolution == "1280x720")
        precondition(mfxRep.visualsLine.contains("1280x720->1920x1080"))
        precondition(mfxRep.isWorldDensityReduced)
        let mfxV22Obj = try! JSONSerialization.jsonObject(
            with: Data(mfxRep.mwBenchV22Line!.dropFirst("MW_BENCH_V22 ".count).utf8)
        ) as! [String: Any]
        precondition((mfxV22Obj["world_density"] as? String) == "reduced")
        precondition((mfxV22Obj["low1"] as? Double).map { approx($0, 25.0, tol: 0.1) } == true)
        precondition(((mfxV22Obj["extended"] as? [String: Any])?["power"] as? String) == "battery")

        // Backwards-compatible decode without worldDensityReduced or redstoneModeHint fields
        let enc = try! JSONEncoder().encode(report)
        var rawDict = try! JSONSerialization.jsonObject(with: enc) as! [String: Any]
        rawDict.removeValue(forKey: "worldDensityReduced")
        rawDict.removeValue(forKey: "redstoneModeHint")
        let legacyData = try! JSONSerialization.data(withJSONObject: rawDict)
        let decodedLegacy = try! JSONDecoder().decode(BenchmarkReport.self, from: legacyData)
        precondition(!decodedLegacy.isWorldDensityReduced)
        precondition(decodedLegacy.redstoneModeHint == nil)

        print("BenchmarkReport tests passed")
    }
}
