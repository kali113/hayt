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
        precondition(settings.values["HAYT_METALFX_FG"] == "1", "benchmarkMode must not mutate saved settings")

        // 9. submissionKey tracks build + profile and falls back to appVersion when gitShortSHA is nil
        let keyA = BenchmarkReport.submissionKey(build: sampleBuild(), profile: "seriesx-1440p-rt")
        let keyB = BenchmarkReport.submissionKey(build: BuildMeta(appVersion: "0.1.0", gitShortSHA: "deadbeef", gitDirty: false), profile: "seriesx-1440p-rt")
        let keyC = BenchmarkReport.submissionKey(build: sampleBuild(), profile: "16gb-safe")
        let keyNoGit = BenchmarkReport.submissionKey(build: BuildMeta(appVersion: "0.2.0", gitShortSHA: nil, gitDirty: false), profile: "")
        precondition(keyA == "9dd285d0::seriesx-1440p-rt", "keyA=\(keyA)")
        precondition(keyA != keyB && keyA != keyC)
        precondition(keyNoGit == "0.2.0::default", "keyNoGit=\(keyNoGit)")
        precondition(fgReport.submissionKey == keyA, "fgReport.submissionKey=\(fgReport.submissionKey)")

        print("BenchmarkReport tests passed")
    }
}
