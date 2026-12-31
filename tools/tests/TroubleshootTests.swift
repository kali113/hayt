import Foundation

private func expect(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

private func testTroubleshootCLIArguments() {
    var s = Settings()
    s.exe = "/tmp/fake/game.exe"
    s.values["HAYT_PROFILE"] = "seriesx-1440p-rt"

    let fastSafe = s.troubleshootCLIArguments(for: TroubleshootLaunchOptions(
        safeMode: "fast",
        armSnap: true
    ))
    expect(fastSafe == ["run", "--profile", "seriesx-1440p-rt", "--safe", "--snap", "/tmp/fake/game.exe"],
           "fast safe args mismatch: \(fastSafe)")

    let fullConfirm = s.troubleshootCLIArguments(for: TroubleshootLaunchOptions(
        safeMode: "full",
        resetCacheConfirmed: true,
        noWorkarounds: true,
        profileOverride: "16gb-safe",
        runtimeOverride: "crossarch",
        extraOverrides: ["HAYT_METAL_CANONICAL_SPANS": "0"]
    ))
    expect(fullConfirm == [
        "run", "--profile", "16gb-safe",
        "--runtime", "crossarch",
        "--safe-full", "--yes",
        "--reset-cache", "--yes",
        "--no-workarounds",
        "--set", "HAYT_METAL_CANONICAL_SPANS=0",
        "/tmp/fake/game.exe"
    ], "full confirm args mismatch: \(fullConfirm)")
}

private func testDecodeDiagnosisAndCandidateConversion() {
    let json = """
    {
      "confidence": "pinpointed",
      "headline": "Pinpointed likely fix: Test without shader/pipeline cache (--reset-cache)",
      "hayt_version": "0.2.1",
      "git_short_sha": "2384080a",
      "host_summary": "apple10/16g/macos27/arm64-mast",
      "profile": "default",
      "manifest_line": "hayt-run: profile=default intent=11111111 effective=22222222",
      "symptom": "water-or-geometry",
      "log_summary": {
        "has_log": true,
        "exit_code": 1,
        "gpu_errors_max": 2,
        "mtl4_halted": false,
        "access_revoked": false,
        "oom_detected": false,
        "shader_cache_error": true,
        "redstone_error": false,
        "mast_sigbus": false,
        "guest_crash_exception": null,
        "ir_misses_total": 0,
        "gameplay_windows": 4,
        "snap_markers_count": 1
      },
      "findings": [
        {
          "id": "shader-cache-error",
          "severity": "warning",
          "title": "Metal shader or pipeline archive reported a load error",
          "detail": "Test without cache first.",
          "rule": "log:shader-cache-error"
        }
      ],
      "non_default_overrides": [],
      "changed_since_last_good": [
        {
          "key": "HAYT_METAL_CANONICAL_SPANS",
          "previous_value": "0",
          "current_value": "1",
          "title": "One GPU address per buffer"
        }
      ],
      "candidates": [
        {
          "id": "bypass-cache",
          "title": "Test without shader/pipeline cache (--reset-cache)",
          "reason": "Isolates stale archives.",
          "env_overrides": {"HAYT_METAL_NO_CACHE": "1"},
          "cli_flags": ["--reset-cache"],
          "retry_command": "hayt run --reset-cache --set HAYT_METAL_NO_CACHE=1 <game.exe>",
          "safe_mode": "off",
          "cache_bypass": true,
          "rebuilds_shaders": true,
          "requires_confirmation": true,
          "confirmation_prompt": "Are you sure you want to do this?",
          "changed_since_last_good": false,
          "pinpointed": true
        },
        {
          "id": "canonical-spans",
          "title": "One GPU address per buffer (HAYT_METAL_CANONICAL_SPANS=0)",
          "reason": "Disable on black squares.",
          "env_overrides": {"HAYT_METAL_CANONICAL_SPANS": "0"},
          "cli_flags": [],
          "retry_command": "hayt run --set HAYT_METAL_CANONICAL_SPANS=0 <game.exe>",
          "safe_mode": "off",
          "cache_bypass": false,
          "rebuilds_shaders": false,
          "requires_confirmation": false,
          "confirmation_prompt": null,
          "changed_since_last_good": true,
          "pinpointed": false
        }
      ],
      "snap_summary": {
        "snap_dir_local": "/tmp/snaps/s1",
        "snap_count": 6,
        "burst_count": 1,
        "worst_blink_tile": 0.56,
        "min_ssim": 0.9988
      }
    }
    """
    let dto = try! TroubleshootBridge.decodeDiagnosis(Data(json.utf8))
    expect(dto.shouldAutoSurface, "pinpointed + exit_code=1 must auto-surface")
    expect(dto.candidates.count == 2, "expected 2 candidates")
    expect(dto.candidates[0].requires_confirmation, "cache bypass requires confirmation")

    let unconfirmedOpts = dto.candidates[0].toLaunchOptions(armSnap: true, confirmed: false)
    expect(!unconfirmedOpts.resetCacheConfirmed, "unconfirmed cache bypass must not set resetCacheConfirmed")
    let confirmedOpts = dto.candidates[0].toLaunchOptions(armSnap: true, confirmed: true)
    expect(confirmedOpts.resetCacheConfirmed && confirmedOpts.armSnap, "confirmed cache bypass should set flag")
    expect(confirmedOpts.extraOverrides["HAYT_METAL_NO_CACHE"] == nil, "cache_bypass removes duplicate env var")

    let pair = dto.candidates[1].primaryWorkaroundPair
    expect(pair?.key == "HAYT_METAL_CANONICAL_SPANS" && pair?.value == "0", "primary workaround pair mismatch")
    expect(dto.snap_summary?.snap_count == 6 && dto.snap_summary?.worst_blink_tile == 0.56, "snap summary mismatch")
}

private func testDecodeWorkaroundsSnapAndIssueDraft() {
    let waJSON = """
    {
      "schema_version": 1,
      "current_version": "0.2.1",
      "path": "/tmp/workarounds.toml",
      "last_known_good": null,
      "workarounds": [
        {
          "key": "HAYT_METAL_CANONICAL_SPANS",
          "value": "0",
          "added_version": "0.2.0",
          "reason": "water squares",
          "saved_at_unix": 1798660000,
          "stale": true
        }
      ]
    }
    """
    let wa = try! TroubleshootBridge.decodeWorkarounds(Data(waJSON.utf8))
    expect(wa.workarounds.count == 1 && wa.workarounds[0].stale, "workaround decode mismatch")

    let snapJSON = """
    {
      "label": "snap-01",
      "frames": 6,
      "stride": 1,
      "snap_dir": "/tmp/snaps/s1",
      "trigger_path": "/tmp/snaps/s1/trigger",
      "moment_path": "/tmp/snaps/s1/snap-01-moment.txt"
    }
    """
    let snap = try! TroubleshootBridge.decodeSnapTrigger(Data(snapJSON.utf8))
    expect(snap.label == "snap-01" && snap.frames == 6, "snap decode mismatch")

    let issueText = """
    Title: [Diagnose] Water / geometry artifacts on apple9/64g/macos27/arm64-mast (workaround: HAYT_METAL_CANONICAL_SPANS=0)

    ### Hayt Clean-Room Diagnostic Report (Text Only)

    - **Confirmed Workaround:** `HAYT_METAL_CANONICAL_SPANS=0`

    Pre-filled GitHub Issue URL (clean-room text only):
    https://github.com/dartersfloss/hayt/issues/new?title=Test&body=Hello%20World
    """
    let draft = TroubleshootBridge.parseIssueDraft(issueText)
    expect(draft != nil, "issue draft parse failed")
    expect(draft?.title.contains("HAYT_METAL_CANONICAL_SPANS=0") == true, "title mismatch")
    expect(draft?.body.contains("Clean-Room Diagnostic Report") == true, "body mismatch")
    expect(draft?.url?.absoluteString == "https://github.com/dartersfloss/hayt/issues/new?title=Test&body=Hello%20World", "url mismatch")
}

private func testLaunchPhaseParsing() {
    expect(LaunchPhase.parse(output: "") == .starting, "empty output should be starting")
    let prewarmPhase = LaunchPhase.parse(output: "hayt: checking shader cache for profile 'default'\nhayt-prewarm: stage=shaders done=50 total=100 pct=50")
    expect(
        prewarmPhase == .preparingShaders(percent: 50)
            && prewarmPhase.badgeText == "50%"
            && prewarmPhase.progressFraction == 0.5,
        "prewarm percent parse mismatch"
    )
    let corePhase = LaunchPhase.parse(output: """
        hayt: checking shader cache for profile 'default'
        hayt-prewarm: stage=done warm=1
        Shader pack scan skipped (cache warm).
        hayt: building x86_64 runtime for Mast -> /tmp/hayt-rt.exe
           Compiling hayt-core v0.2.1 (/tmp/crates/hayt-core)
        """)
    expect(
        corePhase == .buildingRuntime(step: 1, totalSteps: 4, stepLabel: "Preparing core files")
            && corePhase.badgeText == "Step 1 of 4"
            && corePhase.progressFraction == nil,
        "hayt-core runtime progress mismatch"
    )
    expect(corePhase.title == "Finishing Hayt update…", "buildingRuntime plain title mismatch")

    let gpuPhase = LaunchPhase.parse(output: """
        hayt: building x86_64 runtime for Mast -> /tmp/hayt-rt.exe
           Compiling hayt-core v0.2.1 (/tmp/crates/hayt-core)
           Compiling hayt-gpu v0.2.1 (/tmp/crates/hayt-gpu)
        """)
    expect(
        gpuPhase == .buildingRuntime(step: 2, totalSteps: 4, stepLabel: "Optimizing Metal graphics")
            && gpuPhase.badgeText == "Step 2 of 4",
        "hayt-gpu runtime progress mismatch"
    )

    let hlePhase = LaunchPhase.parse(output: """
        hayt: building x86_64 runtime for Mast -> /tmp/hayt-rt.exe
           Compiling hayt-gpu v0.2.1 (/tmp/crates/hayt-gpu)
           Compiling hayt-hle v0.2.1 (/tmp/crates/hayt-hle)
        """)
    expect(
        hlePhase == .buildingRuntime(step: 3, totalSteps: 4, stepLabel: "Setting up controllers & game support")
            && hlePhase.badgeText == "Step 3 of 4",
        "hayt-hle runtime progress mismatch"
    )

    let rtPhase = LaunchPhase.parse(output: """
        hayt: building x86_64 runtime for Mast -> /tmp/hayt-rt.exe
           Compiling hayt-gpu v0.2.1 (/tmp/crates/hayt-gpu)
           Compiling hayt-runtime v0.2.1 (/tmp/apps/hayt)
        """)
    expect(
        rtPhase == .buildingRuntime(step: 4, totalSteps: 4, stepLabel: "Finishing up")
            && rtPhase.badgeText == "Step 4 of 4"
            && rtPhase.progressFraction == nil,
        "hayt-runtime progress mismatch"
    )
    expect(
        LaunchPhase.parse(output: "hayt: building ARM64 Metal bridge -> /tmp/target/metal-arm64") == .buildingBridge,
        "building bridge parse mismatch"
    )
    let finishedPhase = LaunchPhase.parse(output: "   Compiling hayt-runtime v0.2.1\n    Finished `release` profile [optimized] target(s) in 1m 12s")
    expect(finishedPhase == .launchingGame && finishedPhase.progressFraction == nil, "finished release parse mismatch")
    expect(
        LaunchPhase.parse(output: "2026-12-30 INFO hayt: metal frame summary fps=60.0 gpu_ms=10.0 gpu_errors=0") == .inGame,
        "frame summary should be inGame"
    )
    expect(
        LaunchPhase.parse(output: "   Compiling hayt-gpu", hasFrameTelemetry: true) == .inGame,
        "hasFrameTelemetry should force inGame"
    )
}

private func testStutterAndPipelineAutoSurface() {
    func makeReport(confidence: String, stutterWindows: Int, hitches: Int, skips: Int, skipWindows: Int) -> DiagnosisReportDTO {
        let json = """
        {
          "confidence": "\(confidence)",
          "headline": "Test",
          "hayt_version": "0.2.1",
          "git_short_sha": "abcdef0",
          "host_summary": "apple9/64g/macos27/arm64-mast",
          "profile": "default",
          "manifest_line": "hayt-run: profile=default",
          "symptom": null,
          "log_summary": {
            "has_log": true,
            "exit_code": 0,
            "gpu_errors_max": 0,
            "mtl4_halted": false,
            "access_revoked": false,
            "oom_detected": false,
            "shader_cache_error": false,
            "redstone_error": false,
            "mast_sigbus": false,
            "guest_crash_exception": null,
            "ir_misses_total": null,
            "gameplay_windows": 15,
            "hitches_total": \(hitches),
            "worst_frame_ms": 256,
            "worst_gameplay_frame_ms": 180,
            "stutter_windows": \(stutterWindows),
            "pipeline_skips_total": \(skips),
            "pipeline_skip_windows": \(skipWindows),
            "snap_markers_count": 0
          },
          "findings": [],
          "non_default_overrides": [],
          "changed_since_last_good": [],
          "candidates": [],
          "snap_summary": null
        }
        """
        return try! TroubleshootBridge.decodeDiagnosis(Data(json.utf8))
    }

    let clean = makeReport(confidence: "clean", stutterWindows: 0, hitches: 0, skips: 85, skipWindows: 1)
    expect(!clean.shouldAutoSurface, "clean load spike + 85 skips should not auto-surface")

    let stutter = makeReport(confidence: "suspected", stutterWindows: 3, hitches: 0, skips: 0, skipWindows: 0)
    expect(stutter.shouldAutoSurface, "stutter_windows>=3 should auto-surface")

    let skips = makeReport(confidence: "suspected", stutterWindows: 0, hitches: 0, skips: 220, skipWindows: 4)
    expect(skips.shouldAutoSurface, "pipeline_skips>=200 should auto-surface")
}

private func testHardwareFitAdvisory() {
    func makeConfig(gpuFamily: Int, ramGB: Int, chipTier: String, env: [String: String]) -> EffectiveConfig {
        let envJSON = env.map { "\"\($0.key)\": \"\($0.value)\"" }.joined(separator: ", ")
        let json = """
        {
          "profile": "custom",
          "intent_hash": "11111111",
          "effective_hash": "22222222",
          "shader_hash": "33333333",
          "manifest": "hayt-run: profile=custom",
          "host": {
            "gpu_family": \(gpuFamily),
            "ram_gb": \(ramGB),
            "macos_major": 27,
            "runtime": "arm64-mast",
            "fsr4_installed": true,
            "redstone_installed": false,
            "fanless": false,
            "chip_tier": "\(chipTier)"
          },
          "env": { \(envJSON) },
          "sources": {},
          "fallbacks": [],
          "diagnostics": [],
          "memory_estimate": null
        }
        """
        return try! JSONDecoder().decode(EffectiveConfig.self, from: Data(json.utf8))
    }

    let m1_16 = makeConfig(gpuFamily: 7, ramGB: 16, chipTier: "pro", env: ["HAYT_CONSOLE": "series-x", "HAYT_OUTPUT": "2560x1440"])
    let adv16 = HardwareFitAdvisory.evaluate(config: m1_16)
    expect(adv16?.targetProfileID == "16gb-safe", "M1 16 GB overspec should recommend 16gb-safe")

    let m1_24 = makeConfig(gpuFamily: 7, ramGB: 24, chipTier: "pro", env: ["HAYT_RAYS": "1"])
    let advM1 = HardwareFitAdvisory.evaluate(config: m1_24)
    expect(advM1?.targetProfileID == "default", "M1 24 GB RT overspec should recommend default")

    let m4_64 = makeConfig(gpuFamily: 9, ramGB: 64, chipTier: "max", env: ["HAYT_CONSOLE": "series-x", "HAYT_OUTPUT": "2560x1440", "HAYT_RAYS": "1"])
    expect(HardwareFitAdvisory.evaluate(config: m4_64) == nil, "M4 Max 64 GB should not get overspec advisory")
}

private func testRedstoneANEDiagnosisDecodingAndSuggestion() {
    let cleanJSON = """
    {
      "confidence": "clean",
      "headline": "Session log looks clean.",
      "hayt_version": "0.2.1",
      "git_short_sha": "82beee98",
      "host_summary": "apple9/64g/macos27/arm64-mast",
      "profile": "seriesx-1440p-rt",
      "manifest_line": "hayt-run: profile=seriesx-1440p-rt",
      "symptom": null,
      "log_summary": {
        "has_log": true,
        "exit_code": 0,
        "gpu_errors_max": 0,
        "mtl4_halted": false,
        "access_revoked": false,
        "oom_detected": false,
        "shader_cache_error": false,
        "redstone_error": false,
        "mast_sigbus": false,
        "guest_crash_exception": null,
        "ir_misses_total": 0,
        "gameplay_windows": 12,
        "hitches_total": 0,
        "worst_frame_ms": 38,
        "worst_gameplay_frame_ms": 38,
        "stutter_windows": 0,
        "pipeline_skips_total": 0,
        "pipeline_skip_windows": 0,
        "gameplay_fps_median": 30.0,
        "gameplay_gpu_ms_median": 28.6,
        "redstone_ane_active": false,
        "redstone_ane_untested": false,
        "redstone_ane_fallbacks": 0,
        "redstone_ane_busy_total": 0,
        "snap_markers_count": 0
      },
      "findings": [],
      "non_default_overrides": [],
      "changed_since_last_good": [],
      "candidates": [
        {
          "id": "enable-redstone-ane-worker",
          "title": "Enable AMD Redstone Neural Engine worker (--fg-ane worker)",
          "reason": "Frees GPU time on GPU-bound Apple 9/10 sessions.",
          "env_overrides": { "HAYT_REDSTONE_NEURAL": "worker" },
          "cli_flags": [],
          "retry_command": "hayt run --set HAYT_REDSTONE_NEURAL=worker <game.exe>",
          "safe_mode": "off",
          "cache_bypass": false,
          "rebuilds_shaders": false,
          "requires_confirmation": false,
          "confirmation_prompt": null,
          "changed_since_last_good": false,
          "pinpointed": false
        }
      ],
      "snap_summary": null
    }
    """
    let cleanReport = try! TroubleshootBridge.decodeDiagnosis(Data(cleanJSON.utf8))
    expect(!cleanReport.shouldAutoSurface, "clean ANE suggestion must not auto-surface")
    expect(cleanReport.log_summary.gameplay_fps_median == 30.0, "fps median must decode")
    expect(cleanReport.log_summary.gameplay_gpu_ms_median == 28.6, "gpu median must decode")
    let optCand = cleanReport.candidates.first!
    expect(optCand.primaryWorkaroundPair?.key == "HAYT_REDSTONE_NEURAL" && optCand.primaryWorkaroundPair?.value == "worker", "primaryWorkaroundPair must expose ANE worker")
    expect(optCand.toLaunchOptions(armSnap: false).extraOverrides["HAYT_REDSTONE_NEURAL"] == "worker", "toLaunchOptions must pass HAYT_REDSTONE_NEURAL=worker")

    let fbJSON = """
    {
      "confidence": "pinpointed",
      "headline": "Pinpointed ANE fallback",
      "hayt_version": "0.2.1",
      "git_short_sha": "82beee98",
      "host_summary": "apple10/16g/macos27/arm64-mast",
      "profile": "16gb-safe",
      "manifest_line": "hayt-run: profile=16gb-safe",
      "symptom": null,
      "log_summary": {
        "has_log": true,
        "exit_code": 0,
        "gpu_errors_max": 0,
        "mtl4_halted": false,
        "access_revoked": false,
        "oom_detected": false,
        "shader_cache_error": false,
        "redstone_error": false,
        "mast_sigbus": false,
        "guest_crash_exception": null,
        "ir_misses_total": 0,
        "gameplay_windows": 12,
        "hitches_total": 0,
        "worst_frame_ms": 60,
        "worst_gameplay_frame_ms": 60,
        "stutter_windows": 0,
        "pipeline_skips_total": 0,
        "pipeline_skip_windows": 0,
        "gameplay_fps_median": 20.7,
        "gameplay_gpu_ms_median": 35.0,
        "redstone_ane_active": true,
        "redstone_ane_untested": false,
        "redstone_ane_fallbacks": 4,
        "redstone_ane_busy_total": 0,
        "snap_markers_count": 0
      },
      "findings": [],
      "non_default_overrides": [],
      "changed_since_last_good": [],
      "candidates": [
        {
          "id": "redstone-ane-to-gpu",
          "title": "Keep AMD Redstone on GPU",
          "reason": "Avoids repeated ANE fallbacks.",
          "env_overrides": { "HAYT_REDSTONE_NEURAL": "0" },
          "cli_flags": [],
          "retry_command": "hayt run --set HAYT_REDSTONE_NEURAL=0 <game.exe>",
          "safe_mode": "off",
          "cache_bypass": false,
          "rebuilds_shaders": false,
          "requires_confirmation": false,
          "confirmation_prompt": null,
          "changed_since_last_good": false,
          "pinpointed": true
        }
      ],
      "snap_summary": null
    }
    """
    let fbReport = try! TroubleshootBridge.decodeDiagnosis(Data(fbJSON.utf8))
    expect(fbReport.shouldAutoSurface, "pinpointed ANE fallback must auto-surface")
    expect(fbReport.log_summary.redstone_ane_active == true, "redstone_ane_active must decode")
    expect(fbReport.log_summary.redstone_ane_fallbacks == 4, "redstone_ane_fallbacks must decode")
    let fbCand = fbReport.candidates.first!
    expect(fbCand.primaryWorkaroundPair?.key == "HAYT_REDSTONE_NEURAL" && fbCand.primaryWorkaroundPair?.value == "0", "fallback candidate must expose HAYT_REDSTONE_NEURAL=0")
}

private func testMtl4QueueStallAndGuestCrashFieldsDecoding() {
    let json = """
    {
      "confidence": "pinpointed",
      "headline": "Pinpointed likely fix: Switch FG to Apple MetalFX (HAYT_METALFX_FG=1)",
      "hayt_version": "0.3.0",
      "git_short_sha": "27cc2f68",
      "host_summary": "apple9/96g/macos27/arm64-mast",
      "profile": "seriesx-1440p-pro-rt",
      "manifest_line": "hayt-run: profile=seriesx-1440p-pro-rt",
      "symptom": null,
      "log_summary": {
        "has_log": true,
        "exit_code": 0,
        "gpu_errors_max": 0,
        "mtl4_halted": false,
        "handoff_gate_timeouts": 5,
        "fg_presenter_timed_out": true,
        "late_cb_count": 3,
        "late_cb_max_ms": 5520,
        "mtl4_silent_stall": true,
        "mtl4_queue_replaces": 2,
        "access_revoked": false,
        "oom_detected": false,
        "jetsam_sigkill": true,
        "thermal_pressure_max": 2,
        "headless_window_error": true,
        "shader_cache_error": false,
        "redstone_error": false,
        "mast_sigbus": false,
        "guest_crash_exception": "0xc0000005",
        "guest_crash_site": "title.dll+0x112233",
        "guest_crash_null_write": true,
        "ir_misses_total": 0,
        "gameplay_windows": 100,
        "snap_markers_count": 0
      },
      "findings": [],
      "non_default_overrides": [],
      "changed_since_last_good": [],
      "candidates": [],
      "snap_summary": null
    }
    """
    let dto = try! TroubleshootBridge.decodeDiagnosis(Data(json.utf8))
    expect(dto.shouldAutoSurface, "queue stall and guest crash must auto-surface")
    expect(dto.log_summary.handoff_gate_timeouts == 5, "handoff_gate_timeouts mismatch")
    expect(dto.log_summary.fg_presenter_timed_out == true, "fg_presenter_timed_out mismatch")
    expect(dto.log_summary.late_cb_count == 3 && dto.log_summary.late_cb_max_ms == 5520, "late_cb fields mismatch")
    expect(dto.log_summary.mtl4_silent_stall == true, "mtl4_silent_stall mismatch")
    expect(dto.log_summary.mtl4_queue_replaces == 2, "mtl4_queue_replaces mismatch")
    expect(dto.log_summary.jetsam_sigkill == true, "jetsam_sigkill mismatch")
    expect(dto.log_summary.thermal_pressure_max == 2, "thermal_pressure_max mismatch")
    expect(dto.log_summary.headless_window_error == true, "headless_window_error mismatch")
    expect(dto.log_summary.guest_crash_site == "title.dll+0x112233", "guest_crash_site mismatch")
    expect(dto.log_summary.guest_crash_null_write == true, "guest_crash_null_write mismatch")

    let cleanExitCrashJSON = json.replacingOccurrences(of: "\"confidence\": \"pinpointed\"", with: "\"confidence\": \"clean\"")
    let cleanExitCrash = try! TroubleshootBridge.decodeDiagnosis(Data(cleanExitCrashJSON.utf8))
    expect(cleanExitCrash.shouldAutoSurface, "guest_crash_exception / handoff_gate_timeouts must auto-surface even with exit_code=0")
}

@main
enum TroubleshootTestMain {
    static func main() {
        testTroubleshootCLIArguments()
        testDecodeDiagnosisAndCandidateConversion()
        testDecodeWorkaroundsSnapAndIssueDraft()
        testLaunchPhaseParsing()
        testStutterAndPipelineAutoSurface()
        testHardwareFitAdvisory()
        testRedstoneANEDiagnosisDecodingAndSuggestion()
        testMtl4QueueStallAndGuestCrashFieldsDecoding()
        print("TroubleshootTests: PASS")
    }
}
