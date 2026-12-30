import Foundation
import Metal

struct Option: Identifiable {
    let id: String
    let name: String
    let choices: [(String, String)]
    let hint: String
    var defaultLabel: String {
        switch id {
        case "HAYT_CONSOLE": "Series S (default)"
        case "HAYT_METAL_ASPECT_16_9": "Fit 16:9 (default)"
        case "HAYT_DISPLAY_MODE": "Native fullscreen / last used in game (default)"
        case "HAYT_PREFERRED_DISPLAY": "Automatic — Prefer External (default)"
        case "HAYT_UPSCALER_MODE": "Balanced (58%)"
        case "HAYT_FIDELITYFX_METALFX": "FSR 4 Lite (default)"
        case "HAYT_OUTPUT": "Game default"
        case "RAYS": "Automatic"
        case "HAYT_PREWARM": "Automatic (default)"
        case "HAYT_KEYMAP": "PC (default)"
        case "HAYT_KEYS": "On (default)"
        case "HAYT_WINE_RUNTIME": "Mast Framework (default)"
        case "HAYT_PROFILE": "Default (Series S 1080p)"
        case "HAYT_FULL_REFLECTIONS": "Automatic (follows Pro)"
        case "HAYT_METALFX_FG_SHADOWS", "HAYT_FIRST_LEVEL", "HAYT_METAL_TILE_SURVEY": "Off (default)"
        case "HAYT_DIRECT_TEXTURES", "HAYT_IDLE_TEXTURE_MEMORY", "HAYT_SERIES_S_POOLS": "Automatic (default)"
        default: "Default"
        }
    }
    init(_ key: String, _ name: String, _ values: String = "1:On|0:Off", _ hint: String = "") {
        id = ["RAYS", "RAYS_PLUS"].contains(key) ? key : "HAYT_" + key
        self.name = name
        self.hint = hint
        choices = values.components(separatedBy: "|").map {
            // The value ends at the first colon; a label may hold colons of its own ("16:10").
            let parts = $0.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
            return (parts[0], parts.last!)
        }
    }
}

let runProfile = Option("PROFILE", "Profile",
    "default:Default (Series S 1080p)|16gb-safe:16 GB Safe|series-s-1080p-rt:Series S 1080p RT|seriesx-1440p-rt:Series X 1440p RT|seriesx-1440p-high-rt:Series X 1440p High RT|seriesx-1440p-pro-rt:Series X 1440p Pro RT|seriesx-4k-rt:Series X 4K RT|seriesx-4k-pro-rt:Series X 4K Pro RT|bench-seriesx-1440p-nofg:Benchmark 1440p (No FG)",
    "Declarative profile from profiles/*.toml. Hardware policy applies automatically. M4 Max FG=1: 1440p RT ~36.2 fps (28.5 ms GPU); High RT ~33.3–34.0 fps (+2.1 ms GPU); 4K RT ~24.7 fps (+13.9 ms GPU). Pro RT profiles enable Pro graphics and full-res RT reflections.")
let quick = [
    runProfile,
    Option("CONSOLE", "Console profile", "series-x:Series X", "Series X needs more memory and GPU power."),
    Option("OUTPUT", "Output size", "1280x720:1280 × 720|1664x936:1664 × 936|1728x1080:1728 × 1080 (16:10, fills a MacBook screen)|1920x1080:1920 × 1080|2304x1440:2304 × 1440 (16:10, fills a MacBook screen)|2560x1440:2560 × 1440|3840x2160:3840 × 2160", "Series S normally outputs 1920 × 1080. The 16:10 sizes fill a MacBook screen with no black bars; sizes from 2304 × 1440 up need the Series X profile."),
    Option("RAYS", "Lighting", "0:No rays (fill)|1:Hardware rays|compute:Compute rays|hybrid:Hybrid (experimental)"),
    Option("APP", "Game as its own app", "1:On|0:Off", "Mast enables macOS Game Mode automatically in full screen. On ARM64 Wine, enables Game Mode in full screen and lets screen recording select the game by name (requires a signed wine.app loader with Game Mode keys).")
]
let renderQuality = Option("UPSCALER_MODE", "Render quality",
    "quality:Quality|" + (50...66).reversed().filter { $0 != 58 }.map { "\($0)%" }.joined(separator: "|"),
    "Balanced (58%) is the default. Quality uses a higher render scale (M4 Max 1440p RT FG: -3.1 fps, +2.7 ms GPU, sharper distant detail). Below 58% runs faster and looks softer.")
// The "fsr4-" values are the launcher's own: the game gets the temporal path with HAYT_FSR4 and HAYT_FSR4_MODE
// (bridge/fsr4). Unset is FSR 4 Lite on every Apple Silicon Mac (M1 to M4 run it on the port's slower kernels).
// Where the optional FSR 4 bridge is not installed, or FSR 4 cannot start, MetalFX temporal upscales.
let upscaler = Option("FIDELITYFX_METALFX", "Upscaler",
    "fsr4-lite:FSR 4 Lite|fsr4-lite-pixfix:FSR 4 Lite + pixel fix|fsr4-full:FSR 4.1.1 full model|fsr4-full-exact:FSR 4.1.1 full, exact math|fsr4-full-lossy:FSR 4.1.1 full, lossy|fsr4-lite-rg:FSR 4 Lite, reduced grid|fsr4-full-rg:FSR 4.1.1 full, reduced grid|temporal:MetalFX temporal|spatial:MetalFX spatial|bilinear:Bilinear|0:Game",
    "FSR 4 needs its optional component (System → FSR 4 upscaler → Install). Above 1920 × 1080 only FSR 4 Lite runs, and a component installed before 20 Dec 2026 must be installed again for it. Otherwise MetalFX temporal upscales. The full models cost more GPU time than Lite. The reduced-grid choices cost less and are lossy.")
// The window's display mode (crates/hayt-hle/src/display_mode.rs). Unset keeps the one last chosen in game (F10 or
// Option-Enter, saved in settings.ini); a choice here wins over it for each launch.
let displayMode = Option("DISPLAY_MODE", "Display mode",
    "windowed:Windowed|borderless:Borderless fullscreen|native:Native fullscreen (macOS)",
    "First launch starts in macOS native fullscreen for Game Mode and lower frame pacing overhead. Changes made in game (F10 or Option-Enter) persist in settings.ini. Borderless and Windowed remain selectable here; render and output sizes stay the same.")
// The display the game goes on (crates/hayt-hle/src/display_target.rs). A display is saved by its macOS UUID, never
// by its place in the list; its name is kept beside it for when it is not connected. Unset keeps the one chosen in
// game (F10, settings.ini), automatic at first; a choice here wins over it for each launch.
let preferredDisplay = Option("PREFERRED_DISPLAY", "Preferred display",
    "auto:Automatic — prefer external|builtin:Built-in display|primary:Primary display",
    "Automatic puts the game on an external display, moves it to the built-in one when that is unplugged and back when it returns.")
let preferredDisplayName = "HAYT_PREFERRED_DISPLAY_NAME"

/// A display connected now, as Hayt.app lists it (Displays.swift): its macOS UUID, name and whether it is built in.
struct ConnectedDisplay: Equatable {
    let uuid: String
    let name: String
    let builtin: Bool
}

/// A CoreFoundation UUID string (8-4-4-4-12 hex digits), the form a display is saved in.
func isDisplayUUID(_ text: String) -> Bool {
    let groups = text.split(separator: "-", omittingEmptySubsequences: false)
    return groups.count == 5 && zip(groups, [8, 4, 4, 4, 12]).allSatisfy { group, count in
        group.count == count && group.allSatisfy(\.isHexDigit) && group.allSatisfy(\.isASCII)
    }
}

extension Settings {
    /// The Preferred display menu: the fixed choices, each display connected now by its UUID (external ones first),
    /// and a saved display that is not connected, by the name kept with it.
    func displayChoices(_ connected: [ConnectedDisplay]) -> [(String, String)] {
        var list = preferredDisplay.choices
        let sorted = connected.sorted { ($0.builtin ? 1 : 0, $0.name, $0.uuid) < ($1.builtin ? 1 : 0, $1.name, $1.uuid) }
        for display in sorted where !list.contains(where: { $0.0 == display.uuid }) {
            list.append((display.uuid, display.name))
        }
        if let saved = values[preferredDisplay.id], isDisplayUUID(saved),
           !list.contains(where: { $0.0.caseInsensitiveCompare(saved) == .orderedSame }) {
            let name = values[preferredDisplayName].flatMap { $0.isEmpty ? nil : $0 } ?? "Saved display"
            list.append((saved, name + " (not connected)"))
        }
        return list
    }

    /// Chooses a preferred display, keeping a named display's name beside its UUID.
    mutating func selectDisplay(_ value: String?, connected: [ConnectedDisplay]) {
        values[preferredDisplay.id] = value
        if let value, isDisplayUUID(value) {
            if let display = connected.first(where: { $0.uuid.caseInsensitiveCompare(value) == .orderedSame }) {
                values[preferredDisplayName] = display.name
            }
        } else {
            values[preferredDisplayName] = nil
        }
    }
}

let display = [
    displayMode,
    preferredDisplay,
    renderQuality,
    upscaler,
    Option("METALFX_FG", "Frame generation", "1:MetalFX|redstone:AMD Redstone|0:Off",
           "Requires macOS 26 and temporal upscaling. On M3, M4, and M5 (Apple 9+), AMD Redstone is the default once installed (falling back to MetalFX if missing or on unsupported sizes); M1 and M2 default to MetalFX."),
    Option("METALFX_FG_CLEAN", "Motion clean-up", "1:On|0:Off", "Reduces motion smear around moving edges when Frame Generation is on."),
    Option("METAL_ASPECT_16_9", "Aspect ratio", "0:Stretch to fill", "Fit keeps the picture in proportion with black bars where needed. Stretch fills the window or fullscreen display."),
    Option("METAL_PRESENT_FILTER", "Scaling filter", "nearest:Nearest|linear:Linear|metalfx:MetalFX", "How the finished frame is scaled to fit the window or display."),
    Option("METAL_RETINA", "Retina resolution", "1:On|0:Off", "Try Off if the window stays black."),
    Option("HDR", "HDR (HDR10)", "1:On|0:Off",
           "Off by default. On a screen with HDR (EDR) headroom, such as a MacBook Pro's XDR display, the game renders HDR10 and highlights go brighter than white. Stays SDR on other screens. Not yet tested with frame generation; if the picture freezes at the start, turn it off."),
    Option("PREWARM", "Shader cache", "1:Rescan before launch|full:All pipelines before launch|only:Prepare only|0:Off",
           "Prepare shaders, Metal IR, and standalone compute pipelines before play. All pipelines before launch prebuilds every graphics and compute pipeline from the shader pack before starting the game."),
    Option("METAL_FPS_OVERLAY", "Frame rate and pipeline progress", "1:On|0:Off", "Shows live FPS, frame time, and pipeline compile progress in the corner."),
    Option("METAL_HUD_SCALE", "Counter size", "1|2|3|4|5|6", "Text size multiplier for the in-game FPS overlay."),
    Option("SETTINGS_MENU", "In-game settings (F10)", "1:On|0:Off", "Enables the F10 quick-settings overlay in game.")
]
func percentages(_ low: Int) -> String {
    stride(from: low, through: 150, by: 10).map { "\(Double($0)/100):\($0)%" }.joined(separator: "|")
}
let world = [
    Option("METAL_INIT_PROBE_RAYS", "Reflection speckle fix", "1:On|0:Off",
           "Clear stale ray directions to prevent colored flashes in reflections with stand-in lighting."),
    Option("WAIT_FOR_CULL", "Scenery flicker fix", "1:On|0:Off",
           "Wait for the GPU before culling distant scenery. Can stop trees and buildings blinking, but may lower frame rate."),
    Option("CROWD_DENSITY", "Crowds", percentages(0),
           "Default 50%. M4 Max 1440p RT FG: 100% crowds + 100% traffic costs -1.1 fps (+1.0 ms GPU), 0 hitches."),
    Option("TRAFFIC_DENSITY", "Traffic", percentages(0),
           "Default 50%. M4 Max 1440p RT FG: 100% crowds + 100% traffic costs -1.1 fps (+1.0 ms GPU), 0 hitches."),
    Option("DRAW_SCALE", "Draw distance", percentages(20),
           "Default 70%. M4 Max 1440p RT FG: 100% costs ~-1.4 fps (+1.2 ms GPU), 0 hitches.")
]
// Empirically checked visual polish levers (M4 Max 1440p RT, MetalFX Balanced, FG=1).
let visualPolish = [
    Option("HAIR_BLUR", "Hair blur strength", "0.35:Light (35%)|0.5:Medium (50%)|1:Full (the game's own)|0:Off",
           "Reduces the post-upscale blur over hair, brows, and lashes so faces stay sharper. Default 35%. M4 Max 1440p RT FG at 35%: ~0 ms GPU impact, 0 hitches."),
    Option("METALFX_UNCOVERED", "Disocclusion shimmer calm", "1:On|0:Off",
           "Gently calms noise revealed behind moving objects on the Metal 4 path. On by default. M4 Max 1440p RT FG: ~0 ms GPU impact, 0 hitches.")
]
// Pro fidelity switches (also enabled by the Series X Pro RT profiles).
let proGraphics = [
    Option("PRO_LOOK", "Pro graphics preset", "1:On|0:Off",
           "Raises 39 lighting, shadow, water, hair, volumetric, and texture-tier settings above Series X defaults, plus 7 RT tiers (Ultra BVH, Ultra reflections, High GI, High RT directional and local shadows, RT dynamic shadows, RT LOD light shadows) and full-res RT reflections when ray tracing is on. Never lowers higher overrides."),
    Option("FULL_REFLECTIONS", "Full-detail RT reflections", "1:On|0:Off",
           "Traces ray-traced reflections at full render resolution for cleaner mirrors and wet surfaces at extra GPU cost. Enabled automatically with Pro graphics preset when ray tracing is on; set Off here to keep half-res reflections with Pro graphics.")
]
// Clean-room title render quality levers composed into HAYT_TITLE_SET (never leaked as synthetic keys).
let titleQuality = [
    Option("TITLE_FIELD_reflection_quality", "Reflections", "0:Console default (0)|1:Medium (1)|2:High (2)",
           "Part of the High RT preset (combined High RT delta on M4 Max 1440p RT FG: -2.5 fps, +1.8–2.5 ms GPU, 0 hitches)."),
    Option("TITLE_FIELD_global_illumination_quality", "Global illumination", "1:Console default (1)|2:High (2)",
           "Part of the High RT preset (combined High RT delta on M4 Max 1440p RT FG: -2.5 fps, +1.8–2.5 ms GPU, 0 hitches)."),
    Option("TITLE_FIELD_rt_directional_shadows", "RT directional shadows", "0:Off (0)|1:Medium (1)|2:High (2)",
           "Enables ray-traced directional shadows. Part of the High RT preset (combined M4 Max delta: -2.5 fps, +1.8–2.5 ms GPU, 0 hitches)."),
    Option("TITLE_FIELD_water_res", "Water reflection resolution", "512x256:512 × 256 (default)|1024x512:1024 × 512 (High)",
           "Sets both water reflection width and height. Part of the High RT preset (combined M4 Max delta: -2.5 fps, +1.8–2.5 ms GPU, 0 hitches).")
]
// The screen-effect rows (crates/hayt-shader/src/emit/postfx.rs): each effect stays unless set to Off.
// Only the programs that make an effect are translated again, on the next start after a change.
let screenEffects = [
    Option("DEPTH_OF_FIELD", "Depth of field", "1:On|0:Off",
           "Off keeps the whole picture in focus, backgrounds in cutscenes and when aiming included."),
    Option("DARK_EDGES", "Dark screen edges", "1:On|0:Off",
           "Off removes the dark gradient at the top and bottom of the screen. It is strongest at night."),
    Option("VIGNETTE", "Vignette", "1:On|0:Off", "Off removes the darker corners."),
    Option("HEAT_HAZE", "Heat haze", "1:On|0:Off", "Off removes heat shimmer. The sky and haze stay.")
]
let inputOptions = [
    Option("KEYMAP", "Control layout", "pc:PC|xbox:Xbox (pre-PR #21)|legacy:Legacy",
           "Xbox restores the original controls and icons. Change layouts before launching."),
    Option("KEYS", "Press Enter on startup", ":Off", "By default, presses Enter after 20, 30 and 40 seconds."),
    Option("PROMPTS", "Button prompts", "auto:Follow input|keyboard:Keyboard|xbox:Xbox|playstation:PlayStation|nintendo:Nintendo",
           "Native DualSense input follows the last device used by default. Xbox layout keeps Xbox icons. Custom icons require a supported game build."),
    Option("HOST_PADS", "Game controllers", "1:On|0:Off", "Pair a DualSense, Xbox or other SDL-compatible controller with macOS before play."),
    Option("ONE_PAD", "Combine keyboard and controllers", "1:On|0:Off", "On by default. Turn off to expose separate controllers."),
    Option("MOUSE_PAD", "Mouse look"),
    Option("MOUSE_SENS", "Mouse speed", "0.5|0.75|1|1.25|1.5|1.75|2|2.5|3"),
    Option("MOUSE_DEADZONE", "Mouse dead zone", "0|0.05|0.1|0.15|0.2|0.25|0.3"),
    Option("STEER_RAMP", "Gradual steering"),
    Option("STICK_DEADZONE", "Stick dead zone", "0|0.05|0.1|0.15|0.2|0.25|0.3"),
    Option("PAD_RUMBLE", "Wine controller vibration", "1:On|0:Off", "Xbox and other Wine controllers. For native feedback, choose Configure next to DualSense.")
]
let wineRuntime = Option("WINE_RUNTIME", "Runtime / translator",
    "arm64-mast:Mast Framework (recommended)|arm64-crossarch:Apple CrossArch|arm64-fex:FEX-darwin",
    "Hayt recommends Mast Framework (auto-installed, no signing needed). Native ARM64 Wine 12 (CrossArch or FEX) is optional.")
let memoryOptions = [
    wineRuntime,
    Option("METAL_TEX_MIP_DROP", "Texture levels to skip", "0|1|2|3", "Higher values save memory and soften textures."),
    Option("METAL_BUDGET_GB", "Metal budget (GB)", (4...48).map(String.init).joined(separator: "|"), "Optional hard ceiling on Metal GPU memory. Leave Default to let Hayt size caches automatically for your Mac’s RAM."),
    Option("METAL_GOVERNOR", "Release unused textures", "1:On|0:Off", "Reclaims texture memory when approaching the GPU budget. Enabled automatically on 16 GB Macs."),
    Option("METAL_NO_APP_NAP", "Prevent App Nap", "1:On|0:Off", "Prevents macOS from throttling background game threads when the window loses focus."),
    Option("METAL_NO_CACHE", "Bypass shader cache", "1:On|0:Off", "Diagnostic only. Ignores the saved shader cache and recompiles shaders from scratch."),
    Option("DIAGNOSTICS", "Build with diagnostics", "1:On|0:Off", "Diagnostic only. Builds with extra runtime checks and logging for bug reports; slower.")
]
// Curated optional, experimental, and auto-policy override switches shown on the Advanced page.
let advancedExperimental = [
    Option("DIRECT_TEXTURES", "Direct textures in game memory", "1:On|0:Off",
           "Automatic by default: On on 16 GB M5 (Apple 10) Macs, Off otherwise. Reads ~1,400 loaded block-compressed textures straight from game memory in Apple GPU tile order (self-checks on startup and falls back safely if unsupported)."),
    Option("METALFX_FG_SHADOWS", "Frame generation shadow check", "1:On|0:Off",
           "Off by default. Adds shadow-consistency checks to the Frame Generation settle pass. Only enable if you see shadow ghosting with Frame Generation on."),
    Option("FIRST_LEVEL", "Aggressive first-mip streaming", "1:On|0:Off",
           "Off by default (experimental). Defers finer texture mip levels until directly viewed to trim memory spikes during fast travel; may cause brief texture pop-in."),
    Option("IDLE_TEXTURE_MEMORY", "Idle memory reclaim", "30:30 seconds (aggressive)|60:60 seconds (balanced)|120:2 minutes|0:Off",
           "Automatic by default: 30 s on ≤24 GB Macs, 60 s on 36+ GB Macs. Reclaims idle unpacked streaming cache, staging buffers, and unused textures (saved 82–884 MiB in tests with 0 hitches)."),
    Option("SERIES_S_POOLS", "Series S render-target pools", "fit:Fit output size|0:Game default",
           "Automatic by default: Fit on Series S, Game default on Series X. Scales Series S render-target and page pools to match sub-1080p or laptop-fitted windows."),
    Option("METAL_TILE_SURVEY", "Render-pass tile survey (diagnostic)", "1:On|0:Off",
           "Off by default (diagnostic only). Logs per-pass tile-kind telemetry to the session log for profiling; leave Off during normal play.")
]
let compute = [Option("COMPUTE_PACK", "Compute helpers of your shader folder"), Option("BVH_BRANCH", "Traversal mode", "2:Previous|3:Standard|4:Experimental")]
let hybrid = [Option("RAYS_PLUS", "Load all replacements")]
private let commonOptions = quick + display + world + visualPolish + proGraphics + titleQuality + screenEffects + inputOptions + memoryOptions + advancedExperimental
let allOptions = commonOptions + compute + hybrid

// Keep the controller page independent of Wine's input and rumble settings.
enum PadOptions {
    static let prefix = "HAYT_DUALSENSE"
    static let rgb = prefix + "_LIGHT"
    static let steps = (0...10).map(String.init).joined(separator: "|")
    static let route = [
        Option("DUALSENSE", "Native input", "1:On|0:Off", "Use your DualSense over USB or Bluetooth with Metal."),
        Option("DUALSENSE_FEEDBACK", "Native feedback", "1:On|0:Input only", "Required for the DualSense page in F10."),
        Option("PROMPTS", "Button prompts", "auto:Follow input|keyboard:Keyboard|xbox:Xbox|playstation:PlayStation|nintendo:Nintendo", "Independent of routing. The controller diagram stays unchanged.")
    ]
    static let vibration = [
        Option("DUALSENSE_GRIP", "Grip vibration", steps),
        Option("DUALSENSE_BOOST", "Soft vibration boost", "0:Off|1:Light|2:Medium|3:High", "Lift faint effects while preserving silence and full impacts."),
        Option("DUALSENSE_PULSES", "Short grip pulses"),
        Option("DUALSENSE_SPLIT", "Grip routing", "0:Combined|1:Split", "Separate low and high tones when both grips are available."),
        Option("DUALSENSE_TRIGGER", "Trigger vibration", steps, "Resistance takes priority during a vehicle stop.")
    ]
    static let driving = [
        Option("DUALSENSE_NOTCH", "Adaptive triggers for driving", "1:On|0:Off", "Adds an R2 stop at 70% travel. Adjust braking and resistance in Advanced."),
        Option("DUALSENSE_BRAKE", "Brake resistance", "1:On|0:Off", "Add an L2 stop for recognized braking effects."),
        Option("DUALSENSE_EFFECTS", "Game effects", "1:On|0:Off", "Enable game lighting, adaptive triggers and additional brake detection."),
        Option("DUALSENSE_EARLY_BRAKE", "Early braking", "1:On|0:Off", "Prepares L2 after acceleration and between quick brake taps. Requires brake resistance and game effects."),
        Option("DUALSENSE_SPEED_LIMITER", "Adaptive speed limiter", "1:Allow|0:Off", "Changes driving input. Brake or squeeze R2 to 88% to override. F10 can pause it.")
    ]
    static let stops = [
        Option("DUALSENSE_RESISTANCE", "Vehicle resistance", "0:Off|10:10%|15:15%|20:20%|25:25%|30:30%|35:35%|40:40%"),
        Option("DUALSENSE_ADAPTIVE", "Adaptive resistance", steps, "Game effects outside vehicles.")
    ]
    static let observers = [
        Option("DUALSENSE_MAP", "Map gestures", "1:On|0:Off", "Enable map drag and pinch. Touchpad click always sends View."),
        Option("DUALSENSE_AUDIO", "USB audio observer", "1:On|0:Off", "Enables USB playback by default. A muted or unavailable controller output falls back to ordinary vibration."),
        Option("DUALSENSE_USB_VOLUME", "Temporary USB volume", "0:Off|1:On", "Raise a silent controller to −12 dB for USB playback. Keep headphones unplugged. Restores the previous level when playback ends."),
        Option("DUALSENSE_USB_DETAIL", "USB detail enhancement", "1:Standard|2:Strong|0:Off", "Boost quiet wired effects by up to 2.5× or 6×. Both settings preserve full-scale impacts."),
        Option("DUALSENSE_SPEAKER", "USB speaker trial", "1:On|0:Off", "Enable wired speaker controls in F10. Requires the USB audio observer and USB playback."),
        Option("DUALSENSE_TRACE", "Diagnostic trace", "1:On|0:Off", "Write controller activity summaries to the session log.")
    ]
    static let live = [
        Option("DUALSENSE_TOUCHPAD", "Touchpad", "0:Click|1:Map|2:Swipes|3:Both", "Swipes tap the D-pad. Map gestures require the map observer."),
        Option("DUALSENSE_LIGHT_MODE", "Light bar", "0:System|1:Game|2:Custom|3:Off|4:Blue|5:Red|6:Amber|7:White", "Game colors require game effects."),
        Option("DUALSENSE_AUDIO_MODE", "USB haptics", "0:Off|1:Trace only|2:USB playback", "One compatible wired pad required. F10 shows actual availability and fallback."),
        Option("DUALSENSE_GAIN", "USB strength", steps, "Lower this for gentler USB vibration. Zero also mutes the controller speaker.")
    ]
    static let speaker = [
        Option("DUALSENSE_CONTROLLER_SPEAKER", "Controller speaker", "1:On|0:Off", "USB only. Turn on to enable wired audio for GPS and phone ringing on the next launch. Bluetooth keeps sound on your Mac."),
        Option("DUALSENSE_SCANNER", "Police scanner", "0:Off|1:Dispatch|2:Environmental radio|3:Automatic", "Dispatch plays when the game sends it. Automatic adds nearby radio during quiet periods. Off mutes only the scanner."),
        Option("DUALSENSE_SPEAKER_LEVEL", "Speaker volume", steps, "Zero mutes only the controller speaker.")
    ]
    static let all = route + vibration + driving + stops + observers + live + speaker
    static let byKey = Dictionary(uniqueKeysWithValues: all.map { ($0.id, $0) })
    // Presentation only. Collapsing Advanced must never change launch defaults or routing.
    static let basicKeys = Set(["", "_GRIP", "_NOTCH", "_CONTROLLER_SPEAKER", "_SPEAKER_LEVEL"].map { prefix + $0 })
    static let basics = all.filter { basicKeys.contains($0.id) }
    static let advanced: [(title: String, options: [Option], live: Bool)] = [
        ("Input and prompts", route, false),
        ("Vibration", vibration, true),
        ("Driving and game effects", driving, false),
        ("Resistance", stops, true),
        ("Gestures, USB and diagnostics", observers, false),
        ("Touchpad, light and USB", live, true),
        ("Radio", speaker, true)
    ].map { title, options, live in
        (title, options.filter { !basicKeys.contains($0.id) }, live)
    }
    static let keys = Set(byKey.keys).union([rgb])
    static let inherited = ProcessInfo.processInfo.environment
    static func valid(_ key: String, _ value: String) -> Bool {
        if key == rgb { return value.utf8.count == 6 && value.allSatisfy(\.isHexDigit) && value.allSatisfy(\.isASCII) }
        return byKey[key]?.choices.contains(where: { $0.0 == value }) == true
    }
}

extension Settings {
    var padBasics: [Option] {
        PadOptions.basics.filter {
            $0.id != "HAYT_DUALSENSE_SPEAKER_LEVEL" || padActive($0.id)
        }
    }

    mutating func migratePad() {
        for key in Array(extra.keys) where PadOptions.keys.contains(key) || ["HAYT_HOST_PADS", "HAYT_ONE_PAD"].contains(key) {
            let old = extra.removeValue(forKey: key)
            if values[key] == nil { values[key] = old }
        }
        if let prompt = values["HAYT_PROMPTS"] {
            let key = prompt.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let aliases = ["switch": "nintendo", "0": "keyboard", "ps4": "playstation", "ps5": "playstation"]
            values["HAYT_PROMPTS"] = aliases[key] ?? key
        }
    }

    mutating func resetPad(to seed: Settings = Settings()) {
        extra["HAYT_DUALSENSE_SWIPES"] = seed.extra["HAYT_DUALSENSE_SWIPES"]
        for key in PadOptions.keys {
            extra[key] = nil
            values[key] = seed.values[key]
        }
    }

    func padValue(_ key: String, parent: [String: String] = PadOptions.inherited) -> String? {
        values[key] ?? extra[key] ?? parent[key]
    }

    // Only a direct selection in Basic enables the two launch options. Restoring
    // a profile or disabling either advanced option must never re-enable it.
    mutating func selectPad(_ key: String, _ value: String?) {
        values[key] = value
        if key == "HAYT_DUALSENSE_CONTROLLER_SPEAKER", value == "1" {
            values["HAYT_DUALSENSE_AUDIO"] = "1"
            values["HAYT_DUALSENSE_SPEAKER"] = "1"
        }
    }

    func padDisabledReason(_ key: String, parent: [String: String] = PadOptions.inherited) -> String? {
        // A saved color can always be cleared. The speaker switch enables its
        // own audio prerequisites, so only the general feedback gates apply.
        if key == PadOptions.rgb && values[key] != nil { return nil }
        if key == "HAYT_DUALSENSE_CONTROLLER_SPEAKER" {
            return padRequirement("HAYT_DUALSENSE_AUDIO", parent: parent)
        }
        return padRequirement(key, parent: parent)
    }

    var speakerHint: String {
        let key = "HAYT_DUALSENSE_CONTROLLER_SPEAKER"
        guard padValue(key) != "0" else { return "Speaker off. Navigation plays through your Mac." }
        guard padActive(key) else {
            if padValue(key) == "1" {
                return "Wired audio disabled. Enable USB audio observer and USB speaker trial in Advanced."
            }
            return PadOptions.byKey[key]!.hint
        }
        let mode = padValue("HAYT_DUALSENSE_AUDIO_MODE") ?? padAudioDefault()
        if mode != "2" { return "Select USB playback under Advanced → USB haptics or in F10 to hear sound." }
        if padValue("HAYT_DUALSENSE_GAIN") == "0" { return "Set USB strength above zero in Advanced or F10 to hear sound." }
        if padValue("HAYT_DUALSENSE_SPEAKER_LEVEL") == "0" { return "Raise Speaker volume above zero to hear sound." }
        let tip = padValue("HAYT_DUALSENSE_USB_VOLUME") == "1"
            ? "Temporary USB volume is on. Leave the headphone jack empty."
            : "If the controller volume is at minimum, see Advanced → Temporary USB volume."
        return "USB only. Check F10 → DualSense → Test speaker after launch. " + tip
    }

    func padActive(_ key: String, parent: [String: String] = PadOptions.inherited) -> Bool {
        padRequirement(key, parent: parent) == nil
    }

    // Keep launch eligibility and the instructions for unlocking a row together.
    private func padRequirement(_ key: String, parent: [String: String]) -> String? {
        let prefix = PadOptions.prefix
        func on(_ suffix: String) -> Bool { padValue(prefix + suffix, parent: parent) == "1" }
        if key == "HAYT_PROMPTS" {
            return xboxLayout ? "In Controls, set Control layout to PC or Legacy to change button prompts." : nil
        }
        if key == prefix { return nil }
        if padValue("HAYT_HOST_PADS", parent: parent) == "0" {
            return "In Controls, turn on Game controllers."
        }
        guard on("") else { return "Turn on Native input under Basic." }
        if key == prefix + "_FEEDBACK" { return nil }
        if padValue(prefix + "_FEEDBACK", parent: parent) == "0" {
            return "Turn on Native feedback under Advanced → Input and prompts."
        }
        switch key {
        case "HAYT_DUALSENSE_EARLY_BRAKE", "HAYT_DUALSENSE_ADAPTIVE", "HAYT_DUALSENSE_BRAKE",
             "HAYT_DUALSENSE_EFFECTS", "HAYT_DUALSENSE_RESISTANCE", "HAYT_DUALSENSE_SPEED_LIMITER":
            guard on("_NOTCH") else { return "Turn on Adaptive triggers for driving under Basic." }
            if key == prefix + "_EARLY_BRAKE" {
                if !on("_BRAKE") && !on("_EFFECTS") { return "Turn on Brake resistance and Game effects above." }
                if !on("_BRAKE") { return "Turn on Brake resistance above." }
                if !on("_EFFECTS") { return "Turn on Game effects above." }
            }
            if key == prefix + "_ADAPTIVE" && !on("_EFFECTS") {
                return "Turn on Game effects under Advanced → Driving and game effects."
            }
        case "HAYT_DUALSENSE_USB_DETAIL", "HAYT_DUALSENSE_USB_VOLUME", "HAYT_DUALSENSE_SPEAKER":
            if !on("_AUDIO") { return "Turn on USB audio observer above." }
        case "HAYT_DUALSENSE_AUDIO_MODE", "HAYT_DUALSENSE_GAIN":
            if !on("_AUDIO") { return "Turn on USB audio observer under Advanced → Gestures, USB and diagnostics." }
        case "HAYT_DUALSENSE_CONTROLLER_SPEAKER", "HAYT_DUALSENSE_SCANNER",
             "HAYT_DUALSENSE_SPEAKER_LEVEL":
            if !on("_AUDIO") || !on("_SPEAKER") {
                let master = padValue(prefix + "_CONTROLLER_SPEAKER", parent: parent)
                if master == "0" || (master == nil && !on("_SPEAKER")) {
                    return key == prefix + "_SCANNER"
                        ? "Turn on Controller speaker under Basic to use the police scanner."
                        : "Turn on Controller speaker under Basic."
                }
                if !on("_AUDIO") && !on("_SPEAKER") {
                    return "Turn on USB audio observer and USB speaker trial under Advanced → Gestures, USB and diagnostics."
                }
                let needed = on("_AUDIO") ? "USB speaker trial" : "USB audio observer"
                return "Turn on \(needed) under Advanced → Gestures, USB and diagnostics."
            }
        default: break
        }
        return nil
    }

    func padAudioDefault(parent: [String: String] = PadOptions.inherited) -> String {
        padValue("HAYT_DUALSENSE_AUDIO", parent: parent) == "1" ? "2" : "0"
    }

    func padDefault(_ option: Option, parent: [String: String] = PadOptions.inherited) -> String {
        let effects = padValue("HAYT_DUALSENSE_EFFECTS", parent: parent) == "1"
        func fallback() -> String {
            switch option.id {
            case "HAYT_PROMPTS":
                let layout = padValue("HAYT_KEYMAP", parent: parent)
                if layout == "xbox" { return "xbox" }
                if padValue(PadOptions.prefix, parent: parent) == "1",
                   padValue("HAYT_HOST_PADS", parent: parent) != "0" { return "auto" }
                return layout == "legacy" ? "xbox" : "keyboard"
            case "HAYT_DUALSENSE_FEEDBACK": return "1"
            case "HAYT_DUALSENSE_GRIP", "HAYT_DUALSENSE_TRIGGER", "HAYT_DUALSENSE_GAIN": return "10"
            case "HAYT_DUALSENSE_RESISTANCE": return "20"
            case "HAYT_DUALSENSE_ADAPTIVE": return effects ? "5" : "0"
            case "HAYT_DUALSENSE_USB_DETAIL": return "2"
            case "HAYT_DUALSENSE_CONTROLLER_SPEAKER", "HAYT_DUALSENSE_SCANNER":
                return padValue("HAYT_DUALSENSE_SPEAKER", parent: parent) == "1" ? "1" : "0"
            case "HAYT_DUALSENSE_SPEAKER_LEVEL": return "3"
            case "HAYT_DUALSENSE_AUDIO_MODE": return padAudioDefault(parent: parent)
            case "HAYT_DUALSENSE_LIGHT_MODE":
                if padValue(PadOptions.rgb, parent: parent) != nil { return "2" }
                return effects ? "1" : "0"
            case "HAYT_DUALSENSE_TOUCHPAD":
                let map = padValue("HAYT_DUALSENSE_MAP", parent: parent) == "1"
                let swipe = padValue("HAYT_DUALSENSE_SWIPES", parent: parent) == "1"
                return String((map ? 1 : 0) + (swipe ? 2 : 0))
            default: return "0"
            }
        }
        let key = parent[option.id] ?? fallback()
        guard let label = option.choices.first(where: { $0.0 == key })?.1 else { return "Default" }
        return parent[option.id] == nil ? "Default · \(label)" : "Inherited · \(label)"
    }

    var padProblem: String? {
        for (key, value) in values where PadOptions.keys.contains(key) && !PadOptions.valid(key, value) {
            return key == PadOptions.rgb ? "Enter six hexadecimal digits for the DualSense light bar." : "Invalid \(key). Choose a value or reset DualSense."
        }
        if padActive(PadOptions.rgb), padValue("HAYT_DUALSENSE_LIGHT_MODE") == "2",
           !PadOptions.valid(PadOptions.rgb, padValue(PadOptions.rgb) ?? "") {
            return "Custom light needs a six-digit RGB color."
        }
        return nil
    }
}

struct Settings: Codable {
    var exe = ""
    var folder = ""
    var profile = ""
    var keepLog = false
    var values: [String: String] = [:]
    var extra: [String: String] = [:]

    // The switch could previously be saved as a custom Advanced override.
    mutating func migrateAspectRatio() {
        let key = "HAYT_METAL_ASPECT_16_9"
        if let old = extra.removeValue(forKey: key), values[key] == nil, old == "0" {
            values[key] = old
        }
    }

    static func validCustomKey(_ name: String) -> Bool {
        name.hasPrefix("HAYT_") && name.utf8.count > 7 && name.utf8.dropFirst(7).allSatisfy {
            (65...90).contains($0) || (48...57).contains($0) || $0 == 95
        }
    }

    var isSeriesXConsole: Bool {
        if values["HAYT_CONSOLE"] == "series-x" { return true }
        if values["HAYT_CONSOLE"] == "series-s" { return false }
        let p = selectedProfile.lowercased()
        return p.contains("seriesx") || p.contains("series-x")
    }

    func supportsOutput(_ size: String) -> Bool {
        isSeriesXConsole || !["2304x1440", "2560x1440", "3840x2160"].contains(size)
    }

    var hardwareRays: Bool { values["RAYS"] == "1" }

    /// The Upscaler menu says what will run: on M3/M4/M5 (Apple 9+), FSR 4 Lite is the default once installed;
    /// on M1/M2 (Apple 7/8) or when FSR 4 is not installed, MetalFX temporal is the default.
    func upscalerDefault(fsrInstalled: Bool) -> String {
        fsrInstalled && Self.fsrDefaultOnChip ? upscaler.defaultLabel : "MetalFX temporal (default)"
    }

    func upscalerLabel(_ value: String, _ label: String, fsrInstalled: Bool, reducedGrid: Bool = true) -> String {
        guard value.hasPrefix("fsr4-") else { return label }
        if fsrInstalled && !reducedGrid && Self.needsReducedGrid(value) { return label + " (reinstall FSR 4)" }
        return fsrInstalled ? label : label + " (not installed)"
    }

    /// The reduced-grid choices came with the port's v4.7 release: an install of v3.2 from before keeps its own
    /// modes, and lists these as needing the FSR 4 step on the System page run again.
    static func needsReducedGrid(_ value: String) -> Bool { value.hasPrefix("fsr4-") && value.hasSuffix("-rg") }

    static func fsrReducedGrid(root: URL, runtime: URL? = nil) -> Bool {
        FileManager.default.fileExists(atPath: (runtime ?? fsrRuntime(root: root))
            .appendingPathComponent("src/fsr41x/fsr41x_reduced_grid.h").path)
    }

    func upscalerHint(fsrInstalled: Bool) -> String {
        let saved = values[upscaler.id]?.hasPrefix("fsr4-") == true
        if fsrInstalled {
            if !Self.fsrDefaultOnChip {
                return "MetalFX temporal is the default on M1 and M2 for best frame rate. FSR 4 v5.3 is installed and can be selected above."
            }
            return upscaler.hint + (Self.fsrNative ? "" : Self.fsrSlowerHint)
        }
        return (saved ? "FSR 4 is not installed, so MetalFX temporal upscales instead of this choice. " : "MetalFX temporal upscales. ")
            + "To use FSR 4, which keeps thin details steady in motion, install it on System → FSR 4 upscaler."
    }

    /// Said on M1 to M4, where FSR 4 is the default as on M5 and costs more.
    static let fsrSlowerHint = " On M1 to M4 FSR 4 costs more GPU time than on M5: choose MetalFX temporal if the frame rate matters more."

    /// Native ARM64 Wine requires macOS 27 (for Apple's cross-architecture-support entitlement).
    /// A variable so that the launcher test covers both cases on any Mac.
    static var arm64Supported = ProcessInfo.processInfo.isOperatingSystemAtLeast(
        .init(majorVersion: 27, minorVersion: 0, patchVersion: 0))

    var wineArm64: Bool { true }

    var arm64Translator: String? {
        switch values[wineRuntime.id] {
        case "arm64-crossarch": return "crossarch"
        case "arm64-fex": return "fex"
        case "arm64-mast": return "mast"
        default: return "mast"
        }
    }

    var selectedProfile: String {
        let raw = values[runProfile.id]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return raw.isEmpty ? "default" : raw
    }

    func runtimeLabel(_ value: String, _ label: String, arm64Installed: Bool, crossArch: Bool, mastInstalled: Bool = false) -> String {
        switch value {
        case "arm64-crossarch": return (arm64Installed && crossArch) ? label : label + " (not installed)"
        case "arm64-fex": return arm64Installed ? label : label + " (not installed)"
        case "arm64-mast": return mastInstalled ? label : label + " (not installed)"
        default: return label
        }
    }

    func runtimeHint(arm64Installed: Bool, crossArch: Bool, mastInstalled: Bool = false) -> String {
        if mastInstalled && arm64Installed {
            return "Mast Framework is ready (recommended). Native ARM64 Wine 12 is also installed."
        }
        if mastInstalled {
            return "Mast Framework is ready. No Apple Developer account or Wine loader signing required."
        }
        if arm64Installed && crossArch {
            return "Native ARM64 Wine 12 is installed with Apple CrossArchitecture.framework and FEX-darwin. Install Mast Framework on System to switch."
        }
        if arm64Installed {
            return "Native ARM64 Wine 12 is installed with FEX-darwin. Install Mast Framework (recommended) or CrossArch on System."
        }
        return "Run ./setup.sh (or System → Setup) to install Mast Framework automatically."
    }

    /// Whether the GPU runs FSR 4 on the port's tensor kernels (Apple GPU family 10, M5). M1 to M4 run its slower
    /// simdgroup kernels: FSR 4 Lite is the default there too once installed, and the launcher says that it costs
    /// more GPU time. A variable so that the launcher test covers both cases on any Mac.
    static var fsrNative = MTLCreateSystemDefaultDevice().map { device in
        MTLGPUFamily(rawValue: 1010).map(device.supportsFamily) ?? false
    } ?? false

    /// Whether FSR 4 Lite is the default upscaler once installed (Apple GPU family 9+, M3/M4/M5).
    /// M1/M2 (Apple 7/8) keep MetalFX temporal as default while leaving FSR 4 selectable.
    static var fsrDefaultOnChip = MTLCreateSystemDefaultDevice().map { device in
        MTLGPUFamily(rawValue: 1009).map(device.supportsFamily) ?? false
    } ?? false

    /// The Upscaler choices listed: omit whichever option is already shown as the default entry.
    var upscalerChoices: [(String, String)] {
        Self.fsrDefaultOnChip
            ? upscaler.choices.filter { $0.0 != "fsr4-lite" }
            : upscaler.choices.filter { $0.0 != "temporal" }
    }

    /// The FSR 4 model asked for (a `HAYT_FSR4_MODE`), or nil for another upscaler.
    /// Unset defaults to FSR 4 Lite on Apple 9+ (M3/M4/M5) and MetalFX temporal on Apple 7/8 (M1/M2).
    var fsrMode: String? {
        let choice = values[upscaler.id] ?? (Self.fsrDefaultOnChip ? "fsr4-lite" : "temporal")
        return choice.hasPrefix("fsr4-") ? String(choice.dropFirst(5)) : nil
    }

    var lightingHint: String {
        switch values["RAYS"] {
        case "0": "Usually fastest overall. Even fill lighting without ray tracing."
        case "1": "Usually the fastest ray tracing on supported Macs. Uses Metal ray queries."
        case "compute": "Slower ray tracing without hardware ray queries. Try 1280 × 720 for better performance."
        case "hybrid": "Experimental. Needs your own shader folder (custom variable HAYT_SHADERS_DIR); without one it runs as Hardware rays."
        default: "Normally uses fill lighting. Choose No rays for speed or Hardware rays for fast ray tracing."
        }
    }

    // Let rays.sh discover the full pack even when a saved override or a parent
    // shell specifies a partial list, an external folder or disabled tracing.
    var ignoredOverrides: [String] {
        hardwareRays ? ["HAYT_SHADER_REPLACE", "HAYT_SHADER_REPLACE_DIR", "HAYT_METAL_RT",
                        "HAYT_RAY_SKIP", "HAYT_AMBIENT", "HAYT_ALPHA_LIGHT"] : []
    }

    /// MetalFX frame generation needs macOS 26. A variable so that the launcher test covers both cases on any Mac.
    static var frameGeneration = ProcessInfo.processInfo.isOperatingSystemAtLeast(
        .init(majorVersion: 26, minorVersion: 0, patchVersion: 0))

    /// Local AMD Redstone model folder installed by `bridge/redstone/install.sh`.
    static let redstoneDirectory = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Application Support/Hayt/redstone")

    static func redstoneInstalled(at dir: URL = redstoneDirectory) -> Bool {
        FileManager.default.fileExists(atPath: dir.appendingPathComponent("plan.json").path)
    }

    /// Whether AMD Redstone is the default FG engine once installed (Apple GPU family 9+, M3/M4/M5).
    static var redstoneDefaultOnChip = MTLCreateSystemDefaultDevice().map { device in
        MTLGPUFamily(rawValue: 1009).map(device.supportsFamily) ?? false
    } ?? false

    func frameGenerationDefault(redstoneInstalled: Bool = Self.redstoneInstalled()) -> String {
        redstoneInstalled && Self.redstoneDefaultOnChip ? "AMD Redstone (default)" : "MetalFX (default)"
    }

    var xboxLayout: Bool { values["HAYT_KEYMAP"] == "xbox" }

    var active: [Option] {
        var options = commonOptions
        if xboxLayout {
            options.removeAll { ["HAYT_PROMPTS", "HAYT_ONE_PAD"].contains($0.id) }
        }
        switch values["RAYS"] {
        case "compute": options += compute
        case "hybrid": options += hybrid
        default: break
        }
        if !Self.arm64Supported { options.removeAll { $0.id == wineRuntime.id } }
        if !Self.frameGeneration
            || (fsrMode == nil && values[upscaler.id] ?? "temporal" != "temporal") {
            options.removeAll { $0.id.hasPrefix("HAYT_METALFX_FG") }
        }
        if values["HAYT_METALFX_FG"] == "0" || values["HAYT_METALFX_FG"] == "redstone" {
            options.removeAll { $0.id == "HAYT_METALFX_FG_CLEAN" }
        }
        return options
    }

    var environment: [String: String] {
        let keys = Set(active.map(\.id))
        var result = values.filter { key, value in
            keys.contains(key) || (PadOptions.keys.contains(key) && PadOptions.valid(key, value) && padActive(key))
        }
        result.removeValue(forKey: wineRuntime.id)
        // Compose synthetic HAYT_TITLE_FIELD_* choices cleanly into HAYT_TITLE_SET without leaking them.
        var titleFields: [String: String] = [:]
        for opt in titleQuality {
            guard let raw = result.removeValue(forKey: opt.id), !raw.isEmpty else { continue }
            let suffix = String(opt.id.dropFirst("HAYT_TITLE_FIELD_".count))
            if suffix == "water_res" {
                let parts = raw.split(separator: "x", maxSplits: 1)
                if parts.count == 2 {
                    titleFields["water_reflection_res_x"] = String(parts[0])
                    titleFields["water_reflection_res_y"] = String(parts[1])
                }
            } else {
                titleFields[suffix] = raw
            }
        }
        if let customSet = extra["HAYT_TITLE_SET"], !customSet.isEmpty {
            for part in customSet.split(separator: ",") {
                let pair = part.split(separator: "=", maxSplits: 1)
                if pair.count == 2 {
                    let k = pair[0].trimmingCharacters(in: .whitespaces)
                    let v = pair[1].trimmingCharacters(in: .whitespaces)
                    if !k.isEmpty && !v.isEmpty { titleFields[k] = v }
                }
            }
        }
        if !titleFields.isEmpty {
            result["HAYT_TITLE_SET"] = titleFields.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: ",")
        }
        if !profile.isEmpty { result["HAYT_TITLE_PROFILE"] = profile }
        if let mode = result[displayMode.id], !mode.isEmpty {
            result["HAYT_DISPLAY_MODE_EXPLICIT"] = "1"
        }
        if let id = result[preferredDisplay.id], !id.isEmpty {
            result["HAYT_PREFERRED_DISPLAY_EXPLICIT"] = "1"
            if isDisplayUUID(id), let name = values[preferredDisplayName], !name.isEmpty {
                result[preferredDisplayName] = name
            }
        }
        if !folder.isEmpty { result["HAYT_GAME_DIR"] = "Z:" + folder.replacingOccurrences(of: "/", with: "\\") }
        if keepLog { result["HAYT_METAL_HITCH_MS"] = "100" }
        for (key, value) in extra where key == "WINEMSYNC" || Self.validCustomKey(key) {
            if !PadOptions.keys.contains(key) && key != "HAYT_TITLE_SET" { result[key] = value }
        }
        if let translator = arm64Translator {
            result["HAYT_WINE_ARM64"] = "1"
            result["HAYT_ARM64_TRANSLATOR"] = translator
        }
        // FSR 4 takes MetalFX temporal's place on the same inputs, and frame generation works from them as before.
        if let mode = fsrMode {
            result[upscaler.id] = "temporal"
            result["HAYT_FSR4"] = "412"
            result["HAYT_FSR4_MODE"] = mode
        }
        if xboxLayout {
            result["HAYT_PROMPTS"] = "xbox"
            result["HAYT_ONE_PAD"] = "0"
        }
        result["HAYT_GPU"] = "metal"
        if let rawRays = result.removeValue(forKey: "RAYS") {
            result["HAYT_RAYS"] = rawRays
        }
        result.removeValue(forKey: "RAYS_PLUS")
        if hardwareRays {
            result["HAYT_RAYS_PLUS"] = "1"
            for key in ignoredOverrides { result.removeValue(forKey: key) }
        }
        // Hybrid needs a shader folder of the player's own. Without one the game would not start, so a saved
        // Hybrid choice runs as hardware rays.
        if values["RAYS"] == "hybrid", (result["HAYT_SHADERS_DIR"] ?? "").isEmpty,
           (result["HAYT_SHADER_REPLACE_DIR"] ?? "").isEmpty {
            result["HAYT_RAYS"] = "1"
            result.removeValue(forKey: "HAYT_RAYS_PLUS")
        }
        return result
    }

    /// Environment passed to `hayt run` / `hayt config`: omits `HAYT_FSR4*` when FSR 4 is not installed
    /// so `hayt_core::run_config` stays cleanly on MetalFX temporal without bypassing its safety fallback.
    func launchEnvironment(fsrInstalled: Bool) -> [String: String] {
        var result = environment
        if !fsrInstalled && fsrMode != nil {
            result.removeValue(forKey: "HAYT_FSR4")
            result.removeValue(forKey: "HAYT_FSR4_MODE")
            if values[upscaler.id] == nil {
                result.removeValue(forKey: upscaler.id)
            }
        }
        return result
    }

    var arguments: [String] { ["hayt", "run", "--profile", selectedProfile, exe] }

    var command: String {
        func quote(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let unset = ignoredOverrides.isEmpty ? [] : ["env"] + ignoredOverrides.flatMap { ["-u", $0] }
        return (unset + environment.sorted { $0.key < $1.key }.map { $0.key + "=" + quote($0.value) }
            + arguments.map(quote)).joined(separator: " ")
    }

    func problem(root: URL) -> String? {
        if let padProblem { return padProblem }
        let fm = FileManager.default
        let base = root.resolvingSymlinksInPath().path.lowercased()
        for file in [exe, folder, profile] where !file.isEmpty {
            let path = URL(fileURLWithPath: file).resolvingSymlinksInPath().path.lowercased()
            if path == base || path.hasPrefix(base + "/") { return "Keep game files and profiles outside the Hayt folder." }
            var dir: ObjCBool = false
            if !fm.fileExists(atPath: file, isDirectory: &dir) || !fm.isReadableFile(atPath: file) || dir.boolValue != (file == folder) {
                return "Choose a readable path for \(file)."
            }
        }
        if RunConfigBridge.cliBinary(root: root) == nil {
            return "Build the native hayt CLI first (`cargo build -p hayt-cli --release`) or keep Hayt.app next to setup.sh."
        }
        if exe.isEmpty || !exe.lowercased().hasSuffix(".exe") { return "Choose your game’s .exe file." }
        if folder.isEmpty { return "Choose your game folder." }
        return executableProblem()
    }

    /// Quick header check before launch. The loader still validates the PE image.
    private func executableProblem() -> String? {
        let choose = "Choose the 64-bit x86 (AMD64 PE32+) .exe from your game dump."
        let malformed = "The selected .exe has a missing or damaged PE header. " + choose
        let unreadable = "Could not read the selected .exe. Check its permissions or choose another file."

        // Nonblocking open avoids waiting on a FIFO. Inspect the opened file so symlinks still work.
        let fd = open(exe, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return unreadable }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? file.close() }
        var info = stat()
        guard fstat(fd, &info) == 0 else { return unreadable }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            return "Choose a regular file for the game .exe."
        }

        let dosSize = 64
        let coffEnd = 24  // PE signature (4 bytes) and COFF header (20 bytes).
        let prefixSize = coffEnd + 2  // Include the optional header magic.
        func word(_ bytes: Data, at offset: Int) -> UInt16 {
            UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
        }

        do {
            guard let dos = try file.read(upToCount: dosSize), dos.count == dosSize,
                  word(dos, at: 0) == 0x5a4d else { return malformed }
            // e_lfanew is a signed 32-bit offset. Widen before doing any offset arithmetic.
            let peOffset = Int64(word(dos, at: 0x3c)) | (Int64(word(dos, at: 0x3e)) << 16)
            guard peOffset >= Int64(dosSize), peOffset <= Int64(Int32.max),
                  peOffset + Int64(prefixSize) <= info.st_size else { return malformed }
            try file.seek(toOffset: UInt64(peOffset))
            guard let pe = try file.read(upToCount: prefixSize), pe.count == prefixSize,
                  pe.prefix(4).elementsEqual([0x50, 0x45, 0, 0]) else { return malformed }

            let optionalSize = Int64(word(pe, at: 20))
            guard optionalSize >= 2, peOffset + Int64(coffEnd) + optionalSize <= info.st_size else {
                return malformed
            }
            let magic = word(pe, at: coffEnd)
            if magic == 0x010b { return "This game .exe is 32-bit (PE32). " + choose }
            // The fixed PE32+ optional header is 112 bytes, before any data-directory entries.
            guard magic == 0x020b, optionalSize >= 112 else { return malformed }

            let machine = word(pe, at: 4)
            if machine == 0xaa64 { return "This game .exe uses ARM64. " + choose }
            guard machine == 0x8664 else {
                return String(format: "This game .exe uses an unsupported CPU architecture (0x%04X). ", machine) + choose
            }
            return nil
        } catch {
            return unreadable
        }
    }

    func process(root: URL, prepareRecent: Bool = false, prewarmMode: String? = nil, benchmarkMode: Bool = false) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = RunConfigBridge.cliBinary(root: root) ?? root.appendingPathComponent("target/release/hayt")
        if let mode = prewarmMode {
            p.arguments = ["prewarm", "--profile", selectedProfile, "--mode", mode, exe]
        } else if prepareRecent {
            p.arguments = ["prewarm", "--profile", selectedProfile, "--mode", "recent", exe]
        } else {
            p.arguments = Array(arguments.dropFirst())
        }
        var base = Self.baseEnvironment
        for key in ignoredOverrides { base.removeValue(forKey: key) }
        let launchEnv = launchEnvironment(fsrInstalled: Self.fsrInstalled(root: root))
        var launch = base.merging(launchEnv) { _, new in new }
        if benchmarkMode && prewarmMode == nil && !prepareRecent {
            launch["HAYT_METALFX_FG"] = "0"
            launch["HAYT_METAL_STATS"] = "1"
            launch["HAYT_METAL_HITCH_MS"] = "100"
        }
        launch["HAYT_ARM64_TRANSLATOR"] = effectiveTranslator(root: root)
        launch["HAYT_REPO_ROOT"] = root.path
        p.environment = launch
        return p
    }

    static var baseEnvironment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        env.removeValue(forKey: "HAYT_LAUNCHER_PRESET")
        env["PATH"] = "/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:/usr/local/bin:\(NSHomeDirectory())/.cargo/bin:" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
        return env
    }

    /// Where bridge/fsr4/install.sh downloads the FSR 4 runtime: Hayt's own folder, since the port's own
    /// app keeps another version in `fsr4-native-macos` beside it.
    static let fsrDownload = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Application Support/Hayt/fsr4-native-macos-v5.3")

    /// The runtime folder the ARM64 FSR 4 bridge was built against: install.sh notes it beside the bridge.
    static func fsrRuntime(root: URL) -> URL {
        let noted = (try? String(contentsOf: root.appendingPathComponent("target/metal-arm64-fsr4/fsr4-root"), encoding: .utf8))?
            .split(separator: "\n").first.map(String.init) ?? ""
        return noted.hasPrefix("/") ? URL(fileURLWithPath: noted) : fsrDownload
    }

    /// Legacy FSR 4 runtime folders (v4.7, v3.2, and the port's own folder) that require upgrading to v5.3.
    static var fsrLegacyDirectories: [URL] {
        let appSupport = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return [
            appSupport.appendingPathComponent("Hayt/fsr4-native-macos-v4.7"),
            appSupport.appendingPathComponent("Hayt/fsr4-native-macos-v3.2"),
            appSupport.appendingPathComponent("fsr4-native-macos"),
        ]
    }

    /// Whether `dir` holds a compiled FSR 4 v5.3 runtime (distinguished from v4.7/v3.2 by its v5.3 MPP RG shader).
    static func fsrIsV53(_ dir: URL) -> Bool {
        let fm = FileManager.default
        return dir.lastPathComponent != "fsr4-native-macos-v4.7"
            && fm.fileExists(atPath: dir.appendingPathComponent("src/fsr41x/shaders/fsr41x_rg_heads_mpp.metal").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("build/fsr412_native_1080").path)
    }

    /// Whether the optional ARM64 FSR 4 v5.3 upscaler is ready: its Wine OR Mast bridge in the checkout and a v5.3 runtime folder.
    static func fsrInstalled(root: URL, runtime: URL? = nil) -> Bool {
        let fm = FileManager.default
        let runtime = runtime ?? fsrRuntime(root: root)
        let dir = "target/metal-arm64-fsr4"
        // A bridge older than its sources is rebuilt by `hayt run`, so it does not count as installed.
        func modified(_ url: URL) -> Date? { (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date }
        guard fsrIsV53(runtime) else { return false }
        let built: Date
        if let dll = modified(root.appendingPathComponent("\(dir)/aarch64-windows/hayt_metal.dll")),
           let so = modified(root.appendingPathComponent("\(dir)/aarch64-unix/hayt_metal.so")) {
            built = min(dll, so)
        } else if let mastDylib = modified(root.appendingPathComponent("\(dir)/mast-bridges/hayt-metal/libhayt_metal_mast.dylib")),
                  let mastConf = modified(root.appendingPathComponent("\(dir)/mast-bridges/hayt-metal/bridge.conf")) {
            built = min(mastDylib, mastConf)
        } else {
            return false
        }
        for source in ["tools/macos/build-metal-bridge.sh", "bridge/fsr4/build.sh",
                       "bridge/fsr4/simd_kernels.metal", "bridge/fsr4/simd_epilogue.h",
                       "bridge/fsr4/simd_kernels.py", "tools/metal/fg-projection/projected.h"] {
            if let changed = modified(root.appendingPathComponent(source)), changed > built { return false }
        }
        for dir in [root.appendingPathComponent("bridge/metal"),
                    root.appendingPathComponent("tools/metal/frame-replay")] {
            let isBridge = dir.lastPathComponent == "metal"
            for file in (try? fm.contentsOfDirectory(atPath: dir.path)) ?? [] {
                let input = isBridge
                    ? file.hasSuffix(".h") || (file.hasPrefix("dualsense") && file.hasSuffix(".m"))
                    : file.hasSuffix("capture.h")
                if input, let changed = modified(dir.appendingPathComponent(file)), changed > built { return false }
            }
        }
        return true
    }

    /// True when v5.3 is not ready yet, but an older FSR 4 runtime (v4.7 or earlier) is present and must be updated.
    static func fsrNeedsUpdate(root: URL, runtime: URL? = nil, legacyDirs: [URL]? = nil) -> Bool {
        guard !fsrInstalled(root: root, runtime: runtime) else { return false }
        let fm = FileManager.default
        func hasLegacyRuntime(_ dir: URL) -> Bool {
            guard !fsrIsV53(dir) else { return false }
            return fm.fileExists(atPath: dir.appendingPathComponent("src").path)
                || fm.fileExists(atPath: dir.appendingPathComponent("build").path)
        }
        if let runtime {
            if hasLegacyRuntime(runtime) { return true }
        } else {
            let noted = (try? String(contentsOf: root.appendingPathComponent("target/metal-arm64-fsr4/fsr4-root"), encoding: .utf8))?
                .split(separator: "\n").first.map(String.init) ?? ""
            if noted.hasPrefix("/"), hasLegacyRuntime(URL(fileURLWithPath: noted)) { return true }
        }
        return (legacyDirs ?? fsrLegacyDirectories).contains(where: hasLegacyRuntime)
    }

    /// Whether the current Graphics → Upscaler choice uses FSR 4 (including the launcher's default).
    var wantsFSR4: Bool {
        guard let choice = values[upscaler.id] else { return true }
        return choice.hasPrefix("fsr4-")
    }

    /// True when an outdated FSR 4 install must be updated to v5.3 before launching with FSR 4.
    func fsrUpdateBlocksPlay(root: URL, runtime: URL? = nil, legacyDirs: [URL]? = nil) -> Bool {
        wantsFSR4 && Self.fsrNeedsUpdate(root: root, runtime: runtime, legacyDirs: legacyDirs)
    }

    /// The optional FSR 4 install (System page): downloads the port's release, compiles its graphs, builds its bridge.
    static func fsrProcess(root: URL) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [root.appendingPathComponent("bridge/fsr4/install.sh").path]
        var env = baseEnvironment
        env.removeValue(forKey: "HAYT_FSR4_ROOT")
        p.environment = env
        return p
    }

    static func setupProcess(root: URL, dmg: URL?) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = [root.appendingPathComponent("setup.sh").path]
        var env = baseEnvironment
        env["HAYT_SKIP_LAUNCHER_BUILD"] = "1"
        if let dmg { env["GPTK_DMG"] = dmg.path }
        p.environment = env
        return p
    }

    static func mastSetupProcess(root: URL) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = [root.appendingPathComponent("tools/macos/install-mast.sh").path]
        var env = baseEnvironment
        env["HAYT_SKIP_LAUNCHER_BUILD"] = "1"
        p.environment = env
        return p
    }

    /// Shared space-free alias used by tools/macos/setup-arm64.sh and hayt.sh.
    static let arm64Cache = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Caches/hayt-macos-arm64")

    /// Local CrossOver Preview installations whose GPTK 4.0 beta 4+ bundle includes a signed wine.app loader.
    static let crossOverPreviewApps: [URL] = [
        URL(fileURLWithPath: "/Applications/CrossOver Preview.app"),
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Applications/CrossOver Preview.app"),
    ]

    static var crossOverPreviewLoaders: [URL] {
        crossOverPreviewApps.map {
            $0.appendingPathComponent("Contents/SharedSupport/CrossOver/lib/wine/aarch64-unix/wine.app")
        }
    }

    /// Locates the native ARM64 Wine prefix in this checkout first, then the shared cache.
    static func arm64WineDir(root: URL, cache: URL = arm64Cache) -> URL? {
        let fm = FileManager.default
        let candidates: [URL] = [
            root.appendingPathComponent("target/wine-arm64"),
            cache.appendingPathComponent("target/wine-arm64"),
        ]
        for dir in candidates {
            let bin = dir.appendingPathComponent("bin/wine").path
            let app = dir.appendingPathComponent("lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine").path
            if fm.isExecutableFile(atPath: bin) && fm.isExecutableFile(atPath: app) { return dir }
        }
        return nil
    }

    /// Whether Native ARM64 Wine and its ARM64 Metal bridge are ready and up to date.
    static func arm64Installed(root: URL, cache: URL = arm64Cache) -> Bool {
        let fm = FileManager.default
        guard arm64WineDir(root: root, cache: cache) != nil else { return false }
        let dll = root.appendingPathComponent("target/metal-arm64/aarch64-windows/hayt_metal.dll")
        let so = root.appendingPathComponent("target/metal-arm64/aarch64-unix/hayt_metal.so")
        func modified(_ url: URL) -> Date? { (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date }
        guard let dllDate = modified(dll), let soDate = modified(so) else { return false }
        let built = min(dllDate, soDate)
        for source in ["tools/macos/build-metal-bridge.sh", "bridge/metal/bridge.m",
                       "tools/metal/fg-projection/projected.h"] {
            if let changed = modified(root.appendingPathComponent(source)), changed > built { return false }
        }
        let bridgeDir = root.appendingPathComponent("bridge/metal")
        for file in (try? fm.contentsOfDirectory(atPath: bridgeDir.path)) ?? [] where file.hasSuffix(".h") {
            if let changed = modified(bridgeDir.appendingPathComponent(file)), changed > built { return false }
        }
        return true
    }

    static let defaultSystemMastFrameworkRoots: [String] = [
        "/Applications/Mast.app/Contents/Frameworks/mast.framework",
        NSHomeDirectory() + "/Applications/Mast.app/Contents/Frameworks/mast.framework",
        "/Library/Frameworks/mast.framework",
    ]

    /// Whether Mast Framework (`mast.framework`) is installed on this Mac or under `target/mast`.
    static func mastInstalled(root: URL, systemFrameworkRoots: [String]? = nil) -> Bool {
        let fm = FileManager.default
        let sysRoots = systemFrameworkRoots ?? defaultSystemMastFrameworkRoots
        let candidates = sysRoots.map { $0 + "/Versions/Current/Helpers/mast" }
            + sysRoots.map { $0 + "/Helpers/mast" }
            + [
                root.appendingPathComponent("target/mast/mast.framework/Versions/Current/Helpers/mast").path,
                root.appendingPathComponent("target/mast/mast.framework/Helpers/mast").path,
            ]
        return candidates.contains { fm.isExecutableFile(atPath: $0) }
    }

    /// Whether Hayt's Mast Metal & native ARM64 MBI bridges exist and are up to date.
    static func mastBridgesInstalled(root: URL) -> Bool {
        let fm = FileManager.default
        func modified(_ url: URL) -> Date? { (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date }
        guard let metalDylib = modified(root.appendingPathComponent("target/metal-arm64/mast-bridges/hayt-metal/libhayt_metal_mast.dylib")),
              let metalConf = modified(root.appendingPathComponent("target/metal-arm64/mast-bridges/hayt-metal/bridge.conf")),
              let nativeDylib = modified(root.appendingPathComponent("target/metal-arm64/mast-bridges/hayt-native/libhayt_native_mast.dylib")),
              let nativeConf = modified(root.appendingPathComponent("target/metal-arm64/mast-bridges/hayt-native/bridge.conf")) else {
            return false
        }
        let metalBuilt = min(metalDylib, metalConf)
        let nativeBuilt = min(nativeDylib, nativeConf)
        for source in ["tools/macos/build-metal-bridge.sh", "bridge/metal/bridge.m",
                       "tools/metal/fg-projection/projected.h"] {
            if let changed = modified(root.appendingPathComponent(source)), changed > metalBuilt { return false }
        }
        let bridgeDir = root.appendingPathComponent("bridge/metal")
        for file in (try? fm.contentsOfDirectory(atPath: bridgeDir.path)) ?? [] where file.hasSuffix(".h") {
            if let changed = modified(bridgeDir.appendingPathComponent(file)), changed > metalBuilt { return false }
        }
        for source in ["tools/macos/build-mast-native.sh", "crates/hayt-mast-bridge/Cargo.toml"] {
            if let changed = modified(root.appendingPathComponent(source)), changed > nativeBuilt { return false }
        }
        let nativeSrcDir = root.appendingPathComponent("crates/hayt-mast-bridge/src")
        for file in (try? fm.contentsOfDirectory(atPath: nativeSrcDir.path)) ?? [] where file.hasSuffix(".rs") {
            if let changed = modified(nativeSrcDir.appendingPathComponent(file)), changed > nativeBuilt { return false }
        }
        return true
    }

    /// Checks `codesign -d --entitlements -` output (DER or XML) for `disable-library-validation = true`.
    static func entitlementsAllowDisableLibraryValidation(_ text: String) -> Bool {
        let key = "com.apple.security.cs.disable-library-validation"
        guard let range = text.range(of: key) else { return false }
        let lines = text[range.upperBound...].split(separator: "\n", omittingEmptySubsequences: false).prefix(4)
        for (idx, line) in lines.enumerated() {
            if idx > 0 && (line.contains("<key>") || line.contains("[Key]")) {
                return false
            }
            if line.contains("<false/>") || line.contains("[Bool] false") {
                return false
            }
            if line.contains("<true/>") || line.contains("[Bool] true") {
                return true
            }
        }
        return false
    }

    /// Whether Mast's host helper allows loading third-party bridges (either a locally signed
    /// `target/mast/mast.framework` or upstream `com.apple.security.cs.disable-library-validation`).
    static func mastSupportsExternalBridges(root: URL, systemFrameworkRoots: [String]? = nil) -> Bool {
        let fm = FileManager.default
        if fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Versions/Current/Helpers/mast").path)
            || fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Helpers/mast").path) {
            return true
        }
        let frameworkRoots = systemFrameworkRoots ?? defaultSystemMastFrameworkRoots
        let helperRels = [
            "Versions/Current/Helpers/mast-host-own-game.app",
            "Versions/Current/Helpers/mast-host-own.app",
            "Versions/Current/Helpers/mast-host-arm-game.app",
            "Versions/Current/Helpers/mast-host-arm.app",
            "Versions/Current/Helpers/mast-host-game.app",
            "Versions/Current/Helpers/mast-host.app",
            "Helpers/mast-host-own-game.app",
            "Helpers/mast-host-own.app",
            "Helpers/mast-host-arm-game.app",
            "Helpers/mast-host-arm.app",
            "Helpers/mast-host-game.app",
            "Helpers/mast-host.app",
        ]
        for fw in frameworkRoots {
            for rel in helperRels {
                let helper = fw + "/" + rel
                guard fm.fileExists(atPath: helper) else { continue }
                let p = Process()
                let out = Pipe()
                p.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
                p.arguments = ["-d", "--entitlements", "-", helper]
                p.standardOutput = out
                p.standardError = FileHandle.nullDevice
                do { try p.run() } catch { continue }
                let data = out.fileHandleForReading.readDataToEndOfFile()
                p.waitUntilExit()
                let text = String(decoding: data, as: UTF8.self)
                if entitlementsAllowDisableLibraryValidation(text) {
                    return true
                }
            }
        }
        return false
    }

    /// Whether this Mac has a valid Keychain signing cert matched to a non-expired
    /// `com.apple.developer.cross-architecture-support` provisioning profile.
    static func hasLocalCrossArchSigning() -> Bool {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        p.arguments = ["-c", """
import datetime, glob, hashlib, os, plistlib, re, subprocess, sys
try:
    id_out = subprocess.check_output(["security", "find-identity", "-v", "-p", "codesigning"], stderr=subprocess.DEVNULL, text=True)
except Exception:
    sys.exit(1)
ids = []
for line in id_out.splitlines():
    m = re.match(r'^\\s*\\d+\\)\\s+([0-9A-Fa-f]{40})\\s+"([^"]+)"', line)
    if m and (m.group(2).startswith("Apple Development:") or m.group(2).startswith("Developer ID Application:")):
        ids.append(m.group(1).upper())
if not ids:
    sys.exit(1)
cands = []
for pat in (
    os.path.expanduser("~/.config/hayt-macos/*.provisionprofile"),
    os.path.expanduser("~/Downloads/*.provisionprofile"),
    os.path.expanduser("~/Library/MobileDevice/Provisioning Profiles/*.provisionprofile"),
    os.path.expanduser("~/Library/Developer/Xcode/UserData/Provisioning Profiles/*.provisionprofile"),
):
    cands.extend(glob.glob(pat))
now = datetime.datetime.now(datetime.timezone.utc)
for path in cands:
    try:
        pl = plistlib.loads(subprocess.check_output(["security", "cms", "-D", "-i", path], stderr=subprocess.DEVNULL))
    except Exception:
        continue
    ent = pl.get("Entitlements", {})
    if not ent.get("com.apple.developer.cross-architecture-support"):
        continue
    exp = pl.get("ExpirationDate")
    if exp is not None:
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=datetime.timezone.utc)
        if exp < now:
            continue
    app_id = ent.get("com.apple.application-identifier", "")
    bundle = app_id.split(".", 1)[1] if "." in app_id else app_id
    if not bundle or "*" in bundle:
        continue
    sha1s = {hashlib.sha1(c).hexdigest().upper() for c in pl.get("DeveloperCertificates", [])}
    if any(s in sha1s for s in ids):
        sys.exit(0)
sys.exit(1)
"""]
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return false }
        p.waitUntilExit()
        return p.terminationStatus == 0
    }

    static func preferredDefaultTranslator(
        root: URL,
        cache: URL = arm64Cache,
        hasDevSigning: Bool? = nil,
        systemMastRoots: [String]? = nil
    ) -> String {
        _ = hasDevSigning
        if mastSupportsExternalBridges(root: root, systemFrameworkRoots: systemMastRoots) {
            return "mast"
        }
        if arm64WineDir(root: root, cache: cache) != nil {
            return arm64CrossArchInstalled(root: root, cache: cache) ? "crossarch" : "fex"
        }
        return "mast"
    }

    func effectiveTranslator(root: URL) -> String {
        switch values[wineRuntime.id] {
        case "arm64-mast": return "mast"
        case "arm64-crossarch": return "crossarch"
        case "arm64-fex": return "fex"
        default: return Self.preferredDefaultTranslator(root: root)
        }
    }

    /// Whether Mast Framework and both of Hayt's Mast bridges are installed and ready.
    static func mastReady(root: URL, systemFrameworkRoots: [String]? = nil) -> Bool {
        mastInstalled(root: root, systemFrameworkRoots: systemFrameworkRoots)
            && mastSupportsExternalBridges(root: root, systemFrameworkRoots: systemFrameworkRoots)
            && mastBridgesInstalled(root: root)
    }

    /// Whether Apple CrossArchitecture.framework is staged into the installed Native ARM64 Wine prefix.
    static func arm64CrossArchInstalled(root: URL, cache: URL = arm64Cache) -> Bool {
        let fm = FileManager.default
        guard let dir = arm64WineDir(root: root, cache: cache) else { return false }
        return fm.fileExists(atPath: dir.appendingPathComponent("lib/external/CrossArchitecture.framework").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("lib/wine/aarch64-unix/libcrossarchitecture.so").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("lib/wine/aarch64-windows/libcrossarchitecture.dll").path)
    }

    /// Native ARM64 Wine setup (System page): runs ./setup.sh --wine.
    static func arm64SetupProcess(root: URL, dmg: URL?, signedLoader: URL?, profile: URL?) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = [root.appendingPathComponent("setup.sh").path, "--wine"]
        var env = baseEnvironment
        for key in ["GPTK_DMG", "WINE_SIGNED_LOADER", "WINE_PROVISIONING_PROFILE"] { env.removeValue(forKey: key) }
        if let dmg { env["GPTK_DMG"] = dmg.path }
        if let signedLoader { env["WINE_SIGNED_LOADER"] = signedLoader.path }
        if let profile { env["WINE_PROVISIONING_PROFILE"] = profile.path }
        p.environment = env
        return p
    }

    /// Validates a pre-signed ARM64 wine.app or .zip via tools/macos/build-wine-arm64.sh --check-loader.
    /// Returns nil when valid, or the script's stderr diagnostic on failure.
    static func arm64LoaderProblem(root: URL, loader: URL) -> String? {
        let script = root.appendingPathComponent("tools/macos/build-wine-arm64.sh")
        guard FileManager.default.fileExists(atPath: script.path) else { return nil }
        let p = Process()
        let err = Pipe()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = [script.path, "--check-loader", loader.path]
        p.environment = baseEnvironment
        p.standardOutput = FileHandle.nullDevice
        p.standardError = err
        do { try p.run() } catch { return error.localizedDescription }
        let data = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus != 0 else { return nil }
        let msg = String(decoding: data, as: UTF8.self)
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
        return msg.isEmpty ? "wine.app loader check failed (exit \(p.terminationStatus))" : msg
    }
}

// A trusted local wrapper can seed a separate set of launcher preferences.
// Only read settings. Wine and its sandbox stay in the parent's environment.
struct LaunchProfile {
    let key: String
    let seed: Settings
    var isolated: Bool { key != "settings" }

    init(path: String? = nil) throws {
        guard let path else {
            key = "settings"
            seed = Settings()
            return
        }
        guard path.hasPrefix("/") else { throw CocoaError(.fileReadInvalidFileName) }
        let url = URL(fileURLWithPath: path).standardizedFileURL
        key = "settings:" + url.path
        var saved = try JSONDecoder().decode(Settings.self, from: Data(contentsOf: url))
        saved.migratePad()
        guard saved.padProblem == nil else { throw CocoaError(.fileReadCorruptFile) }
        seed = saved
    }

    func restore(_ data: Data?) -> Settings {
        var saved = data.flatMap { try? JSONDecoder().decode(Settings.self, from: $0) } ?? seed
        saved.migrateAspectRatio()
        saved.migratePad()
        if saved.values[renderQuality.id] == "balanced" { saved.values[renderQuality.id] = nil }
        return saved
    }

    func reset(_ current: Settings) -> Settings {
        var settings = seed
        settings.exe = current.exe
        settings.folder = current.folder
        settings.profile = current.profile
        return settings
    }
}
