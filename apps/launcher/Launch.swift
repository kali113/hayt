import Darwin
import Foundation
import Metal

enum OptionBadge: String, Equatable {
    case experimental = "Experimental"
    case diagnostic = "Diagnostic"
    case retranslatesShaders = "Rebuilds shaders"
}

enum OptionControlStyle: Equatable {
    case auto
    case toggle
    case segmented
    case slider
    case picker
}

struct Option: Identifiable {
    let id: String
    let name: String
    let choices: [(String, String)]
    let hint: String
    let detail: String
    let badges: [OptionBadge]
    let controlStyle: OptionControlStyle
    var defaultLabel: String {
        switch id {
        case "HAYT_CONSOLE": "Automatic (default)"
        case "HAYT_METAL_ASPECT_16_9": "Fit 16:9 (default)"
        case "HAYT_DISPLAY_MODE": "Native fullscreen / last used in game (default)"
        case "HAYT_PREFERRED_DISPLAY": "Automatic — Prefer External (default)"
        case "HAYT_UPSCALER_MODE": "Balanced (58%)"
        case "HAYT_FIDELITYFX_METALFX": "FSR 4 Lite (default)"
        case "HAYT_OUTPUT": "Game default"
        case "RAYS": "Automatic"
        case "HAYT_PREWARM": "Automatic (default)"
        case "HAYT_KEYMAP": "PC (default)"
        case "HAYT_KEYS": "Off (default)"
        case "HAYT_WINE_RUNTIME": "Mast Framework (default)"
        case "HAYT_PROFILE": "Default (Auto for this Mac)"
        case "HAYT_FPS_CAP": "Game default (30 native)"
        case "HAYT_FULL_REFLECTIONS": "Automatic (follows Pro)"
        case "HAYT_METALFX_FG_SHADOWS", "HAYT_FIRST_LEVEL", "HAYT_METAL_TILE_SURVEY", "HAYT_SKIP_MOVIES", "HAYT_NOFENCE", "HAYT_MTL4_RT_LANE": "Off (default)"
        case "HAYT_FG_EXTRAPOLATE": "Off (default)"
        case "HAYT_METAL_RECT_VERTEX", "HAYT_METAL_MESH_PULL": "Off (default)"
        case "HAYT_DIRECT_TEXTURES", "HAYT_IDLE_TEXTURE_MEMORY", "HAYT_SERIES_S_POOLS", "HAYT_METAL_BOUNDS": "Automatic (default)"
        default: "Default"
        }
    }
    var resolvedControlStyle: OptionControlStyle {
        if controlStyle != .auto { return controlStyle }
        if choices.count == 2 && choices.map(\.0) == ["1", "0"] { return .toggle }
        return .picker
    }
    init(
        _ key: String,
        _ name: String,
        _ values: String = "1:On|0:Off",
        _ hint: String = "",
        detail: String = "",
        badges: [OptionBadge] = [],
        controlStyle: OptionControlStyle = .auto
    ) {
        id = ["RAYS", "RAYS_PLUS"].contains(key) ? key : "HAYT_" + key
        self.name = name
        self.hint = hint
        self.detail = detail
        self.badges = badges
        self.controlStyle = controlStyle
        choices = values.components(separatedBy: "|").map {
            // The value ends at the first colon; a label may hold colons of its own ("16:10").
            let parts = $0.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
            return (parts[0], parts.last!)
        }
    }
    init(
        _ key: String,
        _ name: String,
        choices: [(String, String)],
        _ hint: String = "",
        detail: String = "",
        badges: [OptionBadge] = [],
        controlStyle: OptionControlStyle = .auto
    ) {
        id = ["RAYS", "RAYS_PLUS"].contains(key) ? key : "HAYT_" + key
        self.name = name
        self.choices = choices
        self.hint = hint
        self.detail = detail
        self.badges = badges
        self.controlStyle = controlStyle
    }
}

struct IntentPreset: Identifiable, Equatable {
    let id: String
    let title: String
    let subtitle: String
    let summary: [(String, String)]
    let minRAMGB: Int?

    init(
        id: String,
        title: String,
        subtitle: String,
        summary: [(String, String)],
        minRAMGB: Int? = nil
    ) {
        self.id = id
        self.title = title
        self.subtitle = subtitle
        self.summary = summary
        self.minRAMGB = minRAMGB
    }

    static func == (lhs: IntentPreset, rhs: IntentPreset) -> Bool {
        lhs.id == rhs.id
            && lhs.title == rhs.title
            && lhs.subtitle == rhs.subtitle
            && lhs.minRAMGB == rhs.minRAMGB
            && lhs.summary.elementsEqual(rhs.summary) { $0.0 == $1.0 && $0.1 == $1.1 }
    }
}

let curatedPresets: [IntentPreset] = [
    IntentPreset(
        id: "default",
        title: "Auto",
        subtitle: "Automatically tuned for your Mac’s chip, RAM, and cooling.",
        summary: [
            ("Console", "Auto"),
            ("Output", "Auto"),
            ("Lighting", "Auto"),
            ("Frame Gen", "On"),
        ]
    ),
    IntentPreset(
        id: "16gb-safe",
        title: "16 GB Safe",
        subtitle: "Lowest memory footprint for 16 GB Macs.",
        summary: [
            ("Console", "Series S"),
            ("Output", "1080p"),
            ("Lighting", "Stand-in"),
            ("Frame Gen", "On"),
        ]
    ),
    IntentPreset(
        id: "series-s-1080p-rt",
        title: "Balanced RT",
        subtitle: "Series S 1080p with hardware ray tracing.",
        summary: [
            ("Console", "Series S"),
            ("Output", "1080p"),
            ("Lighting", "HW RT"),
            ("Frame Gen", "On"),
        ]
    ),
    IntentPreset(
        id: "seriesx-1440p-rt",
        title: "1440p RT",
        subtitle: "Validated Series X 1440p with ray tracing.",
        summary: [
            ("Console", "Series X"),
            ("Output", "1440p"),
            ("Lighting", "HW RT"),
            ("Frame Gen", "On"),
        ],
        minRAMGB: 24
    ),
    IntentPreset(
        id: "seriesx-1440p-pro-rt",
        title: "Pro Quality",
        subtitle: "Raised title tiers and full-res RT reflections.",
        summary: [
            ("Console", "Series X"),
            ("Output", "1440p"),
            ("Preset", "Pro Look"),
            ("Reflections", "Full-res"),
        ],
        minRAMGB: 32
    ),
]

let runProfile = Option("PROFILE", "Profile",
    "default:Default (Auto for this Mac)|16gb-safe:16 GB Safe|max-fps-720p:Max FPS 720p (No RT)|max-fps-1080p:Max FPS 1080p (No RT)|performance-1080p-rt:Performance 1080p RT|series-s-1080p-rt:Series S 1080p RT|seriesx-1440p-rt:Series X 1440p RT|seriesx-1440p-high-rt:Series X 1440p High RT|seriesx-1440p-pro-rt:Series X 1440p Pro RT|seriesx-4k-rt:Series X 4K RT|seriesx-4k-pro-rt:Series X 4K Pro RT|bench-seriesx-1440p-nofg:Benchmark 1440p (No FG)",
    "Declarative profile from profiles/*.toml. Default chooses console, resolution, and lighting for your Mac automatically; hardware policy applies to every profile.")
let coreGraphics = [
    Option("CONSOLE", "Console profile", "series-s:Series S|series-x:Series X", "Series X needs more memory and GPU power.", badges: [.retranslatesShaders], controlStyle: .segmented),
    Option("OUTPUT", "Output size", "1280x720:1280 × 720|1664x936:1664 × 936|1728x1080:1728 × 1080 (16:10, fills a MacBook screen)|1920x1080:1920 × 1080|2304x1440:2304 × 1440 (16:10, fills a MacBook screen)|2560x1440:2560 × 1440|3840x2160:3840 × 2160", "Series S normally outputs 1920 × 1080. The 16:10 sizes fill a MacBook screen with no black bars; sizes from 2304 × 1440 up need the Series X profile."),
    Option("RAYS", "Lighting", "0:No rays (fill)|1:Hardware rays|compute:Compute rays|hybrid:Hybrid (experimental)", badges: [.retranslatesShaders])
]
let quick = [
    Option("SKIP_MOVIES", "Skip movies", "intro:Intro movies|all:All movies",
           "Skips startup intro videos (or all Bink2 movies) to reach the menu faster. Leave Off to watch normally."),
    Option("KEYS", "Auto-skip start screens", choices: [("menu:Enter", "On (auto-load save)")],
           "Automatically presses Enter on startup and menu screens to load straight into your save, then turns off once in game.",
           detail: "Uses Hayt’s frame-aware menu advance (HAYT_KEYS=menu:Enter) to clear the initial prompt and load straight into your saved game, then disarms permanently as soon as the 3D world renders. Leave Off if you want to stay on the main menu.")
]
let renderQuality = Option("UPSCALER_MODE", "Render quality",
    "quality:Quality|" + (50...66).reversed().filter { $0 != 58 }.map { "\($0)%" }.joined(separator: "|"),
    "Balanced (58%) is the default. Quality renders at a higher internal resolution for sharper distant detail at extra GPU cost. Lower percentages run faster and look softer.",
    controlStyle: .slider)
// The "fsr4-" values are the launcher's own: the game gets the temporal path with HAYT_FSR4 and HAYT_FSR4_MODE
// (bridge/fsr4). Unset is FSR 4 Lite on every Apple Silicon Mac (M1 to M4 run it on the port's slower kernels).
// Where the optional FSR 4 bridge is not installed, or FSR 4 cannot start, MetalFX temporal upscales.
let upscaler = Option("FIDELITYFX_METALFX", "Upscaler",
    "fsr4-lite:FSR 4 Lite|fsr4-lite-pixfix:FSR 4 Lite + pixel fix|fsr4-full:FSR 4.1.1 full model|fsr4-full-exact:FSR 4.1.1 full, exact math|fsr4-full-lossy:FSR 4.1.1 full, lossy|fsr4-lite-rg:FSR 4 Lite, reduced grid|fsr4-full-rg:FSR 4.1.1 full, reduced grid|temporal:MetalFX temporal|spatial:MetalFX spatial|bilinear:Bilinear|0:Game",
    "MetalFX temporal runs out of the box with no extra download. Install the optional FSR 4 component for steadier fine detail in motion.",
    detail: "MetalFX temporal is Apple’s built-in upscaler and works automatically. FSR 4 requires an optional install on System → FSR 4 upscaler; above 1920 × 1080 only FSR 4 Lite runs, full models cost more GPU time than Lite, and reduced-grid choices trade sharpness for speed.")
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
    Option("FG_MULTIPLIER", "Frame multiplier", "2:2× (Recommended)|auto:Auto (Match display Hz)|3:3× (120 Hz)|4:4× (120 Hz)",
           "Generates 1, 2, or 3 frames per real frame with AMD Redstone. 2× is recommended for most setups; Auto adapts 1–3× to match your display refresh rate; 3× and 4× are built for 120 Hz displays."),
    Option("REDSTONE_NEURAL", "Redstone Neural Engine", "0:Off (GPU)|worker:ANE Worker (recommended)|1:ANE In-process",
           "Offloads AMD Redstone optical-flow and blend networks to the Apple Neural Engine (Core ML), freeing GPU time on GPU-bound scenes. ANE Worker isolates Core ML in a helper process (~25 MB) so disabling FG reclaims 100% of its memory."),
    Option("FG_EXTRAPOLATE", "Low-latency extrapolation", "1:On|0:Off",
           "Experimental. Predicts one frame ahead using 6-DOF camera motion instead of holding a real frame back — cuts ~1 frame of input lag and lowers GPU cost on M3/M4/M5 with AMD Redstone.",
           detail: "Off by default. Standard frame generation holds each real frame back by one frame so it can blend between two known frames. Extrapolation shows each real frame immediately (0-frame holdback) and projects one forward frame ahead, trading occasional edge disocclusion during fast turns for lower input latency and lighter GPU work. Runs at 2× on the GPU (skips 3×/4× and Neural Engine while enabled).",
           badges: [.experimental]),
    Option("FPS_CAP", "Frame-rate limit", "uncapped:Uncapped (up to 240 FPS)|30:30 FPS|40:40 FPS|45:45 FPS|60:60 FPS|72:72 FPS|80:80 FPS|90:90 FPS|120:120 FPS",
           "Caps your frame rate for steadier pacing, lower heat, and fewer swings. Game default keeps the title’s built-in 30 FPS native limit.",
           detail: "Game default leaves the title’s built-in 30 FPS native limit alone (60 displayed with 2× frame generation; 20 native on fanless MacBook Air). Uncapped unlocks the title’s frame-rate limit up to 240 FPS while keeping physics, animations, and driving at normal speed. Below 60 FPS, Hayt pauses frame generation and renders natively for lower input latency and smooth pacing. At 60 FPS and above with frame generation on, Hayt automatically paces the game so the on-screen frame rate locks cleanly at your target."),
    Option("METAL_ASPECT_16_9", "Aspect ratio", "0:Stretch to fill", "Fit keeps the picture in proportion with black bars where needed. Stretch fills the window or fullscreen display.", controlStyle: .segmented),
    Option("HDR", "HDR (HDR10)", "1:On|0:Off",
           "Renders HDR10 highlights on displays with HDR (EDR) headroom.",
           detail: "Off by default. On an HDR-capable display such as a MacBook Pro XDR screen or HDR external monitor, highlights extend brighter than SDR white. Stays SDR on non-HDR screens. Frame generation + HDR is still experimental; turn HDR off if the picture freezes at startup."),
    Option("PREWARM", "Shader cache", "1:Rescan before launch|full:All pipelines before launch|recent:Recent pipelines before launch|0:Off (compile in-game)",
           "Automatic prepares base shaders offline before launch and skips in milliseconds once warm.",
           detail: "• Automatic (default): prepares base shaders and Metal IR offline before play, then skips immediately on future launches; scene-specific effects still cache once on first sight in game.\n• Rescan before launch: forces a fresh base shader-pack scan before launching.\n• All pipelines before launch: prebuilds more of the Metal pipeline archive upfront to reduce first-visit hitches (takes longer once; some scene-specific effects still cache once in game).\n• Recent pipelines before launch: rebuilds only pipelines seen in recent sessions after a shader or driver update.\n• Off (compile in-game): skips offline prep and compiles shaders during gameplay (causes heavy hitching; not recommended).")
]
let overlayOptions = [
    Option("METAL_FPS_OVERLAY", "Frame rate and pipeline progress", "1:On|0:Off", "Shows live FPS, frame time, and pipeline compile progress in the corner."),
    Option("METAL_HUD_SCALE", "FPS overlay size", "1|2|3|4|5|6", "Text size multiplier for the in-game FPS overlay."),
    Option("SETTINGS_MENU", "In-game settings (F10)", "1:On|0:Off", "Enables the F10 quick-settings overlay in game.")
]
func percentages(_ low: Int) -> String {
    stride(from: low, through: 150, by: 10).map { "\(Double($0)/100):\($0)%" }.joined(separator: "|")
}
let world = [
    Option("CROWD_DENSITY", "Crowds", percentages(0),
           "Scales pedestrian density. Auto chooses a level matched to your Mac’s chip and memory.",
           controlStyle: .slider),
    Option("TRAFFIC_DENSITY", "Traffic", percentages(0),
           "Scales road traffic density. Auto chooses a level matched to your Mac’s chip and memory.",
           controlStyle: .slider),
    Option("DRAW_SCALE", "Draw distance", percentages(20),
           "Scales distant object streaming distance. Higher values increase memory and GPU load.",
           controlStyle: .slider)
]
// Visual polish levers.
let visualPolish = [
    Option("HAIR_BLUR", "Hair blur strength", "0.35:Light (35%)|0.5:Medium (50%)|1:Full (the game's own)|0:Off",
           "Reduces the post-upscale blur over hair, brows, and lashes so faces stay sharper with negligible GPU impact. Default 35%."),
    Option("METALFX_UNCOVERED", "Disocclusion shimmer calm", "1:On|0:Off",
           "Gently calms noise revealed behind moving objects on the Metal 4 path with negligible GPU impact. On by default.")
]
// Pro fidelity switches (also enabled by the Series X Pro RT profiles).
let proGraphics = [
    Option("PRO_LOOK", "Pro graphics preset", "1:On|0:Off",
           "Raises 39 visual settings and 7 RT tiers above Series X defaults. Individual choices below still override it.",
           detail: "When On, raises lighting, shadow, water, hair, volumetric, and texture-tier fields plus 7 RT fields (including Reflections → Ultra, Global illumination → High and RT directional and local shadows → High) and enables full-res RT reflections when ray tracing is on.\n\nDoes not change Crowds, Traffic, Draw distance, or Water reflection resolution. Any explicit override you set below takes precedence over Pro graphics."),
    Option("FULL_REFLECTIONS", "Full-detail RT reflections", "1:On|0:Off",
           "Traces ray-traced reflections at full render resolution for cleaner mirrors and wet surfaces at extra GPU cost.",
           detail: "Requires Hardware or Compute rays. Enabled automatically when Pro graphics preset is On; explicitly set Off here if you want Pro graphics with half-resolution RT reflections.")
]
// Clean-room title render quality levers composed into HAYT_TITLE_SET (never leaked as synthetic keys).
let titleQuality = [
    Option("TITLE_FIELD_reflection_quality", "Reflections", "0:Console default (0)|1:Medium (1)|2:High (2)",
           "Overrides reflection quality tier. Explicit choices override Pro graphics."),
    Option("TITLE_FIELD_global_illumination_quality", "Global illumination", "1:Console default (1)|2:High (2)",
           "Overrides global illumination tier. Explicit choices override Pro graphics."),
    Option("TITLE_FIELD_rt_directional_shadows", "RT directional shadows", "0:Off (0)|1:Medium (1)|2:High (2)",
           "Enables ray-traced directional shadows (independent of Pro graphics)."),
    Option("TITLE_FIELD_water_res", "Water reflection resolution", "512x256:512 × 256 (default)|1024x512:1024 × 512 (High)",
           "Sets water reflection render resolution (independent of Pro graphics).")
]
// The screen-effect rows (crates/hayt-shader/src/emit/postfx.rs): each effect stays unless set to Off.
// Only the programs that make an effect are translated again, on the next start after a change.
let screenEffects = [
    Option("DEPTH_OF_FIELD", "Depth of field", "1:On|0:Off",
           "Off keeps the whole picture in focus, backgrounds in cutscenes and when aiming included.",
           badges: [.retranslatesShaders]),
    Option("DARK_EDGES", "Dark screen edges", "1:On|0:Off",
           "Off removes the dark gradient at the top and bottom of the screen. It is strongest at night.",
           badges: [.retranslatesShaders]),
    Option("VIGNETTE", "Vignette", "1:On|0:Off", "Off removes the darker corners.",
           badges: [.retranslatesShaders]),
    Option("HEAT_HAZE", "Heat haze", "1:On|0:Off", "Off removes heat shimmer. The sky and haze stay.",
           badges: [.retranslatesShaders])
]
let controlsPrimary = [
    Option("KEYMAP", "Keyboard layout", "pc:PC|xbox:Xbox (pre-PR #21)|legacy:Legacy",
           "Controls keyboard bindings and default icon mapping. Change before launching."),
    Option("PROMPTS", "Button prompts", "auto:Follow input|keyboard:Keyboard|xbox:Xbox|playstation:PlayStation|nintendo:Nintendo",
           "Chooses which controller or keyboard icons appear in game. Follow input switches automatically to the last device used.",
           detail: "Follow input automatically switches prompts between keyboard, DualSense, and Xbox controllers. Custom PlayStation/Nintendo prompt icons require a supported game build; Xbox keyboard layout keeps Xbox icons."),
    Option("MOUSE_SENS", "Mouse speed", "0.5|0.75|1|1.25|1.5|1.75|2|2.5|3"),
    Option("MOUSE_DEADZONE", "Mouse dead zone", "0|0.05|0.1|0.15|0.2|0.25|0.3"),
    Option("STICK_DEADZONE", "Stick dead zone", "0|0.05|0.1|0.15|0.2|0.25|0.3")
]
let controlsMore = [
    Option("HOST_PADS", "Game controllers", "1:On|0:Off", "Enables macOS-paired DualSense, Xbox, and SDL-compatible controllers."),
    Option("ONE_PAD", "Combine keyboard and controllers", "1:On|0:Off", "On by default so keyboard and controller share player 1. Turn Off to expose separate controller slots."),
    Option("MOUSE_PAD", "Mouse look", "1:On|0:Off", "Maps mouse movement to camera look input."),
    Option("STEER_RAMP", "Gradual steering", "1:On|0:Off", "Smooths digital keyboard steering inputs instead of instant full lock."),
    Option("PAD_RUMBLE", "Wine controller vibration", "1:On|0:Off", "Rumble for Xbox and generic controllers under Wine. Native DualSense feedback is configured above.")
]
let inputOptions = controlsPrimary + controlsMore
let wineRuntime = Option("WINE_RUNTIME", "Runtime / translator",
    "arm64-mast:Mast Framework (recommended)|arm64-crossarch:Apple CrossArch|arm64-fex:FEX-darwin",
    "Mast Framework is faster, simpler, and recommended. Native ARM64 Wine 12 (CrossArch or FEX) is optional and not recommended for most players.")
let systemRuntimeOptions = [wineRuntime]
let advancedDisplayFixes = [
    Option("METALFX_FG_CLEAN", "Motion clean-up", "1:On|0:Off",
           "On by default. Reduces motion smear around moving edges when Frame Generation is active; turn Off only for troubleshooting."),
    Option("METAL_PRESENT_FILTER", "Window scaling filter", "nearest:Nearest|linear:Linear|metalfx:MetalFX",
           "Controls how the finished frame is scaled when output size differs from window size.",
           detail: "Linear (default) blends smoothly, Nearest keeps sharp pixel edges, and MetalFX uses spatial scaling on presentation. Most players can leave this at Default."),
    Option("METAL_RETINA", "Retina resolution", "1:On|0:Off",
           "Renders the presentation layer at native HiDPI pixel density. Turn Off only when diagnosing display scaling issues."),
    Option("METAL_INIT_PROBE_RAYS", "Reflection speckle fix (No RT)", "1:On|0:Off",
           "Clears stale ray directions to prevent colored reflection flashes with stand-in lighting. Has no effect when ray tracing is on."),
    Option("WAIT_FOR_CULL", "Synchronous cull wait", "1:On|0:Off",
           "Troubleshooting fallback that forces a blocking GPU wait before culling; lowers frame rate.",
           detail: "Hayt already enables non-blocking commit cuts and double-precision far-cull bounds by default, fixing scenery flicker without stalling the GPU. Enable this only if you still see distant trees or buildings blinking."),
    Option("APP", "Game as its own app (ARM64 Wine)", "1:On|0:Off",
           "ARM64 Wine only (Mast enables Game Mode automatically in fullscreen). Launches via a signed wine.app loader for Game Mode and named screen recording.")
]
let advancedMemoryOptions = [
    Option("METAL_TEX_MIP_DROP", "Texture levels to skip", "0|1|2|3", "Higher values save memory and soften textures."),
    Option("METAL_BUDGET_GB", "Metal budget (GB)", (4...48).map(String.init).joined(separator: "|"), "Optional hard ceiling on Metal GPU memory. Leave Default to let Hayt size caches automatically for your Mac’s RAM."),
    Option("METAL_GOVERNOR", "Release unused textures", "1:On|0:Off", "Reclaims texture memory when approaching the GPU budget. Enabled automatically on ≤24 GB Macs."),
    Option("METAL_NO_APP_NAP", "Prevent App Nap", "1:On|0:Off", "Prevents macOS from throttling background game threads when the window loses focus.")
]
let advancedDiagnostics = [
    Option("METAL_NO_CACHE", "Bypass shader cache", "1:On|0:Off", "Diagnostic only. Ignores the saved shader cache and recompiles shaders from scratch.", badges: [.diagnostic]),
    Option("DIAGNOSTICS", "Build with diagnostics", "1:On|0:Off", "Diagnostic only. Builds with extra runtime checks and logging for bug reports; slower.", badges: [.diagnostic])
]
let memoryOptions = [wineRuntime] + advancedMemoryOptions + advancedDiagnostics
// Curated optional, experimental, and auto-policy override switches shown on the Advanced page.
let advancedExperimental = [
    Option("DIRECT_TEXTURES", "Direct textures in game memory", "1:On|0:Off",
           "Automatic by default: On on ≤24 GB M5 (Apple 10) Macs, Off otherwise.",
           detail: "Reads ~1,400 loaded block-compressed textures straight from game memory in Apple GPU tile order to lower RAM usage on ≤24 GB Apple 10 Macs. Self-checks on startup and falls back safely if unsupported."),
    Option("METALFX_FG_SHADOWS", "Frame generation shadow check", "1:On|0:Off",
           "Off by default. Adds shadow-consistency checks to the Frame Generation settle pass. Only enable if you see shadow ghosting with Frame Generation on."),
    Option("FIRST_LEVEL", "Aggressive first-mip streaming", "1:On|0:Off",
           "Off by default (experimental). Defers finer texture mip levels until directly viewed to trim memory spikes during fast travel; may cause brief texture pop-in.",
           badges: [.experimental]),
    Option("IDLE_TEXTURE_MEMORY", "Idle texture cleanup", "30:30 seconds (aggressive)|60:60 seconds (balanced)|120:2 minutes|0:Off",
           "Automatic by default: 30 s on ≤24 GB Macs, 60 s on 36+ GB Macs.",
           detail: "Automatically frees idle unpacked streaming cache, staging buffers, and unused textures after the configured idle window (reclaimed 82–884 MiB in memory tests without frame hitches)."),
    Option("SERIES_S_POOLS", "Series S render-target pools", "fit:Fit output size|0:Game default",
           "Automatic by default: Fit on Series S, Game default on Series X. Scales Series S render-target and page pools to match sub-1080p or laptop-fitted windows.",
           controlStyle: .segmented),
    Option("METAL_TILE_SURVEY", "Render-pass tile survey (diagnostic)", "1:On|0:Off",
           "Off by default (diagnostic only). Logs per-pass tile-kind telemetry to the session log for profiling; leave Off during normal play.",
           badges: [.diagnostic]),
    Option("METAL_RECT_VERTEX", "Rectangles without mesh emulation (M1/M2 test)", "1:On|0:Off",
           "Off by default (experimental, M1/M2 Apple 7–8). Completes rectangle lists in a plain vertex shader instead of mesh emulation.",
           detail: "Designed for M1/M2 Macs without dedicated mesh shader hardware. Turning it On triggers a one-time shader pre-warm and records pipeline counts in your session report. Leave Off on M3/M4/M5 (which have hardware mesh shaders).",
           badges: [.experimental, .retranslatesShaders]),
    Option("METAL_BOUNDS", "Compute buffer bounds checks (M1/M2 test)", "nobounds_compute:Graphics only (M1/M2 test)|1:All stages|0:Off",
           "Automatic by default: All stages on M1/M2 (Apple 7–8), Off on M3/M4/M5 (Apple 9–10). Graphics only keeps bounds checks on graphics stages and selective shaders while omitting them on regular compute shaders with the null-buffer guard.",
           detail: "Designed for M1/M2 Macs to test lowering compute GPU cost while keeping graphics bounds checks and the 1 MiB null-buffer guard active. Changing this triggers a one-time shader pre-warm.",
           badges: [.experimental, .retranslatesShaders]),
    Option("NOFENCE", "Volumetric-light read-only UAV loads (experimental)", "1:On|0:Off",
           "Off by default (experimental). Re-annotates pre-write heap UAV texture loads in volumetric-light compute passes as read-only views to avoid AGX texture fences and register spilling.",
           detail: "Targets 32 volumetric-light gather compute shaders. Turning it On triggers a one-time shader pre-warm.",
           badges: [.experimental, .retranslatesShaders]),
    Option("METAL_MESH_PULL", "Compute mesh-pull (M1/M2 test)",
           "all:Full — All passes + clip/linked (recommended test)|all-256:Full — 256 MiB ring (16 GB low-RAM)|all-safe:Safe full — Plain mesh only (no clip/linked)|depth:Depth & shadows only (safest)",
           "Off by default (experimental, M1/M2 Apple 7–8). Replaces emulated mesh shaders with compute + vertex-pull.",
           detail: "Designed for M1/M2 Macs without dedicated mesh shader hardware. Turning it On automatically applies the tested companion flags and triggers a one-time shader pre-warm. Start on Full; step down to 256 MiB, Safe full, or Depth only if needed. Leave Off on M3/M4/M5 (which have hardware mesh shaders).",
           badges: [.experimental, .retranslatesShaders]),
    Option("MTL4_RT_LANE", "Async Metal 4 RT lane (M3–M5 test)", "1:On|0:Off",
           "Off by default (experimental, M3/M4/M5 with ray tracing). Runs Metal 4 RT structure builds on an async compute lane beside drawing.",
           detail: "Designed for Apple 9+ (M3/M4/M5) Macs on macOS 26+ with Hardware Rays enabled. Leave Off if you see ray-tracing flicker or stalls.",
           badges: [.experimental])
]
let compute = [Option("COMPUTE_PACK", "Compute helpers of your shader folder"), Option("BVH_BRANCH", "Traversal mode", "2:Previous|3:Standard|4:Experimental")]
let hybrid = [Option("RAYS_PLUS", "Load all replacements")]
private let commonOptions = [runProfile] + quick + coreGraphics + display + overlayOptions + world + visualPolish + proGraphics + titleQuality + screenEffects + inputOptions + advancedDisplayFixes + memoryOptions + advancedExperimental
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

    func padNativeInputEnabled(parent: [String: String] = PadOptions.inherited) -> Bool {
        padValue(PadOptions.prefix, parent: parent) != "0"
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
        guard padNativeInputEnabled(parent: parent) else { return "Turn on Native input under Basic." }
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
                if padNativeInputEnabled(parent: parent),
                   padValue("HAYT_HOST_PADS", parent: parent) != "0" { return "auto" }
                return layout == "legacy" ? "xbox" : "keyboard"
            case "HAYT_DUALSENSE": return "1"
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

/// Temporary non-mutating launch flags for troubleshooting test runs (Safe Mode,
/// surgical single-flag tests, local visual snaps, or confirmed cache-bypass runs).
struct TroubleshootLaunchOptions: Equatable {
    var safeMode: String? = nil          // "fast" (--safe) or "full" (--safe-full --yes)
    var resetCacheConfirmed: Bool = false // --reset-cache --yes (caller must confirm first)
    var noWorkarounds: Bool = false       // --no-workarounds
    var armSnap: Bool = false             // --snap
    var profileOverride: String? = nil    // optional temporary --profile override
    var runtimeOverride: String? = nil    // optional temporary --runtime override
    var extraOverrides: [String: String] = [:] // temporary --set KEY=VAL overrides
}

/// Hardware-targeted opt-in tests surfaced in the unified Play-screen Help Improve Hayt card.
enum ExperimentID: String, CaseIterable, Identifiable, Equatable, Hashable {
    case meshPull = "mesh-pull"
    case rectVertex = "rect-vertex"
    case noBoundsCompute = "bounds-gfx"
    case nativeF16Valu = "native-f16"
    case directIndirectCompute = "direct-indirect"
    case clampBarrier = "clamp-barrier"
    case nativeLodBias = "native-lod-bias"
    case noFence = "nofence"
    case rtLane = "rt-lane"
    case m1m2Rays = "m1-m2-rays"
    case fgAuto = "fg-auto"
    case fgExtrap = "fg-extrap"
    case fsr4LiteRg = "fsr4-lite-rg"
    case directTextures = "direct-textures"
    case targetEvictAny = "target-evict-any"
    case firstLevel = "first-level"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .meshPull: "Faster 3D geometry (Mesh-Pull)"
        case .rectVertex: "Faster 2D effects & menus"
        case .noBoundsCompute: "Faster background GPU work"
        case .nativeF16Valu: "Faster 16-bit GPU math"
        case .directIndirectCompute: "Faster GPU compute dispatch"
        case .clampBarrier: "Lighter Metal 4 barriers"
        case .nativeLodBias: "Native texture sharpness math"
        case .noFence: "Faster fog & lighting"
        case .rtLane: "Parallel ray-tracing updates"
        case .m1m2Rays: "Ray tracing on M1/M2 (Metal 3 queue)"
        case .fgAuto: "Adaptive display-Hz frame gen"
        case .fgExtrap: "Low-latency frame extrapolation"
        case .fsr4LiteRg: "FSR 4 Lite (reduced grid)"
        case .directTextures: "Direct texture memory"
        case .targetEvictAny: "Free idle render targets"
        case .firstLevel: "Lower memory spikes"
        }
    }

    var badge: String {
        switch self {
        case .meshPull, .noBoundsCompute, .nativeF16Valu: "Big FPS boost"
        case .rectVertex, .directIndirectCompute, .clampBarrier, .nativeLodBias: "Lighter GPU load"
        case .noFence: "Faster lighting"
        case .rtLane: "Smoother RT"
        case .m1m2Rays: "RT lighting test"
        case .fgAuto: "Smoother pacing"
        case .fgExtrap: "Lower input lag"
        case .fsr4LiteRg: "Sharper upscaling"
        case .directTextures, .targetEvictAny, .firstLevel: "Saves RAM"
        }
    }

    var requiresShaderPrewarm: Bool {
        switch self {
        case .meshPull, .rectVertex, .noBoundsCompute, .nativeF16Valu, .noFence, .m1m2Rays: true
        case .directIndirectCompute, .clampBarrier, .nativeLodBias, .rtLane,
             .fgAuto, .fgExtrap, .fsr4LiteRg,
             .directTextures, .targetEvictAny, .firstLevel: false
        }
    }

    var isRecommendedForBulk: Bool {
        switch self {
        case .firstLevel, .fgAuto, .fgExtrap, .fsr4LiteRg, .m1m2Rays: false
        default: true
        }
    }

    var flagTooltip: String {
        switch self {
        case .meshPull: "HAYT_METAL_MESH_PULL"
        case .rectVertex: "HAYT_METAL_RECT_VERTEX=1"
        case .noBoundsCompute: "HAYT_METAL_BOUNDS=nobounds_compute or 0 + HAYT_METAL_NULL_GUARD=1"
        case .nativeF16Valu: "HAYT_NATIVE_F16=1 + HAYT_AGX_FAST_VALU=1"
        case .directIndirectCompute: "HAYT_METAL_DIRECT_INDIRECT_COMPUTE=3"
        case .clampBarrier: "HAYT_MTL4_CLAMP_BARRIER=1"
        case .nativeLodBias: "HAYT_METAL_NATIVE_LOD_BIAS=1"
        case .noFence: "HAYT_NOFENCE=1 or all"
        case .rtLane: "HAYT_MTL4_RT_LANE=1"
        case .m1m2Rays: "HAYT_RAYS=1 + HAYT_MTL4_RT_M3=2"
        case .fgAuto: "HAYT_FG_MULTIPLIER=auto"
        case .fgExtrap: "HAYT_FG_EXTRAPOLATE=1"
        case .fsr4LiteRg: "HAYT_UPSCALER=temporal + HAYT_FSR4=412 + HAYT_FSR4_MODE=lite-rg"
        case .directTextures: "HAYT_DIRECT_TEXTURES=1"
        case .targetEvictAny: "HAYT_METAL_TARGET_EVICT_ANY=1"
        case .firstLevel: "HAYT_FIRST_LEVEL=1"
        }
    }

    var summary: String {
        switch self {
        case .meshPull:
            "Works around missing mesh-shader hardware on M1/M2 for higher FPS. Start on Full; step down to 256M (16 GB) or Safe / Depth if anything looks off."
        case .rectVertex:
            "Draws flat effects and UI boxes directly instead of emulating console geometry on M1/M2."
        case .noBoundsCompute:
            "Skips extra safety checks on compute shaders (or all stages with the 23-shader keep-list) with a memory guard."
        case .nativeF16Valu:
            "Uses native M1/M2 half-float GPU math and vector ALU paths (default on M3–M5)."
        case .directIndirectCompute:
            "Dispatches indirect compute directly on the GPU without extra staging overhead (default on M3–M5)."
        case .clampBarrier:
            "Uses lighter Metal 4 stage barriers on clamp passes (default on M3–M5, macOS 26+)."
        case .nativeLodBias:
            "Uses Metal 4 hardware sampler LOD bias instead of manual shader math (default on M3–M5, macOS 26+)."
        case .noFence:
            "Lets fog and light-beam shaders (or all compute shaders) read textures faster without extra GPU waits."
        case .rtLane:
            "Updates ray-tracing scene data in the background while frames draw."
        case .m1m2Rays:
            "Tests ray-traced lighting and reflections on 24 GB+ M1/M2 Macs (macOS 26+) using the Metal 3 ray-structure queue. Confirm indoor lighting looks normal and share your session report."
        case .fgAuto:
            "Matches AMD Redstone frame generation (2×–4×) to your high-refresh display automatically. Mutually exclusive with frame extrapolation."
        case .fgExtrap:
            "Generates 2× frames ahead with lower input delay instead of waiting for the next frame. Mutually exclusive with adaptive display-Hz FG."
        case .fsr4LiteRg:
            "Tests AMD FSR 4 Lite reduced-grid upscaling on M1/M2 instead of MetalFX temporal so we can measure real-world FPS and stability."
        case .directTextures:
            "Reads textures directly from game memory instead of duplicating them in Metal (default on 16–24 GB M5)."
        case .targetEvictAny:
            "Releases unused render targets across cutscenes and new areas to curb RAM pile-up (default on M5)."
        case .firstLevel:
            "Delays full-resolution textures until viewed to cut RAM spikes during fast travel (may cause brief pop-in)."
        }
    }
}

/// Pure hardware gating policy for the unified Play-screen Help Improve Hayt card.
/// Keeps Apple 7–8, Apple 9, and Apple 10 tests strictly scoped to chips where they are not yet defaults.
enum ExperimentCatalog {
    static func eligible(
        gpuFamily: Int?,
        fallbackApple7Or8: Bool,
        ramGB: Int,
        macosMajor: Int,
        raysEnabled: Bool,
        maxDisplayHz: Int = 60,
        redstoneActive: Bool = false,
        fsrInstalled: Bool = false,
        fsrReducedGrid: Bool = false
    ) -> [ExperimentID] {
        let isApple7Or8: Bool
        let isApple9Plus: Bool
        let isApple7To9: Bool
        if let fam = gpuFamily, fam > 0 {
            isApple7Or8 = fam >= 7 && fam <= 8
            isApple9Plus = fam >= 9
            isApple7To9 = fam >= 7 && fam <= 9
        } else {
            isApple7Or8 = fallbackApple7Or8
            isApple9Plus = !fallbackApple7Or8
            isApple7To9 = fallbackApple7Or8 || !Settings.fsrNative
        }

        var list: [ExperimentID] = []
        if isApple7Or8 {
            list.append(.meshPull)
            list.append(.rectVertex)
            list.append(.noBoundsCompute)
            list.append(.nativeF16Valu)
            list.append(.directIndirectCompute)
            if macosMajor >= 26 {
                list.append(.clampBarrier)
                list.append(.nativeLodBias)
            }
        }
        list.append(.noFence)
        if isApple9Plus && macosMajor >= 26 && raysEnabled {
            list.append(.rtLane)
        }
        if isApple7Or8 && macosMajor >= 26 && ramGB >= 24 {
            list.append(.m1m2Rays)
        }
        if macosMajor >= 26 && redstoneActive && maxDisplayHz >= 100 {
            list.append(.fgAuto)
        }
        if isApple9Plus && macosMajor >= 26 && redstoneActive {
            list.append(.fgExtrap)
        }
        if isApple7Or8 && fsrInstalled && fsrReducedGrid {
            list.append(.fsr4LiteRg)
        }
        if isApple7To9 && ramGB > 0 && ramGB <= 24 {
            list.append(.directTextures)
            list.append(.targetEvictAny)
        }
        if ramGB > 0 && ramGB <= 24 {
            list.append(.firstLevel)
        }
        return list
    }

    static func shouldShowCard(
        eligible: [ExperimentID],
        needsSetup: Bool,
        running: Bool,
        settingUp: Bool,
        hasExe: Bool,
        anyActive: Bool,
        dismissed: Bool,
        pgoActiveOrBusy: Bool = false
    ) -> Bool {
        guard (!eligible.isEmpty || pgoActiveOrBusy), !needsSetup, !running, !settingUp, hasExe else { return false }
        return anyActive || pgoActiveOrBusy || !dismissed
    }
}

/// Recorded profile coverage reported by `tools/macos/pgo-build.sh status --json`.
struct PgoRecordedProfiles: Codable, Equatable {
    var guest: Bool
    var bridge: Bool
    var native: Bool
}

/// Structured JSON payload returned by `tools/macos/pgo-build.sh status --json`.
struct PgoStatusReport: Codable, Equatable {
    var state: String
    var available: Bool
    var missing_tools: [String]
    var git_head: String
    var version: String
    var saved_head: String
    var saved_version: String
    var recorded_profiles: PgoRecordedProfiles
    var recorded_count: Int
    var started_at: Int
    var completed_at: Int
}

/// Parsed line from `HAYT_PGO_PROGRESS pct=<0..100> step=<k>/<n> label=<text>`.
struct PgoProgressLine: Equatable {
    var pct: Int
    var step: String
    var label: String

    var fraction: Double {
        Double(min(100, max(0, pct))) / 100.0
    }

    static func parse(_ rawLine: String) -> PgoProgressLine? {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        guard line.hasPrefix("HAYT_PGO_PROGRESS ") else { return nil }
        let rest = String(line.dropFirst("HAYT_PGO_PROGRESS ".count))
        guard let labelRange = rest.range(of: " label=") else { return nil }
        let head = rest[..<labelRange.lowerBound]
        let label = String(rest[labelRange.upperBound...]).trimmingCharacters(in: .whitespaces)
        var pct: Int?
        var step = ""
        for token in head.split(separator: " ") {
            if token.hasPrefix("pct="), let v = Int(token.dropFirst(4)) {
                pct = min(100, max(0, v))
            } else if token.hasPrefix("step=") {
                step = String(token.dropFirst(5))
            }
        }
        guard let pct else { return nil }
        return PgoProgressLine(pct: pct, step: step, label: label)
    }
}

/// Launcher UI state machine for local Engine Speed Tuning (PGO + ThinLTO).
enum PgoTuningState: Equatable {
    case unavailable
    case idle
    case stale
    case buildingTrain(label: String, fraction: Double)
    case recording
    case readyToFinish(profiles: PgoRecordedProfiles)
    case buildingOptimized(label: String, fraction: Double)
    case optimized
    case reverting(label: String, fraction: Double)
    case failed(message: String, canRevert: Bool)

    /// True ONLY while actively compiling/rebuilding binaries (gates Play to prevent file races).
    /// Explicitly false during `.recording` and `.readyToFinish` so Play stays unlocked between Step 1 & Step 2.
    var isBuilding: Bool {
        switch self {
        case .buildingTrain, .buildingOptimized, .reverting: true
        default: false
        }
    }

    var keepsCardVisible: Bool {
        switch self {
        case .buildingTrain, .recording, .readyToFinish, .buildingOptimized, .reverting, .failed: true
        default: false
        }
    }

    var progressFraction: Double? {
        switch self {
        case .buildingTrain(_, let f), .buildingOptimized(_, let f), .reverting(_, let f):
            min(1.0, max(0.0, f))
        default:
            nil
        }
    }

    var progressLabel: String? {
        switch self {
        case .buildingTrain(let l, _), .buildingOptimized(let l, _), .reverting(let l, _):
            l
        default:
            nil
        }
    }

    var stickyBarTitle: String? {
        switch self {
        case .buildingTrain(_, let f):
            "Tuning engine · Step 1/2 (\(Int((f * 100).rounded()))%)"
        case .buildingOptimized(_, let f):
            "Finishing engine tuning · Step 2/2 (\(Int((f * 100).rounded()))%)"
        case .reverting(_, let f):
            "Restoring standard build (\(Int((f * 100).rounded()))%)"
        default:
            nil
        }
    }

    var stickyBarSubtitle: String? {
        switch self {
        case .buildingTrain(let l, _), .buildingOptimized(let l, _):
            "\(l) · Play unlocks automatically when done"
        case .reverting(let l, _):
            "\(l) · Play unlocks automatically when done"
        default:
            nil
        }
    }
}

/// Pure visibility and timing-estimate policy for the Play hero's opt-in
/// "Prepare all pipelines" callout.
enum PreparePipelinesPrompt {
    static func shouldShow(
        needsSetup: Bool,
        settingUp: Bool,
        running: Bool,
        updateBlocked: Bool,
        memBlocked: Bool,
        hasExe: Bool,
        prewarmDisabled: Bool,
        prewarmState: PrewarmGateState,
        prewarmMode: String,
        alreadyPrepared: Bool,
        dismissed: Bool
    ) -> Bool {
        guard !needsSetup, !settingUp, !running, !updateBlocked, !memBlocked, hasExe else { return false }
        guard !prewarmDisabled, !alreadyPrepared, !dismissed else { return false }
        if case .warming = prewarmState, prewarmMode == "pipelines" { return false }
        return true
    }

    /// Calibrated from live measurements: Pro/Max/Ultra (~3-4 min on warm shaders, ~8-9 min cold)
    /// and 16 GB fanless Air (~8-9 min on warm shaders, ~14 min cold).
    static func timeEstimate(ramGB: Int, baseWarm: Bool) -> String {
        let isSmallMac = ramGB > 0 && ramGB <= 18
        if baseWarm {
            return isSmallMac ? "~8–9 min once" : "~3–4 min once"
        }
        return isSmallMac ? "~14 min once" : "~8–9 min once"
    }
}

/// The pipelines no session has used yet, made quietly while the launcher is open and the title is not running. Play
/// never waits for it: what it has made so far is kept when it is stopped.
enum RestPreparation {
    static func shouldRun(ready: Bool, running: Bool, blocked: Bool, prewarmDisabled: Bool, alreadyPrepared: Bool, lowPower: Bool, freeBytes: Int64?) -> Bool {
        guard ready, !running, !blocked, !prewarmDisabled, !alreadyPrepared, !lowPower else { return false }
        // All of them take about 3 GB; a nearly full disk is left alone.
        return (freeBytes ?? 0) >= 15 << 30
    }

    /// A third of the cores, so that the Mac stays usable and cool.
    static func jobs(cores: Int) -> Int { min(8, max(2, cores / 3)) }

    static func statusText(_ progress: PrewarmProgress?) -> String {
        guard let progress, progress.stage == "pipelines", progress.total > 0 else {
            return "Getting places you haven't visited ready. You can play at any time."
        }
        return "Getting places you haven't visited ready: \(progress.done.formatted()) of \(progress.total.formatted()) effects. You can play at any time."
    }
}

struct Settings: Codable {
    var exe = ""
    var folder = ""
    var profile = ""
    var keepLog = false
    var allowOverMemoryLaunch = false
    var values: [String: String] = [:]
    var extra: [String: String] = [:]

    enum CodingKeys: String, CodingKey {
        case exe, folder, profile, keepLog, allowOverMemoryLaunch, values, extra
    }

    init(
        exe: String = "",
        folder: String = "",
        profile: String = "",
        keepLog: Bool = false,
        allowOverMemoryLaunch: Bool = false,
        values: [String: String] = [:],
        extra: [String: String] = [:]
    ) {
        self.exe = exe
        self.folder = folder
        self.profile = profile
        self.keepLog = keepLog
        self.allowOverMemoryLaunch = allowOverMemoryLaunch
        self.values = values
        self.extra = extra
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        exe = try c.decodeIfPresent(String.self, forKey: .exe) ?? ""
        folder = try c.decodeIfPresent(String.self, forKey: .folder) ?? ""
        profile = try c.decodeIfPresent(String.self, forKey: .profile) ?? ""
        keepLog = try c.decodeIfPresent(Bool.self, forKey: .keepLog) ?? false
        allowOverMemoryLaunch = try c.decodeIfPresent(Bool.self, forKey: .allowOverMemoryLaunch) ?? false
        values = try c.decodeIfPresent([String: String].self, forKey: .values) ?? [:]
        extra = try c.decodeIfPresent([String: String].self, forKey: .extra) ?? [:]
    }

    /// Recommended minimum unified memory (GB) for built-in declarative profiles.
    static func recommendedMinRAMGB(forProfile id: String) -> Int? {
        switch id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "seriesx-1440p-rt", "seriesx-1440p-high-rt", "bench-seriesx-1440p-nofg":
            return 24
        case "seriesx-1440p-pro-rt", "seriesx-4k-rt", "seriesx-4k-pro-rt":
            return 32
        default:
            return nil
        }
    }

    // The switch could previously be saved as a custom Advanced override.
    mutating func migrateAspectRatio() {
        let key = "HAYT_METAL_ASPECT_16_9"
        if let old = extra.removeValue(forKey: key), values[key] == nil, old == "0" {
            values[key] = old
        }
    }

    static func validCustomKey(_ name: String) -> Bool {
        name.hasPrefix("HAYT_") && name.utf8.count > 5 && name.utf8.dropFirst(5).allSatisfy {
            (65...90).contains($0) || (48...57).contains($0) || $0 == 95
        }
    }

    var isSeriesXConsole: Bool {
        if values["HAYT_CONSOLE"] == "series-x" { return true }
        if values["HAYT_CONSOLE"] == "series-s" { return false }
        let p = selectedProfile.lowercased()
        return p.contains("seriesx") || p.contains("series-x")
    }

    func effectiveIsSeriesX(effective: EffectiveConfig?) -> Bool {
        if values["HAYT_CONSOLE"] == "series-x" { return true }
        if values["HAYT_CONSOLE"] == "series-s" { return false }
        if let resolved = effective?.env["HAYT_CONSOLE"]?.lowercased() {
            return resolved == "series-x"
        }
        return isSeriesXConsole
    }

    func supportsOutput(_ size: String, effective: EffectiveConfig? = nil) -> Bool {
        effectiveIsSeriesX(effective: effective) || !["2304x1440", "2560x1440", "3840x2160"].contains(size)
    }

    /// Plain-language label for the primary setup button on Play and System.
    static func setupActionTitle(
        activeTranslator: String,
        mastInstalled: Bool,
        mastExternalBridgesOK: Bool
    ) -> String {
        guard activeTranslator == "mast" else { return "Run ARM64 setup" }
        if !mastInstalled { return "Install Mast" }
        if !mastExternalBridgesOK { return "Upgrade Mast" }
        return "Finish setup"
    }

    var hardwareRays: Bool { values["RAYS"] == "1" }

    /// The Upscaler menu says what will run: on M3/M4 (Apple 9) FSR 4 Lite reduced grid is the default once installed;
    /// on M5 (Apple 10+) FSR 4 Lite is the default; on M1/M2 (Apple 7/8) or when FSR 4 is not installed, MetalFX temporal is the default.
    func upscalerDefault(fsrInstalled: Bool) -> String {
        guard fsrInstalled && Self.fsrDefaultOnChip else { return "MetalFX temporal (default)" }
        return Self.defaultFsrChoice == "fsr4-lite-rg" ? "FSR 4 Lite, reduced grid (default)" : upscaler.defaultLabel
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

    func runtimeLabel(_ value: String, _ label: String, arm64Installed: Bool, crossArch: Bool, mastInstalled: Bool = false, legacyLoader: Bool = false) -> String {
        switch value {
        case "arm64-crossarch":
            if arm64Installed && legacyLoader { return label + " (needs SDK 13+ loader)" }
            return (arm64Installed && crossArch) ? label + " (not recommended)" : label + " (not installed)"
        case "arm64-fex": return arm64Installed ? label + " (not recommended)" : label + " (not installed)"
        case "arm64-mast": return mastInstalled ? label : label + " (not installed)"
        default: return label
        }
    }

    func runtimeHint(arm64Installed: Bool, crossArch: Bool, mastInstalled: Bool = false, legacyLoader: Bool = false) -> String {
        if mastInstalled && arm64Installed {
            if legacyLoader {
                return "Mast Framework is ready and recommended (faster). Native ARM64 Wine 12 is installed with a macOS 12 SDK loader (FEX only; Apple CrossArch requires an SDK 13+ signed loader) and is not recommended for everyday play."
            }
            return "Mast Framework is ready and recommended (faster). Native ARM64 Wine 12 is also installed as an optional fallback (not recommended for everyday play)."
        }
        if mastInstalled {
            return "Mast Framework is ready and recommended. Native ARM64 Wine is optional and not recommended for most players."
        }
        if arm64Installed && legacyLoader {
            return "Native ARM64 Wine 12 is running with the auto-fetched macOS 12 SDK loader, which supports FEX-darwin only (Apple CrossArch requires an SDK 13+ signed loader). Mast Framework is faster and recommended."
        }
        if arm64Installed && crossArch {
            return "Native ARM64 Wine 12 is installed with Apple CrossArchitecture.framework and FEX-darwin (not recommended vs Mast). Install Mast Framework above for better performance."
        }
        if arm64Installed {
            return "Native ARM64 Wine 12 is installed with FEX-darwin (not recommended vs Mast). Install Mast Framework above for better performance."
        }
        return "Run ./setup.sh (or System → Setup) to install Mast Framework automatically."
    }

    /// Whether the GPU runs FSR 4 on the port's tensor kernels (Apple GPU family 10, M5). M1 to M4 run its slower
    /// simdgroup kernels: FSR 4 Lite is the default there too once installed, and the launcher says that it costs
    /// more GPU time. A variable so that the launcher test covers both cases on any Mac.
    static var fsrNative = MTLCreateSystemDefaultDevice().map { device in
        MTLGPUFamily(rawValue: 1010).map(device.supportsFamily) ?? false
    } ?? false

    /// Whether FSR 4 is the default upscaler once installed (Apple GPU family 9+, M3/M4/M5).
    /// M1/M2 (Apple 7/8) keep MetalFX temporal as default while leaving FSR 4 selectable.
    static var fsrDefaultOnChip = MTLCreateSystemDefaultDevice().map { device in
        MTLGPUFamily(rawValue: 1009).map(device.supportsFamily) ?? false
    } ?? false

    /// Default FSR 4 upscaler choice when `upscaler.id` is unset on Apple 9+.
    static var defaultFsrChoice: String {
        fsrNative ? "fsr4-lite" : "fsr4-lite-rg"
    }

    var isRectVertexEnabled: Bool {
        let raw = (values["HAYT_METAL_RECT_VERTEX"] ?? extra["HAYT_METAL_RECT_VERTEX"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setRectVertexTestEnabled(_ enabled: Bool) {
        values["HAYT_METAL_RECT_VERTEX"] = enabled ? "1" : nil
        extra.removeValue(forKey: "HAYT_METAL_RECT_VERTEX")
    }

    /// Incremental bounds-check elimination steps for M1/M2 (Apple 7–8) testers.
    enum BoundsTestStep: String, CaseIterable, Identifiable {
        case compute = "nobounds_compute"
        case all = "nobounds_all"

        var id: String { rawValue }

        var shortLabel: String {
            switch self {
            case .compute: "Compute only"
            case .all: "All stages"
            }
        }

        var runtimeValue: String {
            switch self {
            case .compute: "nobounds_compute"
            case .all: "0"
            }
        }

        var tag: String {
            switch self {
            case .compute: "bounds-gfx"
            case .all: "bounds-all"
            }
        }
    }

    var boundsTestStep: BoundsTestStep? {
        let raw = (values["HAYT_METAL_BOUNDS"] ?? extra["HAYT_METAL_BOUNDS"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch raw {
        case "nobounds_compute", "graphics": return .compute
        case "nobounds_all": return .all
        default: return nil
        }
    }

    var isNoBoundsComputeEnabled: Bool { boundsTestStep != nil }

    mutating func selectBoundsTestStep(_ step: BoundsTestStep?) {
        if let step {
            values["HAYT_METAL_BOUNDS"] = step.rawValue
            extra.removeValue(forKey: "HAYT_METAL_BOUNDS")
        } else {
            if let v = values["HAYT_METAL_BOUNDS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               v == "nobounds_compute" || v == "graphics" || v == "nobounds_all" {
                values.removeValue(forKey: "HAYT_METAL_BOUNDS")
            }
            if let v = extra["HAYT_METAL_BOUNDS"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               v == "nobounds_compute" || v == "graphics" || v == "nobounds_all" {
                extra.removeValue(forKey: "HAYT_METAL_BOUNDS")
            }
        }
    }

    mutating func setNoBoundsComputeTestEnabled(_ enabled: Bool) {
        selectBoundsTestStep(enabled ? .compute : nil)
    }

    /// Incremental `HAYT_NOFENCE` scope steps for Speed Boost Tests.
    enum NoFenceStep: String, CaseIterable, Identifiable {
        case fog = "1"
        case all = "all"

        var id: String { rawValue }

        var shortLabel: String {
            switch self {
            case .fog: "Fog (32)"
            case .all: "All compute"
            }
        }

        var tag: String {
            switch self {
            case .fog: "nofence"
            case .all: "nofence-all"
            }
        }
    }

    var noFenceStep: NoFenceStep? {
        let raw = (values["HAYT_NOFENCE"] ?? extra["HAYT_NOFENCE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch raw {
        case "", "0": return nil
        case "all": return .all
        default: return .fog
        }
    }

    var isNoFenceEnabled: Bool {
        let raw = (values["HAYT_NOFENCE"] ?? extra["HAYT_NOFENCE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return !raw.isEmpty && raw != "0"
    }

    mutating func selectNoFenceStep(_ step: NoFenceStep?) {
        values["HAYT_NOFENCE"] = step?.rawValue
        extra.removeValue(forKey: "HAYT_NOFENCE")
    }

    mutating func setNoFenceTestEnabled(_ enabled: Bool) {
        selectNoFenceStep(enabled ? .fog : nil)
    }

    /// Whether this Mac uses Apple GPU family 7 or 8 (M1/M2), which emulate mesh shaders
    /// and are the target hardware for opt-in compute mesh-pull testing.
    /// Mutable so launcher unit tests can exercise both Apple 7/8 and Apple 9+ paths.
    static var isApple7Or8 = MTLCreateSystemDefaultDevice().map { device in
        let hasApple7 = MTLGPUFamily(rawValue: 1007).map(device.supportsFamily) ?? false
        let hasApple9 = MTLGPUFamily(rawValue: 1009).map(device.supportsFamily) ?? false
        return hasApple7 && !hasApple9
    } ?? false

    /// Incremental compute mesh-pull test steps for M1/M2 (Apple 7–8) testers.
    enum MeshPullStep: String, CaseIterable, Identifiable {
        case full = "all"
        case lowRAM = "all-256"
        case safeFull = "all-safe"
        case depthOnly = "depth"

        var id: String { rawValue }

        var label: String {
            switch self {
            case .full: "Full (all + clip/linked + overlap)"
            case .lowRAM: "Full — 256 MiB ring (16 GB)"
            case .safeFull: "Safe full (plain mesh only)"
            case .depthOnly: "Depth & shadows only"
            }
        }

        var shortLabel: String {
            switch self {
            case .full: "Full"
            case .lowRAM: "256 MiB"
            case .safeFull: "Safe full"
            case .depthOnly: "Depth only"
            }
        }

        var runtimeMode: String {
            switch self {
            case .depthOnly: "depth"
            case .full, .lowRAM, .safeFull: "all"
            }
        }

        var more: String? {
            switch self {
            case .full, .lowRAM: "clip,linked"
            case .safeFull, .depthOnly: nil
            }
        }

        var ringMB: String? {
            switch self {
            case .lowRAM: "256"
            case .full, .safeFull, .depthOnly: nil
            }
        }

        var pullAhead: Bool {
            switch self {
            case .full: true
            case .lowRAM, .safeFull, .depthOnly: false
            }
        }

        var leanMode: String {
            switch self {
            case .full, .lowRAM, .depthOnly: "reads,f16"
            case .safeFull: "reads"
            }
        }

        var pullOnce: Bool {
            switch self {
            case .full, .lowRAM, .depthOnly: true
            case .safeFull: false
            }
        }
    }

    var meshPullStep: MeshPullStep? {
        let raw = (values["HAYT_METAL_MESH_PULL"] ?? extra["HAYT_METAL_MESH_PULL"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return MeshPullStep(rawValue: raw)
    }

    var meshPullMode: String? {
        if let step = meshPullStep { return step.runtimeMode }
        let raw = (values["HAYT_METAL_MESH_PULL"] ?? extra["HAYT_METAL_MESH_PULL"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1" ? "1" : nil
    }

    var isMeshPullEnabled: Bool { meshPullMode != nil }

    mutating func selectMeshPullStep(_ step: MeshPullStep) {
        values["HAYT_METAL_MESH_PULL"] = step.rawValue
        extra.removeValue(forKey: "HAYT_METAL_MESH_PULL")
    }

    mutating func setMeshPullTestEnabled(_ enabled: Bool, mode: String = "all") {
        values["HAYT_METAL_MESH_PULL"] = enabled ? mode : nil
        extra.removeValue(forKey: "HAYT_METAL_MESH_PULL")
    }

    /// Pure visibility predicate for the Play-tab M1/M2 compute mesh-pull invite banner.
    /// Strictly gated to Apple GPU families 7–8 (M1/M2) so Apple 9+ and already-configured
    /// or dismissed users are never spammed.
    static func shouldShowMeshPullInvite(
        gpuFamily: Int?,
        fallbackApple7Or8: Bool = Settings.isApple7Or8,
        needsSetup: Bool,
        running: Bool,
        settingUp: Bool,
        hasExe: Bool,
        meshPullEnabled: Bool,
        dismissed: Bool
    ) -> Bool {
        let onTargetFamily: Bool
        if let fam = gpuFamily, fam > 0 {
            onTargetFamily = fam >= 7 && fam <= 8
        } else {
            onTargetFamily = fallbackApple7Or8
        }
        return onTargetFamily && !needsSetup && !running && !settingUp && hasExe && !meshPullEnabled && !dismissed
    }

    /// User-overridden keys implicated by `EffectiveConfig.fallbacks` or `diagnostics`
    /// that can be cleared in one click to restore safe defaults.
    struct PreflightFixPlan: Equatable {
        let keys: [String]
        let shellKeys: [String]

        init(keys: [String], shellKeys: [String] = []) {
            self.keys = keys
            self.shellKeys = shellKeys
        }

        var allKeys: [String] { Array(Set(keys).union(shellKeys)).sorted() }
        var isEmpty: Bool { keys.isEmpty && shellKeys.isEmpty }
    }

    /// Computes which saved user overrides (`values` / `extra`) or inherited shell env vars
    /// triggered pre-flight fallbacks or warnings/conflicts. Purely host-forced fallbacks with
    /// no user override or shell var return an empty plan.
    func preflightFixPlan(
        for config: EffectiveConfig,
        processEnv: [String: String] = ProcessInfo.processInfo.environment
    ) -> PreflightFixPlan {
        var found = Set<String>()
        var foundShell = Set<String>()
        func addIfOverridden(_ key: String) {
            if values[key] != nil || extra[key] != nil {
                found.insert(key)
            } else if processEnv[key] != nil {
                foundShell.insert(key)
            }
        }
        func inspectImplicatedKey(_ key: String) {
            addIfOverridden(key)
            if key == "HAYT_UPSCALER" || key == "HAYT_FSR4" {
                if let choice = values[upscaler.id], choice.hasPrefix("fsr4-") {
                    found.insert(upscaler.id)
                }
                addIfOverridden("HAYT_FSR4_MODE")
            } else if key == "HAYT_RAYS" {
                addIfOverridden("RAYS")
            }
        }
        for fb in config.fallbacks {
            inspectImplicatedKey(fb.key)
        }
        for diag in config.diagnostics {
            if diag.key == "HAYT_FPS_CAP" && diag.message.contains("HAYT_FRAME_RATE") {
                addIfOverridden("HAYT_FRAME_RATE")
                continue
            }
            inspectImplicatedKey(diag.key)
        }
        return PreflightFixPlan(keys: found.sorted(), shellKeys: foundShell.sorted())
    }

    /// Clears saved user overrides identified by `preflightFixPlan(for:)`, returning the number of keys removed.
    @discardableResult
    mutating func applyPreflightFix(for config: EffectiveConfig) -> Int {
        let plan = preflightFixPlan(for: config)
        var cleared = 0
        for key in plan.keys {
            let removedVal = values.removeValue(forKey: key) != nil
            let removedExtra = extra.removeValue(forKey: key) != nil
            if removedVal || removedExtra { cleared += 1 }
        }
        return cleared
    }

    var isRtLaneEnabled: Bool {
        let raw = (values["HAYT_MTL4_RT_LANE"] ?? extra["HAYT_MTL4_RT_LANE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return !raw.isEmpty && raw != "0"
    }

    mutating func setRtLaneTestEnabled(_ enabled: Bool) {
        values["HAYT_MTL4_RT_LANE"] = enabled ? "1" : nil
        extra.removeValue(forKey: "HAYT_MTL4_RT_LANE")
    }

    var isNativeF16ValuEnabled: Bool {
        let f16 = (values["HAYT_NATIVE_F16"] ?? extra["HAYT_NATIVE_F16"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let valu = (values["HAYT_AGX_FAST_VALU"] ?? extra["HAYT_AGX_FAST_VALU"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return f16 == "1" || valu == "1"
    }

    mutating func setNativeF16ValuTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_NATIVE_F16"] = "1"
            values["HAYT_AGX_FAST_VALU"] = "1"
            extra.removeValue(forKey: "HAYT_NATIVE_F16")
            extra.removeValue(forKey: "HAYT_AGX_FAST_VALU")
        } else {
            if values["HAYT_NATIVE_F16"] == "1" { values.removeValue(forKey: "HAYT_NATIVE_F16") }
            if values["HAYT_AGX_FAST_VALU"] == "1" { values.removeValue(forKey: "HAYT_AGX_FAST_VALU") }
            if extra["HAYT_NATIVE_F16"] == "1" { extra.removeValue(forKey: "HAYT_NATIVE_F16") }
            if extra["HAYT_AGX_FAST_VALU"] == "1" { extra.removeValue(forKey: "HAYT_AGX_FAST_VALU") }
        }
    }

    var isDirectIndirectComputeEnabled: Bool {
        let raw = (values["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] ?? extra["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return !raw.isEmpty && raw != "0"
    }

    mutating func setDirectIndirectComputeTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] = "3"
            extra.removeValue(forKey: "HAYT_METAL_DIRECT_INDIRECT_COMPUTE")
        } else {
            if let v = values["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"], v != "0" { values.removeValue(forKey: "HAYT_METAL_DIRECT_INDIRECT_COMPUTE") }
            if let v = extra["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"], v != "0" { extra.removeValue(forKey: "HAYT_METAL_DIRECT_INDIRECT_COMPUTE") }
        }
    }

    var isClampBarrierEnabled: Bool {
        let raw = (values["HAYT_MTL4_CLAMP_BARRIER"] ?? extra["HAYT_MTL4_CLAMP_BARRIER"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setClampBarrierTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_MTL4_CLAMP_BARRIER"] = "1"
            extra.removeValue(forKey: "HAYT_MTL4_CLAMP_BARRIER")
        } else {
            if values["HAYT_MTL4_CLAMP_BARRIER"] == "1" { values.removeValue(forKey: "HAYT_MTL4_CLAMP_BARRIER") }
            if extra["HAYT_MTL4_CLAMP_BARRIER"] == "1" { extra.removeValue(forKey: "HAYT_MTL4_CLAMP_BARRIER") }
        }
    }

    var isNativeLodBiasEnabled: Bool {
        let raw = (values["HAYT_METAL_NATIVE_LOD_BIAS"] ?? extra["HAYT_METAL_NATIVE_LOD_BIAS"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setNativeLodBiasTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_METAL_NATIVE_LOD_BIAS"] = "1"
            extra.removeValue(forKey: "HAYT_METAL_NATIVE_LOD_BIAS")
        } else {
            if values["HAYT_METAL_NATIVE_LOD_BIAS"] == "1" { values.removeValue(forKey: "HAYT_METAL_NATIVE_LOD_BIAS") }
            if extra["HAYT_METAL_NATIVE_LOD_BIAS"] == "1" { extra.removeValue(forKey: "HAYT_METAL_NATIVE_LOD_BIAS") }
        }
    }

    var isDirectTexturesEnabled: Bool {
        let raw = (values["HAYT_DIRECT_TEXTURES"] ?? extra["HAYT_DIRECT_TEXTURES"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setDirectTexturesTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_DIRECT_TEXTURES"] = "1"
            extra.removeValue(forKey: "HAYT_DIRECT_TEXTURES")
        } else {
            if values["HAYT_DIRECT_TEXTURES"] == "1" { values.removeValue(forKey: "HAYT_DIRECT_TEXTURES") }
            if extra["HAYT_DIRECT_TEXTURES"] == "1" { extra.removeValue(forKey: "HAYT_DIRECT_TEXTURES") }
        }
    }

    var isTargetEvictAnyEnabled: Bool {
        let raw = (values["HAYT_METAL_TARGET_EVICT_ANY"] ?? extra["HAYT_METAL_TARGET_EVICT_ANY"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setTargetEvictAnyTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_METAL_TARGET_EVICT_ANY"] = "1"
            extra.removeValue(forKey: "HAYT_METAL_TARGET_EVICT_ANY")
        } else {
            if values["HAYT_METAL_TARGET_EVICT_ANY"] == "1" { values.removeValue(forKey: "HAYT_METAL_TARGET_EVICT_ANY") }
            if extra["HAYT_METAL_TARGET_EVICT_ANY"] == "1" { extra.removeValue(forKey: "HAYT_METAL_TARGET_EVICT_ANY") }
        }
    }

    var isFirstLevelEnabled: Bool {
        let raw = (values["HAYT_FIRST_LEVEL"] ?? extra["HAYT_FIRST_LEVEL"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    mutating func setFirstLevelTestEnabled(_ enabled: Bool) {
        values["HAYT_FIRST_LEVEL"] = enabled ? "1" : nil
        extra.removeValue(forKey: "HAYT_FIRST_LEVEL")
    }

    var isFgAutoEnabled: Bool {
        let raw = (values["HAYT_FG_MULTIPLIER"] ?? extra["HAYT_FG_MULTIPLIER"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw == "auto"
    }

    mutating func setFgAutoTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_FG_MULTIPLIER"] = "auto"
            extra.removeValue(forKey: "HAYT_FG_MULTIPLIER")
            // Mutually exclusive with low-latency frame extrapolation (which forces 2× GPU).
            setFgExtrapTestEnabled(false)
        } else {
            if values["HAYT_FG_MULTIPLIER"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "auto" {
                values.removeValue(forKey: "HAYT_FG_MULTIPLIER")
            }
            if extra["HAYT_FG_MULTIPLIER"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "auto" {
                extra.removeValue(forKey: "HAYT_FG_MULTIPLIER")
            }
        }
    }

    var isFgExtrapEnabled: Bool {
        let raw = (values["HAYT_FG_EXTRAPOLATE"] ?? extra["HAYT_FG_EXTRAPOLATE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "on", "true", "yes"].contains(raw)
    }

    mutating func setFgExtrapTestEnabled(_ enabled: Bool) {
        if enabled {
            values["HAYT_FG_EXTRAPOLATE"] = "1"
            extra.removeValue(forKey: "HAYT_FG_EXTRAPOLATE")
            // Mutually exclusive with adaptive display-Hz FG multiplier.
            setFgAutoTestEnabled(false)
        } else {
            values.removeValue(forKey: "HAYT_FG_EXTRAPOLATE")
            extra.removeValue(forKey: "HAYT_FG_EXTRAPOLATE")
        }
    }

    var isFsr4LiteRgEnabled: Bool {
        if values[upscaler.id] == "fsr4-lite-rg" {
            return true
        }
        let fsrRaw = (extra["HAYT_FSR4"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let modeRaw = (extra["HAYT_FSR4_MODE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return (fsrRaw == "1" || fsrRaw == "412") && modeRaw == "lite-rg"
    }

    mutating func setFsr4LiteRgTestEnabled(_ enabled: Bool) {
        if enabled {
            values[upscaler.id] = "fsr4-lite-rg"
            extra.removeValue(forKey: "HAYT_FSR4")
            extra.removeValue(forKey: "HAYT_FSR4_MODE")
        } else {
            if values[upscaler.id] == "fsr4-lite-rg" {
                values.removeValue(forKey: upscaler.id)
            }
            let modeRaw = (extra["HAYT_FSR4_MODE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if modeRaw == "lite-rg" {
                extra.removeValue(forKey: "HAYT_FSR4_MODE")
                extra.removeValue(forKey: "HAYT_FSR4")
            }
        }
    }

    var isM1M2RaysEnabled: Bool {
        let raysRaw = (values["RAYS"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let m3Raw = (values["HAYT_MTL4_RT_M3"] ?? extra["HAYT_MTL4_RT_M3"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return ["1", "hw", "hybrid"].contains(raysRaw) && (m3Raw == "2" || m3Raw == "1")
    }

    mutating func setM1M2RaysTestEnabled(_ enabled: Bool) {
        if enabled {
            values["RAYS"] = "1"
            values["HAYT_MTL4_RT_M3"] = "2"
            extra.removeValue(forKey: "HAYT_MTL4_RT_M3")
        } else {
            values.removeValue(forKey: "HAYT_MTL4_RT_M3")
            extra.removeValue(forKey: "HAYT_MTL4_RT_M3")
            if values["RAYS"] == "1" {
                values.removeValue(forKey: "RAYS")
            }
        }
    }

    func effectiveRaysEnabled(effective: EffectiveConfig?) -> Bool {
        let raw = (values["RAYS"] ?? effective?.env["HAYT_RAYS"] ?? "0")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "hw", "hybrid", "compute"].contains(raw)
    }

    func isExperimentActive(_ id: ExperimentID) -> Bool {
        switch id {
        case .meshPull: isMeshPullEnabled
        case .rectVertex: isRectVertexEnabled
        case .noBoundsCompute: isNoBoundsComputeEnabled
        case .nativeF16Valu: isNativeF16ValuEnabled
        case .directIndirectCompute: isDirectIndirectComputeEnabled
        case .clampBarrier: isClampBarrierEnabled
        case .nativeLodBias: isNativeLodBiasEnabled
        case .noFence: isNoFenceEnabled
        case .rtLane: isRtLaneEnabled
        case .m1m2Rays: isM1M2RaysEnabled
        case .fgAuto: isFgAutoEnabled
        case .fgExtrap: isFgExtrapEnabled
        case .fsr4LiteRg: isFsr4LiteRgEnabled
        case .directTextures: isDirectTexturesEnabled
        case .targetEvictAny: isTargetEvictAnyEnabled
        case .firstLevel: isFirstLevelEnabled
        }
    }

    func activeExperiments(from list: [ExperimentID] = ExperimentID.allCases) -> [ExperimentID] {
        list.filter { isExperimentActive($0) }
    }

    var anyExperimentActive: Bool {
        ExperimentID.allCases.contains { isExperimentActive($0) }
    }

    var activeExperimentTags: [String] {
        var tags: [String] = []
        if isMeshPullEnabled {
            let stepTag: String = switch meshPullStep {
            case .full: "mesh-pull full"
            case .lowRAM: "mesh-pull full-256m"
            case .safeFull: "mesh-pull safe-full"
            case .depthOnly: "mesh-pull depth"
            case nil: "mesh-pull \(meshPullMode ?? "on")"
            }
            tags.append(stepTag)
        }
        if isRectVertexEnabled { tags.append("rect-vertex") }
        if let boundsStep = boundsTestStep { tags.append(boundsStep.tag) }
        if isNativeF16ValuEnabled { tags.append("native-f16") }
        if isDirectIndirectComputeEnabled { tags.append("direct-indirect") }
        if isClampBarrierEnabled { tags.append("clamp-barrier") }
        if isNativeLodBiasEnabled { tags.append("native-lod-bias") }
        if let nfStep = noFenceStep { tags.append(nfStep.tag) }
        if isRtLaneEnabled { tags.append("rt-lane") }
        if isM1M2RaysEnabled { tags.append("m1-m2-rays") }
        if isFgAutoEnabled { tags.append("fg-auto") }
        if isFgExtrapEnabled { tags.append("fg-extrap") }
        if isFsr4LiteRgEnabled { tags.append("fsr4-lite-rg") }
        if isDirectTexturesEnabled { tags.append("direct-textures") }
        if isTargetEvictAnyEnabled { tags.append("target-evict-any") }
        if isFirstLevelEnabled { tags.append("first-level") }
        return tags
    }

    mutating func setExperiment(_ id: ExperimentID, enabled: Bool) {
        switch id {
        case .meshPull: setMeshPullTestEnabled(enabled)
        case .rectVertex: setRectVertexTestEnabled(enabled)
        case .noBoundsCompute: setNoBoundsComputeTestEnabled(enabled)
        case .nativeF16Valu: setNativeF16ValuTestEnabled(enabled)
        case .directIndirectCompute: setDirectIndirectComputeTestEnabled(enabled)
        case .clampBarrier: setClampBarrierTestEnabled(enabled)
        case .nativeLodBias: setNativeLodBiasTestEnabled(enabled)
        case .noFence: setNoFenceTestEnabled(enabled)
        case .rtLane: setRtLaneTestEnabled(enabled)
        case .m1m2Rays: setM1M2RaysTestEnabled(enabled)
        case .fgAuto: setFgAutoTestEnabled(enabled)
        case .fgExtrap: setFgExtrapTestEnabled(enabled)
        case .fsr4LiteRg: setFsr4LiteRgTestEnabled(enabled)
        case .directTextures: setDirectTexturesTestEnabled(enabled)
        case .targetEvictAny: setTargetEvictAnyTestEnabled(enabled)
        case .firstLevel: setFirstLevelTestEnabled(enabled)
        }
    }

    mutating func enableRecommendedExperiments(from eligible: [ExperimentID], ramGB: Int) {
        for exp in eligible {
            switch exp {
            case .meshPull:
                selectMeshPullStep((ramGB > 0 && ramGB <= 18) ? .lowRAM : .full)
            case .rectVertex, .noBoundsCompute, .nativeF16Valu, .directIndirectCompute,
                 .clampBarrier, .nativeLodBias, .noFence, .rtLane,
                 .directTextures, .targetEvictAny:
                setExperiment(exp, enabled: true)
            case .firstLevel, .fgAuto, .fgExtrap, .fsr4LiteRg, .m1m2Rays:
                break
            }
        }
    }

    mutating func disableAllExperiments() {
        for exp in ExperimentID.allCases {
            setExperiment(exp, enabled: false)
        }
        for key in ["HAYT_METAL_NULL_GUARD", "HAYT_METAL_MESH_PULL_MORE", "HAYT_METAL_PULL_LEAN", "HAYT_METAL_PULL_ONCE", "HAYT_METAL_PULL_ONE_ENC", "HAYT_METAL_MESH_PULL_AHEAD", "HAYT_METAL_MESH_PULL_MB"] {
            values.removeValue(forKey: key)
            extra.removeValue(forKey: key)
        }
    }

    /// The Upscaler choices listed: omit whichever option is already shown as the default entry.
    var upscalerChoices: [(String, String)] {
        Self.fsrDefaultOnChip
            ? upscaler.choices.filter { $0.0 != Self.defaultFsrChoice }
            : upscaler.choices.filter { $0.0 != "temporal" }
    }

    /// The FSR 4 model asked for (a `HAYT_FSR4_MODE`), or nil for another upscaler.
    /// Unset defaults to `Self.defaultFsrChoice` on Apple 9+ (M3/M4/M5) and MetalFX temporal on Apple 7/8 (M1/M2).
    var fsrMode: String? {
        let choice = values[upscaler.id] ?? (Self.fsrDefaultOnChip ? Self.defaultFsrChoice : "temporal")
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

    func isRedstoneActive(redstoneInstalled: Bool) -> Bool {
        values["HAYT_METALFX_FG"] == "redstone"
            || (values["HAYT_METALFX_FG"] == nil && redstoneInstalled && Self.redstoneDefaultOnChip)
    }

    var fpsCapUncapped: Bool {
        values["HAYT_FPS_CAP"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "uncapped"
    }

    var fpsCapValue: Int? {
        guard let raw = values["HAYT_FPS_CAP"]?.trimmingCharacters(in: .whitespacesAndNewlines),
              let v = Int(raw), (10...240).contains(v) else { return nil }
        return v
    }

    var fgPausedByFpsCap: Bool {
        guard let cap = fpsCapValue else { return false }
        return cap < 60
    }

    func activeOptions(redstoneInstalled: Bool) -> [Option] {
        var opts = active
        if fgPausedByFpsCap {
            opts.removeAll { $0.id == "HAYT_METALFX_FG_CLEAN" || $0.id == "HAYT_FG_MULTIPLIER" || $0.id == "HAYT_REDSTONE_NEURAL" || $0.id == "HAYT_FG_EXTRAPOLATE" }
        } else if isRedstoneActive(redstoneInstalled: redstoneInstalled) {
            opts.removeAll { $0.id == "HAYT_METALFX_FG_CLEAN" }
        } else {
            opts.removeAll { $0.id == "HAYT_FG_MULTIPLIER" || $0.id == "HAYT_REDSTONE_NEURAL" || $0.id == "HAYT_FG_EXTRAPOLATE" }
        }
        return opts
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
            options.removeAll {
                $0.id.hasPrefix("HAYT_METALFX_FG")
                    || $0.id == "HAYT_FG_MULTIPLIER"
                    || $0.id == "HAYT_REDSTONE_NEURAL"
                    || $0.id == "HAYT_FG_EXTRAPOLATE"
            }
        }
        if fgPausedByFpsCap {
            options.removeAll {
                $0.id == "HAYT_METALFX_FG_CLEAN"
                    || $0.id == "HAYT_FG_MULTIPLIER"
                    || $0.id == "HAYT_REDSTONE_NEURAL"
                    || $0.id == "HAYT_FG_EXTRAPOLATE"
            }
        }
        if values["HAYT_METALFX_FG"] == "0" || values["HAYT_METALFX_FG"] == "redstone" {
            options.removeAll { $0.id == "HAYT_METALFX_FG_CLEAN" }
        }
        if values["HAYT_METALFX_FG"] == "0" || values["HAYT_METALFX_FG"] == "1" {
            options.removeAll { $0.id == "HAYT_FG_MULTIPLIER" || $0.id == "HAYT_REDSTONE_NEURAL" || $0.id == "HAYT_FG_EXTRAPOLATE" }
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
        if isRectVertexEnabled {
            result["HAYT_METAL_RECT_VERTEX"] = "1"
        } else {
            result.removeValue(forKey: "HAYT_METAL_RECT_VERTEX")
        }
        if let boundsStep = boundsTestStep {
            result["HAYT_METAL_BOUNDS"] = boundsStep.runtimeValue
            if result["HAYT_METAL_NULL_GUARD"] == nil {
                result["HAYT_METAL_NULL_GUARD"] = "1"
            }
        }
        if isNativeF16ValuEnabled {
            if values["HAYT_NATIVE_F16"] == "1" || extra["HAYT_NATIVE_F16"] == "1" {
                result["HAYT_NATIVE_F16"] = "1"
            }
            if values["HAYT_AGX_FAST_VALU"] == "1" || extra["HAYT_AGX_FAST_VALU"] == "1" {
                result["HAYT_AGX_FAST_VALU"] = "1"
            }
        }
        if isDirectIndirectComputeEnabled {
            result["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] = values["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] ?? extra["HAYT_METAL_DIRECT_INDIRECT_COMPUTE"] ?? "3"
        }
        if isClampBarrierEnabled {
            result["HAYT_MTL4_CLAMP_BARRIER"] = "1"
        }
        if isNativeLodBiasEnabled {
            result["HAYT_METAL_NATIVE_LOD_BIAS"] = "1"
        }
        if isDirectTexturesEnabled {
            result["HAYT_DIRECT_TEXTURES"] = "1"
        }
        if isTargetEvictAnyEnabled {
            result["HAYT_METAL_TARGET_EVICT_ANY"] = "1"
        }
        if !isNoFenceEnabled {
            result.removeValue(forKey: "HAYT_NOFENCE")
        }
        if let mode = meshPullMode {
            let step = meshPullStep
            result["HAYT_METAL_MESH_PULL"] = mode
            if let more = step?.more, (result["HAYT_METAL_MESH_PULL_MORE"] ?? "").isEmpty {
                result["HAYT_METAL_MESH_PULL_MORE"] = more
            }
            if (result["HAYT_METAL_PULL_LEAN"] ?? "").isEmpty {
                result["HAYT_METAL_PULL_LEAN"] = step?.leanMode ?? "reads,f16"
            }
            if step?.pullOnce == true, (result["HAYT_METAL_PULL_ONCE"] ?? "").isEmpty {
                result["HAYT_METAL_PULL_ONCE"] = "1"
            }
            if (result["HAYT_METAL_PULL_ONE_ENC"] ?? "").isEmpty {
                result["HAYT_METAL_PULL_ONE_ENC"] = "1"
            }
            if step?.pullAhead == true, (result["HAYT_METAL_MESH_PULL_AHEAD"] ?? "").isEmpty {
                result["HAYT_METAL_MESH_PULL_AHEAD"] = "1"
            }
            if let mb = step?.ringMB, (result["HAYT_METAL_MESH_PULL_MB"] ?? "").isEmpty {
                result["HAYT_METAL_MESH_PULL_MB"] = mb
            }
        } else {
            result.removeValue(forKey: "HAYT_METAL_MESH_PULL")
        }
        if isM1M2RaysEnabled {
            result["HAYT_MTL4_RT_M3"] = values["HAYT_MTL4_RT_M3"] ?? extra["HAYT_MTL4_RT_M3"] ?? "2"
        }
        if !isRtLaneEnabled {
            result.removeValue(forKey: "HAYT_MTL4_RT_LANE")
        }
        if !isFirstLevelEnabled {
            result.removeValue(forKey: "HAYT_FIRST_LEVEL")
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

    var prewarmDisabled: Bool {
        let raw = (values["HAYT_PREWARM"] ?? extra["HAYT_PREWARM"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["0", "off", "false", "no", "skip"].contains(raw)
    }

    func autoPrewarmProcess(root: URL, backgroundJobs: Int?) -> Process {
        prewarmProcess(root: root, mode: "auto", backgroundJobs: backgroundJobs)
    }

    func prewarmProcess(root: URL, mode: String, backgroundJobs: Int? = nil) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = RunConfigBridge.cliBinary(root: root) ?? root.appendingPathComponent("target/release/hayt")
        let translator = effectiveTranslator(root: root)
        var args = ["prewarm", "--profile", selectedProfile, "--mode", mode]
        if let jobs = backgroundJobs, jobs > 0 {
            args += ["--jobs", String(jobs)]
        }
        args += ["--runtime", translator, exe]
        p.arguments = args
        var base = Self.baseEnvironment
        for key in ignoredOverrides { base.removeValue(forKey: key) }
        let launchEnv = launchEnvironment(fsrInstalled: Self.fsrInstalled(root: root))
        var launch = base.merging(launchEnv) { _, new in new }
        launch["HAYT_PREWARM"] = mode
        launch["HAYT_PREWARM_WINDOW"] = "0"
        launch["HAYT_ARM64_TRANSLATOR"] = translator
        launch["HAYT_REPO_ROOT"] = root.path
        p.environment = launch
        return p
    }

    /// Build `hayt` CLI arguments for a temporary troubleshooting test launch without
    /// modifying the user's saved launcher settings.
    func troubleshootCLIArguments(for options: TroubleshootLaunchOptions) -> [String] {
        let profile = (options.profileOverride?.isEmpty == false) ? options.profileOverride! : selectedProfile
        var args = ["run", "--profile", profile]
        if let runtime = options.runtimeOverride, !runtime.isEmpty {
            args += ["--runtime", runtime]
        }
        if options.safeMode == "fast" {
            args.append("--safe")
        } else if options.safeMode == "full" {
            args += ["--safe-full", "--yes"]
        }
        if options.resetCacheConfirmed {
            args += ["--reset-cache", "--yes"]
        }
        if options.noWorkarounds {
            args.append("--no-workarounds")
        }
        if options.armSnap {
            args.append("--snap")
        }
        for (k, v) in options.extraOverrides.sorted(by: { $0.key < $1.key }) where !k.isEmpty {
            args += ["--set", "\(k)=\(v)"]
        }
        args.append(exe)
        return args
    }

    func process(
        root: URL,
        prepareRecent: Bool = false,
        prewarmMode: String? = nil,
        benchmarkMode: Bool = false,
        troubleshoot: TroubleshootLaunchOptions? = nil,
        bypassExperiments: Bool = false
    ) -> Process {
        var effective = self
        if bypassExperiments && prewarmMode == nil && !prepareRecent && troubleshoot == nil {
            effective.disableAllExperiments()
        }
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = RunConfigBridge.cliBinary(root: root) ?? root.appendingPathComponent("target/release/hayt")
        if let mode = prewarmMode {
            p.arguments = ["prewarm", "--profile", selectedProfile, "--mode", mode, exe]
        } else if prepareRecent {
            p.arguments = ["prewarm", "--profile", selectedProfile, "--mode", "recent", exe]
        } else if let ts = troubleshoot {
            p.arguments = troubleshootCLIArguments(for: ts)
        } else {
            p.arguments = Array(effective.arguments.dropFirst())
        }
        var base = Self.baseEnvironment
        for key in ignoredOverrides { base.removeValue(forKey: key) }
        let launchEnv = effective.launchEnvironment(fsrInstalled: Self.fsrInstalled(root: root))
        var launch = base.merging(launchEnv) { _, new in new }
        if benchmarkMode && prewarmMode == nil && !prepareRecent {
            launch["HAYT_METALFX_FG"] = "0"
            launch["HAYT_FPS_CAP"] = "0"
            launch["HAYT_METAL_STATS"] = "1"
            launch["HAYT_METAL_HITCH_MS"] = "100"
            let curRate = (launch["HAYT_FRAME_RATE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if curRate.isEmpty || curRate == "0" {
                launch["HAYT_FRAME_RATE"] = "120"
            }
        }
        if let ts = troubleshoot, prewarmMode == nil && !prepareRecent {
            if let prof = ts.profileOverride, !prof.isEmpty {
                for key in Self.presetControlledKeys {
                    launch.removeValue(forKey: key)
                }
                for key in ["HAYT_RAYS", "RAYS", "HAYT_CONSOLE", "HAYT_OUTPUT", "HAYT_PRO", "HAYT_FULL_REFLECTIONS"] {
                    launch.removeValue(forKey: key)
                }
            }
            for (k, v) in ts.extraOverrides where !k.isEmpty {
                launch[k] = v
            }
            if let runtime = ts.runtimeOverride, !runtime.isEmpty {
                launch["HAYT_ARM64_TRANSLATOR"] = runtime
            } else {
                launch["HAYT_ARM64_TRANSLATOR"] = effectiveTranslator(root: root)
            }
        } else {
            launch["HAYT_ARM64_TRANSLATOR"] = effectiveTranslator(root: root)
        }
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

    /// Whether the optional ARM64 FSR 4 v5.3 upscaler is installed: its v5.3 runtime folder and a built Wine or Mast bridge.
    /// Does not return false solely because `bridge/metal/*.h` was updated by a git pull — `hayt run` rebuilds stale bridges automatically.
    static func fsrInstalled(root: URL, runtime: URL? = nil) -> Bool {
        let fm = FileManager.default
        let runtime = runtime ?? fsrRuntime(root: root)
        let dir = "target/metal-arm64-fsr4"
        guard fsrIsV53(runtime) else { return false }
        let hasWineBridge = fm.fileExists(atPath: root.appendingPathComponent("\(dir)/aarch64-windows/hayt_metal.dll").path)
            && fm.fileExists(atPath: root.appendingPathComponent("\(dir)/aarch64-unix/hayt_metal.so").path)
        let hasMastBridge = fm.fileExists(atPath: root.appendingPathComponent("\(dir)/mast-bridges/hayt-metal/libhayt_metal_mast.dylib").path)
            && fm.fileExists(atPath: root.appendingPathComponent("\(dir)/mast-bridges/hayt-metal/bridge.conf").path)
        return hasWineBridge || hasMastBridge
    }

    /// True when the installed FSR 4 bridge binary is older than its local bridge sources and will rebuild automatically on next launch.
    static func fsrBridgeNeedsRebuild(root: URL, runtime: URL? = nil) -> Bool {
        guard fsrInstalled(root: root, runtime: runtime) else { return false }
        let fm = FileManager.default
        let dir = "target/metal-arm64-fsr4"
        func modified(_ url: URL) -> Date? { (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date }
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
            if let changed = modified(root.appendingPathComponent(source)), changed > built { return true }
        }
        for sourceDir in [root.appendingPathComponent("bridge/metal"),
                          root.appendingPathComponent("tools/metal/frame-replay")] {
            let isBridge = sourceDir.lastPathComponent == "metal"
            for file in (try? fm.contentsOfDirectory(atPath: sourceDir.path)) ?? [] {
                let input = isBridge
                    ? file.hasSuffix(".h") || (file.hasPrefix("dualsense") && file.hasSuffix(".m"))
                    : file.hasSuffix("capture.h")
                if input, let changed = modified(sourceDir.appendingPathComponent(file)), changed > built { return true }
            }
        }
        return false
    }

    /// True when v5.3 is not ready yet, but an older FSR 4 runtime (v4.7 or earlier) is present and must be updated.
    static func fsrNeedsUpdate(root: URL, runtime: URL? = nil, legacyDirs: [URL]? = nil) -> Bool {
        let resolvedRuntime = runtime ?? fsrRuntime(root: root)
        guard !fsrIsV53(resolvedRuntime), !fsrInstalled(root: root, runtime: resolvedRuntime) else { return false }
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

    /// Whether the current Graphics → Upscaler choice uses FSR 4 (including the launcher's default on Apple 9+).
    var wantsFSR4: Bool {
        guard let choice = values[upscaler.id] else { return Self.fsrDefaultOnChip }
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

    /// The optional AMD Redstone ML frame generation install (System page): downloads AMD's FidelityFX SDK 2.4.0 DLL,
    /// converts locally into ~/Library/Application Support/Hayt/redstone, runs a GPU smoke test, and deletes the DLL.
    static func redstoneProcess(root: URL) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [root.appendingPathComponent("bridge/redstone/install.sh").path]
        p.environment = baseEnvironment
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
        env["NONINTERACTIVE"] = "1"
        p.environment = env
        return p
    }

    /// Fast stock Mast.app upgrade (`--upgrade-mast-only`): upgrades `/Applications/Mast.app` (or `~/Applications/Mast.app`)
    /// to `recommendedMastVersion+` without requiring Homebrew, Rust, Xcode, or bridge rebuilds.
    static func mastUpgradeProcess(root: URL) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = [root.appendingPathComponent("tools/macos/install-mast.sh").path, "--upgrade-mast-only"]
        var env = baseEnvironment
        env["HAYT_SKIP_LAUNCHER_BUILD"] = "1"
        env["NONINTERACTIVE"] = "1"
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

    static let savedRootFile = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent("Library/Application Support/Hayt/root-path.txt")

    /// True when `dir` is a valid Hayt project/release root (`.hayt-root` + `setup.sh`).
    static func isValidRoot(_ dir: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: dir.appendingPathComponent(".hayt-root").path)
            && fm.fileExists(atPath: dir.appendingPathComponent("setup.sh").path)
    }

    private static func isTemporaryOrWorktree(_ dir: URL) -> Bool {
        let p = dir.path
        if p.hasPrefix("/tmp/") || p.hasPrefix("/private/tmp/") || p.hasPrefix("/var/folders/") || p.contains("/target/package.") {
            return true
        }
        var isDir: ObjCBool = false
        let gitPath = dir.appendingPathComponent(".git").path
        // Linked git worktrees store `.git` as a regular file, not a directory.
        return FileManager.default.fileExists(atPath: gitPath, isDirectory: &isDir) && !isDir.boolValue
    }

    /// Saves `dir` to `root-path.txt` so a manually moved `/Applications/Hayt.app` can locate its Hayt folder.
    @discardableResult
    static func saveRootPath(_ dir: URL, to file: URL = savedRootFile) -> Bool {
        let resolved = dir.resolvingSymlinksInPath()
        guard isValidRoot(resolved) else { return false }
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try (resolved.path + "\n").write(to: file, atomically: true, encoding: .utf8)
            return true
        } catch {
            return false
        }
    }

    /// Resolves the Hayt workspace/release folder for `Hayt.app`:
    /// 1. Preserves `/AppTranslocation/` so quarantine instructions still display.
    /// 2. Follows symlinks on `bundleURL` (supporting `/Applications/Hayt.app -> <root>/Hayt.app`).
    /// 3. Falls back to `HAYT_REPO_ROOT` or `~/Library/Application Support/Hayt/root-path.txt`
    ///    when the user dragged a copy of `Hayt.app` directly into `/Applications`.
    static func resolveRoot(
        bundleURL: URL = Bundle.main.bundleURL,
        savedRootFile: URL = savedRootFile,
        persist: Bool = true
    ) -> URL {
        if bundleURL.path.contains("/AppTranslocation/") {
            return bundleURL.deletingLastPathComponent()
        }
        let resolvedParent = bundleURL.resolvingSymlinksInPath().deletingLastPathComponent()
        if isValidRoot(resolvedParent) {
            if persist && !isTemporaryOrWorktree(resolvedParent) {
                _ = saveRootPath(resolvedParent, to: savedRootFile)
            }
            return resolvedParent
        }
        if persist,
           let envRoot = ProcessInfo.processInfo.environment["HAYT_REPO_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envRoot.isEmpty {
            let candidate = URL(fileURLWithPath: envRoot).resolvingSymlinksInPath()
            if isValidRoot(candidate) { return candidate }
        }
        if let saved = (try? String(contentsOf: savedRootFile, encoding: .utf8))?
            .split(whereSeparator: \.isNewline).first
            .map({ String($0).trimmingCharacters(in: .whitespacesAndNewlines) }),
           saved.hasPrefix("/") {
            let candidate = URL(fileURLWithPath: saved).resolvingSymlinksInPath()
            if isValidRoot(candidate) { return candidate }
        }
        return resolvedParent
    }

    static let defaultApplicationsDirs: [URL] = [
        URL(fileURLWithPath: "/Applications"),
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Applications"),
    ]

    /// True when `/Applications/Hayt.app` or `~/Applications/Hayt.app` already links to `root/Hayt.app`
    /// or holds a standalone Hayt bundle pointing at `root`.
    static func isLinkedInApplications(
        root: URL,
        searchDirs: [URL]? = nil,
        savedRootFile: URL = savedRootFile
    ) -> Bool {
        let fm = FileManager.default
        let targetApp = root.appendingPathComponent("Hayt.app").resolvingSymlinksInPath().path
        let dirs = searchDirs ?? defaultApplicationsDirs
        for dir in dirs {
            let cand = dir.appendingPathComponent("Hayt.app")
            guard fm.fileExists(atPath: cand.path) else { continue }
            if cand.resolvingSymlinksInPath().path == targetApp {
                return true
            }
            let plist = cand.appendingPathComponent("Contents/Info.plist")
            if let data = try? Data(contentsOf: plist),
               let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
               (dict["CFBundleIdentifier"] as? String) == "dev.hayt.launcher",
               resolveRoot(bundleURL: cand, savedRootFile: savedRootFile, persist: false).path == root.resolvingSymlinksInPath().path {
                return true
            }
        }
        return false
    }

    /// Links `root/Hayt.app` into `/Applications` (or `~/Applications`) via `tools/macos/install-app-link.sh --force`.
    static func installApplicationsLink(root: URL) -> String? {
        let script = root.appendingPathComponent("tools/macos/install-app-link.sh")
        guard FileManager.default.fileExists(atPath: script.path) else {
            return "Could not find tools/macos/install-app-link.sh in \(root.path)."
        }
        let p = Process()
        let err = Pipe()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [script.path, "--force", root.path]
        p.environment = baseEnvironment
        p.standardOutput = FileHandle.nullDevice
        p.standardError = err
        do {
            try p.run()
            let data = err.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            if p.terminationStatus == 0 { return nil }
            let msg = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            return msg.isEmpty ? "Could not add Hayt to Applications (exit \(p.terminationStatus))." : msg
        } catch {
            return "Could not add Hayt to Applications: \(error.localizedDescription)"
        }
    }

    static let fallbackMastVersion = "1.0.40"

    /// Reads `MAST_VERSION="..."` from `tools/macos/install-mast.sh` so future Mast bumps
    /// automatically propagate to the launcher checklist, cards, and version gate.
    static func readPinnedMastVersion(root: URL) -> String? {
        let script = root.appendingPathComponent("tools/macos/install-mast.sh")
        guard let text = try? String(contentsOf: script, encoding: .utf8) else { return nil }
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("MAST_VERSION=") else { continue }
            let rhs = line.dropFirst("MAST_VERSION=".count)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"' \t"))
            if !rhs.isEmpty, rhs.split(separator: ".", omittingEmptySubsequences: false).allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0.isASCII && $0.isNumber } }) {
                return rhs
            }
        }
        return nil
    }

    static let recommendedMastVersion: String =
        readPinnedMastVersion(root: resolveRoot(persist: false)) ?? fallbackMastVersion

    static let defaultSystemMastFrameworkRoots: [String] = [
        "/Applications/Mast.app/Contents/Frameworks/mast.framework",
        NSHomeDirectory() + "/Applications/Mast.app/Contents/Frameworks/mast.framework",
        "/Library/Frameworks/mast.framework",
    ]

    /// Fail-open numeric dot-version comparison (`1.0.3 < 1.0.40` => true).
    /// Missing, empty, or non-numeric strings always return `false` so custom/beta installs are never falsely blocked.
    static func mastVersionLessThan(_ installed: String, _ wanted: String) -> Bool {
        func parse(_ raw: String) -> [Int]? {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let segs = trimmed.split(separator: ".", omittingEmptySubsequences: false)
            var out: [Int] = []
            for s in segs {
                guard !s.isEmpty, s.allSatisfy({ $0.isASCII && $0.isNumber }), let n = Int(s) else { return nil }
                out.append(n)
            }
            return out
        }
        guard let lhs = parse(installed), let rhs = parse(wanted) else { return false }
        let count = max(lhs.count, rhs.count)
        for i in 0..<count {
            let a = i < lhs.count ? lhs[i] : 0
            let b = i < rhs.count ? rhs[i] : 0
            if a != b { return a < b }
        }
        return false
    }

    private static func plistShortVersion(at url: URL) -> String? {
        guard let data = try? Data(contentsOf: url),
              let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
              let raw = dict["CFBundleShortVersionString"] as? String else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Reads the highest installed stock `Mast.app` version (`CFBundleShortVersionString`).
    /// Returns `nil` when using a custom `HAYT_MAST_DIR` or locally signed `target/mast/mast.framework`.
    static func stockMastAppVersion(root: URL, systemFrameworkRoots: [String]? = nil) -> String? {
        let fm = FileManager.default
        if systemFrameworkRoots == nil {
            if let explicit = ProcessInfo.processInfo.environment["HAYT_MAST_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
               !explicit.isEmpty {
                return nil
            }
        }
        if fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Versions/Current/Helpers/mast").path)
            || fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Helpers/mast").path) {
            return nil
        }
        let sysRoots = systemFrameworkRoots ?? defaultSystemMastFrameworkRoots
        var best: String? = nil
        for fwPath in sysRoots {
            let hasMast = fm.isExecutableFile(atPath: fwPath + "/Versions/Current/Helpers/mast")
                || fm.isExecutableFile(atPath: fwPath + "/Helpers/mast")
            guard hasMast else { continue }
            var ver: String? = nil
            var cur = URL(fileURLWithPath: fwPath)
            while cur.path != "/" {
                if cur.pathExtension == "app" {
                    ver = plistShortVersion(at: cur.appendingPathComponent("Contents/Info.plist"))
                    break
                }
                cur.deleteLastPathComponent()
            }
            if ver == nil {
                let fwURL = URL(fileURLWithPath: fwPath)
                ver = plistShortVersion(at: fwURL.appendingPathComponent("Resources/Info.plist"))
                    ?? plistShortVersion(at: fwURL.appendingPathComponent("Versions/Current/Resources/Info.plist"))
            }
            guard let found = ver else { continue }
            if let existing = best {
                if mastVersionLessThan(existing, found) { best = found }
            } else {
                best = found
            }
        }
        return best
    }

    /// True when an active stock `Mast.app` installation is strictly older than the pinned Mast version.
    static func mastNeedsUpgrade(root: URL, systemFrameworkRoots: [String]? = nil) -> Bool {
        guard let ver = stockMastAppVersion(root: root, systemFrameworkRoots: systemFrameworkRoots) else {
            return false
        }
        let wanted = readPinnedMastVersion(root: root) ?? recommendedMastVersion
        return mastVersionLessThan(ver, wanted)
    }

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

    private static let mastBridgeCacheLock = NSLock()
    private static var mastBridgeCache: [String: (value: Bool, at: Date)] = [:]
    private static let mastBridgeCacheTTL: TimeInterval = 15.0

    /// Clears cached `mastSupportsExternalBridges` results so the next check re-probes `codesign`.
    static func invalidateMastBridgeCache() {
        mastBridgeCacheLock.lock()
        mastBridgeCache.removeAll()
        mastBridgeCacheLock.unlock()
    }

    /// Whether Mast's host helper allows loading third-party bridges (either a locally signed
    /// `target/mast/mast.framework` or upstream `com.apple.security.cs.disable-library-validation`).
    static func mastSupportsExternalBridges(root: URL, systemFrameworkRoots: [String]? = nil) -> Bool {
        let useCache = systemFrameworkRoots == nil
        let cacheKey = root.path
        if useCache {
            mastBridgeCacheLock.lock()
            let cached = mastBridgeCache[cacheKey]
            mastBridgeCacheLock.unlock()
            if let cached, Date().timeIntervalSince(cached.at) < mastBridgeCacheTTL {
                return cached.value
            }
        }

        let fm = FileManager.default
        if fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Versions/Current/Helpers/mast").path)
            || fm.isExecutableFile(atPath: root.appendingPathComponent("target/mast/mast.framework/Helpers/mast").path) {
            if useCache {
                mastBridgeCacheLock.lock()
                mastBridgeCache[cacheKey] = (true, Date())
                mastBridgeCacheLock.unlock()
            }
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
        var result = false
        outer: for fw in frameworkRoots {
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
                    result = true
                    break outer
                }
            }
        }
        if useCache {
            mastBridgeCacheLock.lock()
            mastBridgeCache[cacheKey] = (result, Date())
            mastBridgeCacheLock.unlock()
        }
        return result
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
            let hasCrossArch = arm64CrossArchInstalled(root: root, cache: cache)
            let legacyLoader = arm64CrossArchBlockedByLegacyLoader(root: root, cache: cache)
            return (hasCrossArch && !legacyLoader) ? "crossarch" : "fex"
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

    /// Parses the major macOS SDK version from `otool -arch arm64 -l` output for a `wine.app` loader.
    static func parseLoaderSdkMajor(otoolOutput: String) -> Int? {
        var inVersion = false
        for line in otoolOutput.split(whereSeparator: \.isNewline) {
            let parts = line.split(whereSeparator: \.isWhitespace)
            guard let first = parts.first else { continue }
            let second = parts.dropFirst().first
            if first == "Load" && second == "command" {
                inVersion = false
            } else if first == "cmd" && (second == "LC_BUILD_VERSION" || second == "LC_VERSION_MIN_MACOSX") {
                inVersion = true
            } else if inVersion && first == "sdk", let ver = second {
                let majorStr = ver.split(separator: ".").first ?? ver
                if let major = Int(majorStr), major > 0 { return major }
                return nil
            }
        }
        return nil
    }

    /// Returns the major macOS SDK version of `<wine_dir>/lib/wine/aarch64-unix/wine.app`, or nil when unavailable.
    static func arm64LoaderSdkMajor(root: URL, cache: URL = arm64Cache) -> Int? {
        guard let dir = arm64WineDir(root: root, cache: cache) else { return nil }
        let bin = dir.appendingPathComponent("lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine")
        guard FileManager.default.fileExists(atPath: bin.path) else { return nil }
        let p = Process()
        let out = Pipe()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/otool")
        p.arguments = ["-arch", "arm64", "-l", bin.path]
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return nil }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { return nil }
        return parseLoaderSdkMajor(otoolOutput: String(decoding: data, as: UTF8.self))
    }

    /// True when ARM64 Wine is installed with a macOS SDK < 13.0 `wine.app` loader (where
    /// `libcrossarchitecture.so` traps on `os_set_custom_x18_abi_enabled`).
    static func arm64CrossArchBlockedByLegacyLoader(root: URL, cache: URL = arm64Cache) -> Bool {
        guard arm64Installed(root: root, cache: cache),
              let sdk = arm64LoaderSdkMajor(root: root, cache: cache) else { return false }
        return sdk > 0 && sdk < 13
    }

    static func formatByteCount(_ bytes: UInt64) -> String {
        if bytes >= 1_073_741_824 {
            return String(format: "%.1f GB", Double(bytes) / 1_073_741_824.0)
        }
        if bytes >= 1_048_576 {
            return String(format: "%.0f MB", Double(bytes) / 1_048_576.0)
        }
        if bytes > 0 {
            return String(format: "%.0f KB", max(1.0, Double(bytes) / 1_024.0))
        }
        return "0 MB"
    }

    static func probeStorageCleanup(root: URL) -> StorageCleanupReport? {
        guard let cli = RunConfigBridge.cliBinary(root: root) else { return nil }
        let p = Process()
        let out = Pipe()
        p.currentDirectoryURL = root
        p.executableURL = cli
        p.arguments = ["clean", "--json"]
        p.environment = baseEnvironment
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return nil }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { return nil }
        return try? JSONDecoder().decode(StorageCleanupReport.self, from: data)
    }

    static func parseStorageCleanupOutput(exitCode: Int32, stdout: Data, stderr: Data) -> (ok: Bool, report: StorageCleanupReport?, message: String) {
        let errMsg = String(decoding: stderr, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        if let report = try? JSONDecoder().decode(StorageCleanupReport.self, from: stdout) {
            let freed = formatByteCount(report.freed_bytes)
            if exitCode == 0 && report.errors.isEmpty {
                return (true, report, report.freed_bytes > 0 ? "Freed \(freed). Saves, shader caches, and active runtimes were untouched." : "Already clean — nothing to remove.")
            }
            if !report.errors.isEmpty {
                let joined = report.errors.joined(separator: "; ")
                if report.freed_bytes > 0 {
                    return (true, report, "Freed \(freed) with \(report.errors.count) warning(s): \(joined)")
                }
                return (false, report, "Cleanup failed: \(joined)")
            }
            return (false, report, errMsg.isEmpty ? "Cleanup failed (exit \(exitCode))." : errMsg)
        }
        if exitCode != 0 {
            return (false, nil, errMsg.isEmpty ? "Cleanup failed (exit \(exitCode))." : errMsg)
        }
        return (true, nil, "Cleanup finished.")
    }

    static func pgoScript(root: URL) -> URL {
        root.appendingPathComponent("tools/macos/pgo-build.sh")
    }

    static func pgoProcess(root: URL, action: String) -> Process {
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [pgoScript(root: root).path, action]
        var env = baseEnvironment
        env["HAYT_PGO_ROOT"] = root.path
        p.environment = env
        return p
    }

    static func probePgoStatus(root: URL) -> PgoTuningState {
        let script = pgoScript(root: root)
        let cargo = root.appendingPathComponent("Cargo.toml")
        let fm = FileManager.default
        guard fm.fileExists(atPath: script.path), fm.fileExists(atPath: cargo.path) else {
            return .unavailable
        }
        let p = Process()
        let out = Pipe()
        let err = Pipe()
        p.currentDirectoryURL = root
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [script.path, "status", "--json"]
        var env = baseEnvironment
        env["HAYT_PGO_ROOT"] = root.path
        p.environment = env
        p.standardOutput = out
        p.standardError = err
        do { try p.run() } catch { return .unavailable }
        let outData = out.fileHandleForReading.readDataToEndOfFile()
        let errData = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return parsePgoStatusOutput(exitCode: p.terminationStatus, stdout: outData, stderr: errData)
    }

    static func parsePgoStatusOutput(exitCode: Int32, stdout: Data, stderr: Data) -> PgoTuningState {
        guard exitCode == 0,
              let report = try? JSONDecoder().decode(PgoStatusReport.self, from: stdout) else {
            let errMsg = String(decoding: stderr, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            if exitCode != 0 && !errMsg.isEmpty {
                return .failed(message: errMsg, canRevert: false)
            }
            return .unavailable
        }
        guard report.available else { return .unavailable }
        switch report.state {
        case "idle":
            return .idle
        case "stale":
            return .stale
        case "recording":
            return .recording
        case "ready_to_finish":
            return .readyToFinish(profiles: report.recorded_profiles)
        case "optimized":
            return .optimized
        case "building_train", "building_optimized":
            return .failed(message: "Previous tuning build was interrupted. Try again or restore the standard build.", canRevert: true)
        default:
            return .idle
        }
    }

    static func runStorageCleanup(root: URL, includeWineRuntime: Bool) -> (ok: Bool, report: StorageCleanupReport?, message: String) {
        guard let cli = RunConfigBridge.cliBinary(root: root) else {
            return (false, nil, "Hayt CLI not found.")
        }
        let p = Process()
        let out = Pipe()
        let err = Pipe()
        p.currentDirectoryURL = root
        p.executableURL = cli
        var args = ["clean", "--apply", "--all-build"]
        if includeWineRuntime {
            args.append("--wine-runtime")
        }
        args.append("--json")
        p.arguments = args
        p.environment = baseEnvironment
        p.standardOutput = out
        p.standardError = err
        do { try p.run() } catch {
            return (false, nil, error.localizedDescription)
        }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        let errData = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return parseStorageCleanupOutput(exitCode: p.terminationStatus, stdout: data, stderr: errData)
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

enum SettingPageTarget: String, Equatable {
    case play = "Play"
    case graphics = "Graphics"
    case controls = "Controls"
    case system = "System"
    case advanced = "Advanced"
}

struct SearchableOption: Identifiable {
    let option: Option
    let page: SettingPageTarget
    let section: String
    var id: String { "\(page.rawValue):\(section):\(option.id)" }
}

enum HostMemoryPressure: Int, Equatable {
    case normal = 1
    case warning = 2
    case critical = 4

    var label: String {
        switch self {
        case .normal: "Normal"
        case .warning: "Memory pressure: Warning"
        case .critical: "Memory pressure: Critical"
        }
    }

    static func current() -> HostMemoryPressure {
        var level: Int32 = 1
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else {
            return .normal
        }
        if level >= 4 { return .critical }
        if level >= 2 { return .warning }
        return .normal
    }
}

/// Live snapshot of unified memory currently used by macOS and other open apps.
struct HostMemorySnapshot: Equatable, Sendable {
    let physicalBytes: UInt64
    let usedBytes: UInt64
    let pressure: HostMemoryPressure
    let lowPowerMode: Bool

    init(
        physicalBytes: UInt64,
        usedBytes: UInt64,
        pressure: HostMemoryPressure,
        lowPowerMode: Bool = false
    ) {
        self.physicalBytes = physicalBytes
        self.usedBytes = usedBytes
        self.pressure = pressure
        self.lowPowerMode = lowPowerMode
    }

    var physicalGB: Double { Double(physicalBytes) / 1_073_741_824.0 }
    var usedGB: Double { Double(usedBytes) / 1_073_741_824.0 }
    var availableBytes: UInt64 { physicalBytes > usedBytes ? physicalBytes - usedBytes : 0 }
    var availableGB: Double { Double(availableBytes) / 1_073_741_824.0 }

    /// Matches macOS Activity Monitor "Memory Used": (internal - purgeable) + wired + compressed.
    static func current() -> HostMemorySnapshot {
        let physical = ProcessInfo.processInfo.physicalMemory
        let pressure = HostMemoryPressure.current()
        let lowPowerMode = ProcessInfo.processInfo.isLowPowerModeEnabled
        let host = mach_host_self()
        var pageSize: vm_size_t = 0
        guard host_page_size(host, &pageSize) == KERN_SUCCESS, pageSize > 0 else {
            return HostMemorySnapshot(physicalBytes: physical, usedBytes: 0, pressure: pressure, lowPowerMode: lowPowerMode)
        }
        var vmStats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &vmStats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else {
            return HostMemorySnapshot(physicalBytes: physical, usedBytes: 0, pressure: pressure, lowPowerMode: lowPowerMode)
        }
        let ps = UInt64(pageSize)
        let internalPages = UInt64(vmStats.internal_page_count)
        let purgeablePages = UInt64(vmStats.purgeable_count)
        let appPages = internalPages > purgeablePages ? internalPages - purgeablePages : 0
        let wiredPages = UInt64(vmStats.wire_count)
        let compressedPages = UInt64(vmStats.compressor_page_count)
        let used = min((appPages + wiredPages + compressedPages) &* ps, physical)
        return HostMemorySnapshot(physicalBytes: physical, usedBytes: used, pressure: pressure, lowPowerMode: lowPowerMode)
    }
}

/// Actionable memory headroom / over-limit warning with an optional 1-click profile fallback.
struct MemoryHeadroomWarning: Equatable, Sendable {
    enum Severity: Equatable, Sendable {
        case warning
        case critical
    }

    let severity: Severity
    let message: String
    let fallbackProfileID: String?
    let fallbackButtonTitle: String?
    let isLikelyCrash: Bool

    static func evaluate(
        snapshot: HostMemorySnapshot,
        estimate: EffectiveConfig.MemoryEstimate,
        isSeriesX: Bool,
        raysOn: Bool,
        hostRamGB: Int
    ) -> MemoryHeadroomWarning? {
        let fallbackProfileID: String?
        let fallbackButtonTitle: String?
        if isSeriesX {
            fallbackProfileID = hostRamGB <= 18 ? "16gb-safe" : "series-s-1080p-rt"
            fallbackButtonTitle = hostRamGB <= 18 ? "Switch to 16 GB Safe" : "Switch to Series S"
        } else if raysOn {
            fallbackProfileID = "16gb-safe"
            fallbackButtonTitle = "Switch to 16 GB Safe"
        } else {
            fallbackProfileID = nil
            fallbackButtonTitle = nil
        }

        let staticAction: String
        if let title = fallbackButtonTitle {
            staticAction = "Use \(title) or lower resolution / mip drop to fit safely."
        } else {
            staticAction = "Lower output resolution or set Texture mip drop to 1 before launching."
        }

        let hasSample = snapshot.physicalBytes > 0 && snapshot.usedBytes > 0
        let openAppsCritical = snapshot.pressure == .critical || (hasSample && snapshot.availableGB < estimate.lowGB)

        if estimate.isExceeds {
            let overStr = String(format: "%.1f", max(0.1, estimate.overflowGB))
            let msg = String(
                format: "This configuration needs ~%.1f–%.1f GB against your Mac’s %.1f GB GPU limit (+%@ GB over) and is likely to crash or freeze. %@",
                estimate.lowGB, estimate.highGB, estimate.effectiveBudgetGB, overStr, staticAction
            )
            return MemoryHeadroomWarning(
                severity: .critical,
                message: msg,
                fallbackProfileID: fallbackProfileID,
                fallbackButtonTitle: fallbackButtonTitle,
                isLikelyCrash: true
            )
        }

        if estimate.isRisky {
            let overStr = String(format: "%.1f", max(0.1, estimate.overflowGB))
            let extra = openAppsCritical && hasSample
                ? String(format: " Open apps also leave only ~%.1f GB free right now.", snapshot.availableGB)
                : ""
            let msg = String(
                format: "Peak memory (~%.1f GB) exceeds your Mac’s %.1f GB GPU limit (+%@ GB over) and may stutter heavily or crash.%@ %@",
                estimate.highGB, estimate.effectiveBudgetGB, overStr, extra, staticAction
            )
            return MemoryHeadroomWarning(
                severity: openAppsCritical ? .critical : .warning,
                message: msg,
                fallbackProfileID: fallbackProfileID,
                fallbackButtonTitle: fallbackButtonTitle,
                isLikelyCrash: openAppsCritical || estimate.overflowGB >= 1.0
            )
        }

        let tightOpenApps = snapshot.pressure == .warning || (hasSample && (snapshot.availableGB - estimate.highGB) < 1.5)
        guard openAppsCritical || tightOpenApps else { return nil }

        let usedStr = String(format: "%.1f", snapshot.usedGB)
        let freeStr = String(format: "%.1f", snapshot.availableGB)
        let prefix = hasSample
            ? "Other open apps are using ~\(usedStr) GB right now (~\(freeStr) GB free)."
            : "macOS reports elevated memory pressure right now."
        let action: String
        if fallbackButtonTitle == "Switch to Series S" {
            action = "Close heavy apps before launching, or switch to Series S if you want to keep them open."
        } else if fallbackButtonTitle == "Switch to 16 GB Safe" {
            action = "Close heavy apps before launching, or switch to 16 GB Safe if you want to keep them open."
        } else {
            action = "Close heavy apps before launching to avoid swap or crashes."
        }

        return MemoryHeadroomWarning(
            severity: openAppsCritical ? .critical : .warning,
            message: "\(prefix) \(action)",
            fallbackProfileID: fallbackProfileID,
            fallbackButtonTitle: fallbackButtonTitle,
            isLikelyCrash: openAppsCritical
        )
    }
}

struct CustomPresetSnapshot: Equatable {
    let profile: String?
    let overrides: [String: String]
}

extension Settings {
    static let presetControlledKeys: Set<String> = [
        "HAYT_CONSOLE", "HAYT_OUTPUT", "RAYS", "HAYT_UPSCALER_MODE",
        "HAYT_FIDELITYFX_METALFX", "HAYT_METALFX_FG", "HAYT_METALFX_FG_CLEAN",
        "HAYT_HDR", "HAYT_CROWD_DENSITY", "HAYT_TRAFFIC_DENSITY", "HAYT_DRAW_SCALE",
        "HAYT_HAIR_BLUR", "HAYT_METALFX_UNCOVERED",
        "HAYT_PRO_LOOK", "HAYT_FULL_REFLECTIONS",
        "HAYT_TITLE_FIELD_reflection_quality",
        "HAYT_TITLE_FIELD_global_illumination_quality",
        "HAYT_TITLE_FIELD_rt_directional_shadows",
        "HAYT_TITLE_FIELD_water_res",
        "HAYT_DEPTH_OF_FIELD", "HAYT_DARK_EDGES", "HAYT_VIGNETTE", "HAYT_HEAT_HAZE",
        "HAYT_METAL_TEX_MIP_DROP", "HAYT_SERIES_S_POOLS",
    ]

    var activePresetID: String {
        let hasOverride = Self.presetControlledKeys.contains { values[$0] != nil }
        if !hasOverride && curatedPresets.contains(where: { $0.id == selectedProfile }) {
            return selectedProfile
        }
        return "custom"
    }

    /// Captures the active custom base profile and preset-controlled overrides so leaving Custom is non-destructive.
    func captureCustomSnapshot() -> CustomPresetSnapshot? {
        guard activePresetID == "custom" else { return nil }
        let overrides = values.filter { Self.presetControlledKeys.contains($0.key) }
        return CustomPresetSnapshot(profile: values[runProfile.id], overrides: overrides)
    }

    /// Restores a previously captured Custom preset while keeping non-preset choices (paths, controls, FPS cap, runtime).
    mutating func restoreCustomSnapshot(_ snapshot: CustomPresetSnapshot) {
        values[runProfile.id] = snapshot.profile
        for key in Self.presetControlledKeys {
            values.removeValue(forKey: key)
        }
        for (key, value) in snapshot.overrides {
            values[key] = value
        }
    }

    /// Selects a declarative profile and clears graphics/preset overrides while preserving paths, controls, and runtime.
    mutating func selectPreset(_ profileId: String) {
        values[runProfile.id] = profileId == "default" ? nil : profileId
        for key in Self.presetControlledKeys {
            values.removeValue(forKey: key)
        }
    }

    func isModified(_ optionId: String) -> Bool {
        values[optionId] != nil
    }

    var modifiedOptionIDs: Set<String> {
        Set(values.keys).subtracting([runProfile.id, preferredDisplayName])
    }

    func modifiedCount(in list: [Option]) -> Int {
        list.reduce(0) { $0 + (isModified($1.id) ? 1 : 0) }
    }

    mutating func resetSection(_ list: [Option]) {
        for opt in list {
            values.removeValue(forKey: opt.id)
            if opt.id == preferredDisplay.id {
                values.removeValue(forKey: preferredDisplayName)
            }
        }
    }

    static var searchableOptions: [SearchableOption] {
        var items: [SearchableOption] = []
        func add(_ list: [Option], _ page: SettingPageTarget, _ section: String) {
            for opt in list {
                items.append(SearchableOption(option: opt, page: page, section: section))
            }
        }
        add([runProfile], .play, "Quality preset")
        add(quick, .play, "Quality preset")
        add(coreGraphics, .graphics, "Core graphics")
        add(display, .graphics, "Display & upscaling")
        add(overlayOptions, .graphics, "Overlay & HUD")
        add(world, .graphics, "World detail")
        add(visualPolish, .graphics, "Visual polish")
        add(proGraphics + titleQuality, .graphics, "Graphics fidelity")
        add(screenEffects, .graphics, "Screen effects")
        add(controlsPrimary, .controls, "Input & controllers")
        add(controlsMore, .controls, "More input options")
        add(systemRuntimeOptions, .system, "Active runtime")
        add(advancedDisplayFixes, .advanced, "Display & compatibility")
        add(advancedMemoryOptions, .advanced, "Memory & power overrides")
        add(advancedExperimental, .advanced, "Optional & experimental")
        add(advancedDiagnostics, .advanced, "Diagnostics")
        return items
    }

    static func searchOptions(_ query: String) -> [SearchableOption] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        return searchableOptions.filter { item in
            item.option.name.localizedCaseInsensitiveContains(trimmed)
                || item.option.id.localizedCaseInsensitiveContains(trimmed)
                || item.option.hint.localizedCaseInsensitiveContains(trimmed)
                || item.option.detail.localizedCaseInsensitiveContains(trimmed)
                || item.section.localizedCaseInsensitiveContains(trimmed)
        }
    }

    func recipeSummary(effective: EffectiveConfig?, fsrInstalled: Bool, redstoneInstalled: Bool = false) -> String {
        let presetLabel: String
        if activePresetID == "default" {
            presetLabel = effectiveIsSeriesX(effective: effective) ? "Auto · Series X" : "Auto · Series S"
        } else if let preset = curatedPresets.first(where: { $0.id == activePresetID }) {
            presetLabel = preset.title
        } else {
            presetLabel = "Custom"
        }
        let rawOut = values["HAYT_OUTPUT"] ?? effective?.env["HAYT_OUTPUT"] ?? ""
        let outText = rawOut.isEmpty ? "Default res" : rawOut.replacingOccurrences(of: "x", with: "×")
        let rawRays = values["RAYS"] ?? effective?.env["HAYT_RAYS"] ?? "0"
        let rayText: String
        switch rawRays {
        case "1", "hw": rayText = "HW RT"
        case "compute": rayText = "Compute RT"
        case "hybrid": rayText = "Hybrid RT"
        default: rayText = "No RT"
        }
        let upChoice = values[upscaler.id] ?? ((fsrInstalled && Self.fsrDefaultOnChip) ? Self.defaultFsrChoice : "temporal")
        let upText: String
        if upChoice.hasPrefix("fsr4-") {
            if !fsrInstalled {
                upText = "MetalFX"
            } else if upChoice.contains("full") {
                upText = "FSR 4 Full"
            } else if upChoice == "fsr4-lite-rg" {
                upText = "FSR 4 Lite (RG)"
            } else {
                upText = "FSR 4 Lite"
            }
        } else if upChoice == "spatial" {
            upText = "MetalFX Spatial"
        } else if upChoice == "bilinear" {
            upText = "Bilinear"
        } else if upChoice == "0" {
            upText = "Game upscale"
        } else {
            upText = "MetalFX"
        }
        let rawFg = fgPausedByFpsCap
            ? (effective?.env["HAYT_METALFX_FG"] ?? "0")
            : (values["HAYT_METALFX_FG"] ?? effective?.env["HAYT_METALFX_FG"] ?? "0")
        let fgText: String
        if fgPausedByFpsCap && (rawFg == "0" || rawFg.isEmpty) {
            fgText = "FG Off"
        } else if rawFg == "redstone"
            || (values["HAYT_METALFX_FG"] == nil && !fgPausedByFpsCap && effective == nil && isRedstoneActive(redstoneInstalled: redstoneInstalled))
            || (rawFg == "1" && values["HAYT_METALFX_FG"] == nil && !fgPausedByFpsCap && redstoneInstalled && Self.redstoneDefaultOnChip && effective?.env["HAYT_METALFX_FG"] == "redstone") {
            let rawExtrap = (values["HAYT_FG_EXTRAPOLATE"] ?? effective?.env["HAYT_FG_EXTRAPOLATE"] ?? "0").lowercased()
            let extrapOn = ["1", "on", "true", "yes"].contains(rawExtrap)
            let rawMult = (values["HAYT_FG_MULTIPLIER"] ?? effective?.env["HAYT_FG_MULTIPLIER"] ?? "2")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            let rawAne = (values["HAYT_REDSTONE_NEURAL"] ?? effective?.env["HAYT_REDSTONE_NEURAL"] ?? "0").lowercased()
            let aneOn = ["1", "2", "3", "on", "force", "worker"].contains(rawAne)
            if extrapOn {
                fgText = "Redstone FG · Extrap"
            } else {
                let base = rawMult == "auto" ? "Redstone FG · Auto" : "Redstone FG"
                fgText = aneOn ? "\(base) · ANE" : base
            }
        } else if rawFg == "1" {
            fgText = "FG On"
        } else {
            fgText = "FG Off"
        }
        let rtRaw = effective?.host.runtime ?? arm64Translator ?? "mast"
        let rtShort: String
        if rtRaw.contains("crossarch") { rtShort = "CrossArch" }
        else if rtRaw.contains("fex") { rtShort = "FEX" }
        else { rtShort = "Mast" }
        var parts = [presetLabel, outText, rayText, upText, fgText]
        if fpsCapUncapped {
            parts.append("Uncapped FPS")
        } else if let cap = fpsCapValue {
            parts.append("\(cap) FPS cap")
        }
        parts.append(rtShort)
        return parts.joined(separator: " · ")
    }
}

struct StorageCleanupItem: Decodable, Equatable, Sendable {
    let category: String
    let label: String
    let path: String
    let bytes: UInt64
    let removed: Bool
}

struct StorageCleanupReport: Decodable, Equatable, Sendable {
    let applied: Bool
    let mast_ready: Bool
    let build_bytes: UInt64
    let wine_build_bytes: UInt64
    let cargo_build_bytes: UInt64
    let wine_runtime_bytes: UInt64
    let freed_bytes: UInt64
    let items: [StorageCleanupItem]
    let errors: [String]
}

enum SetupKind: String, Equatable, Sendable {
    case mast
    case arm64
    case fsr
    case redstone

    var displayName: String {
        switch self {
        case .mast: "Mast Framework"
        case .arm64: "Native ARM64 Wine"
        case .fsr: "FSR 4 upscaler"
        case .redstone: "AMD Redstone frame generation"
        }
    }

    var totalSteps: Int {
        switch self {
        case .mast: 6
        case .arm64: 7
        case .fsr: 4
        case .redstone: 4
        }
    }

    var initialStageLabel: String {
        switch self {
        case .mast: "Starting Mast setup…"
        case .arm64: "Starting Native ARM64 Wine setup…"
        case .fsr: "Starting FSR 4 installation…"
        case .redstone: "Starting AMD Redstone installation…"
        }
    }
}

struct SetupProgress: Equatable, Sendable {
    let kind: SetupKind
    let stepIndex: Int
    let totalSteps: Int
    let stageLabel: String
    let detailLine: String

    var fraction: Double {
        let total = max(1, totalSteps)
        guard stepIndex > 0 else { return 0.06 }
        return min(1.0, max(0.06, Double(stepIndex) / Double(total)))
    }

    static func stripANSI(_ text: String) -> String {
        guard let regex = try? NSRegularExpression(pattern: #"\u001B\[[0-9;]*[A-Za-z]"#) else {
            return text
        }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, range: range, withTemplate: "")
    }

    private static func stageIndex(for kind: SetupKind, bannerLower: String) -> Int? {
        switch kind {
        case .mast:
            if bannerLower.contains("host cli") || bannerLower.contains("hayt.app launcher") { return 6 }
            if bannerLower.contains("x86_64 runtime") || bannerLower.contains("hayt-rt.exe") { return 5 }
            if bannerLower.contains("native arm64 mast bridge") || bannerLower.contains("hayt-native") { return 4 }
            if bannerLower.contains("building metal bridge") || bannerLower.contains("building fsr 4 metal bridge") { return 3 }
            if bannerLower.contains("mast framework") || bannerLower.contains("signed mast") || bannerLower.contains("mast.app")
                || bannerLower.contains("disable-library-validation") || bannerLower.contains("locally signed mast") { return 2 }
            if bannerLower.contains("with homebrew") || bannerLower.contains("setting up rust") { return 1 }
            return nil
        case .arm64:
            if bannerLower.contains("host cli") || bannerLower.contains("hayt.app launcher") { return 7 }
            if bannerLower.contains("metal bridge") { return 6 }
            if bannerLower.contains("crossarchitecture") || bannerLower.contains("wine prefix") { return 5 }
            if bannerLower.contains("arm64 wine 12") || bannerLower.contains("arm64 wine loader")
                || bannerLower.contains("signing identity") || bannerLower.contains("provisioning profile") { return 4 }
            if bannerLower.contains("arm64ec sdk") { return 3 }
            if bannerLower.contains("llvm-mingw") { return 2 }
            if bannerLower.contains("with homebrew") || bannerLower.contains("setting up rust") { return 1 }
            return nil
        case .fsr:
            if bannerLower.contains("ready") || bannerLower.contains("installed") || bannerLower.contains("complete") { return 4 }
            if bannerLower.contains("bridge") || bannerLower.contains("build") { return 3 }
            if bannerLower.contains("compil") || bannerLower.contains("metal") || bannerLower.contains("shader") { return 2 }
            if bannerLower.contains("download") || bannerLower.contains("release") || bannerLower.contains("curl") || bannerLower.contains("extract") { return 1 }
            return nil
        case .redstone:
            if bannerLower.contains("ready") || bannerLower.contains("already installed") { return 4 }
            if bannerLower.contains("smoke test") { return 3 }
            if bannerLower.contains("spirv-cross") || bannerLower.contains("rebuilding") || bannerLower.contains("convert") { return 2 }
            if bannerLower.contains("downloading") { return 1 }
            return nil
        }
    }

    private static func sentenceCase(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = trimmed.first else { return "" }
        return String(first).uppercased() + trimmed.dropFirst()
    }

    static func parse(kind: SetupKind, output: String) -> SetupProgress {
        let clean = stripANSI(output)
        var step = 0
        var stageLabel = kind.initialStageLabel
        var detail = ""
        for rawLine in clean.split(whereSeparator: { $0.isNewline }) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }
            detail = line
            if line.hasPrefix("==>") {
                let banner = line.dropFirst(3).trimmingCharacters(in: .whitespaces)
                guard !banner.isEmpty else { continue }
                let nice = sentenceCase(banner)
                if !nice.isEmpty { stageLabel = nice }
                if let matched = stageIndex(for: kind, bannerLower: banner.lowercased()), matched > step {
                    step = matched
                }
            } else if kind == .redstone && line.lowercased().hasPrefix("redstone:") {
                let body = line.dropFirst("redstone:".count).trimmingCharacters(in: .whitespaces)
                if !body.isEmpty { stageLabel = sentenceCase(body) }
                if let matched = stageIndex(for: .redstone, bannerLower: body.lowercased()), matched > step {
                    step = matched
                }
            } else if kind == .fsr, let matched = stageIndex(for: .fsr, bannerLower: line.lowercased()), matched > step {
                step = matched
            }
        }
        return SetupProgress(
            kind: kind,
            stepIndex: step,
            totalSteps: kind.totalSteps,
            stageLabel: stageLabel,
            detailLine: detail
        )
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
