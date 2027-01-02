import SwiftUI

// macOS 27's SwiftUI SDK declares an attached @State macro backed by SwiftUIMacros,
// which Xcode ships but Command Line Tools omit. Aliasing SwiftUI.State resolves to
// the underlying @propertyWrapper directly so Hayt.app builds with CLT alone (no Xcode).
typealias ViewState<Value> = SwiftUI.State<Value>

// Arrakis Obsidian & Spice Gold palette.
let spice = Color(red: 0.91, green: 0.65, blue: 0.29)
let spiceGlow = Color(red: 0.96, green: 0.79, blue: 0.48)
let copper = Color(red: 0.72, green: 0.43, blue: 0.16)
let ibad = Color(red: 0.35, green: 0.72, blue: 0.94)
let obsidian = Color(red: 0.045, green: 0.041, blue: 0.039)
let basalt = Color(red: 0.084, green: 0.075, blue: 0.068)
let basaltRaised = Color(red: 0.115, green: 0.102, blue: 0.092)
let coralAlert = Color(red: 0.94, green: 0.36, blue: 0.30)
let amberWarn = Color(red: 0.96, green: 0.82, blue: 0.28)

// Centralized launcher typography scale so buttons, links, controls, and badges stay consistent.
enum LauncherType {
    static let cta: Font = .headline.weight(.semibold)
    static let compactCTA: Font = .subheadline.weight(.semibold)
    static let secondaryCTA: Font = .subheadline.weight(.medium)
    static let heroCTA: Font = .subheadline.weight(.bold)
    static let control: Font = .caption.weight(.medium)
    static let controlSelected: Font = .caption.weight(.semibold)
    static let inlineLink: Font = .caption.weight(.medium)
    static let sectionHeader: Font = .caption.bold()
    static let microBadge: Font = .system(size: 10, weight: .bold)
}

struct Panel<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        VStack(alignment: .leading, spacing: 14, content: content)
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(basalt, in: RoundedRectangle(cornerRadius: 14))
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .stroke(
                        LinearGradient(
                            colors: [.white.opacity(0.10), .white.opacity(0.03)],
                            startPoint: .top, endPoint: .bottom
                        ),
                        lineWidth: 1
                    )
            )
            .shadow(color: .black.opacity(0.24), radius: 10, x: 0, y: 4)
    }
}

struct Primary: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.cta)
                .foregroundStyle(obsidian)
                .padding(.horizontal, 22)
                .frame(height: 40)
                .background(
                    LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom),
                    in: Capsule()
                )
                .overlay(Capsule().fill(Color.white.opacity(activeHover ? 0.11 : 0)))
                .overlay(Capsule().stroke(.white.opacity(activeHover ? 0.46 : 0.22), lineWidth: 1))
                .shadow(
                    color: spice.opacity(configuration.isPressed ? 0.10 : (activeHover ? 0.42 : 0.22)),
                    radius: activeHover ? 15 : 12,
                    x: 0,
                    y: 4
                )
                .opacity(isEnabled ? (configuration.isPressed ? 0.86 : 1.0) : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct SecondaryCapsule: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.secondaryCTA)
                .foregroundStyle(activeHover ? .white : .white.opacity(0.90))
                .padding(.horizontal, 16)
                .frame(height: 40)
                .background(
                    configuration.isPressed
                        ? basaltRaised.opacity(0.98)
                        : (activeHover ? Color(red: 0.165, green: 0.145, blue: 0.128) : basaltRaised.opacity(0.85)),
                    in: Capsule()
                )
                .overlay(Capsule().stroke(activeHover ? spice.opacity(0.46) : .white.opacity(0.14), lineWidth: 1))
                .shadow(color: activeHover ? spice.opacity(0.14) : .clear, radius: 8, x: 0, y: 2)
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct CompactPrimary: ButtonStyle {
    enum Accent { case spice, ibad }
    var accent: Accent = .spice

    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration, accent: accent)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        let accent: Accent
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let top = accent == .ibad ? Color(red: 0.48, green: 0.82, blue: 0.98) : spiceGlow
            let bottom = accent == .ibad ? ibad : spice
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.compactCTA)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(obsidian)
                .padding(.horizontal, 14)
                .frame(height: 34)
                .background(
                    LinearGradient(colors: [top, bottom], startPoint: .top, endPoint: .bottom),
                    in: Capsule()
                )
                .overlay(Capsule().fill(Color.white.opacity(activeHover ? 0.11 : 0)))
                .overlay(Capsule().stroke(.white.opacity(activeHover ? 0.50 : 0.28), lineWidth: 1))
                .shadow(
                    color: bottom.opacity(configuration.isPressed ? 0.12 : (activeHover ? 0.46 : 0.28)),
                    radius: activeHover ? 13 : 10,
                    x: 0,
                    y: 3
                )
                .opacity(isEnabled ? (configuration.isPressed ? 0.86 : 1.0) : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct CompactSecondary: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.compactCTA)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(activeHover ? .white : .white.opacity(0.90))
                .padding(.horizontal, 14)
                .frame(height: 34)
                .background(
                    configuration.isPressed
                        ? basaltRaised.opacity(0.98)
                        : (activeHover ? Color(red: 0.165, green: 0.145, blue: 0.128) : basaltRaised.opacity(0.85)),
                    in: Capsule()
                )
                .overlay(Capsule().stroke(activeHover ? spice.opacity(0.46) : .white.opacity(0.16), lineWidth: 1))
                .shadow(color: activeHover ? spice.opacity(0.14) : .clear, radius: 8, x: 0, y: 2)
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct DestructiveCapsule: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.compactCTA)
                .foregroundStyle(.white)
                .padding(.horizontal, 16)
                .frame(height: 36)
                .background(
                    coralAlert.opacity(configuration.isPressed ? 0.78 : (activeHover ? 1.0 : 0.92)),
                    in: Capsule()
                )
                .overlay(Capsule().fill(Color.white.opacity(activeHover ? 0.10 : 0)))
                .overlay(Capsule().stroke(.white.opacity(activeHover ? 0.40 : 0.18), lineWidth: 1))
                .shadow(color: activeHover ? coralAlert.opacity(0.36) : .clear, radius: 12, x: 0, y: 3)
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct HeroPlayButton: ButtonStyle {
    var gated: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration, gated: gated)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        let gated: Bool
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.heroCTA)
                .foregroundStyle(gated ? (activeHover ? .white : .white.opacity(0.86)) : obsidian)
                .padding(.horizontal, 18)
                .padding(.vertical, 10)
                .background(
                    gated
                        ? LinearGradient(
                            colors: [Color.white.opacity(activeHover ? 0.20 : 0.14), Color.white.opacity(activeHover ? 0.13 : 0.08)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                        : LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom),
                    in: Capsule()
                )
                .overlay(Capsule().fill(Color.white.opacity(!gated && activeHover ? 0.11 : 0)))
                .overlay(
                    Capsule().stroke(
                        gated
                            ? (activeHover ? spice.opacity(0.42) : Color.white.opacity(0.16))
                            : (activeHover ? Color.white.opacity(0.46) : Color.white.opacity(0.22)),
                        lineWidth: 1
                    )
                )
                .shadow(
                    color: gated ? .clear : spice.opacity(configuration.isPressed ? 0.10 : (activeHover ? 0.42 : 0.22)),
                    radius: activeHover ? 15 : 10,
                    x: 0,
                    y: 4
                )
                .opacity(isEnabled ? (configuration.isPressed ? 0.86 : 1.0) : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

enum LauncherLinkTone {
    case accent
    case utility
    case subtle
    case destructive

    func foreground(hovered: Bool, isEnabled: Bool) -> Color {
        guard isEnabled else { return .secondary }
        switch self {
        case .accent:
            return hovered ? Color(red: 1.0, green: 0.90, blue: 0.72) : spiceGlow
        case .utility:
            return hovered ? spiceGlow : .white.opacity(0.80)
        case .subtle:
            return hovered ? .white.opacity(0.95) : .white.opacity(0.60)
        case .destructive:
            return hovered ? Color(red: 1.0, green: 0.56, blue: 0.50) : coralAlert
        }
    }

    func background(hovered: Bool, isPressed: Bool, isEnabled: Bool) -> Color {
        switch self {
        case .accent:
            return hovered && isEnabled ? spice.opacity(isPressed ? 0.22 : 0.14) : .clear
        case .utility:
            return hovered && isEnabled ? spice.opacity(isPressed ? 0.22 : 0.14) : Color.white.opacity(0.04)
        case .subtle:
            return hovered && isEnabled ? Color.white.opacity(isPressed ? 0.12 : 0.075) : .clear
        case .destructive:
            return hovered && isEnabled ? coralAlert.opacity(isPressed ? 0.24 : 0.15) : .clear
        }
    }

    func border(hovered: Bool, isEnabled: Bool) -> Color {
        switch self {
        case .accent:
            return hovered && isEnabled ? spice.opacity(0.34) : .clear
        case .utility:
            return hovered && isEnabled ? spice.opacity(0.34) : Color.white.opacity(0.11)
        case .subtle:
            return hovered && isEnabled ? Color.white.opacity(0.16) : .clear
        case .destructive:
            return hovered && isEnabled ? coralAlert.opacity(0.36) : .clear
        }
    }

    var horizontalPadding: CGFloat {
        self == .utility ? 8 : 6
    }

    var verticalPadding: CGFloat {
        self == .utility ? 4 : 3
    }
}

struct LauncherLink: ButtonStyle {
    var tone: LauncherLinkTone = .accent
    var font: Font = LauncherType.inlineLink

    init(_ tone: LauncherLinkTone = .accent, font: Font = LauncherType.inlineLink) {
        self.tone = tone
        self.font = font
    }

    func makeBody(configuration: Configuration) -> some View {
        LinkBody(configuration: configuration, tone: tone, font: font)
    }

    private struct LinkBody: View {
        let configuration: Configuration
        let tone: LauncherLinkTone
        let font: Font
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            configuration.label
                .font(font)
                .lineLimit(1)
                .foregroundStyle(tone.foreground(hovered: hovered, isEnabled: isEnabled))
                .padding(.horizontal, tone.horizontalPadding)
                .padding(.vertical, tone.verticalPadding)
                .background(
                    tone.background(hovered: hovered, isPressed: configuration.isPressed, isEnabled: isEnabled),
                    in: RoundedRectangle(cornerRadius: 7)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(tone.border(hovered: hovered, isEnabled: isEnabled), lineWidth: 1)
                )
                .contentShape(RoundedRectangle(cornerRadius: 7))
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.97 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct LauncherExternalLink: View {
    let title: String
    let destination: URL
    var tone: LauncherLinkTone = .accent
    var font: Font = LauncherType.inlineLink
    @ViewState private var hovered = false

    var body: some View {
        Link(destination: destination) {
            Text(title)
                .font(font)
                .lineLimit(1)
                .foregroundStyle(tone.foreground(hovered: hovered, isEnabled: true))
                .padding(.horizontal, tone.horizontalPadding)
                .padding(.vertical, tone.verticalPadding)
                .background(
                    tone.background(hovered: hovered, isPressed: false, isEnabled: true),
                    in: RoundedRectangle(cornerRadius: 7)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(tone.border(hovered: hovered, isEnabled: true), lineWidth: 1)
                )
                .contentShape(RoundedRectangle(cornerRadius: 7))
                .animation(.easeInOut(duration: 0.14), value: hovered)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .pointerStyle(.link)
    }
}

struct HeroLinkPill<Icon: View>: View {
    let title: String
    let destination: URL
    let help: String
    @ViewBuilder var icon: () -> Icon
    @ViewState private var hovered = false

    var body: some View {
        Link(destination: destination) {
            HStack(spacing: 5) {
                icon()
                Text(title)
            }
            .font(LauncherType.microBadge)
            .tracking(1.1)
            .foregroundStyle(hovered ? .white : .white.opacity(0.84))
            .padding(.horizontal, 9)
            .padding(.vertical, 3)
            .background(
                hovered ? spice.opacity(0.14) : obsidian.opacity(0.65),
                in: Capsule()
            )
            .overlay(
                Capsule()
                    .stroke(hovered ? spice.opacity(0.45) : .white.opacity(0.18), lineWidth: 1)
            )
            .animation(.easeInOut(duration: 0.14), value: hovered)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .pointerStyle(.link)
        .help(help)
    }
}

struct SidebarLink<Icon: View>: View {
    let title: String
    let destination: URL
    let help: String
    @ViewBuilder var icon: () -> Icon
    @ViewState private var hovered = false

    var body: some View {
        Link(destination: destination) {
            HStack(spacing: 10) {
                icon()
                    .frame(width: 18)
                Text(title)
                    .font(.callout)
                    .foregroundStyle(.white.opacity(hovered ? 0.96 : 0.78))
                Spacer()
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.white.opacity(hovered ? 0.76 : 0.34))
                    .offset(x: hovered ? 1.5 : 0, y: hovered ? -1.5 : 0)
            }
            .padding(.horizontal, 12)
            .frame(height: 28)
            .contentShape(Rectangle())
            .background(hovered ? Color.white.opacity(0.065) : .clear, in: RoundedRectangle(cornerRadius: 9))
            .animation(.easeInOut(duration: 0.14), value: hovered)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .pointerStyle(.link)
        .help(help)
    }
}

struct LauncherIconLink: View {
    let systemImage: String
    let destination: URL
    let help: String
    @ViewState private var hovered = false

    var body: some View {
        Link(destination: destination) {
            Image(systemName: systemImage)
                .font(.callout)
                .foregroundStyle(hovered ? spiceGlow : .white.opacity(0.65))
                .padding(4)
                .background(hovered ? spice.opacity(0.14) : .clear, in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(hovered ? spice.opacity(0.32) : .clear, lineWidth: 1))
                .animation(.easeInOut(duration: 0.14), value: hovered)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .pointerStyle(.link)
        .help(help)
    }
}

struct LauncherDisclosureButton: View {
    let title: String
    @Binding var isExpanded: Bool
    var collapsedTitle: String? = nil
    var expandedTitle: String? = nil

    var body: some View {
        let label = isExpanded ? (expandedTitle ?? title) : (collapsedTitle ?? title)
        Button {
            withAnimation(.easeInOut(duration: 0.16)) {
                isExpanded.toggle()
            }
        } label: {
            HStack(spacing: 5) {
                Text(label)
                Image(systemName: "chevron.down")
                    .font(.system(size: 9.5, weight: .bold))
                    .rotationEffect(.degrees(isExpanded ? 180 : 0))
                    .animation(.easeInOut(duration: 0.16), value: isExpanded)
            }
        }
        .buttonStyle(LauncherLink(.utility))
    }
}

struct ControlButton: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.control)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(activeHover ? .white : .white.opacity(0.90))
                .padding(.horizontal, 10)
                .frame(height: 28)
                .background(
                    configuration.isPressed
                        ? basaltRaised.opacity(0.98)
                        : (activeHover ? Color(red: 0.165, green: 0.145, blue: 0.128) : basaltRaised),
                    in: RoundedRectangle(cornerRadius: 8)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(activeHover ? spice.opacity(0.46) : Color.white.opacity(0.14), lineWidth: 1)
                )
                .shadow(color: activeHover ? spice.opacity(0.12) : .clear, radius: 6, x: 0, y: 2)
                .contentShape(RoundedRectangle(cornerRadius: 8))
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.98 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct ControlPrimary: ButtonStyle {
    enum Accent { case spice, ibad, destructive }
    var accent: Accent = .spice

    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration, accent: accent)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        let accent: Accent
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let top: Color = switch accent {
            case .spice: spiceGlow
            case .ibad: Color(red: 0.48, green: 0.82, blue: 0.98)
            case .destructive: Color(red: 0.98, green: 0.46, blue: 0.40)
            }
            let bottom: Color = switch accent {
            case .spice: spice
            case .ibad: ibad
            case .destructive: coralAlert
            }
            let fg: Color = accent == .destructive ? .white : obsidian
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(LauncherType.controlSelected)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(fg)
                .padding(.horizontal, 12)
                .frame(height: 28)
                .background(
                    LinearGradient(colors: [top, bottom], startPoint: .top, endPoint: .bottom),
                    in: RoundedRectangle(cornerRadius: 8)
                )
                .overlay(RoundedRectangle(cornerRadius: 8).fill(Color.white.opacity(activeHover ? 0.11 : 0)))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(activeHover ? 0.46 : 0.24), lineWidth: 1))
                .shadow(
                    color: bottom.opacity(configuration.isPressed ? 0.10 : (activeHover ? 0.40 : 0.20)),
                    radius: activeHover ? 10 : 7,
                    x: 0,
                    y: 2
                )
                .contentShape(RoundedRectangle(cornerRadius: 8))
                .opacity(isEnabled ? (configuration.isPressed ? 0.86 : 1.0) : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.98 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct ControlIconButton: ButtonStyle {
    var size: CGFloat = 28

    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration, size: size)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        let size: CGFloat
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            configuration.label
                .font(.caption.weight(.semibold))
                .foregroundStyle(activeHover ? spiceGlow : .white.opacity(0.72))
                .frame(width: size, height: size)
                .background(
                    activeHover ? spice.opacity(0.14) : basaltRaised.opacity(0.85),
                    in: RoundedRectangle(cornerRadius: 7)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(activeHover ? spice.opacity(0.42) : Color.white.opacity(0.12), lineWidth: 1)
                )
                .contentShape(RoundedRectangle(cornerRadius: 7))
                .opacity(isEnabled ? 1.0 : 0.40)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.95 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct SelectableChipButton: ButtonStyle {
    var isSelected: Bool
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        StyleBody(configuration: configuration, isSelected: isSelected, compact: compact)
    }

    private struct StyleBody: View {
        let configuration: Configuration
        let isSelected: Bool
        let compact: Bool
        @ViewState private var hovered = false
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            let activeHover = hovered && isEnabled && !configuration.isPressed
            let hPad: CGFloat = compact ? 10 : 12
            let vPad: CGFloat = compact ? 5 : 7
            let shape = RoundedRectangle(cornerRadius: compact ? 8 : 8)
            configuration.label
                .font(compact ? LauncherType.controlSelected : LauncherType.controlSelected)
                .lineLimit(1)
                .foregroundStyle(isSelected ? obsidian : (activeHover ? .white : .white.opacity(0.84)))
                .padding(.horizontal, hPad)
                .padding(.vertical, vPad)
                .background(
                    isSelected
                        ? AnyShapeStyle(LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom))
                        : AnyShapeStyle(activeHover ? Color(red: 0.165, green: 0.145, blue: 0.128) : basaltRaised),
                    in: shape
                )
                .overlay(shape.fill(Color.white.opacity(isSelected && activeHover ? 0.10 : 0)))
                .overlay(
                    shape.stroke(
                        isSelected
                            ? Color.white.opacity(activeHover ? 0.46 : 0.24)
                            : (activeHover ? spice.opacity(0.46) : Color.white.opacity(0.12)),
                        lineWidth: 1
                    )
                )
                .shadow(color: isSelected && activeHover ? spice.opacity(0.28) : .clear, radius: 6, x: 0, y: 2)
                .contentShape(shape)
                .opacity(isEnabled ? 1.0 : 0.45)
                .scaleEffect(configuration.isPressed && isEnabled ? 0.98 : 1.0)
                .animation(.easeInOut(duration: 0.14), value: hovered)
                .onHover { hovered = $0 }
                .pointerStyle(.link)
        }
    }
}

struct HaytTextFieldChrome: ViewModifier {
    var minHeight: CGFloat = 28
    @ViewState private var hovered = false
    @Environment(\.isEnabled) private var isEnabled

    func body(content: Content) -> some View {
        content
            .textFieldStyle(.plain)
            .font(.callout)
            .foregroundStyle(isEnabled ? Color.white.opacity(0.94) : Color.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .frame(minHeight: minHeight)
            .background(
                hovered && isEnabled ? Color(red: 0.145, green: 0.130, blue: 0.116) : basaltRaised,
                in: RoundedRectangle(cornerRadius: 8)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(hovered && isEnabled ? spice.opacity(0.38) : Color.white.opacity(0.13), lineWidth: 1)
            )
            .opacity(isEnabled ? 1.0 : 0.45)
            .animation(.easeInOut(duration: 0.14), value: hovered)
            .onHover { hovered = $0 }
    }
}

extension View {
    func haytTextField(minHeight: CGFloat = 28) -> some View {
        modifier(HaytTextFieldChrome(minHeight: minHeight))
    }
}

struct HaytSegment<Value: Hashable>: Identifiable {
    let value: Value
    let label: String
    var id: Value { value }
}

struct HaytSegmentedControl<Value: Hashable>: View {
    let items: [HaytSegment<Value>]
    @Binding var selection: Value
    var accessibilityLabel: String = ""
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        HStack(spacing: 3) {
            ForEach(items) { item in
                SegmentButton(
                    label: item.label,
                    selected: selection == item.value,
                    isEnabled: isEnabled
                ) {
                    if selection != item.value {
                        withAnimation(.easeInOut(duration: 0.14)) {
                            selection = item.value
                        }
                    }
                }
            }
        }
        .padding(3)
        .background(basaltRaised, in: RoundedRectangle(cornerRadius: 9))
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.white.opacity(0.11), lineWidth: 1))
        .opacity(isEnabled ? 1.0 : 0.45)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(accessibilityLabel)
    }

    private struct SegmentButton: View {
        let label: String
        let selected: Bool
        let isEnabled: Bool
        let action: () -> Void
        @ViewState private var hovered = false

        var body: some View {
            Button(action: action) {
                Text(label)
                    .font(selected ? LauncherType.controlSelected : LauncherType.control)
                    .lineLimit(1)
                    .foregroundStyle(selected ? obsidian : (hovered && isEnabled ? .white : .white.opacity(0.76)))
                    .padding(.horizontal, 8)
                    .frame(maxWidth: .infinity, minHeight: 24, maxHeight: 24)
                    .background(
                        selected
                            ? AnyShapeStyle(LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom))
                            : AnyShapeStyle(hovered && isEnabled ? Color.white.opacity(0.07) : Color.clear),
                        in: RoundedRectangle(cornerRadius: 6.5)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 6.5)
                            .stroke(selected ? Color.white.opacity(0.24) : Color.clear, lineWidth: 1)
                    )
                    .contentShape(RoundedRectangle(cornerRadius: 6.5))
                    .animation(.easeInOut(duration: 0.14), value: hovered)
            }
            .buttonStyle(.plain)
            .disabled(!isEnabled)
            .onHover { hovered = $0 }
            .pointerStyle(.link)
        }
    }
}

struct LauncherSectionDisclosure<Header: View, Content: View>: View {
    @Binding var isExpanded: Bool
    @ViewBuilder var header: () -> Header
    @ViewBuilder var content: () -> Content
    @ViewState private var hovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.16)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 8) {
                    header()
                    Spacer(minLength: 8)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(isExpanded || hovered ? spiceGlow : .white.opacity(0.58))
                        .rotationEffect(.degrees(isExpanded ? 180 : 0))
                        .animation(.easeInOut(duration: 0.16), value: isExpanded)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(hovered ? Color.white.opacity(0.055) : .clear, in: RoundedRectangle(cornerRadius: 8))
                .contentShape(RoundedRectangle(cornerRadius: 8))
                .animation(.easeInOut(duration: 0.14), value: hovered)
            }
            .buttonStyle(.plain)
            .onHover { hovered = $0 }
            .pointerStyle(.link)

            if isExpanded {
                content()
                    .padding(.top, 8)
            }
        }
    }
}

struct DropdownChoice: Equatable {
    let value: String?
    let label: String
    let disabled: Bool

    init(_ value: String?, _ label: String, disabled: Bool = false) {
        self.value = value
        self.label = label
        self.disabled = disabled
    }
}

struct HaytDropdown: View {
    let items: [DropdownChoice]
    let selection: String?
    var width: CGFloat = 215
    var separatorAfterFirst: Bool = true
    let accessibilityLabel: String
    var disabledTooltip: String? = nil
    let onSelect: (String?) -> Void

    @ViewState private var isOpen = false
    @ViewState private var hovered = false
    @Environment(\.isEnabled) private var isEnabled

    private var effectiveItems: [DropdownChoice] {
        var list = items
        if let sel = selection, !list.contains(where: { $0.value == sel }) {
            list.append(DropdownChoice(sel, sel))
        }
        return list
    }

    private var selectedLabel: String {
        let list = effectiveItems
        if let match = list.first(where: { $0.value == selection }) {
            return match.label
        }
        return list.first?.label ?? ""
    }

    var body: some View {
        let list = effectiveItems
        let activeHover = hovered && isEnabled
        Button {
            if isEnabled {
                isOpen.toggle()
            }
        } label: {
            HStack(spacing: 6) {
                Text(selectedLabel)
                    .font(LauncherType.control)
                    .foregroundStyle(isEnabled ? (activeHover || isOpen ? .white : .white.opacity(0.90)) : .secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 2)
                Image(systemName: "chevron.down")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundStyle(isEnabled ? (isOpen || activeHover ? spiceGlow : .white.opacity(0.62)) : .secondary.opacity(0.6))
                    .rotationEffect(.degrees(isOpen ? 180 : 0))
            }
            .padding(.horizontal, 10)
            .frame(width: width, height: 28)
            .background(
                isOpen
                    ? Color(red: 0.165, green: 0.145, blue: 0.128)
                    : (activeHover ? Color(red: 0.155, green: 0.138, blue: 0.122) : basaltRaised),
                in: RoundedRectangle(cornerRadius: 8)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(
                        isOpen
                            ? spice.opacity(0.55)
                            : (activeHover ? spice.opacity(0.42) : Color.white.opacity(0.12)),
                        lineWidth: 1
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: 8))
            .opacity(isEnabled ? 1.0 : 0.50)
            .animation(.easeInOut(duration: 0.14), value: hovered)
            .animation(.easeInOut(duration: 0.16), value: isOpen)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .pointerStyle(.link)
        .help((!isEnabled ? disabledTooltip : nil) ?? selectedLabel)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityValue(selectedLabel)
        .popover(isPresented: $isOpen, arrowEdge: .bottom) {
            HaytDropdownPopover(
                items: list,
                selection: selection,
                width: width,
                separatorAfterFirst: separatorAfterFirst,
                onSelect: { value in
                    isOpen = false
                    if value != selection {
                        onSelect(value)
                    }
                }
            )
            .padding(8)
            .background(basalt)
            .presentationBackground(basalt)
        }
    }
}

private struct HaytDropdownPopover: View {
    let items: [DropdownChoice]
    let selection: String?
    let width: CGFloat
    let separatorAfterFirst: Bool
    let onSelect: (String?) -> Void

    @ViewState private var highlightedIndex: Int? = nil
    @FocusState private var menuFocused: Bool

    private func firstEnabledIndex() -> Int? {
        items.firstIndex(where: { !$0.disabled })
    }

    private func moveHighlight(step: Int) {
        guard !items.isEmpty else { return }
        let start = highlightedIndex ?? items.firstIndex(where: { $0.value == selection && !$0.disabled }) ?? -1
        for offset in 1...items.count {
            let candidate = (start + step * offset + items.count * 2) % items.count
            if !items[candidate].disabled {
                highlightedIndex = candidate
                return
            }
        }
    }

    var body: some View {
        let rows = VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(items.enumerated()), id: \.offset) { idx, item in
                if separatorAfterFirst && idx == 1 && items.first?.value == nil {
                    Divider()
                        .overlay(Color.white.opacity(0.08))
                        .padding(.vertical, 2)
                }
                HaytDropdownRow(
                    label: item.label,
                    selected: item.value == selection,
                    highlighted: highlightedIndex == idx,
                    disabled: item.disabled,
                    onHoverChanged: { inside in
                        if inside && !item.disabled {
                            highlightedIndex = idx
                        } else if !inside && highlightedIndex == idx {
                            highlightedIndex = nil
                        }
                    }
                ) {
                    onSelect(item.value)
                }
            }
        }
        .frame(minWidth: max(width, 185), maxWidth: max(width + 75, 290))

        Group {
            if items.count > 10 {
                ScrollView {
                    rows
                }
                .frame(maxHeight: 320)
            } else {
                rows
            }
        }
        .focusable()
        .focused($menuFocused)
        .focusEffectDisabled()
        .onAppear {
            highlightedIndex = items.firstIndex(where: { $0.value == selection && !$0.disabled }) ?? firstEnabledIndex()
            menuFocused = true
        }
        .onKeyPress(.downArrow) {
            moveHighlight(step: 1)
            return .handled
        }
        .onKeyPress(.upArrow) {
            moveHighlight(step: -1)
            return .handled
        }
        .onKeyPress(.return) {
            if let idx = highlightedIndex, items.indices.contains(idx), !items[idx].disabled {
                onSelect(items[idx].value)
                return .handled
            }
            return .ignored
        }
    }
}

private struct HaytDropdownRow: View {
    let label: String
    let selected: Bool
    let highlighted: Bool
    let disabled: Bool
    let onHoverChanged: (Bool) -> Void
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: "checkmark")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(selected ? spiceGlow : .clear)
                    .frame(width: 14)
                Text(label)
                    .font(selected ? LauncherType.controlSelected : LauncherType.control)
                    .foregroundStyle(
                        disabled
                            ? Color.secondary.opacity(0.55)
                            : (selected ? spiceGlow : Color.white.opacity(0.92))
                    )
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                highlighted && !disabled
                    ? spice.opacity(0.14)
                    : (selected ? spice.opacity(0.08) : .clear),
                in: RoundedRectangle(cornerRadius: 7)
            )
            .contentShape(RoundedRectangle(cornerRadius: 7))
            .animation(.easeInOut(duration: 0.14), value: highlighted)
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .onHover { onHoverChanged($0) }
        .pointerStyle(.link)
    }
}

struct TelemetryChip: View {
    let text: String
    var icon: String? = nil
    var tint: Color = .white.opacity(0.80)

    var body: some View {
        HStack(spacing: 5) {
            if let icon {
                Image(systemName: icon).font(.caption2.weight(.semibold))
            }
            Text(text).font(.caption.weight(.medium))
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(basaltRaised, in: Capsule())
        .overlay(Capsule().stroke(tint.opacity(0.26), lineWidth: 1))
    }
}

// Crisp sidebar brand mark matching the Hayt app icon.
struct HaytMark: View {
    var size: CGFloat = 28
    var body: some View {
        Canvas { ctx, s in
            let w = s.width, h = s.height
            let rect = CGRect(x: 0.5, y: 0.5, width: w - 1, height: h - 1)
            let tile = Path(roundedRect: rect, cornerRadius: w * 0.24)
            ctx.fill(tile, with: .linearGradient(
                Gradient(colors: [Color(red: 0.16, green: 0.11, blue: 0.07), Color(red: 0.06, green: 0.05, blue: 0.045)]),
                startPoint: CGPoint(x: w, y: 0), endPoint: CGPoint(x: 0, y: h)
            ))
            ctx.drawLayer { layer in
                layer.clip(to: tile)
                // True transparent-cutout crescent sun.
                layer.drawLayer { sunLayer in
                    let sunR = w * 0.16
                    let sunCenter = CGPoint(x: w * 0.67, y: h * 0.31)
                    sunLayer.fill(
                        Path(ellipseIn: CGRect(x: sunCenter.x - sunR, y: sunCenter.y - sunR, width: sunR * 2, height: sunR * 2)),
                        with: .linearGradient(Gradient(colors: [spiceGlow, spice]), startPoint: CGPoint(x: sunCenter.x, y: sunCenter.y - sunR), endPoint: CGPoint(x: sunCenter.x, y: sunCenter.y + sunR))
                    )
                    sunLayer.blendMode = .destinationOut
                    let cutR = sunR * 0.92
                    sunLayer.fill(
                        Path(ellipseIn: CGRect(x: sunCenter.x - cutR - w * 0.055, y: sunCenter.y - cutR - h * 0.05, width: cutR * 2, height: cutR * 2)),
                        with: .color(.black)
                    )
                }
                // Sweeping dune crest
                var dune = Path()
                dune.move(to: CGPoint(x: 0, y: h * 0.72))
                dune.addCurve(to: CGPoint(x: w, y: h * 0.56), control1: CGPoint(x: w * 0.38, y: h * 0.68), control2: CGPoint(x: w * 0.56, y: h * 0.44))
                var fillDune = dune
                fillDune.addLine(to: CGPoint(x: w, y: h))
                fillDune.addLine(to: CGPoint(x: 0, y: h))
                fillDune.closeSubpath()
                layer.fill(fillDune, with: .linearGradient(Gradient(colors: [spice, copper]), startPoint: CGPoint(x: w * 0.65, y: h * 0.5), endPoint: CGPoint(x: w * 0.3, y: h)))
                layer.stroke(dune, with: .color(spiceGlow.opacity(0.9)), lineWidth: max(1, w * 0.045))
            }
            ctx.stroke(tile, with: .color(spiceGlow.opacity(0.32)), lineWidth: 1)
        }
        .frame(width: size, height: size)
    }
}

/// Branded Fluxer vector mark (#4641D9 circle with white wave emblem).
struct FluxerMark: View {
    var size: CGFloat = 16
    var body: some View {
        Canvas { ctx, s in
            let w = s.width, h = s.height
            let circle = Path(ellipseIn: CGRect(x: 0.5, y: 0.5, width: w - 1, height: h - 1))
            ctx.fill(circle, with: .color(Color(red: 0.275, green: 0.255, blue: 0.851)))
            var wave = Path()
            wave.move(to: CGPoint(x: w * 0.23, y: h * 0.56))
            wave.addCurve(
                to: CGPoint(x: w * 0.50, y: h * 0.50),
                control1: CGPoint(x: w * 0.28, y: h * 0.34),
                control2: CGPoint(x: w * 0.42, y: h * 0.36)
            )
            wave.addCurve(
                to: CGPoint(x: w * 0.77, y: h * 0.44),
                control1: CGPoint(x: w * 0.58, y: h * 0.64),
                control2: CGPoint(x: w * 0.72, y: h * 0.66)
            )
            ctx.stroke(
                wave,
                with: .color(.white),
                style: StrokeStyle(lineWidth: max(1.6, w * 0.145), lineCap: .round, lineJoin: .round)
            )
        }
        .frame(width: size, height: size)
    }
}

/// Branded GitHub Invertocat vector mark (crisp monochrome white silhouette).
struct GitHubMark: View {
    var size: CGFloat = 16
    var body: some View {
        Canvas { ctx, s in
            let sx = s.width / 24.0
            let sy = s.height / 24.0
            func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * sx, y: y * sy) }
            var p = Path()
            p.move(to: pt(12, 1.5))
            p.addCurve(to: pt(1.5, 12.1), control1: pt(6.2, 1.5), control2: pt(1.5, 6.2))
            p.addCurve(to: pt(8.7, 22.1), control1: pt(1.5, 16.8), control2: pt(4.5, 20.8))
            p.addCurve(to: pt(9.4, 21.5), control1: pt(9.2, 22.2), control2: pt(9.4, 21.9))
            p.addLine(to: pt(9.4, 19.3))
            p.addCurve(to: pt(5.8, 17.8), control1: pt(6.5, 19.9), control2: pt(5.9, 18.0))
            p.addCurve(to: pt(4.6, 16.4), control1: pt(5.3, 16.6), control2: pt(4.6, 16.4))
            p.addCurve(to: pt(4.7, 16.1), control1: pt(3.7, 15.8), control2: pt(4.7, 16.1))
            p.addCurve(to: pt(6.4, 17.3), control1: pt(5.7, 16.2), control2: pt(6.2, 17.0))
            p.addCurve(to: pt(9.5, 18.1), control1: pt(7.3, 18.8), control2: pt(8.8, 18.4))
            p.addCurve(to: pt(10.1, 16.7), control1: pt(9.6, 17.4), control2: pt(9.8, 17.0))
            p.addCurve(to: pt(5.6, 11.7), control1: pt(7.8, 16.4), control2: pt(5.6, 15.5))
            p.addCurve(to: pt(6.6, 8.9), control1: pt(5.6, 10.6), control2: pt(6.0, 9.7))
            p.addCurve(to: pt(6.7, 6.2), control1: pt(6.5, 8.6), control2: pt(6.2, 7.6))
            p.addCurve(to: pt(9.6, 7.4), control1: pt(6.7, 6.2), control2: pt(7.5, 5.9))
            p.addCurve(to: pt(14.4, 7.4), control1: pt(11.1, 7.0), control2: pt(12.9, 7.0))
            p.addCurve(to: pt(17.3, 6.2), control1: pt(16.5, 5.9), control2: pt(17.3, 6.2))
            p.addCurve(to: pt(17.4, 8.9), control1: pt(17.8, 7.6), control2: pt(17.5, 8.6))
            p.addCurve(to: pt(18.4, 11.7), control1: pt(18.0, 9.7), control2: pt(18.4, 10.6))
            p.addCurve(to: pt(13.9, 16.7), control1: pt(18.4, 15.5), control2: pt(16.2, 16.4))
            p.addCurve(to: pt(14.7, 18.6), control1: pt(14.3, 17.1), control2: pt(14.7, 17.8))
            p.addLine(to: pt(14.7, 21.5))
            p.addCurve(to: pt(15.4, 22.1), control1: pt(14.7, 21.9), control2: pt(14.9, 22.2))
            p.addCurve(to: pt(22.5, 12.1), control1: pt(19.5, 20.8), control2: pt(22.5, 16.8))
            p.addCurve(to: pt(12, 1.5), control1: pt(22.5, 6.2), control2: pt(17.8, 1.5))
            p.closeSubpath()
            ctx.fill(p, with: .color(.white.opacity(0.92)))
        }
        .frame(width: size, height: size)
    }
}

/// Branded Radicle pixel-art seedling vector mark (#5555FF).
struct RadicleMark: View {
    var size: CGFloat = 16
    private static let pixels: [(Int, Int)] = [
        (1, 1), (2, 1), (6, 1), (7, 1),
        (1, 2), (2, 2), (3, 2), (5, 2), (6, 2), (7, 2),
        (2, 3), (3, 3), (4, 3), (5, 3), (6, 3),
        (4, 4),
        (4, 5),
        (3, 6), (4, 6), (5, 6),
        (2, 7), (4, 7), (6, 7),
    ]
    var body: some View {
        Canvas { ctx, s in
            let cell = s.width / 9.0
            let radBlue = Color(red: 0.333, green: 0.333, blue: 1.0)
            for (x, y) in Self.pixels {
                let r = CGRect(x: CGFloat(x) * cell, y: CGFloat(y) * cell, width: cell + 0.15, height: cell + 0.15)
                ctx.fill(Path(r), with: .color(radBlue))
            }
        }
        .frame(width: size, height: size)
    }
}

// Minimal obsidian-and-amber backdrop for the Play hero card (brand mark stays in the sidebar).
struct DunesHorizon: View {
    var body: some View {
        ZStack {
            LinearGradient(
                colors: [
                    basalt,
                    obsidian,
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            RadialGradient(
                colors: [
                    spice.opacity(0.11),
                    copper.opacity(0.05),
                    .clear,
                ],
                center: .topTrailing,
                startRadius: 10,
                endRadius: 340
            )
        }
    }
}
