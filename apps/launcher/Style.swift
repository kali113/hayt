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
        configuration.label
            .font(.headline.weight(.semibold))
            .foregroundStyle(obsidian)
            .padding(.horizontal, 22)
            .frame(height: 40)
            .background(
                LinearGradient(colors: [spiceGlow, spice], startPoint: .top, endPoint: .bottom),
                in: Capsule()
            )
            .overlay(Capsule().stroke(.white.opacity(0.22), lineWidth: 1))
            .shadow(color: spice.opacity(configuration.isPressed ? 0.10 : 0.22), radius: 12, x: 0, y: 4)
            .opacity(configuration.isPressed ? 0.86 : 1)
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
    }
}

struct SecondaryCapsule: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.white.opacity(0.90))
            .padding(.horizontal, 16)
            .frame(height: 40)
            .background(basaltRaised.opacity(configuration.isPressed ? 0.95 : 0.85), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.14), lineWidth: 1))
            .scaleEffect(configuration.isPressed ? 0.985 : 1.0)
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
