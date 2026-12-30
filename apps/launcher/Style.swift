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
