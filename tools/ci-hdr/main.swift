import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let paper = 203.0, scale = 100.0 / 203.0
let options = MTLCompileOptions()
options.preprocessorMacros = ["HDR_OUT": NSNumber(value: 1), "HDR_PQ_LUT": NSNumber(value: 0), "LIFTS": NSNumber(value: 0),
    "SHADOW_LIFT": "0.0f" as NSString, "WHITES": "100.0f" as NSString,
    "PAPER_WHITE": "203.0f" as NSString, "LAYER_SCALE": String(format: "%.6ff", scale) as NSString]
let source = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let library = try! device.makeLibrary(source: source, options: options)
let d = MTLRenderPipelineDescriptor()
d.vertexFunction = library.makeFunction(name: "present_vertex")
d.fragmentFunction = library.makeFunction(name: "overlay_fragment")
d.colorAttachments[0].pixelFormat = .bgr10a2Unorm
d.colorAttachments[0].isBlendingEnabled = true
d.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
d.colorAttachments[0].sourceAlphaBlendFactor = .zero
d.colorAttachments[0].destinationAlphaBlendFactor = .one
let pipeline = try! device.makeRenderPipelineState(descriptor: d)

func pq(_ y: Double) -> Double { let p = pow(max(y, 0), 0.1593017578125); return pow((0.8359375 + 18.8515625 * p) / (1 + 18.6875 * p), 78.84375) }
let white = paper / 10000 * scale

func render(under: Double, grey: Double, alpha: Double) -> Double {
    let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgr10a2Unorm, width: 4, height: 4, mipmapped: false)
    t.usage = [.renderTarget]; t.storageMode = .private
    let target = device.makeTexture(descriptor: t)!
    let o = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
    let over = device.makeTexture(descriptor: o)!
    var px = [UInt8(grey * 255), UInt8(grey * 255), UInt8(grey * 255), UInt8((alpha * 255).rounded())]
    over.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &px, bytesPerRow: 4)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = target
    pass.colorAttachments[0].loadAction = .clear
    let code = pq(under * white)
    pass.colorAttachments[0].clearColor = MTLClearColor(red: code, green: code, blue: code, alpha: 1)
    pass.colorAttachments[0].storeAction = .store
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pipeline)
    enc.setFragmentTexture(over, index: 0)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    let out = device.makeBuffer(length: 256, options: .storageModeShared)!
    let blit = cb.makeBlitCommandEncoder()!
    blit.copy(from: target, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 1, y: 1, z: 0), sourceSize: MTLSize(width: 1, height: 1, depth: 1),
              to: out, destinationOffset: 0, destinationBytesPerRow: 256, destinationBytesPerImage: 256)
    blit.endEncoding()
    cb.commit(); cb.waitUntilCompleted()
    let word = out.contents().load(as: UInt32.self)
    return Double((word >> 10) & 1023)
}

var failed = false
for (under, grey, alpha) in [(1.0, 0.0, 0.5), (1.0, 1.0, 0.5), (3.0, 0.0, 0.25), (0.05, 1.0, 0.5), (0.5, 0.8, 1.0), (2.0, 0.3, 0.0)] {
    let a = (alpha * 255).rounded() / 255, g = Double(UInt8(grey * 255)) / 255
    let mixed = pow(under, 1 / 2.2) * (1 - a) + g * a
    let want = (pq(pow(mixed, 2.2) * white / scale * scale) * 1023).rounded()
    let got = render(under: under, grey: grey, alpha: alpha)
    // What mixing the codes (before this change) gave.
    let old = ((pq(under * white) * (1 - a) + pq(pow(g, 2.2) * white) * a) * 1023).rounded()
    print("under \(under) grey \(grey) alpha \(alpha): got \(got) want \(want) before \(old)")
    if abs(got - want) > 3 { failed = true }
}
exit(failed ? 1 : 0)
