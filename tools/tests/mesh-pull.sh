#!/bin/sh
# Mesh programs run as compute (HAYT_METAL_MESH_PULL, Apple GPU families 7 and 8) against the
# mesh route on the GPU: the same pixels and the same depth bit for bit, one route's depth passing
# the other's equal test, indirect and direct draws, several in one pass, and a ring too small.
# For a plain mesh program, one with clip distances, and that one linked with its pixel program
# (the mesh route draws the linked pair, the other route the two programs made each by itself),
# and the clipped one without the output its pixel program does not read.
# Skips on hosts without a Metal device that draws meshes (CI's paravirtual runners).
set -eu
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::mesh_pull_tests::writes_mesh_pull_metallibs -- --ignored --exact >/dev/null

cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
      !device.name.contains("Paravirtual") else {
    print("mesh-pull: no Apple Silicon Metal device; skipping")
    exit(0)
}
let dir = CommandLine.arguments[1]
func function(_ name: String) -> MTLFunction {
    let data = try! Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib"))
    let library = try! device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
    return library.makeFunction(name: "main")!
}
let prep = try! device.makeComputePipelineState(function: function("prep"))
let size = 128

// The kind tested now: its programs' names, and the bytes of a vertex in the ring.
struct Kind { var name: String; var prefix: String; var stride: UInt32 }
let kinds = [Kind(name: "plain", prefix: "", stride: 32), Kind(name: "clip distances", prefix: "clip-", stride: 64),
             Kind(name: "linked pair", prefix: "linked-", stride: 64),
             Kind(name: "unread outputs left out", prefix: "lean-", stride: 48)]
var stride: UInt32 = 0
var kernel: MTLComputePipelineState! = nil
var meshPipeline: MTLRenderPipelineState! = nil
var pullPipeline: MTLRenderPipelineState! = nil

func use(_ kind: Kind) {
    stride = kind.stride
    kernel = try! device.makeComputePipelineState(function: function(kind.prefix + "kernel"))

    let meshDescriptor = MTLMeshRenderPipelineDescriptor()
    meshDescriptor.meshFunction = function(kind.prefix + "mesh")
    meshDescriptor.fragmentFunction = function(kind.prefix + "mesh-pixel")
    meshDescriptor.colorAttachments[0].pixelFormat = .rgba32Float
    meshDescriptor.depthAttachmentPixelFormat = .depth32Float
    meshPipeline = try! device.makeRenderPipelineState(descriptor: meshDescriptor, options: []).0

    let pullDescriptor = MTLRenderPipelineDescriptor()
    pullDescriptor.vertexFunction = function(kind.prefix + "vertex")
    pullDescriptor.fragmentFunction = function(kind.prefix + "pixel")
    pullDescriptor.colorAttachments[0].pixelFormat = .rgba32Float
    pullDescriptor.depthAttachmentPixelFormat = .depth32Float
    pullPipeline = try! device.makeRenderPipelineState(descriptor: pullDescriptor)
}

func depthState(_ compare: MTLCompareFunction, _ write: Bool) -> MTLDepthStencilState {
    let d = MTLDepthStencilDescriptor()
    d.depthCompareFunction = compare
    d.isDepthWriteEnabled = write
    return device.makeDepthStencilState(descriptor: d)!
}
let less = depthState(.less, true)
let equal = depthState(.equal, false)

func texture(_ format: MTLPixelFormat) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: false)
    d.usage = .renderTarget
    d.storageMode = .private
    return device.makeTexture(descriptor: d)!
}
let queue = device.makeCommandQueue()!

// The ring's layout (lower::mesh).
let recordsAt = 256, recordBytes = 64, dataAt = 4096
let threads: UInt32 = 3

// `lone`: an indirect record of (groups, 0, 0), which the host counts as (groups, 1, 1).
struct Draw { var groups: UInt32; var indirect: Bool; var lone = false }

func shared(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }

// The draws' records as the title writes them: groups x, y, z.
func records(_ draws: [Draw]) -> MTLBuffer {
    let b = shared(12 * draws.count)
    let p = b.contents().bindMemory(to: UInt32.self, capacity: 3 * draws.count)
    for (i, d) in draws.enumerated() { p[3 * i] = d.groups; p[3 * i + 1] = d.lone ? 0 : 1; p[3 * i + 2] = d.lone ? 0 : 1 }
    return b
}

// The kernels of `draws` before their pass, as the host records them.
func compute(_ cb: MTLCommandBuffer, _ draws: [Draw], _ title: MTLBuffer, _ ring: MTLBuffer, _ dataBytes: Int) {
    let fill = cb.makeBlitCommandEncoder()!
    fill.fill(buffer: ring, range: 0..<4, value: 0)
    fill.endEncoding()
    let c = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    c.useResource(ring, usage: [.read, .write])
    c.useResource(title, usage: .read)
    c.setComputePipelineState(prep)
    for (i, d) in draws.enumerated() {
        var args = [UInt8](repeating: 0, count: 64)
        let most = d.groups == 0 ? 0 : UInt32(dataBytes - Int(stride)) / (threads * (stride + 12))
        let constants: [UInt32] = [UInt32(recordsAt + recordBytes * i), UInt32(dataAt), UInt32(dataBytes), threads, stride,
                                   most, d.indirect ? 0 : d.groups, d.indirect ? (d.lone ? 2 : 1) : 0,
                                   0, UInt32(dataBytes), 0, 0]
        let record = d.indirect ? title.gpuAddress + UInt64(12 * i) : ring.gpuAddress
        let at = ring.gpuAddress
        args.withUnsafeMutableBytes { raw in
            constants.withUnsafeBytes { raw.copyMemory(from: $0) }
            raw.storeBytes(of: record, toByteOffset: 48, as: UInt64.self)
            raw.storeBytes(of: at, toByteOffset: 56, as: UInt64.self)
        }
        c.setBytes(&args, length: args.count, index: 2)
        c.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        // (In the draws' order here, so the test knows which draw finds no room.)
        c.memoryBarrier(scope: .buffers)
    }
    c.setComputePipelineState(kernel)
    for i in draws.indices {
        let record = recordsAt + recordBytes * i
        var args: [UInt64] = [ring.gpuAddress + UInt64(record), ring.gpuAddress]
        c.setBytes(&args, length: 16, index: 2)
        c.dispatchThreadgroups(indirectBuffer: ring, indirectBufferOffset: record + 16,
                               threadsPerThreadgroup: MTLSize(width: Int(threads), height: 1, depth: 1))
    }
    c.endEncoding()
}

enum Route { case mesh, pull }

func render(_ cb: MTLCommandBuffer, _ route: Route, _ draws: [Draw], _ title: MTLBuffer, _ ring: MTLBuffer,
            _ color: MTLTexture, _ depth: MTLTexture, _ state: MTLDepthStencilState, keepDepth: Bool) {
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = color
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].storeAction = .store
    pass.depthAttachment.texture = depth
    pass.depthAttachment.loadAction = keepDepth ? .load : .clear
    pass.depthAttachment.clearDepth = 1
    pass.depthAttachment.storeAction = .store
    let r = cb.makeRenderCommandEncoder(descriptor: pass)!
    r.setDepthStencilState(state)
    switch route {
    case .mesh:
        r.setRenderPipelineState(meshPipeline)
        for (i, d) in draws.enumerated() {
            let one = MTLSize(width: 1, height: 1, depth: 1)
            let group = MTLSize(width: Int(threads), height: 1, depth: 1)
            if d.indirect && !d.lone {
                r.drawMeshThreadgroups(indirectBuffer: title, indirectBufferOffset: 12 * i,
                                       threadsPerObjectThreadgroup: one, threadsPerMeshThreadgroup: group)
            } else if d.groups > 0 {
                r.drawMeshThreadgroups(MTLSize(width: Int(d.groups), height: 1, depth: 1),
                                       threadsPerObjectThreadgroup: one, threadsPerMeshThreadgroup: group)
            }
        }
    case .pull:
        r.setRenderPipelineState(pullPipeline)
        r.useResource(ring, usage: .read, stages: .vertex)
        var at = ring.gpuAddress
        r.setVertexBytes(&at, length: 8, index: 2)
        for i in draws.indices {
            r.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: ring, indexBufferOffset: 0,
                                    indirectBuffer: ring, indirectBufferOffset: recordsAt + recordBytes * i + 32)
        }
    }
    r.endEncoding()
}

func read(_ cb: MTLCommandBuffer, _ t: MTLTexture, _ pixelBytes: Int) -> MTLBuffer {
    let out = shared(size * size * pixelBytes)
    let b = cb.makeBlitCommandEncoder()!
    b.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
           sourceSize: MTLSize(width: size, height: size, depth: 1), to: out, destinationOffset: 0,
           destinationBytesPerRow: size * pixelBytes, destinationBytesPerImage: size * size * pixelBytes)
    b.endEncoding()
    return out
}

func finish(_ cb: MTLCommandBuffer) {
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "command buffer: \(String(describing: cb.error))")
}

func data(_ b: MTLBuffer) -> Data { Data(bytes: b.contents(), count: b.length) }

func frame(_ route: Route, _ draws: [Draw], _ ringBytes: Int, _ dataBytes: Int) -> (Data, Data, MTLBuffer) {
    let ring = shared(ringBytes)
    memset(ring.contents(), 0xAB, ring.length)
    memset(ring.contents(), 0, dataAt)
    let title = records(draws)
    let color = texture(.rgba32Float), depth = texture(.depth32Float)
    let cb = queue.makeCommandBuffer()!
    if route == .pull { compute(cb, draws, title, ring, dataBytes) }
    render(cb, route, draws, title, ring, color, depth, less, keepDepth: false)
    let c = read(cb, color, 16), z = read(cb, depth, 4)
    finish(cb)
    return (data(c), data(z), ring)
}

func covered(_ depth: Data) -> Int {
    depth.withUnsafeBytes { $0.bindMemory(to: Float.self).filter { $0 != 1 }.count }
}
func overflows(_ ring: MTLBuffer) -> UInt32 { ring.contents().load(fromByteOffset: 4, as: UInt32.self) }

var failed = 0
var testing = ""
func check(_ ok: Bool, _ what: String) {
    if !ok { print("mesh-pull: FAILED: \(testing): \(what)"); failed += 1 }
}

var pixels: [Int] = []
for kind in kinds {
    use(kind)
    testing = kind.name
    let draws = [Draw(groups: 1, indirect: true), Draw(groups: 3, indirect: true), Draw(groups: 0, indirect: true),
                 Draw(groups: 2, indirect: false), Draw(groups: 1, indirect: true, lone: true),
                 Draw(groups: 4, indirect: true)]
    let big = 1 << 16
    let mesh = frame(.mesh, draws, dataAt + big, big)
    pixels.append(covered(mesh.1))
    let pull = frame(.pull, draws, dataAt + big, big)
    check(covered(mesh.1) > 1000, "the mesh route drew (\(covered(mesh.1)) pixels)")
    check(mesh.0 == pull.0, "the same colour")
    check(mesh.1 == pull.1, "the same depth")
    check(overflows(pull.2) == 0, "nothing overflowed")

    // One route's depth, the other's colour pass with an equal test: every covered pixel passes.
    for (first, then) in [(Route.mesh, Route.pull), (Route.pull, Route.mesh)] {
        let ring = shared(dataAt + big)
        memset(ring.contents(), 0, ring.length)
        let title = records(draws)
        let color = texture(.rgba32Float), depth = texture(.depth32Float)
        let cb = queue.makeCommandBuffer()!
        compute(cb, draws, title, ring, big)
        render(cb, first, draws, title, ring, color, depth, less, keepDepth: false)
        render(cb, then, draws, title, ring, color, depth, equal, keepDepth: true)
        let c = read(cb, color, 16)
        finish(cb)
        check(data(c) == mesh.0, "an equal-depth colour pass of the \(then) route over the \(first) route's depth")
    }

    // A ring with room for the first two draws' 1 and 3 groups and not the 4 of the last: 3 threads *
    // (stride + 12) bytes + stride a draw, claimed in whole 64 bytes.
    let need = { (groups: Int) in (groups * 3 * (Int(stride) + 12) + Int(stride) + 63) / 64 * 64 }
    let tiny = need(1) + need(3) + need(2) + need(1) + 16
    let guardBytes = 4096
    // The draw that does not fit comes before the last one, which must still fit: it claims nothing.
    var spill = draws
    spill.swapAt(4, 5)
    let small = frame(.pull, spill, dataAt + tiny + guardBytes, tiny)
    check(overflows(small.2) == 1, "one draw did not fit (\(overflows(small.2)))")
    var fitting = spill
    fitting.remove(at: 4)
    let without = frame(.mesh, fitting, dataAt + big, big)
    check(small.0 == without.0 && small.1 == without.1, "the draws that fit, and nothing of the one that did not")
    let past = Data(bytes: small.2.contents() + dataAt + tiny, count: guardBytes)
    check(past.allSatisfy { $0 == 0xAB }, "nothing written past the ring")
}
// The kinds draw the same triangles, all but the first with a part cut off.
testing = "clipping"
check(pixels[1] < pixels[0], "the distances cut something away (\(pixels))")
check(pixels[1] == pixels[2], "a pair without the distances that never clip draws the same (\(pixels))")
check(pixels[1] == pixels[3], "and so does one without its unread outputs (\(pixels))")

if failed != 0 { exit(1) }
print("mesh-pull: ok (\(device.name), \(pixels) pixels)")
SWIFT

xcrun swiftc -O -o "$tmp/check" "$tmp/check.swift"
MTL_DEBUG_LAYER=1 "$tmp/check" "$tmp"
