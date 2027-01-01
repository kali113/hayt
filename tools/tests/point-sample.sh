#!/bin/sh
# Point sampling with a sampler in the program's code, on this Mac's GPU: a
# made-up console program through the product's translator, widths 2 to 4096.
# Its coordinates are i * (1 / width), texel i's edge, which the console rounds
# to texel i. With a sampler that truncates, the translation leaves them alone:
# that run is what every sample did before. Then the same again under Metal's
# API and shader validation. Takes about a minute.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::point_sample_tests::point_sample_dump_fixture -- --ignored --exact >/dev/null

cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

let dir = CommandLine.arguments[1]
guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else {
    print("point-sample: no Apple Silicon Metal device; skipping")
    exit(0)
}
func pipeline(_ name: String) throws -> MTLComputePipelineState {
    let data = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib"))
    let library = try device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
    return try device.makeComputePipelineState(function: library.makeFunction(name: "main")!)
}
let round = try pipeline("round"), trunc = try pipeline("trunc")

// The sampler both programs have in their code: point, clamped.
let sd = MTLSamplerDescriptor()
sd.sAddressMode = .clampToEdge
sd.tAddressMode = .clampToEdge
sd.supportArgumentBuffers = true
let sampler = device.makeSamplerState(descriptor: sd)!

// The heaps as the host lays them out: 16 bytes an entry, 2^21 buffer views
// before the textures. Table: a texture at 0, a buffer to read at 1, one to
// write at 2.
let textures = (1 << 21) * 16
let heap = device.makeBuffer(length: textures + 64, options: .storageModeShared)!
let smpHeap = device.makeBuffer(length: 64, options: .storageModeShared)!
let table = device.makeBuffer(length: 16, options: .storageModeShared)!
table.contents().storeBytes(of: sampler.gpuResourceID, toByteOffset: 0, as: MTLResourceID.self)
// Four dwords of user data, then the static sampler table.
let topAB = device.makeBuffer(length: 32, options: .storageModeShared)!
memset(topAB.contents(), 0, 32)
topAB.contents().storeBytes(of: table.gpuAddress, toByteOffset: 16, as: UInt64.self)

let most = 4096
let input = device.makeBuffer(length: most * 16, options: .storageModeShared)!
let output = device.makeBuffer(length: most * 16, options: .storageModeShared)!
for (at, buffer) in [(1, input), (2, output)] {
    heap.contents().storeBytes(of: buffer.gpuAddress, toByteOffset: at * 16, as: UInt64.self)
    heap.contents().storeBytes(of: UInt64(buffer.length), toByteOffset: at * 16 + 8, as: UInt64.self)
}
let queue = device.makeCommandQueue()!

/// The texel each thread got, its coordinate `(i + offset) * (1 / width)`.
func sample(_ pso: MTLComputePipelineState, _ texture: MTLTexture, _ width: Int, _ offset: Float) -> [Int] {
    let floats = input.contents().bindMemory(to: Float.self, capacity: most * 4)
    let inverse = Float(1) / Float(width)
    for i in 0..<most {
        floats[i * 4] = (Float(i % width) + offset) * inverse
        floats[i * 4 + 1] = 0.5
    }
    memset(output.contents(), 0xff, output.length)
    heap.contents().storeBytes(of: texture.gpuResourceID, toByteOffset: textures, as: MTLResourceID.self)
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pso)
    encoder.setBuffer(heap, offset: 0, index: 0)
    encoder.setBuffer(smpHeap, offset: 0, index: 1)
    encoder.setBuffer(topAB, offset: 0, index: 2)
    encoder.useResource(table, usage: .read)
    encoder.useResource(input, usage: .read)
    encoder.useResource(output, usage: .write)
    encoder.useResource(texture, usage: .read)
    encoder.dispatchThreadgroups(
        MTLSize(width: (width + 31) / 32, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    precondition(commands.status == .completed, "width \(width): \(String(describing: commands.error))")
    let result = output.contents().bindMemory(to: Float.self, capacity: most * 4)
    return (0..<width).map { Int(result[$0 * 4]) }
}

var boundaries = 0, before = 0, after = 0, moved = 0, centres = 0
for width in 2...most {
    autoreleasepool {
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: width, height: 1, mipmapped: false)
        td.usage = .shaderRead
        let texture = device.makeTexture(descriptor: td)!
        var texels = (0..<width).map { Float($0) }
        texture.replace(region: MTLRegionMake2D(0, 0, width, 1), mipmapLevel: 0, withBytes: &texels, bytesPerRow: width * 4)
        boundaries += width
        before += sample(trunc, texture, width, 0).enumerated().filter { $0.element != $0.offset }.count
        after += sample(round, texture, width, 0).enumerated().filter { $0.element != $0.offset }.count
        // A texel's 256th under the edge, which the console leaves in the
        // texel before, and texel centres: neither may move.
        moved += sample(round, texture, width, -1.0 / 256).enumerated().filter { $0.element != max($0.offset - 1, 0) }.count
        centres += sample(round, texture, width, 0.5).enumerated().filter { $0.element != $0.offset }.count
    }
}
print("point-sample: \(boundaries) texel edges: \(before) read another texel before, \(after) after; 1/256 under an edge \(moved) moved; centres \(centres) wrong")
exit(before > 0 && after == 0 && moved == 0 && centres == 0 ? 0 : 1)
SWIFT
swiftc -O "$tmp/check.swift" -o "$tmp/check"
"$tmp/check" "$tmp"
echo "point-sample: with API and shader validation"
if ! MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$tmp/check" "$tmp" >"$tmp/validated" 2>&1 ||
    grep -Eiq 'invalid|out of bounds|validation (error|fail)|failed assertion' "$tmp/validated"; then
    cat "$tmp/validated" | head -50
    exit 1
fi
cat "$tmp/validated"
