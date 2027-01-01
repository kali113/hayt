#!/bin/sh
# Compare the variants of the bridge kernel on a Metal device, without title data. `sh tools/tests/single-clamp.sh
# bench` prints their GPU times at 64, 512 and 4,096 draws instead of testing.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp/clamp.metal" "$tmp/check.swift"; rmdir "$tmp"' EXIT
sed -n '/^static const char \*CLAMP_SOURCE =/,/^    ".*";$/p' bridge/metal/clamp-source.h |
    sed -n 's/^    "\(.*\)\\n";*$/\1/p' > "$tmp/clamp.metal"
cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
precondition(!source.isEmpty, "clamp.metal extraction failed")
guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else {
    print("single-clamp: no Apple Silicon Metal device (paravirtual/headless); skipping GPU dispatch")
    exit(0)
}
let queue = device.makeCommandQueue()!
func pipeline(fast: Bool, mesh: Bool) throws -> MTLComputePipelineState {
    let options = MTLCompileOptions()
    var flags = [String: NSNumber]()
    if fast { flags["FAST_SINGLE_RECORD"] = 1 }
    if mesh { flags["MESH_N00"] = 1 }
    options.preprocessorMacros = flags
    let library = try device.makeLibrary(source: source, options: options)
    return try device.makeComputePipelineState(function: library.makeFunction(name: "clamp_batch")!)
}

let args = device.makeBuffer(length: 32, options: .storageModeShared)!
let output = device.makeBuffer(length: 64, options: .storageModeShared)!
func run(_ pipeline: MTLComputePipelineState, kind: UInt32, count: UInt32, budget: UInt32) -> Data {
    let input: [UInt32] = [3, 2, 1, 0, 0, count]
    input.withUnsafeBytes { args.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    // One ClampJob. Output starts after the budget and a padding word.
    let job: [UInt64] = [args.gpuAddress, args.gpuAddress + 20, 8 | UInt64(kind) << 32,
                         20 | 1 << 32, 1 | 65535 << 32, 32]
    memset(output.contents(), 0xaa, output.length)
    output.contents().storeBytes(of: budget, as: UInt32.self)
    let buffer = queue.makeCommandBuffer()!
    let encoder = buffer.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    job.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
    encoder.setBuffer(output, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    encoder.useResource(args, usage: .read)
    encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    encoder.endEncoding()
    buffer.commit()
    buffer.waitUntilCompleted()
    precondition(buffer.status == .completed)
    return Data(bytes: output.contents(), count: output.length)
}

for mesh in [false, true] {
    let original = try pipeline(fast: false, mesh: mesh)
    let fast = try pipeline(fast: true, mesh: mesh)
    for kind in UInt32(0)...5 {
        for count: UInt32 in [0, 1] {
            for budget: UInt32 in [0, (1 << 27) - 6, (1 << 27) - 1, 1 << 27] {
                let a = run(original, kind: kind, count: count, budget: budget)
                let b = run(fast, kind: kind, count: count, budget: budget)
                precondition(a == b, "kind \(kind), count \(count), budget \(budget), mesh \(mesh)")
            }
        }
    }
}
print("Single-record clamp matches the original kernel on", device.name)

// clamp_draws against clamp_batch given one job at a time, which is the jobs' order.
enum Way { case oneByOne, batch, shortcut, draws }
let original = try pipeline(fast: false, mesh: false)
let shortcut = try pipeline(fast: true, mesh: false)
let library = try device.makeLibrary(source: source, options: nil)
let draws = try device.makeComputePipelineState(function: library.makeFunction(name: "clamp_draws")!)

// `n` jobs of one record, each 32 bytes of the output after 64 of budget words. Returns the output and the GPU's time.
func run(_ way: Way, n: Int, lists: Int, budget: UInt32, count: (Int) -> UInt32) -> (Data, Double) {
    let args = device.makeBuffer(length: 32 * n, options: .storageModeShared)!
    let jobs = device.makeBuffer(length: 48 * n, options: .storageModeShared)!
    let output = device.makeBuffer(length: 64 + 32 * n, options: .storageModeShared)!
    memset(output.contents(), 0, output.length)
    let words = output.contents().assumingMemoryBound(to: UInt32.self)
    words[0] = budget
    for l in 1..<max(lists, 1) { words[4 * l] = budget }
    for i in 0..<n {
        let a = args.contents().advanced(by: 32 * i).assumingMemoryBound(to: UInt32.self)
        a[0] = count(i); a[1] = 1; a[2] = 0; a[3] = 0; a[4] = 0
        let kind = UInt32(i % 5 == 4 ? 1 : 0)
        let list = (i / 7) % lists
        let job = jobs.contents().advanced(by: 48 * i)
        job.storeBytes(of: args.gpuAddress + UInt64(32 * i), as: UInt64.self)
        job.storeBytes(of: 0, toByteOffset: 8, as: UInt64.self)
        let rest: [UInt32] = [UInt32(64 + 32 * i), kind, 20, 1, 0, 65535, 3 << 4, UInt32(4 * list)]
        rest.withUnsafeBytes { job.advanced(by: 16).copyMemory(from: $0.baseAddress!, byteCount: 32) }
    }
    let buffer = queue.makeCommandBuffer()!
    let encoder = buffer.makeComputeCommandEncoder()!
    encoder.setBuffer(output, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    encoder.useResource(args, usage: .read)
    let group = MTLSize(width: 64, height: 1, depth: 1)
    switch way {
    case .oneByOne:
        encoder.setComputePipelineState(original)
        for i in 0..<n {
            encoder.setBuffer(jobs, offset: 48 * i, index: 0)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: group)
        }
    case .batch, .shortcut:
        encoder.setComputePipelineState(way == .batch ? original : shortcut)
        encoder.setBuffer(jobs, offset: 0, index: 0)
        encoder.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: group)
    case .draws:
        encoder.setComputePipelineState(draws)
        encoder.setBuffer(jobs, offset: 0, index: 0)
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: group)
    }
    encoder.endEncoding()
    buffer.commit()
    buffer.waitUntilCompleted()
    precondition(buffer.status == .completed, "\(String(describing: buffer.error))")
    return (Data(bytes: output.contents(), count: output.length), buffer.gpuEndTime - buffer.gpuStartTime)
}

if CommandLine.arguments.count > 2 {
    for n in [64, 512, 4096] {
        for (name, way) in [("clamp_batch", Way.batch), ("single-record shortcut", .shortcut), ("clamp_draws", .draws)] {
            let times = (0..<40).map { _ in run(way, n: n, lists: 1, budget: 0) { _ in 3 }.1 }.sorted()
            print(String(format: "%5d draws  %@: median %.1f us, least %.1f us", n, name, times[20] * 1e6, times[0] * 1e6))
        }
    }
    exit(0)
}

let full: UInt32 = 1 << 27
// Zero, too few for a triangle, and up to the counts clamp: all fit the budget, or none does.
let mixed = { (i: Int) -> UInt32 in [3, 0, 2, 300, 7][i % 5] }
for n in [1, 31, 33, 64, 65, 200] {
    for lists in [1, 3] {
        for budget in [0, full] {
            let a = run(.oneByOne, n: n, lists: lists, budget: budget, count: mixed).0
            let b = run(.draws, n: n, lists: lists, budget: budget, count: mixed).0
            precondition(a == b, "\(n) draws, \(lists) lists, budget \(budget)")
        }
    }
}
// The budget ends inside one SIMD group: the jobs' order decides, and a smaller draw still fits after a cut one.
let uneven = { (i: Int) -> UInt32 in [300, 3000, 30, 3, 600][i % 5] }
for left: UInt32 in [1, 3, 303, 3335, 5000] {
    for lists in [1, 3] {
        let a = run(.oneByOne, n: 31, lists: lists, budget: full - left, count: uneven).0
        let b = run(.draws, n: 31, lists: lists, budget: full - left, count: uneven).0
        precondition(a == b, "\(left) left, \(lists) lists")
    }
}
// Across groups the order is the GPU's, as between the batch's threadgroups: exactly as many run as fit.
for _ in 0..<20 {
    let n = 4096, fit = 1000
    let out = run(.draws, n: n, lists: 1, budget: full - UInt32(3 * fit)) { _ in 3 }.0
    out.withUnsafeBytes { raw in
        let w = raw.bindMemory(to: UInt32.self)
        let kept = (0..<n).filter { w[16 + 8 * $0] != 0 }.count
        precondition(w[0] == full && w[1] == UInt32(n - fit) && kept == fit, "budget \(w[0]), cuts \(w[1]), kept \(kept)")
    }
}
print("clamp_draws matches clamp_batch on", device.name)
SWIFT
swift "$tmp/check.swift" "$tmp/clamp.metal" "$@"
