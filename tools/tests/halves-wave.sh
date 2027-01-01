#!/bin/sh
# A console wave of 64 run as two 32-lane host waves keeps the console's order
# (hayt-shader emit::halves_wave_tests): each program 16 times over 512 groups on
# the GPU against what the console gives. Skips without an Apple GPU.
# With `time` as the argument: what the meetings cost instead (a quiet Mac).
set -eu
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::halves_wave_tests::writes_halves_wave_metallibs -- --ignored --exact --nocapture >"$tmp/dump.log" 2>&1 || { cat "$tmp/dump.log"; exit 1; }
[ -z "${VERBOSE:-}" ] || cat "$tmp/dump.log"

cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
      !device.name.contains("Paravirtual") else {
    print("halves-wave: no Apple Silicon Metal device; skipping")
    exit(0)
}
let dir = CommandLine.arguments[1]
let groups = 512, runs = 16
let queue = device.makeCommandQueue()!
let untouched: UInt32 = 0xA5A5_A5A5

// What the console leaves in dword `n` of group `g`'s 128.
func console(_ name: String, _ g: UInt32, _ n: UInt32) -> UInt32 {
    let x = { (t: UInt32) in 1000 * g + t }
    if name.hasPrefix("wait") {
        return n < 64 ? x(n) : x(n - 64) + x((n - 64) ^ 32)
    }
    // "replace": 7 in the four dwords, and every lane read them before that.
    return n < 4 ? 7 : untouched
}

if CommandLine.arguments.count > 2 {
    // 200 dispatches of 512 groups a buffer, the two of a pair in turn.
    let out = device.makeBuffer(length: groups * 128 * 4, options: .storageModePrivate)!
    let heap = device.makeBuffer(length: 64, options: .storageModeShared)!
    memset(heap.contents(), 0, 64)
    heap.contents().storeBytes(of: out.gpuAddress, toByteOffset: 0, as: UInt64.self)
    heap.contents().storeBytes(of: UInt64(out.length), toByteOffset: 8, as: UInt64.self)
    let top = device.makeBuffer(length: 64, options: .storageModeShared)!
    memset(top.contents(), 0, 64)
    let names = ["time-wait-none", "time-wait", "time-replace", "time-replace-listed"]
    let pipelines = names.map { name -> MTLComputePipelineState in
        let data = try! Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib"))
        let library = try! device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
        return try! device.makeComputePipelineState(function: library.makeFunction(name: "main")!)
    }
    var times = names.map { _ in [Double]() }
    for _ in 0..<15 {
        for (i, pipeline) in pipelines.enumerated() {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(heap, offset: 0, index: 0)
            enc.setBuffer(heap, offset: 0, index: 1)
            enc.setBuffer(top, offset: 0, index: 2)
            enc.useResource(out, usage: [.read, .write])
            for _ in 0..<200 {
                enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            times[i].append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / 200)
        }
    }
    for (name, t) in zip(names, times) {
        print(String(format: "halves-wave: %@: %.2f us a dispatch (median of 15)", name, t.sorted()[7]))
    }
    exit(0)
}

var failed = false
for name in ["wait-none", "wait", "wait-barrier", "replace", "replace-listed", "replace-barrier", "replace-branch", "replace-branch-listed"] {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib")) else {
        print("halves-wave: \(name): not translated")
        failed = true
        continue
    }
    let library = try! device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
    let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "main")!)
    var wrong: [Int] = []
    for _ in 0..<runs {
        let out = device.makeBuffer(length: groups * 128 * 4, options: .storageModeShared)!
        memset(out.contents(), 0xA5, out.length)
        // The descriptor heap's entry 0 (address, size), which zeroed user data names.
        let heap = device.makeBuffer(length: 64, options: .storageModeShared)!
        memset(heap.contents(), 0, 64)
        heap.contents().storeBytes(of: out.gpuAddress, toByteOffset: 0, as: UInt64.self)
        heap.contents().storeBytes(of: UInt64(out.length), toByteOffset: 8, as: UInt64.self)
        let top = device.makeBuffer(length: 64, options: .storageModeShared)!
        memset(top.contents(), 0, 64)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(heap, offset: 0, index: 0)
        enc.setBuffer(heap, offset: 0, index: 1)
        enc.setBuffer(top, offset: 0, index: 2)
        enc.useResource(out, usage: [.read, .write])
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed, "\(name): \(String(describing: cb.error))")
        let got = out.contents().bindMemory(to: UInt32.self, capacity: groups * 128)
        var count = 0
        for g in 0..<groups {
            for n in 0..<128 where got[g * 128 + n] != console(name, UInt32(g), UInt32(n)) { count += 1 }
        }
        wrong.append(count)
    }
    print("halves-wave: \(name): wrong dwords a run, of \(groups * 128): \(wrong)")
    // The programs without their wait or barrier race by themselves; how often is the GPU's affair.
    if name != "wait-none" && name != "replace" && name != "replace-branch" && wrong.contains(where: { $0 != 0 }) { failed = true }
}
exit(failed ? 1 : 0)
SWIFT
swiftc -O -o "$tmp/check" "$tmp/check.swift"
"$tmp/check" "$tmp" ${1:+"$1"}
