// Runs the cases `emit::halves_fuzz_tests` wrote against the console's results
// (tools/tests/halves-fuzz.sh). Arguments: the directory, dispatches a case.
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
      !device.name.contains("Paravirtual") else {
    print("halves-fuzz: no Apple Silicon Metal device; skipping")
    exit(0)
}
let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let runs = Int(CommandLine.arguments[2])!
let queue = device.makeCommandQueue()!
let list = try! String(contentsOf: dir.appendingPathComponent("list"), encoding: .utf8)
var failed = 0, ran = 0
for line in list.split(separator: "\n") {
    autoreleasepool {
        let f = line.split(separator: " ").map(String.init)
        let (seed, name, threads, groups, per) = (f[0], f[1], Int(f[2])!, Int(f[3])!, Int(f[4])!)
        let want = try! Data(contentsOf: dir.appendingPathComponent("\(seed).want"))
        let pipeline: MTLComputePipelineState
        do {
            let data = try Data(contentsOf: dir.appendingPathComponent("\(seed)-\(name).metallib"))
            let library = try device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
            pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "main")!)
        } catch {
            print("halves-fuzz: FAIL seed \(seed) \(name): pipeline: \(error)")
            failed += 1
            return
        }
        ran += 1
        var wrong: [Int] = []
        var first = ""
        for _ in 0..<runs {
            let out = device.makeBuffer(length: groups * per * 4, options: .storageModeShared)!
            let words = out.contents().bindMemory(to: UInt32.self, capacity: groups * per)
            for i in 0..<groups * per { words[i] = UInt32(truncatingIfNeeded: i) &* 0x9E37_79B1 ^ 0x5A5A }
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
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if cb.status != .completed {
                print("halves-fuzz: GPU ERROR seed \(seed) \(name): \(String(describing: cb.error))")
                exit(3)
            }
            var count = 0
            want.withUnsafeBytes { raw in
                let w = raw.bindMemory(to: UInt32.self)
                for i in 0..<groups * per where words[i] != w[i] {
                    count += 1
                    if ProcessInfo.processInfo.environment["HAYT_FUZZ_DETAIL"] != nil && count <= 40 {
                        print("  group \(i / per) page \(i % per / threads) element \(i % per % threads): \(words[i]) for \(w[i])")
                    }
                    if first == "" { first = "group \(i / per) page \(i % per / threads) element \(i % per % threads): \(words[i]) for \(w[i])" }
                }
            }
            wrong.append(count)
        }
        if wrong.contains(where: { $0 != 0 }) {
            print("halves-fuzz: FAIL seed \(seed) \(name) (\(threads) threads): wrong dwords a run \(wrong); \(first)")
            failed += 1
        }
    }
}
print("halves-fuzz: ran \(ran), failed \(failed)")
exit(failed == 0 ? 0 : 1)
