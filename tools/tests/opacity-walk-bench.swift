// What a ray walk that leaves out non-opaque triangles costs (foliage, fences,
// glass): Metal's intersector, which Hayt used before c459cc99 and which hits
// them anyway, against the ray query, which passes them over. One made-up
// scene with leaf cards that are not opaque and the same triangles all opaque.
// It never starts a game.
// Run: swiftc -O opacity-walk-bench.swift -o opacity-walk-bench && ./opacity-walk-bench
import Foundation
import Metal

let shader = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
struct Hit { float t; uint ids; };
static inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
static inline float rnd(thread uint &s) { s = hash(s + 0x9e3779b9u); return float(s >> 8) / 16777216.0f; }
// kind 0: camera rays. 1: random rays from all over the scene. 2: rays to the sun, first hit ends.
static inline ray make_ray(uint2 at, uint kind) {
    uint s = hash(at.x + at.y * 4096u + 1u);
    ray r; r.min_distance = 0.001f; r.max_distance = 1000.0f;
    if (kind == 0) {
        float2 uv = (float2(at) + 0.5f) / float2(1920, 1080) * 2.0f - 1.0f;
        r.origin = float3(0.0f, 30.0f, -130.0f);
        r.direction = normalize(float3(uv.x * 0.9f, -uv.y * 0.5f - 0.2f, 1.0f));
    } else {
        float x = rnd(s), y = rnd(s), z = rnd(s);
        r.origin = float3(x * 200.0f - 100.0f, y * 12.0f, z * 200.0f - 100.0f);
        float a = rnd(s) * 6.2831853f, c = rnd(s) * 2.0f - 1.0f, q = sqrt(1.0f - c * c);
        r.direction = kind == 1 ? float3(q * cos(a), c, q * sin(a)) : normalize(float3(0.4f, 0.8f, 0.3f));
    }
    return r;
}
// `ids`: geometry (bit 31: the leaves), instance and triangle.
static inline Hit hit(uint kind, float t, uint geometry, uint instance, uint primitive) {
    Hit h = { kind == 2 ? 1.0f : t, geometry << 31 | (kind == 2 ? 0u : instance * 65536u + primitive) };
    return h;
}
kernel void with_query(instance_acceleration_structure scene [[buffer(0)]], device Hit *out [[buffer(1)]],
                       constant uint &kind [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.set_opacity_cull_mode(opacity_cull_mode::non_opaque);
    p.accept_any_intersection(kind == 2);
    intersection_query<instancing, triangle_data> q;
    q.reset(make_ray(at, kind), scene, 0xFFu, p);
    while (q.next()) {}
    Hit h = { -1.0f, 0u };
    if (q.get_committed_intersection_type() == intersection_type::triangle)
        h = hit(kind, q.get_committed_distance(), q.get_committed_geometry_id(), q.get_committed_instance_id(),
                q.get_committed_primitive_id());
    out[at.y * 1920 + at.x] = h;
}
kernel void with_intersector(instance_acceleration_structure scene [[buffer(0)]], device Hit *out [[buffer(1)]],
                             constant uint &kind [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    intersector<instancing, triangle_data> i;
    i.assume_geometry_type(geometry_type::triangle);
    i.set_opacity_cull_mode(opacity_cull_mode::non_opaque);
    i.accept_any_intersection(kind == 2);
    intersection_result<instancing, triangle_data> r = i.intersect(make_ray(at, kind), scene, 0xFFu);
    Hit h = { -1.0f, 0u };
    if (r.type == intersection_type::triangle)
        h = hit(kind, r.distance, r.geometry_id, r.instance_id, r.primitive_id);
    out[at.y * 1920 + at.x] = h;
}
"""

func fail(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }
guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }
guard device.supportsRaytracing else { print("SKIPPED: \(device.name) has no ray tracing"); exit(0) }
let queue = device.makeCommandQueue()!

// A fixed sequence: the same scene on every Mac and every run.
var seed: UInt64 = 0x2545F4914F6CDD1D
func random() -> Float {
    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17
    return Float(seed >> 40) / Float(1 << 24)
}

func build(_ d: MTLAccelerationStructureDescriptor) -> MTLAccelerationStructure {
    let sizes = device.accelerationStructureSizes(descriptor: d)
    let s = device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
    let scratch = device.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)!
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeAccelerationStructureCommandEncoder()!
    e.build(accelerationStructure: s, descriptor: d, scratchBuffer: scratch, scratchBufferOffset: 0)
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { fail("structure build: \(err)") }
    return s
}

// `count` triangles of about `size` within `spread` of the y axis, `low`..`high` up.
func triangles(_ count: Int, size: Float, spread: Float, low: Float, high: Float) -> [Float] {
    var v: [Float] = []
    for _ in 0..<count {
        let c = ((random() * 2 - 1) * spread, low + random() * (high - low), (random() * 2 - 1) * spread)
        for _ in 0..<3 { v += [c.0 + (random() - 0.5) * size, c.1 + (random() - 0.5) * size, c.2 + (random() - 0.5) * size] }
    }
    return v
}

// 8 trees: a trunk and branches (opaque) and 12,000 leaf cards (their own geometry).
let trees = (0..<8).map { _ in
    (wood: triangles(2000, size: 0.7, spread: 0.4, low: 0, high: 7), leaves: triangles(12000, size: 0.6, spread: 2.5, low: 3, high: 9))
}
let places: [(Float, Float, Float, Float)] = (0..<2500).map { i in
    (random() * 6.2831853, Float(i % 50) * 4 - 100 + random() * 3, random(), Float(i / 50) * 4 - 100 + random() * 3)
}

func makeScene(leavesOpaque: Bool) -> (top: MTLAccelerationStructure, meshes: [MTLAccelerationStructure]) {
    let meshes = trees.map { tree -> MTLAccelerationStructure in
        let geometry = [(tree.wood, true), (tree.leaves, leavesOpaque)].map { part -> MTLAccelerationStructureTriangleGeometryDescriptor in
            let g = MTLAccelerationStructureTriangleGeometryDescriptor()
            g.vertexBuffer = device.makeBuffer(bytes: part.0, length: part.0.count * 4, options: .storageModeShared)
            g.vertexStride = 12
            g.triangleCount = part.0.count / 9
            g.opaque = part.1
            return g
        }
        let d = MTLPrimitiveAccelerationStructureDescriptor()
        d.geometryDescriptors = geometry
        return build(d)
    }
    let instances = places.enumerated().map { i, p -> MTLAccelerationStructureInstanceDescriptor in
        var d = MTLAccelerationStructureInstanceDescriptor()
        let (a, x, y, z) = p
        d.transformationMatrix = MTLPackedFloat4x3(columns: (
            MTLPackedFloat3Make(cos(a), 0, -sin(a)), MTLPackedFloat3Make(0, 1, 0),
            MTLPackedFloat3Make(sin(a), 0, cos(a)), MTLPackedFloat3Make(x, y, z)))
        d.mask = 0xFF
        d.accelerationStructureIndex = UInt32(i % meshes.count)
        return d
    }
    let top = MTLInstanceAccelerationStructureDescriptor()
    top.instancedAccelerationStructures = meshes
    top.instanceCount = instances.count
    top.instanceDescriptorBuffer = device.makeBuffer(
        bytes: instances, length: instances.count * MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride,
        options: .storageModeShared)
    return (build(top), meshes)
}

let library: MTLLibrary
do { library = try device.makeLibrary(source: shader, options: nil) } catch { fail("shader: \(error)") }
func pipeline(_ name: String) -> MTLComputePipelineState {
    do { return try device.makeComputePipelineState(function: library.makeFunction(name: name)!) }
    catch { fail("\(name): \(error)") }
}
let before = pipeline("with_intersector"), after = pipeline("with_query")
// The third is the first again: an A/A control, how far two of the same sit apart.
let pipelines = [before, after, before]
let rays = 1920 * 1080
let outputs = (0..<3).map { _ in device.makeBuffer(length: rays * 8, options: .storageModeShared)! }

// One command buffer of `passes` dispatches; its GPU time in ms per pass.
func run(_ which: Int, _ scene: (top: MTLAccelerationStructure, meshes: [MTLAccelerationStructure]), _ kind: UInt32, passes: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder()!
    let p = pipelines[which]
    var k = kind
    e.setComputePipelineState(p)
    e.setAccelerationStructure(scene.top, bufferIndex: 0)
    e.setBuffer(outputs[which], offset: 0, index: 1)
    e.setBytes(&k, length: 4, index: 2)
    for m in scene.meshes { e.useResource(m, usage: .read) }
    let w = p.threadExecutionWidth
    for _ in 0..<passes {
        e.dispatchThreads(MTLSize(width: 1920, height: 1080, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: w, height: p.maxTotalThreadsPerThreadgroup / w, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { fail("trace: \(err)") }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000 / Double(passes)
}

// The median and the middle half's ends.
func spread(_ a: [Double]) -> (Double, Double, Double) {
    let s = a.sorted()
    return (s[s.count / 2], s[s.count / 4], s[s.count * 3 / 4])
}

print("\(device.name), 1920x1080 rays per pass; GPU ms per pass, median [quartiles] of 21")
print("before: intersector. after: ray query. A/A: before against itself.")
for (title, opaque) in [("leaves not opaque", false), ("all opaque", true)] {
    let scene = makeScene(leavesOpaque: opaque)
    print("== \(title) ==")
    for (kind, name) in [(UInt32(0), "camera"), (1, "bounce"), (2, "shadow")] {
        var times: [[Double]] = [[], [], []]
        for which in 0..<3 { _ = run(which, scene, kind, passes: 4) }
        for round in 0..<21 {
            // Every order in turn.
            let orders = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]]
            for which in orders[round % 6] { times[which].append(run(which, scene, kind, passes: 4)) }
        }
        let a = outputs[0].contents().bindMemory(to: (Float, UInt32).self, capacity: rays)
        let b = outputs[1].contents().bindMemory(to: (Float, UInt32).self, capacity: rays)
        var differ = 0, leavesBefore = 0, leavesAfter = 0
        for i in 0..<rays {
            if a[i].0 != b[i].0 || a[i].1 != b[i].1 { differ += 1 }
            if !opaque && a[i].0 >= 0 && a[i].1 >> 31 == 1 { leavesBefore += 1 }
            if !opaque && b[i].0 >= 0 && b[i].1 >> 31 == 1 { leavesAfter += 1 }
        }
        // Each round's own ratio, so a slow stretch of the Mac cancels.
        let (r, r1, r3) = spread((0..<21).map { times[1][$0] / times[0][$0] })
        let (c, c1, c3) = spread((0..<21).map { times[2][$0] / times[0][$0] })
        let t = times.map(spread)
        print(String(format: "%@ before %6.2f [%.2f %.2f]  after %6.2f [%.2f %.2f]  after/before %.2f [%.2f %.2f]  A/A %.2f [%.2f %.2f]",
                     name, t[0].0, t[0].1, t[0].2, t[1].0, t[1].1, t[1].2, r, r1, r3, c, c1, c3))
        print("       rays that differ \(differ); hits on leaves: before \(leavesBefore), after \(leavesAfter)")
    }
}
