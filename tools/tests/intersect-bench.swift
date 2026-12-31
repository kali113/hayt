// Metal's two ray tracing APIs on one synthetic scene: `intersection_query`
// (what Hayt emits today) against `intersector`. It never starts a game.
// Run: swiftc -O intersect-bench.swift -o intersect-bench && ./intersect-bench
import Foundation
import Metal

let shader = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
struct Hit { float t; uint ids; };
static inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
static inline float rnd(thread uint &s) { s = hash(s + 0x9e3779b9u); return float(s >> 8) / 16777216.0f; }
// kind 0: camera rays. 1: random rays from all over the scene (bounce light).
// 2: rays to the sun from all over the scene (shadows, first hit ends).
static inline ray make_ray(uint2 at, uint kind) {
    uint s = hash(at.x + at.y * 4096u + 1u);
    ray r; r.min_distance = 0.001f; r.max_distance = 1000.0f;
    if (kind == 0) {
        float2 uv = (float2(at) + 0.5f) / float2(1920, 1080) * 2.0f - 1.0f;
        r.origin = float3(0.0f, 30.0f, -130.0f);
        r.direction = normalize(float3(uv.x * 0.9f, -uv.y * 0.5f - 0.2f, 1.0f));
    } else {
        float x = rnd(s), y = rnd(s), z = rnd(s);
        r.origin = float3(x * 200.0f - 100.0f, y * 20.0f, z * 200.0f - 100.0f);
        float a = rnd(s) * 6.2831853f, c = rnd(s) * 2.0f - 1.0f, q = sqrt(1.0f - c * c);
        r.direction = kind == 1 ? float3(q * cos(a), c, q * sin(a)) : normalize(float3(0.4f, 0.8f, 0.3f));
    }
    return r;
}
kernel void with_query(instance_acceleration_structure scene [[buffer(0)]], device Hit *out [[buffer(1)]],
                       constant uint &kind [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.force_opacity(forced_opacity::opaque);
    p.accept_any_intersection(kind == 2);
    intersection_query<instancing, triangle_data> q;
    q.reset(make_ray(at, kind), scene, 0xFFu, p);
    while (q.next()) {}
    Hit h = { -1.0f, 0u };
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        h.t = kind == 2 ? 1.0f : q.get_committed_distance();
        h.ids = kind == 2 ? 0u : q.get_committed_instance_id() * 65536u + q.get_committed_primitive_id();
    }
    out[at.y * 1920 + at.x] = h;
}
kernel void with_intersector(instance_acceleration_structure scene [[buffer(0)]], device Hit *out [[buffer(1)]],
                             constant uint &kind [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    intersector<instancing, triangle_data> i;
    i.assume_geometry_type(geometry_type::triangle);
    i.force_opacity(forced_opacity::opaque);
    i.accept_any_intersection(kind == 2);
    intersection_result<instancing, triangle_data> r = i.intersect(make_ray(at, kind), scene, 0xFFu);
    Hit h = { -1.0f, 0u };
    if (r.type == intersection_type::triangle) {
        h.t = kind == 2 ? 1.0f : r.distance;
        h.ids = kind == 2 ? 0u : r.instance_id * 65536u + r.primitive_id;
    }
    out[at.y * 1920 + at.x] = h;
}
"""

func fail(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }
guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }
guard device.supportsRaytracing else { fail("\(device.name): no ray tracing") }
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

// 8 meshes of 20,000 small triangles each, placed 2,500 times.
var meshes: [MTLAccelerationStructure] = []
for _ in 0..<8 {
    var v: [Float] = []
    for _ in 0..<20000 {
        let c = (random() * 8 - 4, random() * 8, random() * 8 - 4)
        for _ in 0..<3 { v += [c.0 + random() * 0.8 - 0.4, c.1 + random() * 0.8 - 0.4, c.2 + random() * 0.8 - 0.4] }
    }
    let g = MTLAccelerationStructureTriangleGeometryDescriptor()
    g.vertexBuffer = device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared)
    g.vertexStride = 12
    g.triangleCount = 20000
    g.opaque = true
    let d = MTLPrimitiveAccelerationStructureDescriptor()
    d.geometryDescriptors = [g]
    meshes.append(build(d))
}
var instances: [MTLAccelerationStructureInstanceDescriptor] = []
for i in 0..<2500 {
    var d = MTLAccelerationStructureInstanceDescriptor()
    let a = random() * 6.2831853
    let x = Float(i % 50) * 4 - 100 + random() * 3, z = Float(i / 50) * 4 - 100 + random() * 3
    d.transformationMatrix = MTLPackedFloat4x3(columns: (
        MTLPackedFloat3Make(cos(a), 0, -sin(a)), MTLPackedFloat3Make(0, 1, 0),
        MTLPackedFloat3Make(sin(a), 0, cos(a)), MTLPackedFloat3Make(x, random() * 4, z)))
    d.mask = 0xFF
    d.options = .opaque
    d.accelerationStructureIndex = UInt32(i % 8)
    instances.append(d)
}
let top = MTLInstanceAccelerationStructureDescriptor()
top.instancedAccelerationStructures = meshes
top.instanceCount = instances.count
top.instanceDescriptorBuffer = device.makeBuffer(
    bytes: instances, length: instances.count * MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride,
    options: .storageModeShared)
let scene = build(top)

let library: MTLLibrary
do { library = try device.makeLibrary(source: shader, options: nil) } catch { fail("shader: \(error)") }
func pipeline(_ name: String) -> MTLComputePipelineState {
    do { return try device.makeComputePipelineState(function: library.makeFunction(name: name)!) }
    catch { fail("\(name): \(error)") }
}
let pipelines = [pipeline("with_query"), pipeline("with_intersector")]
let rays = 1920 * 1080
let outputs = (0..<2).map { _ in device.makeBuffer(length: rays * 8, options: .storageModeShared)! }

// One command buffer of `passes` dispatches; its GPU time in ms per pass.
func run(_ which: Int, _ kind: UInt32, passes: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder()!
    let p = pipelines[which]
    var k = kind
    e.setComputePipelineState(p)
    e.setAccelerationStructure(scene, bufferIndex: 0)
    e.setBuffer(outputs[which], offset: 0, index: 1)
    e.setBytes(&k, length: 4, index: 2)
    for m in meshes { e.useResource(m, usage: .read) }
    let w = p.threadExecutionWidth
    for _ in 0..<passes {
        e.dispatchThreads(MTLSize(width: 1920, height: 1080, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: w, height: p.maxTotalThreadsPerThreadgroup / w, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { fail("trace: \(err)") }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000 / Double(passes)
}

func median(_ a: [Double]) -> Double { a.sorted()[a.count / 2] }

print("\(device.name), 1920x1080 rays per pass")
print("rays       query ms  intersector ms  intersector is   hits  differ")
for (kind, name) in [(UInt32(0), "camera"), (1, "bounce"), (2, "shadow")] {
    var times: [[Double]] = [[], []]
    _ = run(0, kind, passes: 4); _ = run(1, kind, passes: 4)
    for round in 0..<15 {
        for which in round % 2 == 0 ? [0, 1] : [1, 0] { times[which].append(run(which, kind, passes: 4)) }
    }
    let a = outputs[0].contents().bindMemory(to: (Float, UInt32).self, capacity: rays)
    let b = outputs[1].contents().bindMemory(to: (Float, UInt32).self, capacity: rays)
    var hits = 0, differ = 0
    for i in 0..<rays {
        if a[i].0 >= 0 { hits += 1 }
        if a[i].0 != b[i].0 || a[i].1 != b[i].1 { differ += 1 }
    }
    let q = median(times[0]), n = median(times[1])
    let gain = (q / n - 1) * 100
    print(String(format: "%@ %10.2f %15.2f %13.1f%% %@ %6d %7d",
                 name.padding(toLength: 7, withPad: " ", startingAt: 0) as NSString, q, n, abs(gain),
                 (gain >= 0 ? "faster" : "slower") as NSString, hits, differ))
}
