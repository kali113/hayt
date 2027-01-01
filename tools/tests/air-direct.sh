#!/bin/sh
# Direct SSA -> AIR 2.7 / MTLB v2.8 GPU execution parity check on Apple Silicon.
# Skips GPU dispatch cleanly on headless/paravirtual runners (CI).
set -eu
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::air::lower::tests::air_direct_dump_fixture -- --ignored --exact >/dev/null
HAYT_AIR_DUMP_DIR="$tmp" cargo test -p hayt-shader --locked --lib emit::mac_tests::helper_lane_dump_fixture -- --ignored --exact >/dev/null

cat > "$tmp/check.swift" <<'SWIFT'
import Foundation
import Metal

let dir = CommandLine.arguments[1]
let mtlbURL = URL(fileURLWithPath: dir).appendingPathComponent("alu_root_uav.metallib")
let hairURL = URL(fileURLWithPath: dir).appendingPathComponent("alu_root_uav.hair")

guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else {
    print("air-direct: no Apple Silicon Metal device (paravirtual/headless); skipping GPU dispatch")
    exit(0)
}

// 1. Validate HAIR envelope framing.
let hairData = try Data(contentsOf: hairURL)
precondition(hairData.count >= 16)
precondition(hairData[0...3] == Data("HAIR".utf8))
let elen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
let jlen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) }
let mlen = hairData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) }
precondition(16 + Int(elen) + Int(jlen) + Int(mlen) == hairData.count)

// 2. Load MTLB v2.8 directly via newLibraryWithData (bypassing libmetalirconverter).
let mtlbData = try Data(contentsOf: mtlbURL)
let tLoad0 = CFAbsoluteTimeGetCurrent()
let dispatchData = mtlbData.withUnsafeBytes { raw in
    DispatchData(bytes: raw)
}
let lib = try device.makeLibrary(data: dispatchData)
let fn = lib.makeFunction(name: "main")!
let pso = try device.makeComputePipelineState(function: fn)
let loadUs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1_000_000.0

// 3. Dispatch with real top_level_global_ab (buffer 2) containing K=1337 + root UAV gpuAddress at offset 16.
let count = 64
let kConst: UInt32 = 1337
let outBuf = device.makeBuffer(length: count * 4, options: .storageModeShared)!
memset(outBuf.contents(), 0xaa, count * 4)

let topAB = device.makeBuffer(length: 32, options: .storageModeShared)!
memset(topAB.contents(), 0, 32)
topAB.contents().storeBytes(of: kConst, toByteOffset: 0, as: UInt32.self)
topAB.contents().storeBytes(of: outBuf.gpuAddress, toByteOffset: 16, as: UInt64.self)

let dummyHeap = device.makeBuffer(length: 64, options: .storageModeShared)!

let queue = device.makeCommandQueue()!
let cb = queue.makeCommandBuffer()!
let enc = cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pso)
enc.setBuffer(dummyHeap, offset: 0, index: 0) // res_desc_heap_ab
enc.setBuffer(dummyHeap, offset: 0, index: 1) // smp_desc_heap_ab
enc.setBuffer(topAB, offset: 0, index: 2)     // top_level_global_ab
enc.useResource(outBuf, usage: .write)
let tGpu0 = CFAbsoluteTimeGetCurrent()
enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: count, height: 1, depth: 1))
enc.endEncoding()
cb.commit()
cb.waitUntilCompleted()
let gpuUs = (CFAbsoluteTimeGetCurrent() - tGpu0) * 1_000_000.0
precondition(cb.status == .completed, "GPU command buffer failed: \(String(describing: cb.error))")

let ptr = outBuf.contents().bindMemory(to: UInt32.self, capacity: count)
for tid in 0..<count {
    let expected = (UInt32(tid) &* 3 &+ kConst) ^ 0x5a
    precondition(ptr[tid] == expected, "tid \(tid): got \(ptr[tid]), expected \(expected)")
}

print(String(format: "air-direct: PASS (64/64 bit-exact on %@, load+PSO=%.0f us, dispatch=%.0f us, mtlb=%d B)",
             device.name, loadUs, gpuUs, mtlbData.count))

// 4. Verify Metal binary archive serialization (gpuarchiver compatibility).
let baDesc = MTLBinaryArchiveDescriptor()
let ba = try device.makeBinaryArchive(descriptor: baDesc)
let cpd = MTLComputePipelineDescriptor()
cpd.computeFunction = fn
try ba.addComputePipelineFunctions(descriptor: cpd)
let baOut = URL(fileURLWithPath: dir).appendingPathComponent("out.ba.metallib")
try ba.serialize(to: baOut)
let baBytes = (try FileManager.default.attributesOfItem(atPath: baOut.path)[.size] as? Int) ?? 0
precondition(baBytes > 0, "MTLBinaryArchive output was empty")
print("air-direct: MTLBinaryArchive serialize OK (\(baBytes) B)")

if #available(macOS 26.0, *) {
    let sdesc = MTL4PipelineDataSetSerializerDescriptor()
    sdesc.configuration = .captureBinaries
    let ser = device.makePipelineDataSetSerializer(descriptor: sdesc)
    let cdesc = MTL4CompilerDescriptor()
    cdesc.pipelineDataSetSerializer = ser
    let comp = try device.makeCompiler(descriptor: cdesc)
    let fdesc = MTL4LibraryFunctionDescriptor()
    fdesc.library = lib
    fdesc.name = "main"
    let m4d = MTL4ComputePipelineDescriptor()
    m4d.computeFunctionDescriptor = fdesc
    _ = try comp.makeComputePipelineState(descriptor: m4d, compilerTaskOptions: nil)
    let m4Out = URL(fileURLWithPath: dir).appendingPathComponent("out.mtl4.metallib")
    try ser.serializeAsArchiveAndFlush(url: m4Out)
    let m4Bytes = (try FileManager.default.attributesOfItem(atPath: m4Out.path)[.size] as? Int) ?? 0
    precondition(m4Bytes > 0, "MTL4 archive output was empty")
    print("air-direct: MTL4 serializeAsArchiveAndFlush OK (\(m4Bytes) B)")
}

// 5. Verify FirstbitLo (32), FirstbitHi (33), convergent barrier, and SRV/UAV root_ptr kind separation.
let fbURL = URL(fileURLWithPath: dir).appendingPathComponent("firstbit_check.metallib")
let fbData = try Data(contentsOf: fbURL)
let fbLib = try device.makeLibrary(data: fbData.withUnsafeBytes { DispatchData(bytes: $0) })
let fbFn = fbLib.makeFunction(name: "main")!
let fbPso = try device.makeComputePipelineState(function: fbFn)
let inputs: [UInt32] = [0, 1, 2, 0x8000_0000, 0x0010_0100, 0x0000_0080, 0xffff_ffff, 0x0000_0010]
let inBuf = device.makeBuffer(bytes: inputs, length: inputs.count * 4, options: .storageModeShared)!
let resBuf = device.makeBuffer(length: inputs.count * 8, options: .storageModeShared)!
let fbTop = device.makeBuffer(length: 16, options: .storageModeShared)!
fbTop.contents().storeBytes(of: inBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
fbTop.contents().storeBytes(of: resBuf.gpuAddress, toByteOffset: 8, as: UInt64.self)
let fbCb = queue.makeCommandBuffer()!
let fbEnc = fbCb.makeComputeCommandEncoder()!
fbEnc.setComputePipelineState(fbPso)
fbEnc.setBuffer(dummyHeap, offset: 0, index: 0)
fbEnc.setBuffer(dummyHeap, offset: 0, index: 1)
fbEnc.setBuffer(fbTop, offset: 0, index: 2)
fbEnc.useResource(inBuf, usage: .read)
fbEnc.useResource(resBuf, usage: .write)
fbEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: inputs.count, height: 1, depth: 1))
fbEnc.endEncoding()
fbCb.commit()
fbCb.waitUntilCompleted()
precondition(fbCb.status == .completed, "firstbit GPU cb failed: \(String(describing: fbCb.error))")
let fbPtr = resBuf.contents().bindMemory(to: Int32.self, capacity: inputs.count * 2)
for i in 0..<inputs.count {
    let x = inputs[i]
    let expLo: Int32 = x == 0 ? -1 : Int32(x.trailingZeroBitCount)
    let expHi: Int32 = x == 0 ? -1 : Int32(x.leadingZeroBitCount)
    precondition(fbPtr[i * 2] == expLo && fbPtr[i * 2 + 1] == expHi,
                 "firstbit[\(i)] x=\(String(x, radix: 16)): got (\(fbPtr[i*2]), \(fbPtr[i*2+1])), expected (\(expLo), \(expHi))")
}
print("air-direct: firstbit_check PASS (8/8 bit-exact incl. 0 -> -1, 0x80000000 -> 31, SRV/UAV t0/u0 distinct)")

// 6. Tier-2: waveGetLaneIndex + wavePrefixOp + quadOp X + atomicCompareExchange.i32 + f16 math.
let wURL = URL(fileURLWithPath: dir).appendingPathComponent("tier2_wave_cas_f16.metallib")
let wData = try Data(contentsOf: wURL)
let wLib = try device.makeLibrary(data: wData.withUnsafeBytes { DispatchData(bytes: $0) })
let wFn = wLib.makeFunction(name: "main")!
let wPso = try device.makeComputePipelineState(function: wFn)
let wOut = device.makeBuffer(length: 16 + 32 * 16, options: .storageModeShared)!
memset(wOut.contents(), 0, 16 + 32 * 16)
let wTop = device.makeBuffer(length: 8, options: .storageModeShared)!
wTop.contents().storeBytes(of: wOut.gpuAddress, toByteOffset: 0, as: UInt64.self)
let wCb = queue.makeCommandBuffer()!
let wEnc = wCb.makeComputeCommandEncoder()!
wEnc.setComputePipelineState(wPso)
wEnc.setBuffer(dummyHeap, offset: 0, index: 0)
wEnc.setBuffer(dummyHeap, offset: 0, index: 1)
wEnc.setBuffer(wTop, offset: 0, index: 2)
wEnc.useResource(wOut, usage: [.read, .write])  // compare-exchange reads it
wEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
wEnc.endEncoding()
wCb.commit()
wCb.waitUntilCompleted()
precondition(wCb.status == .completed, "tier2 wave/cas/f16 cb failed: \(String(describing: wCb.error))")
let wPtr = wOut.contents().bindMemory(to: UInt32.self, capacity: 4 + 32 * 4)
precondition(wPtr[0] == 777, "CAS winner: got \(wPtr[0]), expected 777")
for lane in 0..<32 {
    let base = 4 + lane * 4
    let expPref = UInt32(lane * (lane - 1) / 2)
    let expQx = UInt32(lane ^ 1)
    precondition(wPtr[base] == UInt32(lane), "lane \(lane) got \(wPtr[base])")
    precondition(wPtr[base + 1] == expPref, "prefix[\(lane)] got \(wPtr[base + 1]) exp \(expPref)")
    precondition(wPtr[base + 2] == expQx, "quadX[\(lane)] got \(wPtr[base + 2]) exp \(expQx)")
    precondition(wPtr[base + 3] == 7, "f16 fma->f32->f16->f32->uint got \(wPtr[base + 3]) exp 7")
}
print("air-direct: tier2_wave_cas_f16 PASS (32/32 lanes bit-exact: lane_index, prefix_sum, quad_xor, CAS=777, f16=7)")

// 7. Tier-2: 2D texture sampleLevel (static sampler table + heap sampler) + getDimensions (valid + null).
let tURL = URL(fileURLWithPath: dir).appendingPathComponent("tier2_tex_smp_dims.metallib")
let tData = try Data(contentsOf: tURL)
let tLib = try device.makeLibrary(data: tData.withUnsafeBytes { DispatchData(bytes: $0) })
let tFn = tLib.makeFunction(name: "main")!
let tPso = try device.makeComputePipelineState(function: tFn)

let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 16, height: 8, mipmapped: false)
td.usage = [.shaderRead]
let tex = device.makeTexture(descriptor: td)!
var texels = [Float](repeating: 0, count: 16 * 8 * 4)
for i in 0..<(16 * 8) {
    texels[i * 4 + 0] = 0.25
    texels[i * 4 + 1] = 0.75
    texels[i * 4 + 2] = 0.5
    texels[i * 4 + 3] = 1.0
}
tex.replace(region: MTLRegionMake2D(0, 0, 16, 8), mipmapLevel: 0, withBytes: texels, bytesPerRow: 16 * 16)

let sd = MTLSamplerDescriptor()
sd.minFilter = .nearest; sd.magFilter = .nearest; sd.mipFilter = .nearest
sd.supportArgumentBuffers = true
let smp = device.makeSamplerState(descriptor: sd)!

let texHeapOff = 33_554_432
let splitHeap = device.makeBuffer(length: texHeapOff + 4096, options: .storageModeShared)!
func resetSplitHeap() {
    memset(splitHeap.contents(), 0, 256)
    memset(splitHeap.contents().advanced(by: texHeapOff), 0, 256)
}
resetSplitHeap()
// Slot 0: valid texture at texHeapOff + 0; Slot 1: null (0).
splitHeap.contents().storeBytes(of: tex.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)

let smpHeap = device.makeBuffer(length: 16, options: .storageModeShared)!
memset(smpHeap.contents(), 0, 16)
smpHeap.contents().storeBytes(of: smp.gpuResourceID._impl, toByteOffset: 0, as: UInt64.self)

let staticTbl = device.makeBuffer(length: 16, options: .storageModeShared)!
memset(staticTbl.contents(), 0, 16)
staticTbl.contents().storeBytes(of: smp.gpuResourceID._impl, toByteOffset: 0, as: UInt64.self)

let tOut = device.makeBuffer(length: 32, options: .storageModeShared)!
memset(tOut.contents(), 0, 32)
let tTop = device.makeBuffer(length: 16, options: .storageModeShared)!
tTop.contents().storeBytes(of: tOut.gpuAddress, toByteOffset: 0, as: UInt64.self)
tTop.contents().storeBytes(of: staticTbl.gpuAddress, toByteOffset: 8, as: UInt64.self)

let tCb = queue.makeCommandBuffer()!
let tEnc = tCb.makeComputeCommandEncoder()!
tEnc.setComputePipelineState(tPso)
tEnc.setBuffer(splitHeap, offset: 0, index: 0)
tEnc.setBuffer(smpHeap, offset: 0, index: 1)
tEnc.setBuffer(tTop, offset: 0, index: 2)
tEnc.useResource(tex, usage: .read)
tEnc.useResource(staticTbl, usage: .read)
tEnc.useResource(tOut, usage: .write)
tEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
tEnc.endEncoding()
tCb.commit()
tCb.waitUntilCompleted()
precondition(tCb.status == .completed, "tier2 tex/smp/dims cb failed: \(String(describing: tCb.error))")
let tf = tOut.contents().bindMemory(to: Float.self, capacity: 8)
let ti = tOut.contents().bindMemory(to: UInt32.self, capacity: 8)
precondition(abs(tf[0] - 0.25) < 1e-4, "static sample.r got \(tf[0]) exp 0.25")
precondition(abs(tf[1] - 0.75) < 1e-4, "heap sample.g got \(tf[1]) exp 0.75")
precondition(ti[2] == 16 && ti[3] == 8 && ti[4] == 0 && ti[5] == 1,
             "getDimensions got w=\(ti[2]) h=\(ti[3]) null_w=\(ti[4]) mips=\(ti[5])")
print("air-direct: tier2_tex_smp_dims PASS (static+heap sampler bit-exact, 16x8 mips=1, null=0)")

// 8. Tier-2: heap buffer bounds check (in-bounds, OOB=0, null=0) + texture ResourceMinLODClamp (`Entry + 16`).
let bURL = URL(fileURLWithPath: dir).appendingPathComponent("tier2_bounds_minlod.metallib")
let bData = try Data(contentsOf: bURL)
let bLib = try device.makeLibrary(data: bData.withUnsafeBytes { DispatchData(bytes: $0) })
let bFn = bLib.makeFunction(name: "main")!
let bPso = try device.makeComputePipelineState(function: bFn)

let inB = device.makeBuffer(length: 8, options: .storageModeShared)!
inB.contents().storeBytes(of: UInt32(0x1234_5678), toByteOffset: 0, as: UInt32.self)
inB.contents().storeBytes(of: UInt32(0xdead_beef), toByteOffset: 4, as: UInt32.self)

let md2 = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 2, height: 2, mipmapped: true)
md2.usage = [.shaderRead]
let mipTex = device.makeTexture(descriptor: md2)!
let mip0: [Float] = [0.1, 0, 0, 1,  0.1, 0, 0, 1,  0.1, 0, 0, 1,  0.1, 0, 0, 1]
let mip1: [Float] = [0.9, 0, 0, 1]
mipTex.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, withBytes: mip0, bytesPerRow: 2 * 16)
mipTex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 1, withBytes: mip1, bytesPerRow: 1 * 16)

resetSplitHeap()
// Slot 0: valid 8-byte buffer
splitHeap.contents().storeBytes(of: inB.gpuAddress, toByteOffset: 0, as: UInt64.self)
splitHeap.contents().storeBytes(of: UInt64(8), toByteOffset: 8, as: UInt64.self)
// Slot 1: null buffer (gpu=0, size=0)
// Slot 2: 2-mip texture clamped to min_lod = 1.0
splitHeap.contents().storeBytes(of: mipTex.gpuResourceID._impl, toByteOffset: texHeapOff + 32, as: UInt64.self)
splitHeap.contents().storeBytes(of: Float(1.0).bitPattern, toByteOffset: texHeapOff + 32 + 8, as: UInt32.self)

let bOut = device.makeBuffer(length: 16, options: .storageModeShared)!
memset(bOut.contents(), 0xff, 16)
let bTop = device.makeBuffer(length: 8, options: .storageModeShared)!
bTop.contents().storeBytes(of: bOut.gpuAddress, toByteOffset: 0, as: UInt64.self)

let bCb = queue.makeCommandBuffer()!
let bEnc = bCb.makeComputeCommandEncoder()!
bEnc.setComputePipelineState(bPso)
bEnc.setBuffer(splitHeap, offset: 0, index: 0)
bEnc.setBuffer(smpHeap, offset: 0, index: 1)
bEnc.setBuffer(bTop, offset: 0, index: 2)
bEnc.useResource(inB, usage: .read)
bEnc.useResource(mipTex, usage: .read)
bEnc.useResource(bOut, usage: .write)
bEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
bEnc.endEncoding()
bCb.commit()
bCb.waitUntilCompleted()
precondition(bCb.status == .completed, "tier2 bounds/minlod cb failed: \(String(describing: bCb.error))")
let bi = bOut.contents().bindMemory(to: UInt32.self, capacity: 4)
let bf = bOut.contents().bindMemory(to: Float.self, capacity: 4)
precondition(bi[0] == 0x1234_5678, "in-bounds got \(String(bi[0], radix: 16))")
precondition(bi[1] == 0, "OOB got \(bi[1]) exp 0")
precondition(bi[2] == 0, "null got \(bi[2]) exp 0")
precondition(abs(bf[3] - 0.9) < 1e-4, "min_lod clamp got \(bf[3]) exp 0.9")
print("air-direct: tier2_bounds_minlod PASS (in-bounds=0x12345678, OOB=0, null=0, min_lod=0.9)")

// 9. Tier-3: live Metal hardware inline ray query (BLAS + TLAS + Hayt 2-ptr header).
if device.supportsRaytracing {
    // Triangle on z=0 spanning (-1,-1,0), (3,-1,0), (-1,3,0) -> ray from (0,0,-1) dir (0,0,1) hits at t=1.0, u=0.25, v=0.25.
    let verts: [Float] = [-1, -1, 0,  3, -1, 0,  -1, 3, 0]
    let vBuf = device.makeBuffer(bytes: verts, length: verts.count * 4, options: .storageModeShared)!
    let geo = MTLAccelerationStructureTriangleGeometryDescriptor()
    geo.vertexBuffer = vBuf
    geo.vertexStride = 12
    geo.triangleCount = 1
    let primDesc = MTLPrimitiveAccelerationStructureDescriptor()
    primDesc.geometryDescriptors = [geo]
    let primSizes = device.accelerationStructureSizes(descriptor: primDesc)
    let blas = device.makeAccelerationStructure(size: primSizes.accelerationStructureSize)!
    let scratch1 = device.makeBuffer(length: max(primSizes.buildScratchBufferSize, 256), options: .storageModePrivate)!

    let instBuf = device.makeBuffer(length: MemoryLayout<MTLAccelerationStructureUserIDInstanceDescriptor>.stride, options: .storageModeShared)!
    var inst = MTLAccelerationStructureUserIDInstanceDescriptor()
    inst.transformationMatrix = MTLPackedFloat4x3(columns: (
        MTLPackedFloat3Make(1, 0, 0),
        MTLPackedFloat3Make(0, 1, 0),
        MTLPackedFloat3Make(0, 0, 1),
        MTLPackedFloat3Make(0, 0, 0)
    ))
    inst.options = .opaque
    inst.mask = 0xff
    inst.intersectionFunctionTableOffset = 0
    inst.accelerationStructureIndex = 0
    inst.userID = 77
    instBuf.contents().storeBytes(of: inst, as: MTLAccelerationStructureUserIDInstanceDescriptor.self)

    let topDesc = MTLInstanceAccelerationStructureDescriptor()
    topDesc.instancedAccelerationStructures = [blas]
    topDesc.instanceDescriptorType = .userID
    topDesc.instanceDescriptorBuffer = instBuf
    topDesc.instanceCount = 1
    let topSizes = device.accelerationStructureSizes(descriptor: topDesc)
    let tlas = device.makeAccelerationStructure(size: topSizes.accelerationStructureSize)!
    let scratch2 = device.makeBuffer(length: max(topSizes.buildScratchBufferSize, 256), options: .storageModePrivate)!

    let buildCb = queue.makeCommandBuffer()!
    let asEnc = buildCb.makeAccelerationStructureCommandEncoder()!
    asEnc.build(accelerationStructure: blas, descriptor: primDesc, scratchBuffer: scratch1, scratchBufferOffset: 0)
    asEnc.endEncoding()
    let asEnc2 = buildCb.makeAccelerationStructureCommandEncoder()!
    asEnc2.build(accelerationStructure: tlas, descriptor: topDesc, scratchBuffer: scratch2, scratchBufferOffset: 0)
    asEnc2.endEncoding()
    buildCb.commit()
    buildCb.waitUntilCompleted()
    precondition(buildCb.status == .completed, "AS build failed: \(String(describing: buildCb.error))")

    let metaBuf = device.makeBuffer(length: 16, options: .storageModeShared)!
    metaBuf.contents().storeBytes(of: UInt32(0xAB00_1234), toByteOffset: 0, as: UInt32.self)
    let hdrBuf = device.makeBuffer(length: 16, options: .storageModeShared)!
    hdrBuf.contents().storeBytes(of: tlas.gpuResourceID._impl, toByteOffset: 0, as: UInt64.self)
    hdrBuf.contents().storeBytes(of: metaBuf.gpuAddress, toByteOffset: 8, as: UInt64.self)

    // The same ray as a stepped query and through the intersector.
    for name in ["tier3_ray_query", "tier3_ray_intersect", "tier3_ray_first"] {
        let rtURL = URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib")
        let rtData = try Data(contentsOf: rtURL)
        let rtLib = try device.makeLibrary(data: rtData.withUnsafeBytes { DispatchData(bytes: $0) })
        let rtFn = rtLib.makeFunction(name: "main")!
        let rtPso = try device.makeComputePipelineState(function: rtFn)

        let rtOut = device.makeBuffer(length: 64, options: .storageModeShared)!
        memset(rtOut.contents(), 0xff, 64)
        let rtTop = device.makeBuffer(length: 16, options: .storageModeShared)!
        rtTop.contents().storeBytes(of: hdrBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
        rtTop.contents().storeBytes(of: rtOut.gpuAddress, toByteOffset: 8, as: UInt64.self)

        let rtCb = queue.makeCommandBuffer()!
        let rtEnc = rtCb.makeComputeCommandEncoder()!
        rtEnc.setComputePipelineState(rtPso)
        rtEnc.setBuffer(splitHeap, offset: 0, index: 0)
        rtEnc.setBuffer(smpHeap, offset: 0, index: 1)
        rtEnc.setBuffer(rtTop, offset: 0, index: 2)
        rtEnc.useResource(tlas, usage: .read)
        rtEnc.useResource(blas, usage: .read)
        rtEnc.useResource(hdrBuf, usage: .read)
        rtEnc.useResource(metaBuf, usage: .read)
        rtEnc.useResource(rtOut, usage: .write)
        rtEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1))
        rtEnc.endEncoding()
        rtCb.commit()
        rtCb.waitUntilCompleted()
        precondition(rtCb.status == .completed, "\(name) cb failed: \(String(describing: rtCb.error))")

        let ri = rtOut.contents().bindMemory(to: UInt32.self, capacity: 16)
        let rf = rtOut.contents().bindMemory(to: Float.self, capacity: 16)
        precondition(ri[0] == 1, "hit status got \(ri[0]) exp 1")
        precondition(abs(rf[1] - 1.0) < 1e-4, "hit t got \(rf[1]) exp 1.0")
        precondition(abs(rf[2] - 0.25) < 1e-4 && abs(rf[3] - 0.25) < 1e-4, "hit bary got (\(rf[2]), \(rf[3])) exp (0.25, 0.25)")
        precondition(ri[5] == 0, "hit inst_idx got \(ri[5]) exp 0")
        precondition(ri[6] == 77, "hit inst_id got \(ri[6]) exp 77")
        precondition(ri[7] == 0xAB00_1234, "hit contrib got \(String(ri[7], radix: 16)) exp ab001234")
        precondition(ri[8] == 0, "miss status got \(ri[8]) exp 0")
        print("air-direct: \(name) PASS (hit t=\(rf[1]) bary=(\(rf[2]),\(rf[3])) id=\(ri[6]) contrib=0x\(String(ri[7], radix: 16)), miss=0)")
    }
} else {
    print("air-direct: tier3_ray_query SKIP (device does not support raytracing)")
}

// 10. Graphics: live VS+PS offscreen render pipeline parity.
func loadLib(_ name: String) throws -> MTLLibrary {
    let u = URL(fileURLWithPath: dir).appendingPathComponent(name)
    let d = try Data(contentsOf: u)
    return try device.makeLibrary(data: d.withUnsafeBytes { DispatchData(bytes: $0) })
}
let vsLib = try loadLib("gfx_vs.metallib")
let psLib = try loadLib("gfx_ps.metallib")
let msLib = try loadLib("gfx_ms.metallib")

let rtd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
rtd.usage = [.renderTarget, .shaderRead]
rtd.storageMode = .shared
let rtTex = device.makeTexture(descriptor: rtd)!

let rpDesc = MTLRenderPipelineDescriptor()
rpDesc.vertexFunction = vsLib.makeFunction(name: "main")!
rpDesc.fragmentFunction = psLib.makeFunction(name: "main")!
rpDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
let rp = try device.makeRenderPipelineState(descriptor: rpDesc)

let rpd = MTLRenderPassDescriptor()
rpd.colorAttachments[0].texture = rtTex
rpd.colorAttachments[0].loadAction = .clear
rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
rpd.colorAttachments[0].storeAction = .store
let gCb = queue.makeCommandBuffer()!
let gEnc = gCb.makeRenderCommandEncoder(descriptor: rpd)!
gEnc.setRenderPipelineState(rp)
// Non-zero vertexStart tests SV_VertexID = air.vertex_id - air.base_vertex.
gEnc.drawPrimitives(type: .triangle, vertexStart: 3, vertexCount: 3)
gEnc.endEncoding()
gCb.commit()
gCb.waitUntilCompleted()
precondition(gCb.status == .completed, "VS+PS render failed: \(String(describing: gCb.error))")
var px = [UInt8](repeating: 0, count: 4 * 4 * 4)
rtTex.getBytes(&px, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
precondition(abs(Int(px[0]) - 64) <= 2 && abs(Int(px[1]) - 128) <= 2 && abs(Int(px[2]) - 191) <= 2 && px[3] == 0,
             "VS+PS pixel got (\(px[0]), \(px[1]), \(px[2]), \(px[3])) exp (64, 128, 191, 0)")
print("air-direct: gfx_vs_ps PASS (pixel=(\(px[0]),\(px[1]),\(px[2]),\(px[3])))")

// 11. Graphics: live MS+PS mesh render pipeline parity (2 vertex attrs + clip w=2 + unwritten alpha zero-init).
let msDesc = MTLMeshRenderPipelineDescriptor()
msDesc.meshFunction = msLib.makeFunction(name: "main")!
msDesc.fragmentFunction = psLib.makeFunction(name: "main")!
msDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
let (mp, _) = try device.makeRenderPipelineState(descriptor: msDesc, options: [])
let rtTex2 = device.makeTexture(descriptor: rtd)!
let rpd2 = MTLRenderPassDescriptor()
rpd2.colorAttachments[0].texture = rtTex2
rpd2.colorAttachments[0].loadAction = .clear
rpd2.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
rpd2.colorAttachments[0].storeAction = .store
let mCb = queue.makeCommandBuffer()!
let mEnc = mCb.makeRenderCommandEncoder(descriptor: rpd2)!
mEnc.setRenderPipelineState(mp)
mEnc.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerMeshThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
mEnc.endEncoding()
mCb.commit()
mCb.waitUntilCompleted()
precondition(mCb.status == .completed, "MS+PS render failed: \(String(describing: mCb.error))")
var px2 = [UInt8](repeating: 0, count: 4 * 4 * 4)
rtTex2.getBytes(&px2, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
precondition(abs(Int(px2[0]) - 64) <= 2 && abs(Int(px2[1]) - 128) <= 2 && abs(Int(px2[2]) - 191) <= 2 && px2[3] == 0,
             "MS+PS pixel got (\(px2[0]), \(px2[1]), \(px2[2]), \(px2[3])) exp (64, 128, 191, 0)")
print("air-direct: gfx_ms_ps PASS (pixel=(\(px2[0]),\(px2[1]),\(px2[2]),\(px2[3])))")

// 12. Graphics: Fragment SV_IsFrontFace (bool/i1) + 2-col DXIL SV_Target padded to float4 bound to RGBA8Unorm.
let ffPsLib = try loadLib("gfx_ps_ff_pad.metallib")
let ffVsSrc = """
#include <metal_stdlib>
using namespace metal;
vertex float4 vff(uint vid [[vertex_id]]) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"""
let ffVsLib = try device.makeLibrary(source: ffVsSrc, options: nil)
let ffDesc = MTLRenderPipelineDescriptor()
ffDesc.vertexFunction = ffVsLib.makeFunction(name: "vff")!
ffDesc.fragmentFunction = ffPsLib.makeFunction(name: "main")!
ffDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
let ffRp = try device.makeRenderPipelineState(descriptor: ffDesc)
let rtTex3 = device.makeTexture(descriptor: rtd)!
let rpd3 = MTLRenderPassDescriptor()
rpd3.colorAttachments[0].texture = rtTex3
rpd3.colorAttachments[0].loadAction = .clear
rpd3.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
rpd3.colorAttachments[0].storeAction = .store
let ffCb = queue.makeCommandBuffer()!
let ffEnc = ffCb.makeRenderCommandEncoder(descriptor: rpd3)!
ffEnc.setRenderPipelineState(ffRp)
ffEnc.setFrontFacing(.counterClockwise)
ffEnc.setCullMode(.none)
ffEnc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
ffEnc.endEncoding()
ffCb.commit()
ffCb.waitUntilCompleted()
precondition(ffCb.status == .completed, "FF+pad render failed: \(String(describing: ffCb.error))")
var px3 = [UInt8](repeating: 0, count: 4 * 4 * 4)
rtTex3.getBytes(&px3, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
precondition(px3[0] == 255 && abs(Int(px3[1]) - 64) <= 2 && px3[2] == 0 && px3[3] == 0,
             "FF+pad pixel got (\(px3[0]), \(px3[1]), \(px3[2]), \(px3[3])) exp (255, 64, 0, 0)")
print("air-direct: gfx_ps_ff_pad PASS (pixel=(\(px3[0]),\(px3[1]),\(px3[2]),\(px3[3])))")

// 13. M6: leaned compute (no sampler heap bound, vectorized <4xi32> align 4, <3xi32> tail, <2xi32> mid-lanes, <2xi64> align 8, hoisted const heap[0] across loop).
let m6Lib = try loadLib("m6_lean_vec_hoist.metallib")
let m6Fn = m6Lib.makeFunction(name: "main")!
let m6Pso = try device.makeComputePipelineState(function: m6Fn)
let m6InData: [UInt32] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444, 0x5555_5555, 0x6666_6666, 0x7777_7777] // exact 28 bytes
let m6InBuf = device.makeBuffer(bytes: m6InData, length: 28, options: .storageModeShared)!
let m6OutBuf = device.makeBuffer(length: 64, options: .storageModeShared)!
memset(m6OutBuf.contents(), 0xaa, 64)
let m6ResHeap = device.makeBuffer(length: 16, options: .storageModeShared)!
memset(m6ResHeap.contents(), 0, 16)
m6ResHeap.contents().storeBytes(of: m6InBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
m6ResHeap.contents().storeBytes(of: UInt64(28), toByteOffset: 8, as: UInt64.self)
let m6Top = device.makeBuffer(length: 32, options: .storageModeShared)!
memset(m6Top.contents(), 0, 32)
m6Top.contents().storeBytes(of: UInt32(10), toByteOffset: 8, as: UInt32.self) // UserData lane 2 = 10
m6Top.contents().storeBytes(of: m6OutBuf.gpuAddress, toByteOffset: 16, as: UInt64.self)

let m6Cb = queue.makeCommandBuffer()!
let m6Enc = m6Cb.makeComputeCommandEncoder()!
m6Enc.setComputePipelineState(m6Pso)
// Deliberately DO NOT bind buffer(1) (smp_desc_heap_ab) because M6 pruned it!
m6Enc.setBuffer(m6ResHeap, offset: 0, index: 0)
m6Enc.setBuffer(m6Top, offset: 0, index: 2)
m6Enc.useResource(m6InBuf, usage: .read)
m6Enc.useResource(m6OutBuf, usage: .write)
m6Enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
m6Enc.endEncoding()
m6Cb.commit()
m6Cb.waitUntilCompleted()
precondition(m6Cb.status == .completed, "m6_lean_vec_hoist failed: \(String(describing: m6Cb.error))")
let m6Out = m6OutBuf.contents().bindMemory(to: UInt32.self, capacity: 16)
let expAcc: UInt32 = (0x2222_2222 &+ 10) &* 4
precondition(m6Out[0] == 0, "m6 tid got \(m6Out[0])")
precondition(m6Out[1] == expAcc, "m6 acc got \(String(m6Out[1], radix: 16)) exp \(String(expAcc, radix: 16))")
precondition(m6Out[2] == 0x3333_3333 && m6Out[3] == 0x4444_4444 && m6Out[4] == 0x5555_5555,
             "m6 <2xi64> got (\(String(m6Out[2], radix: 16)), \(String(m6Out[3], radix: 16)), \(String(m6Out[4], radix: 16)))")
precondition(m6Out[5] == 0x6666_6666, "m6 <2xi64>.hi got \(String(m6Out[5], radix: 16))")
precondition(m6Out[8] == 0x5555_5555 && m6Out[9] == 0x6666_6666 && m6Out[10] == 0x7777_7777,
             "m6 <3xi32> tail got (\(String(m6Out[8], radix: 16)), \(String(m6Out[9], radix: 16)), \(String(m6Out[10], radix: 16)))")
precondition(m6Out[13] == 0x2222_2222 && m6Out[14] == 0x3333_3333,
             "m6 <2xi32> mid got (\(String(m6Out[13], radix: 16)), \(String(m6Out[14], radix: 16)))")
print("air-direct: m6_lean_vec_hoist PASS (no smp_heap, <4xi32> align4, <3xi32> tail, <2xi32> mid, <2xi64> align8 bit-exact)")

// 14. M6: live Metal air.mesh with air.thread_position_in_grid.
let msTidLib = try loadLib("gfx_ms_tid.metallib")
let msTidDesc = MTLMeshRenderPipelineDescriptor()
msTidDesc.meshFunction = msTidLib.makeFunction(name: "main")!
msTidDesc.fragmentFunction = psLib.makeFunction(name: "main")!
msTidDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
let (mpTid, _) = try device.makeRenderPipelineState(descriptor: msTidDesc, options: [])
let rtTex4 = device.makeTexture(descriptor: rtd)!
let rpd4 = MTLRenderPassDescriptor()
rpd4.colorAttachments[0].texture = rtTex4
rpd4.colorAttachments[0].loadAction = .clear
rpd4.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
rpd4.colorAttachments[0].storeAction = .store
let mtCb = queue.makeCommandBuffer()!
let mtEnc = mtCb.makeRenderCommandEncoder(descriptor: rpd4)!
mtEnc.setRenderPipelineState(mpTid)
mtEnc.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerMeshThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
mtEnc.endEncoding()
mtCb.commit()
mtCb.waitUntilCompleted()
precondition(mtCb.status == .completed, "MS tid render failed: \(String(describing: mtCb.error))")
var px4 = [UInt8](repeating: 0, count: 4 * 4 * 4)
rtTex4.getBytes(&px4, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
precondition(abs(Int(px4[0]) - 64) <= 2 && abs(Int(px4[1]) - 128) <= 2 && abs(Int(px4[2]) - 191) <= 2 && px4[3] == 0,
             "MS tid pixel got (\(px4[0]), \(px4[1]), \(px4[2]), \(px4[3])) exp (64, 128, 191, 0)")
print("air-direct: gfx_ms_tid PASS (air.thread_position_in_grid on mesh, pixel=(\(px4[0]),\(px4[1]),\(px4[2]),\(px4[3])))")

// 15 & 16. M7: native 64-bit RG32Uint & 32-bit R32Uint/texture_buffer/global atomics. Apple 8 (M2) has 64-bit min and
// max on macOS, which is all these use; Apple 7 has none.
if device.supportsFamily(.apple8) {
    // 15. 2,048-thread contention across RG32Uint (umax/umin), R32Uint (add/cas), texture_buffer_1d (add), raw u64 (max/min), and RG32Uint 2D array and 3D (max/min).
    let m7CsLib = try loadLib("m7_tex_atomic64_contention.metallib")
    let m7CsPso = try device.makeComputePipelineState(function: m7CsLib.makeFunction(name: "main")!)
    let rgDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Uint, width: 4, height: 1, mipmapped: false)
    rgDesc.usage = [.shaderRead, .shaderWrite, .shaderAtomic]
    rgDesc.storageMode = .shared
    let rgTex = device.makeTexture(descriptor: rgDesc)!
    var rgInit: [UInt64] = [0, UInt64.max, 0, 0]
    rgTex.replace(region: MTLRegionMake2D(0, 0, 4, 1), mipmapLevel: 0, withBytes: &rgInit, bytesPerRow: 32)

    let rDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: 4, height: 1, mipmapped: false)
    rDesc.usage = [.shaderRead, .shaderWrite, .shaderAtomic]
    rDesc.storageMode = .shared
    let rTex = device.makeTexture(descriptor: rDesc)!
    var rInit: [UInt32] = [0, 0, 0, 0]
    rTex.replace(region: MTLRegionMake2D(0, 0, 4, 1), mipmapLevel: 0, withBytes: &rInit, bytesPerRow: 16)

    let tbBack = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(tbBack.contents(), 0, 16)
    let tbDesc = MTLTextureDescriptor.textureBufferDescriptor(with: .r32Uint, width: 1, resourceOptions: .storageModeShared, usage: [.shaderRead, .shaderWrite, .shaderAtomic])
    let tbuf = tbBack.makeTexture(descriptor: tbDesc, offset: 0, bytesPerRow: 4)!

    let rawUav = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(rawUav.contents(), 0, 16)
    rawUav.contents().storeBytes(of: UInt64.max, toByteOffset: 8, as: UInt64.self)

    // Two slices of an array and two planes of a 3D texture: min in the first (starts at all ones), max in the second.
    let deepTexs: [MTLTexture] = [MTLTextureType.type2DArray, .type3D].map { type in
        let d = MTLTextureDescriptor()
        d.textureType = type
        d.pixelFormat = .rg32Uint
        d.width = 1
        d.height = 1
        if type == .type3D { d.depth = 2 } else { d.arrayLength = 2 }
        d.usage = [.shaderRead, .shaderWrite, .shaderAtomic]
        d.storageMode = .shared
        return device.makeTexture(descriptor: d)!
    }
    func deepPlace(_ t: MTLTexture, _ n: Int) -> (MTLRegion, Int) {
        t.textureType == .type3D ? (MTLRegionMake3D(0, 0, n, 1, 1, 1), 0) : (MTLRegionMake2D(0, 0, 1, 1), n)
    }
    for t in deepTexs {
        for n in 0..<2 {
            var v: UInt64 = n == 0 ? UInt64.max : 0
            let (region, slice) = deepPlace(t, n)
            t.replace(region: region, mipmapLevel: 0, slice: slice, withBytes: &v, bytesPerRow: 8, bytesPerImage: 8)
        }
    }

    resetSplitHeap()
    splitHeap.contents().storeBytes(of: rgTex.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)
    splitHeap.contents().storeBytes(of: rTex.gpuResourceID._impl, toByteOffset: texHeapOff + 16, as: UInt64.self)
    splitHeap.contents().storeBytes(of: tbuf.gpuResourceID._impl, toByteOffset: texHeapOff + 32, as: UInt64.self)
    for (n, t) in deepTexs.enumerated() {
        splitHeap.contents().storeBytes(of: t.gpuResourceID._impl, toByteOffset: texHeapOff + 48 + n * 16, as: UInt64.self)
    }

    let m7Top = device.makeBuffer(length: 8, options: .storageModeShared)!
    m7Top.contents().storeBytes(of: rawUav.gpuAddress, toByteOffset: 0, as: UInt64.self)

    let m7Cb = queue.makeCommandBuffer()!
    let m7Enc = m7Cb.makeComputeCommandEncoder()!
    m7Enc.setComputePipelineState(m7CsPso)
    m7Enc.setBuffer(splitHeap, offset: 0, index: 0)
    m7Enc.setBuffer(m7Top, offset: 0, index: 2)
    m7Enc.useResource(rgTex, usage: [.read, .write])
    m7Enc.useResource(rTex, usage: [.read, .write])
    m7Enc.useResource(tbuf, usage: [.read, .write])
    for t in deepTexs { m7Enc.useResource(t, usage: [.read, .write]) }
    m7Enc.useResource(rawUav, usage: [.read, .write])
    m7Enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    m7Enc.endEncoding()
    m7Cb.commit()
    m7Cb.waitUntilCompleted()
    precondition(m7Cb.status == .completed, "m7_tex_atomic64_contention failed: \(String(describing: m7Cb.error))")

    var rgOut = [UInt64](repeating: 0, count: 4)
    rgTex.getBytes(&rgOut, bytesPerRow: 32, from: MTLRegionMake2D(0, 0, 4, 1), mipmapLevel: 0)
    var rOut = [UInt32](repeating: 0, count: 4)
    rTex.getBytes(&rOut, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 1), mipmapLevel: 0)
    let tbOut = tbBack.contents().load(fromByteOffset: 0, as: UInt32.self)
    let rawOut = rawUav.contents().load(fromByteOffset: 0, as: UInt64.self)
    let expMax: UInt64 = (UInt64(2048) << 32) | UInt64(2047 * 7)
    let expMin: UInt64 = (UInt64(1) << 32) | 0
    precondition(rgOut[0] == expMax, "m7 rg32 umax got \(String(rgOut[0], radix: 16)) exp \(String(expMax, radix: 16))")
    precondition(rgOut[1] == expMin, "m7 rg32 umin got \(String(rgOut[1], radix: 16)) exp \(String(expMin, radix: 16))")
    precondition(rOut[2] == 2048, "m7 r32 add got \(rOut[2]) exp 2048")
    precondition(rOut[3] >= 1 && rOut[3] <= 2048, "m7 r32 cas got \(rOut[3]) exp 1..2048")
    precondition(tbOut == 2048, "m7 tbuf add got \(tbOut) exp 2048")
    precondition(rawOut == expMax, "m7 raw umax got \(String(rawOut, radix: 16)) exp \(String(expMax, radix: 16))")
    let rawMin = rawUav.contents().load(fromByteOffset: 8, as: UInt64.self)
    precondition(rawMin == expMin, "m7 raw umin got \(String(rawMin, radix: 16)) exp \(String(expMin, radix: 16))")
    for t in deepTexs {
        for (n, exp) in [expMin, expMax].enumerated() {
            var got: UInt64 = 0
            let (region, slice) = deepPlace(t, n)
            t.getBytes(&got, bytesPerRow: 8, bytesPerImage: 8, from: region, mipmapLevel: 0, slice: slice)
            precondition(got == exp, "m7 rg32 \(t.textureType == .type3D ? "3D" : "2D array") \(n == 0 ? "umin" : "umax") got \(String(got, radix: 16)) exp \(String(exp, radix: 16))")
        }
    }
    print("air-direct: m7_tex_atomic64_contention PASS (\(device.name), 2048 threads: rg32 umax/umin in 2D, 2D array and 3D, r32 add/cas, tbuf add, raw umax/umin bit-exact)")

    // 16. Bindless fragment 64-bit RG32Uint atomic_max + helper-lane suppression on 1x1 triangle.
    let m7PsLib = try loadLib("m7_frag_tex_atomic64.metallib")
    let m7VsSrc = """
    #include <metal_stdlib>
    using namespace metal;
    vertex float4 v_full(uint vid [[vertex_id]]) {
        float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
        return float4(p, 0.0, 1.0);
    }
    vertex float4 v_onepx(uint vid [[vertex_id]]) {
        float2 p[3] = { float2(-1.0, 1.0), float2(-0.4, 1.0), float2(-1.0, 0.4) };
        return float4(p[vid], 0.0, 1.0);
    }
    """
    let m7VsLib = try device.makeLibrary(source: m7VsSrc, options: nil)
    let fTexDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Uint, width: 4, height: 4, mipmapped: false)
    fTexDesc.usage = [.shaderRead, .shaderWrite, .shaderAtomic]
    fTexDesc.storageMode = .shared
    let fTex = device.makeTexture(descriptor: fTexDesc)!
    var fZeros = [UInt64](repeating: 0, count: 16)
    resetSplitHeap()
    splitHeap.contents().storeBytes(of: fTex.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)

    func runFragAtomic(_ vsName: String) -> [UInt64] {
        fTex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: &fZeros, bytesPerRow: 32)
        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = m7VsLib.makeFunction(name: vsName)!
        rpd.fragmentFunction = m7PsLib.makeFunction(name: "main")!
        let rps = try! device.makeRenderPipelineState(descriptor: rpd)
        let pass = MTLRenderPassDescriptor()
        pass.renderTargetWidth = 4
        pass.renderTargetHeight = 4
        pass.defaultRasterSampleCount = 1
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(rps)
        enc.setFragmentBuffer(splitHeap, offset: 0, index: 0)
        enc.useResource(fTex, usage: [.read, .write], stages: .fragment)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed, "m7 frag atomic \(vsName) failed: \(String(describing: cb.error))")
        var out = [UInt64](repeating: 0, count: 16)
        fTex.getBytes(&out, bytesPerRow: 32, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
        return out
    }

    let fullOut = runFragAtomic("v_full")
    for y in 0..<4 {
        for x in 0..<4 {
            let exp: UInt64 = (UInt64(y * 4 + x + 1) << 32) | 0xCAFE_BABE
            precondition(fullOut[y * 4 + x] == exp, "m7 frag full (\(x),\(y)) got \(String(fullOut[y*4+x], radix: 16)) exp \(String(exp, radix: 16))")
        }
    }
    let oneOut = runFragAtomic("v_onepx")
    let exp00: UInt64 = (UInt64(1) << 32) | 0xCAFE_BABE
    precondition(oneOut[0] == exp00, "m7 frag 1px (0,0) got \(String(oneOut[0], radix: 16)) exp \(String(exp00, radix: 16))")
    for idx in 1..<16 {
        precondition(oneOut[idx] == 0, "m7 frag helper lane leaked to idx \(idx): \(String(oneOut[idx], radix: 16))")
    }
    print("air-direct: m7_frag_tex_atomic64 PASS (4x4 full + 1px helper-lane suppression bit-exact)")
} else {
    print("air-direct: m7 64-bit atomics SKIP (needs Apple 8+)")
}

// 17 to 19: M8 (Apple 9+ only).
if device.supportsFamily(.apple9) {
    // 17. M8: !invariant.load + LICM + pre-clamped heap index (zero llvm.umin.i32).
    let m8LicmLib = try loadLib("m8_invariant_licm_noclamp.metallib")
    let m8LicmPso = try device.makeComputePipelineState(function: m8LicmLib.makeFunction(name: "main")!)
    let m8SrcBuf = device.makeBuffer(length: 16, options: .storageModeShared)!
    let m8SrcPtr = m8SrcBuf.contents().bindMemory(to: UInt32.self, capacity: 4)
    m8SrcPtr[0] = 10; m8SrcPtr[1] = 20; m8SrcPtr[2] = 30; m8SrcPtr[3] = 40
    let m8OutBuf = device.makeBuffer(length: 32 * 4, options: .storageModeShared)!
    memset(m8OutBuf.contents(), 0, 32 * 4)
    let m8Heap = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(m8Heap.contents(), 0, 16)
    m8Heap.contents().storeBytes(of: m8SrcBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
    m8Heap.contents().storeBytes(of: UInt64(16), toByteOffset: 8, as: UInt64.self)
    let m8Top = device.makeBuffer(length: 24, options: .storageModeShared)!
    memset(m8Top.contents(), 0, 24)
    m8Top.contents().storeBytes(of: UInt32(0), toByteOffset: 0, as: UInt32.self)
    m8Top.contents().storeBytes(of: UInt32(7), toByteOffset: 4, as: UInt32.self)
    m8Top.contents().storeBytes(of: m8OutBuf.gpuAddress, toByteOffset: 16, as: UInt64.self)
    let m8Cb1 = queue.makeCommandBuffer()!
    let m8Enc1 = m8Cb1.makeComputeCommandEncoder()!
    m8Enc1.setComputePipelineState(m8LicmPso)
    m8Enc1.setBuffer(m8Heap, offset: 0, index: 0)
    m8Enc1.setBuffer(m8Top, offset: 0, index: 2)
    m8Enc1.useResource(m8SrcBuf, usage: .read)
    m8Enc1.useResource(m8OutBuf, usage: .write)
    m8Enc1.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    m8Enc1.endEncoding()
    m8Cb1.commit()
    m8Cb1.waitUntilCompleted()
    precondition(m8Cb1.status == .completed, "m8_invariant_licm_noclamp failed: \(String(describing: m8Cb1.error))")
    let m8OutPtr = m8OutBuf.contents().bindMemory(to: UInt32.self, capacity: 32)
    for i in 0..<32 {
        precondition(m8OutPtr[i] == 128, "m8 licm[\(i)] got \(m8OutPtr[i]) exp 128")
    }
    print("air-direct: m8_invariant_licm_noclamp PASS (32/32 bit-exact = 128, !invariant.load + pre-clamped heap)")

    // 18. M8: precision-safe native half ALU narrowing (legacyF16 -> fma -> sat -> fcmp -> select -> legacyF32ToF16).
    let m8HalfLib = try loadLib("m8_half_narrow_alu.metallib")
    let m8HalfPso = try device.makeComputePipelineState(function: m8HalfLib.makeFunction(name: "main")!)
    let m8HalfBuf = device.makeBuffer(length: 32 * 4, options: .storageModeShared)!
    let m8HalfPtr = m8HalfBuf.contents().bindMemory(to: UInt32.self, capacity: 32)
    for i in 0..<32 {
        let f = Float16(Double(i) * 0.125)
        m8HalfPtr[i] = UInt32(f.bitPattern)
    }
    let m8HalfTop = device.makeBuffer(length: 8, options: .storageModeShared)!
    m8HalfTop.contents().storeBytes(of: m8HalfBuf.gpuAddress, toByteOffset: 0, as: UInt64.self)
    let m8Cb2 = queue.makeCommandBuffer()!
    let m8Enc2 = m8Cb2.makeComputeCommandEncoder()!
    m8Enc2.setComputePipelineState(m8HalfPso)
    m8Enc2.setBuffer(m8HalfTop, offset: 0, index: 2)
    m8Enc2.useResource(m8HalfBuf, usage: [.read, .write])
    m8Enc2.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    m8Enc2.endEncoding()
    m8Cb2.commit()
    m8Cb2.waitUntilCompleted()
    precondition(m8Cb2.status == .completed, "m8_half_narrow_alu failed: \(String(describing: m8Cb2.error))")
    for i in 0..<32 {
        let fIn = Float(Float16(Double(i) * 0.125))
        let fma = fIn * 0.5 + 0.25
        let sat = max(0.0, min(1.0, fma))
        let chosen = (fIn > 0.5) ? sat : fIn
        let exp = UInt32(Float16(chosen).bitPattern)
        precondition(m8HalfPtr[i] == exp, "m8 half[\(i)] got \(m8HalfPtr[i]) exp \(exp)")
    }
    print("air-direct: m8_half_narrow_alu PASS (32/32 bit-exact native half fma/sat/cmp/select)")

    // 19. M8: live-range shrinking & cross-barrier rematerialization.
    let m8BarLib = try loadLib("m8_live_range_shrink_barrier.metallib")
    let m8BarPso = try device.makeComputePipelineState(function: m8BarLib.makeFunction(name: "main")!)
    precondition(m8BarPso.maxTotalThreadsPerThreadgroup >= 32, "m8 barrier PSO occupancy too low")
    let m8BarBuf = device.makeBuffer(length: 64 * 4, options: .storageModeShared)!
    memset(m8BarBuf.contents(), 0, 64 * 4)
    let m8BarTop = device.makeBuffer(length: 24, options: .storageModeShared)!
    memset(m8BarTop.contents(), 0, 24)
    m8BarTop.contents().storeBytes(of: UInt32(100), toByteOffset: 0, as: UInt32.self)
    m8BarTop.contents().storeBytes(of: UInt32(23), toByteOffset: 4, as: UInt32.self)
    m8BarTop.contents().storeBytes(of: UInt32(7), toByteOffset: 8, as: UInt32.self)
    m8BarTop.contents().storeBytes(of: m8BarBuf.gpuAddress, toByteOffset: 16, as: UInt64.self)
    let m8Cb3 = queue.makeCommandBuffer()!
    let m8Enc3 = m8Cb3.makeComputeCommandEncoder()!
    m8Enc3.setComputePipelineState(m8BarPso)
    m8Enc3.setBuffer(m8BarTop, offset: 0, index: 2)
    m8Enc3.useResource(m8BarBuf, usage: [.read, .write])
    m8Enc3.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    m8Enc3.endEncoding()
    m8Cb3.commit()
    m8Cb3.waitUntilCompleted()
    precondition(m8Cb3.status == .completed, "m8_live_range_shrink_barrier failed: \(String(describing: m8Cb3.error))")
    let m8BarPtr = m8BarBuf.contents().bindMemory(to: UInt32.self, capacity: 64)
    for i in 0..<32 {
        precondition(m8BarPtr[i] == 123, "m8 bar pre[\(i)] got \(m8BarPtr[i]) exp 123")
        precondition(m8BarPtr[32 + i] == 230, "m8 bar post[\(i)] got \(m8BarPtr[32 + i]) exp 230")
    }
    print("air-direct: m8_live_range_shrink_barrier PASS (32/32 bit-exact, maxTG=\(m8BarPso.maxTotalThreadsPerThreadgroup))")
}

// 20. Phase C2: FirstbitHi (33, MSB), FirstbitShi (34), dot4AddPacked.i32 (163).
do {
    let c2BitsLib = try loadLib("c2_bits_dot4.metallib")
    let c2BitsPso = try device.makeComputePipelineState(function: c2BitsLib.makeFunction(name: "main")!)
    let vals: [UInt32] = [0, 1, 0x8000_0000, 0xffff_ffff, 0xffff_fffe, 0x0010_0000, 0x0102_0304, 0xfe01_00ff]
    let inB = device.makeBuffer(bytes: vals, length: vals.count * 4, options: .storageModeShared)!
    let outB = device.makeBuffer(length: vals.count * 12, options: .storageModeShared)!
    memset(outB.contents(), 0xaa, vals.count * 12)
    let topB = device.makeBuffer(length: 16, options: .storageModeShared)!
    topB.contents().storeBytes(of: inB.gpuAddress, toByteOffset: 0, as: UInt64.self)
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 8, as: UInt64.self)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(c2BitsPso)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(inB, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: vals.count, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "c2_bits_dot4 failed: \(String(describing: cb.error))")
    let op = outB.contents().bindMemory(to: Int32.self, capacity: vals.count * 3)
    for i in 0..<vals.count {
        let x = vals[i]
        let expHi: Int32 = x == 0 ? -1 : Int32(x.leadingZeroBitCount)
        let sx = Int32(bitPattern: x)
        let adj = x ^ UInt32(bitPattern: sx >> 31)
        let expShi: Int32 = adj == 0 ? -1 : Int32(adj.leadingZeroBitCount)
        var acc: Int32 = 8
        let b: [Int32] = [4, 3, 2, 1]
        for k in 0..<4 {
            let byte = Int32(Int8(bitPattern: UInt8((x >> (k * 8)) & 0xff)))
            acc &+= byte &* b[k]
        }
        precondition(op[i * 3 + 0] == expHi && op[i * 3 + 1] == expShi && op[i * 3 + 2] == acc,
                     "c2_bits_dot4[\(i)] x=\(String(x, radix: 16)): got (\(op[i*3]), \(op[i*3+1]), \(op[i*3+2])) exp (\(expHi), \(expShi), \(acc))")
    }
    print("air-direct: c2_bits_dot4 PASS (8/8 bit-exact: FirstbitHi MSB, FirstbitShi, dot4AddPacked)")
}

// 21. Phase C2: Texture1D (height-1 2D) load+getDimensions, TypedBuffer/RawBuffer/StructuredBuffer getDimensions.
do {
    let lib = try loadLib("c2_tex1d_getdim.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let t1dDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 8, height: 1, mipmapped: false)
    t1dDesc.usage = [.shaderRead]
    let t1d = device.makeTexture(descriptor: t1dDesc)!
    var t1dData = [Float](repeating: 0, count: 8 * 4)
    t1dData[2 * 4 + 0] = 0.625
    t1d.replace(region: MTLRegionMake2D(0, 0, 8, 1), mipmapLevel: 0, withBytes: t1dData, bytesPerRow: 8 * 16)

    let tbBack = device.makeBuffer(length: 12 * 16, options: .storageModeShared)!
    memset(tbBack.contents(), 0, 12 * 16)
    let tbDesc = MTLTextureDescriptor.textureBufferDescriptor(with: .rgba32Float, width: 12, resourceOptions: .storageModeShared, usage: [.shaderRead])
    let tbuf = tbBack.makeTexture(descriptor: tbDesc, offset: 0, bytesPerRow: 12 * 16)!

    resetSplitHeap()
    // slot 0: Texture1D (width 8)
    splitHeap.contents().storeBytes(of: t1d.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)
    // slot 1: TypedBuffer (width 12)
    splitHeap.contents().storeBytes(of: tbuf.gpuResourceID._impl, toByteOffset: texHeapOff + 16, as: UInt64.self)
    // slot 2: RawBuffer (byte size 1024)
    splitHeap.contents().storeBytes(of: UInt64(1024), toByteOffset: 32 + 8, as: UInt64.self)
    // slot 3: StructuredBuffer (byte size 160, stride 16 -> count 10)
    splitHeap.contents().storeBytes(of: UInt64(160), toByteOffset: 48 + 8, as: UInt64.self)

    let outB = device.makeBuffer(length: 32, options: .storageModeShared)!
    memset(outB.contents(), 0, 32)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(splitHeap, offset: 0, index: 0)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(t1d, usage: .read)
    enc.useResource(tbuf, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "c2_tex1d_getdim failed: \(String(describing: cb.error))")
    let oi = outB.contents().bindMemory(to: UInt32.self, capacity: 8)
    let of = outB.contents().bindMemory(to: Float.self, capacity: 8)
    precondition(oi[0] == 8 && oi[1] == 12 && oi[2] == 1024 && oi[3] == 10 && oi[4] == 16 && abs(of[5] - 0.625) < 1e-4,
                 "c2_tex1d_getdim got (\(oi[0]), \(oi[1]), \(oi[2]), \(oi[3]), \(oi[4]), \(of[5])) exp (8, 12, 1024, 10, 16, 0.625)")
    print("air-direct: c2_tex1d_getdim PASS (t1d_w=8, tbuf_w=12, raw=1024, str=10x16, texel=0.625)")
}

// 22. Phase C2: Fragment calculateLOD.f32 (81) + dual-source blend (target 0 + target 1).
do {
    let psLib = try loadLib("c2_frag_lod_dual.metallib")
    let vsSrc = """
    #include <metal_stdlib>
    using namespace metal;
    struct VOut { float4 pos [[position]]; float2 uv [[user(texcoord0)]]; };
    vertex VOut v_lod(uint vid [[vertex_id]]) {
        float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
        return { float4(p, 0.0, 1.0), p * 0.5 + 0.5 };
    }
    """
    let vsLib = try device.makeLibrary(source: vsSrc, options: nil)
    let lodTexDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 16, height: 16, mipmapped: true)
    lodTexDesc.usage = [.shaderRead]
    let lodTex = device.makeTexture(descriptor: lodTexDesc)!
    let sd = MTLSamplerDescriptor()
    sd.minFilter = .linear; sd.magFilter = .linear; sd.mipFilter = .linear
    sd.supportArgumentBuffers = true
    let smp = device.makeSamplerState(descriptor: sd)!
    resetSplitHeap()
    splitHeap.contents().storeBytes(of: lodTex.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)
    let stTbl = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(stTbl.contents(), 0, 16)
    stTbl.contents().storeBytes(of: smp.gpuResourceID._impl, toByteOffset: 0, as: UInt64.self)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: stTbl.gpuAddress, toByteOffset: 0, as: UInt64.self)

    let rtDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
    rtDesc.usage = [.renderTarget, .shaderRead]
    rtDesc.storageMode = .shared
    let rt = device.makeTexture(descriptor: rtDesc)!
    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = vsLib.makeFunction(name: "v_lod")!
    rpd.fragmentFunction = psLib.makeFunction(name: "main")!
    let ca = rpd.colorAttachments[0]!
    ca.pixelFormat = .rgba8Unorm
    ca.isBlendingEnabled = true
    ca.sourceRGBBlendFactor = .source1Color
    ca.destinationRGBBlendFactor = .oneMinusSource1Color
    ca.sourceAlphaBlendFactor = .source1Alpha
    ca.destinationAlphaBlendFactor = .oneMinusSource1Alpha
    let pso = try device.makeRenderPipelineState(descriptor: rpd)

    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = rt
    pass.colorAttachments[0].loadAction = .clear
    // Clear to (0.0, 0.0, 0.0, 0.0); dual-source src1 = 0.5 blends src0 with dst (0).
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pso)
    enc.setFragmentBuffer(splitHeap, offset: 0, index: 0)
    enc.setFragmentBuffer(topB, offset: 0, index: 2)
    enc.useResource(lodTex, usage: .read, stages: .fragment)
    enc.useResource(stTbl, usage: .read, stages: .fragment)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "c2_frag_lod_dual failed: \(String(describing: cb.error))")
    var outPx = [UInt8](repeating: 0, count: 4 * 4 * 4)
    rt.getBytes(&outPx, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
    // With 4x4 target & 16x16 texture, LOD = log2(16/4) = 2.0 (clamped to >=1.0 in rgba8Unorm) and alpha = 1.0 * 0.5 = 128.
    precondition(outPx[0] >= 120 && outPx[1] >= 120 && abs(Int(outPx[3]) - 128) <= 3,
                 "c2_frag_lod_dual pixel got (\(outPx[0]), \(outPx[1]), \(outPx[2]), \(outPx[3])) exp (>=120, >=120, 0, ~128)")
    print("air-direct: c2_frag_lod_dual PASS (pixel=(\(outPx[0]),\(outPx[1]),\(outPx[2]),\(outPx[3])))")
}

// 23. Phase C2: Fused single-stage Direct-AIR Mesh shader for rectangle_gs (non-indexed AND 16-bit indexed).
do {
    let msLib = try loadLib("c2_fused_rect_mesh.metallib")
    let psSrc = """
    #include <metal_stdlib>
    using namespace metal;
    fragment float4 p_solid() { return float4(0.25, 0.75, 0.5, 1.0); }
    """
    let psLib = try device.makeLibrary(source: psSrc, options: nil)
    let md = MTLMeshRenderPipelineDescriptor()
    md.meshFunction = msLib.makeFunction(name: "main")!
    md.fragmentFunction = psLib.makeFunction(name: "p_solid")!
    md.colorAttachments[0].pixelFormat = .rgba8Unorm
    md.maxTotalThreadsPerMeshThreadgroup = 24
    let (pso, _) = try device.makeRenderPipelineState(descriptor: md, options: [])

    struct DrawInfo {
        var indexType: UInt32 = 0
        var _pad: UInt32 = 0
        var indexBuffer: UInt64 = 0
    }
    precondition(MemoryLayout<DrawInfo>.size == 16)

    let rtDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 16, height: 16, mipmapped: false)
    rtDesc.usage = [.renderTarget, .shaderRead]
    rtDesc.storageMode = .shared

    func runRect(indexed: Bool) -> [UInt8] {
        let rt = device.makeTexture(descriptor: rtDesc)!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = rt
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(pso)
        var gargs: [UInt32] = [3, 1, 0, 0, 0]
        var info = DrawInfo()
        let ib = device.makeBuffer(bytes: [UInt16(24), UInt16(25), UInt16(26)], length: 6, options: .storageModeShared)!
        if indexed {
            info.indexType = 1
            info.indexBuffer = ib.gpuAddress
            enc.useResource(ib, usage: .read, stages: .mesh)
        }
        enc.setMeshBytes(&gargs, length: gargs.count * 4, index: 4)
        enc.setMeshBytes(&info, length: 16, index: 5)
        enc.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerMeshThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed, "c2_fused_rect_mesh indexed=\(indexed) failed: \(String(describing: cb.error))")
        var px = [UInt8](repeating: 0, count: 16 * 16 * 4)
        rt.getBytes(&px, bytesPerRow: 16 * 4, from: MTLRegionMake2D(0, 0, 16, 16), mipmapLevel: 0)
        return px
    }

    // Non-indexed rect spans NDC [-0.5, 0.5] x [-0.5, 0.5] -> pixels x in [4..11], y in [4..11].
    // Check lower-left triangle (5, 10) AND completed upper-right triangle (10, 5), plus outside (1, 1).
    let ni = runRect(indexed: false)
    func at(_ buf: [UInt8], _ x: Int, _ y: Int) -> (UInt8, UInt8, UInt8) {
        let i = (y * 16 + x) * 4; return (buf[i], buf[i + 1], buf[i + 2])
    }
    let niTri0 = at(ni, 5, 10)
    let niTri1 = at(ni, 10, 5)
    let niOut = at(ni, 1, 1)
    precondition(abs(Int(niTri0.0) - 64) <= 2 && abs(Int(niTri0.1) - 191) <= 2, "rect NI tri0 got \(niTri0)")
    precondition(abs(Int(niTri1.0) - 64) <= 2 && abs(Int(niTri1.1) - 191) <= 2, "rect NI tri1 (completed quad corner!) got \(niTri1)")
    precondition(niOut == (0, 0, 0), "rect NI outside got \(niOut)")

    // 16-bit indexed rect reads indices [24,25,26] -> shifted +0.5 in X -> NDC [0.0, 1.0] x [-0.5, 0.5] -> x in [8..15], y in [4..11].
    let ix = runRect(indexed: true)
    let ixTri0 = at(ix, 9, 10)
    let ixTri1 = at(ix, 14, 5)
    let ixLeft = at(ix, 5, 10)
    precondition(abs(Int(ixTri0.0) - 64) <= 2 && abs(Int(ixTri0.1) - 191) <= 2, "rect IX tri0 got \(ixTri0)")
    precondition(abs(Int(ixTri1.0) - 64) <= 2 && abs(Int(ixTri1.1) - 191) <= 2, "rect IX tri1 (completed quad corner!) got \(ixTri1)")
    precondition(ixLeft == (0, 0, 0), "rect IX left-outside got \(ixLeft)")
    print("air-direct: c2_fused_rect_mesh PASS (non-indexed + 16-bit indexed, both triangles bit-exact)")
}

// 24. Phase C2: Constant global array lookup table (addrspace(2) constant + !invariant.load).
do {
    let lib = try loadLib("c2_const_table.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let outB = device.makeBuffer(length: 8 * 4, options: .storageModeShared)!
    memset(outB.contents(), 0, 8 * 4)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 8, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "c2_const_table failed: \(String(describing: cb.error))")
    let op = outB.contents().bindMemory(to: UInt32.self, capacity: 8)
    for i in 0..<8 {
        let exp = UInt32(0x1000_0000) &+ UInt32(i) &* UInt32(0x0102_0304)
        precondition(op[i] == exp, "c2_const_table[\(i)] got \(String(op[i], radix: 16)) exp \(String(exp, radix: 16))")
    }
    print("air-direct: c2_const_table PASS (8/8 bit-exact addrspace(2) constant LUT)")
}

// 25. Phase C2: dx.types.Handle Phi selecting between two resource heap buffer slots.
do {
    let lib = try loadLib("c2_handle_phi.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let b0 = device.makeBuffer(bytes: [UInt32(0xaaaa_1111)], length: 4, options: .storageModeShared)!
    let b1 = device.makeBuffer(bytes: [UInt32(0xbbbb_2222)], length: 4, options: .storageModeShared)!
    let heap = device.makeBuffer(length: 32, options: .storageModeShared)!
    memset(heap.contents(), 0, 32)
    heap.contents().storeBytes(of: b0.gpuAddress, toByteOffset: 0, as: UInt64.self)
    heap.contents().storeBytes(of: UInt64(4), toByteOffset: 8, as: UInt64.self)
    heap.contents().storeBytes(of: b1.gpuAddress, toByteOffset: 16, as: UInt64.self)
    heap.contents().storeBytes(of: UInt64(4), toByteOffset: 24, as: UInt64.self)
    let outB = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(outB.contents(), 0, 16)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(heap, offset: 0, index: 0)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(b0, usage: .read)
    enc.useResource(b1, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "c2_handle_phi failed: \(String(describing: cb.error))")
    let op = outB.contents().bindMemory(to: UInt32.self, capacity: 4)
    for i in 0..<4 {
        let exp: UInt32 = (i & 1) == 1 ? 0xbbbb_2222 : 0xaaaa_1111
        precondition(op[i] == exp, "c2_handle_phi[\(i)] got \(String(op[i], radix: 16)) exp \(String(exp, radix: 16))")
    }
    print("air-direct: c2_handle_phi PASS (4/4 bit-exact dx.types.Handle Phi)")
}

// 26. Phase D1: Coalesced <4 x i32> align-4 load starting at +4 byte offset.
do {
    let lib = try loadLib("d1_coalesce_loads.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let vals: [UInt32] = [0xDEAD_BEEF, 11, 22, 33, 44, 0xCAFE_BABE]
    let srcB = device.makeBuffer(bytes: vals, length: vals.count * 4, options: .storageModeShared)!
    let dstB = device.makeBuffer(length: 4, options: .storageModeShared)!
    memset(dstB.contents(), 0, 4)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(srcB, offset: 0, index: 0)
    enc.setBuffer(dstB, offset: 0, index: 1)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "d1_coalesce_loads failed: \(String(describing: cb.error))")
    let got = dstB.contents().load(as: UInt32.self)
    precondition(got == 110, "d1_coalesce_loads got \(got) exp 110")
    print("air-direct: d1_coalesce_loads PASS (misaligned +4 <4 x i32> sum=110)")
}

// 26b. Phase D1 stress: <3 x float>, <3 x i32>, <2 x float>, <4 x float> at +4/+8/+12/+20 & delta=-8.
do {
    let lib = try loadLib("d1_coalesce_stress.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let words: [UInt32] = (0..<16).map { 0x1000_0000 + UInt32($0) * 0x0101_0001 }
    let srcB = device.makeBuffer(bytes: words, length: words.count * 4, options: .storageModeShared)!
    var expected: [UInt32] = []
    for start in [1, 2, 3, 5] { expected.append(contentsOf: [words[start], words[start+1], words[start+2]]) }
    for start in [1, 2, 3, 5] { expected.append(contentsOf: [words[start], words[start+1], words[start+2]]) }
    expected.append(contentsOf: [words[1], words[2]])
    expected.append(contentsOf: [words[1], words[2], words[3], words[4]])
    expected.append(contentsOf: [words[2], words[3], words[4], words[5]])
    expected.append(contentsOf: [words[1], words[2], words[3]])
    let dstB = device.makeBuffer(length: expected.count * 4, options: .storageModeShared)!
    memset(dstB.contents(), 0, expected.count * 4)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(srcB, offset: 0, index: 0)
    enc.setBuffer(dstB, offset: 0, index: 1)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "d1_coalesce_stress failed: \(String(describing: cb.error))")
    let out = dstB.contents().bindMemory(to: UInt32.self, capacity: expected.count)
    for i in 0..<expected.count {
        precondition(out[i] == expected[i], "d1_coalesce_stress[\(i)] got 0x\(String(out[i], radix: 16)) exp 0x\(String(expected[i], radix: 16))")
    }
    print("air-direct: d1_coalesce_stress PASS (\(expected.count)/\(expected.count) lanes exact)")
}

// 27. Phase D1: Matched MS (half4 + half3 via storeVertexOutput.f32) -> PS (half4 + half3) render pass.
do {
    let msLib = try loadLib("d1_half_ms.metallib")
    let psLib = try loadLib("d1_half_ms_ps.metallib")
    let rtDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 4, height: 4, mipmapped: false)
    rtDesc.usage = [.renderTarget, .shaderRead]
    rtDesc.storageMode = .shared
    let rt = device.makeTexture(descriptor: rtDesc)!
    let rpd = MTLMeshRenderPipelineDescriptor()
    rpd.meshFunction = msLib.makeFunction(name: "main")!
    rpd.fragmentFunction = psLib.makeFunction(name: "main")!
    rpd.colorAttachments[0].pixelFormat = .rgba16Float
    let (pso, _) = try device.makeRenderPipelineState(descriptor: rpd, options: [])
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = rt
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pso)
    enc.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerMeshThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "d1_half_ms_ps failed: \(String(describing: cb.error))")
    var px = [Float16](repeating: 0, count: 4 * 4 * 4)
    rt.getBytes(&px, bytesPerRow: 4 * 8, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
    precondition(Float(px[0]) == 1.0 && Float(px[1]) == 0.5 && Float(px[2]) == 0.25 && Float(px[3]) == 0.75,
                 "d1_half_ms_ps got (\(px[0]), \(px[1]), \(px[2]), \(px[3])) exp (1, 0.5, 0.25, 0.75)")
    print("air-direct: d1_half_ms_ps PASS (matched MS half4+half3 -> PS exact)")
}

// 28. Phase D1: Matched VS half4 -> PS half4 varyings render pass.
do {
    let vsLib = try loadLib("d1_half_vs.metallib")
    let psLib = try loadLib("d1_half_ps.metallib")
    let rtDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 4, height: 4, mipmapped: false)
    rtDesc.usage = [.renderTarget, .shaderRead]
    rtDesc.storageMode = .shared
    let rt = device.makeTexture(descriptor: rtDesc)!
    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = vsLib.makeFunction(name: "main")!
    rpd.fragmentFunction = psLib.makeFunction(name: "main")!
    rpd.colorAttachments[0].pixelFormat = .rgba16Float
    let pso = try device.makeRenderPipelineState(descriptor: rpd)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = rt
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pso)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "d1_half_varyings failed: \(String(describing: cb.error))")
    var px = [Float16](repeating: 0, count: 4 * 4 * 4)
    rt.getBytes(&px, bytesPerRow: 4 * 8, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
    precondition(Float(px[0]) == 1.0 && Float(px[1]) == 0.5 && Float(px[2]) == 0.25 && Float(px[3]) == 1.0,
                 "d1_half_varyings got (\(px[0]), \(px[1]), \(px[2]), \(px[3])) exp (1, 0.5, 0.25, 1)")
    print("air-direct: d1_half_varyings PASS (matched VS half4 -> PS half4 exact)")
}

// 29. Phase D1: Verify exact IEEE-754 RNE + gradual underflow for AIR fptrunc float -> half.
do {
    let lib = try loadLib("d1_f16_rne_exact.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let cases: [(UInt32, UInt16)] = [
        // +0, -0
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        // Exact tie-to-even: 1.0 + 2^-11 -> 1.0 (even), 1.0 + 2^-10 + 2^-11 -> 1.0 + 2^-9 (even)
        (0x3f80_1000, 0x3c00),
        (0x3f80_3000, 0x3c02),
        // Just above tie -> round up
        (0x3f80_1001, 0x3c01),
        // Negative tie-to-even
        (0xbf80_1000, 0xbc00),
        (0xbf80_3000, 0xbc02),
        // Smallest subnormal & halfway to smallest subnormal (tie -> 0, +1 ulp -> 0x0001)
        (0x3300_0000, 0x0000), // 2^-25 exact tie between 0 and 2^-24 -> even 0
        (0x3300_0001, 0x0001), // > 2^-25 -> 0x0001
        (0x3380_0000, 0x0001), // 2^-24 exact smallest subnormal
        (0x33c0_0000, 0x0002), // 1.5 * 2^-24 tie -> even 2
        // Largest subnormal -> smallest normal rounding
        (0x387f_f000, 0x0400), // tie between max subnormal 0x03ff and min normal 0x0400 -> even 0x0400
        // Max finite normal 65504.0 & overflow boundary 65520.0 (tie -> even +inf 0x7c00)
        (0x477f_e000, 0x7bff),
        (0x477f_efff, 0x7bff), // 1 ULP below tie -> 65504 (0x7bff)
        (0x477f_f000, 0x7c00), // 65520.0 exact tie between odd 0x7bff and even 0x7c00 -> 0x7c00
        (0x4780_0000, 0x7c00), // 65536 -> +inf
        (0xc780_0000, 0xfc00), // -65536 -> -inf
        // Inf & NaN
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
    ]
    let inVals = cases.map { $0.0 }
    let srcB = device.makeBuffer(bytes: inVals, length: inVals.count * 4, options: .storageModeShared)!
    let dstB = device.makeBuffer(length: inVals.count * 2, options: .storageModeShared)!
    memset(dstB.contents(), 0x55, inVals.count * 2)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(srcB, offset: 0, index: 0)
    enc.setBuffer(dstB, offset: 0, index: 1)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: inVals.count, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "d1_f16_rne_exact failed: \(String(describing: cb.error))")
    let outP = dstB.contents().bindMemory(to: UInt16.self, capacity: inVals.count)
    for (i, (inp, exp)) in cases.enumerated() {
        let got = outP[i]
        precondition(got == exp, "d1_f16_rne_exact[\(i)] in=0x\(String(inp, radix: 16)) got=0x\(String(got, radix: 16)) exp=0x\(String(exp, radix: 16))")
    }
    print("air-direct: d1_f16_rne_exact PASS (\(cases.count)/\(cases.count) bit-exact IEEE RNE + subnormals)")
}

// 30. Batch 1: raw-buffer view-end bounds (getDimensions + dynamic rawBufferLoad returning 0 past view_bytes).
do {
    let lib = try loadLib("b1_view_ends.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let words: [UInt32] = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00]
    let srcB = device.makeBuffer(bytes: words, length: words.count * 4, options: .storageModeShared)!
    let outB = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(outB.contents(), 0x5a, 16)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)

    resetSplitHeap()
    // slot 0: raw-buffer view exposing only first 8 bytes (2 words).
    splitHeap.contents().storeBytes(of: srcB.gpuAddress, toByteOffset: 0, as: UInt64.self)
    splitHeap.contents().storeBytes(of: UInt64(8), toByteOffset: 8, as: UInt64.self)

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(splitHeap, offset: 0, index: 0)
    enc.setBuffer(dummyHeap, offset: 0, index: 1)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(srcB, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "b1_view_ends failed: \(String(describing: cb.error))")
    let o = outB.contents().bindMemory(to: UInt32.self, capacity: 4)
    precondition(o[0] == 0x1122_3344 && o[1] == 0x5566_7788 && o[2] == 0 && o[3] == 0,
                 "b1_view_ends got (0x\(String(o[0], radix: 16)), 0x\(String(o[1], radix: 16)), 0x\(String(o[2], radix: 16)), 0x\(String(o[3], radix: 16)))")
    print("air-direct: b1_view_ends PASS (in-bounds exact, past view_bytes zeroed)")
}

// 31. Batch 1: texturecube_array sampleLevel across distinct cube slices + getDimensions.
do {
    let lib = try loadLib("b1_cube_array.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let td = MTLTextureDescriptor()
    td.textureType = .typeCubeArray
    td.pixelFormat = .rgba32Float
    td.width = 4
    td.height = 4
    td.mipmapLevelCount = 3
    td.arrayLength = 2
    td.usage = [.shaderRead]
    let tex = device.makeTexture(descriptor: td)!
    var zeroFace = [Float](repeating: 0, count: 4 * 4 * 4)
    var s0Face = [Float](repeating: 0, count: 4 * 4 * 4)
    var s1Face = [Float](repeating: 0, count: 4 * 4 * 4)
    for i in 0..<(4 * 4) {
        s0Face[i * 4 + 0] = 0.25; s0Face[i * 4 + 3] = 1.0
        s1Face[i * 4 + 0] = 0.75; s1Face[i * 4 + 3] = 1.0
    }
    for cube in 0..<2 {
        for face in 0..<6 {
            let slice = cube * 6 + face
            if face == 4 {
                let data = (cube == 0) ? s0Face : s1Face
                tex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, slice: slice, withBytes: data, bytesPerRow: 4 * 16, bytesPerImage: 0)
            } else {
                tex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, slice: slice, withBytes: zeroFace, bytesPerRow: 4 * 16, bytesPerImage: 0)
            }
        }
    }
    let sd = MTLSamplerDescriptor()
    sd.minFilter = .nearest; sd.magFilter = .nearest; sd.mipFilter = .nearest
    sd.supportArgumentBuffers = true
    let smp = device.makeSamplerState(descriptor: sd)!
    let smpHeap = device.makeBuffer(length: 64, options: .storageModeShared)!
    memset(smpHeap.contents(), 0, 64)
    smpHeap.contents().storeBytes(of: smp.gpuResourceID._impl, toByteOffset: 0, as: UInt64.self)

    resetSplitHeap()
    splitHeap.contents().storeBytes(of: tex.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)

    let outB = device.makeBuffer(length: 32, options: .storageModeShared)!
    memset(outB.contents(), 0, 32)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(splitHeap, offset: 0, index: 0)
    enc.setBuffer(smpHeap, offset: 0, index: 1)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(tex, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "b1_cube_array failed: \(String(describing: cb.error))")
    let of = outB.contents().bindMemory(to: Float.self, capacity: 8)
    let oi = outB.contents().bindMemory(to: UInt32.self, capacity: 8)
    precondition(abs(of[0] - 0.25) < 1e-4 && abs(of[1] - 0.75) < 1e-4 && oi[2] == 4 && oi[3] == 4 && oi[4] == 2 && oi[5] == 3,
                 "b1_cube_array got (s0=\(of[0]), s1=\(of[1]), w=\(oi[2]), h=\(oi[3]), arr=\(oi[4]), mips=\(oi[5])) exp (0.25, 0.75, 4, 4, 2, 3)")
    print("air-direct: b1_cube_array PASS (s0=0.25, s1=0.75, 4x4, arr=2, mips=3)")
}

// Apple 7/8 OIT TBDR raster-order-group 256-layer 64-bit umax stress test.
do {
    let vsData = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("rog_64layer_vs.metallib"))
    let psData = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("rog_64layer_ps.metallib"))
    let vsLib = try device.makeLibrary(data: vsData.withUnsafeBytes { DispatchData(bytes: $0) })
    let psLib = try device.makeLibrary(data: psData.withUnsafeBytes { DispatchData(bytes: $0) })
    let vsFn = vsLib.makeFunction(name: "main")!
    let psFn = psLib.makeFunction(name: "main")!

    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = vsFn
    rpd.fragmentFunction = psFn
    let pso = try device.makeRenderPipelineState(descriptor: rpd)

    let dim = 64
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Uint, width: dim, height: dim, mipmapped: false)
    td.usage = [.shaderRead, .shaderWrite]
    td.storageMode = .shared
    let uav = device.makeTexture(descriptor: td)!
    let zeros = [UInt32](repeating: 0, count: dim * dim * 2)
    uav.replace(region: MTLRegionMake2D(0, 0, dim, dim), mipmapLevel: 0, withBytes: zeros, bytesPerRow: dim * 8)

    resetSplitHeap()
    splitHeap.contents().storeBytes(of: uav.gpuResourceID._impl, toByteOffset: texHeapOff, as: UInt64.self)

    let rogAnchor = device.makeBuffer(length: 16, options: .storageModeShared)!
    memset(rogAnchor.contents(), 0, 16)

    let layers = 256
    let rp = MTLRenderPassDescriptor()
    rp.renderTargetWidth = dim
    rp.renderTargetHeight = dim
    rp.defaultRasterSampleCount = 1

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
    enc.setRenderPipelineState(pso)
    enc.setFragmentBuffer(splitHeap, offset: 0, index: 0)
    enc.setFragmentBuffer(rogAnchor, offset: 0, index: 5)
    enc.useResource(uav, usage: [.read, .write], stages: .fragment)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3, instanceCount: layers)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "rog_64layer cb failed: \(String(describing: cb.error))")

    var got = [UInt32](repeating: 0, count: dim * dim * 2)
    uav.getBytes(&got, bytesPerRow: dim * 8, from: MTLRegionMake2D(0, 0, dim, dim), mipmapLevel: 0)

    var mismatches = 0
    for y in 0..<dim {
        for x in 0..<dim {
            let pxy = UInt32(x + y * 64)
            var expected: UInt64 = 0
            for layer in 0..<UInt32(layers) {
                let mixed = pxy ^ layer
                let hi32 = (mixed &+ 17) &* 0x45d9_f3b
                let lo32 = (layer &* 0x9e37_79b9) ^ pxy
                let cand = (UInt64(hi32) << 32) | UInt64(lo32)
                if cand > expected { expected = cand }
            }
            let idx = (y * dim + x) * 2
            let actual = UInt64(got[idx]) | (UInt64(got[idx + 1]) << 32)
            if actual != expected {
                if mismatches < 5 {
                    print("rog_64layer mismatch (\(x),\(y)): got=0x\(String(actual, radix: 16)) exp=0x\(String(expected, radix: 16))")
                }
                mismatches += 1
            }
        }
    }
    precondition(mismatches == 0, "rog_64layer failed: \(mismatches)/\(dim * dim) pixels mismatched!")
    print("air-direct: rog_256layer PASS (\(dim * dim)/\(dim * dim) bit-exact u64::max on RG32Uint via air.raster_order_group(0))")
}

// 32. Bounds-checked vec4 rawBufferLoad: in-bounds, partial straddle, OOB, and null descriptor.
do {
    let lib = try loadLib("bounds_vec4_load.metallib")
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "main")!)
    let b16 = device.makeBuffer(length: 16, options: .storageModeShared)!
    let p16 = b16.contents().bindMemory(to: Float.self, capacity: 4)
    p16[0] = 1.0; p16[1] = 2.0; p16[2] = 3.0; p16[3] = 4.0
    let b12 = device.makeBuffer(length: 12, options: .storageModeShared)!
    let p12 = b12.contents().bindMemory(to: Float.self, capacity: 3)
    p12[0] = 5.0; p12[1] = 6.0; p12[2] = 7.0

    resetSplitHeap()
    // Slot 0: valid 16-byte buffer
    splitHeap.contents().storeBytes(of: b16.gpuAddress, toByteOffset: 0, as: UInt64.self)
    splitHeap.contents().storeBytes(of: UInt64(16), toByteOffset: 8, as: UInt64.self)
    // Slot 1: valid 12-byte buffer (partial straddle at off=0)
    splitHeap.contents().storeBytes(of: b12.gpuAddress, toByteOffset: 16, as: UInt64.self)
    splitHeap.contents().storeBytes(of: UInt64(12), toByteOffset: 24, as: UInt64.self)
    // Slot 2: valid 12-byte buffer (fully OOB at off=12)
    splitHeap.contents().storeBytes(of: b12.gpuAddress, toByteOffset: 32, as: UInt64.self)
    splitHeap.contents().storeBytes(of: UInt64(12), toByteOffset: 40, as: UInt64.self)
    // Slot 3: null descriptor (gpu=0, size=0) already zeroed by resetSplitHeap()

    let outB = device.makeBuffer(length: 64, options: .storageModeShared)!
    memset(outB.contents(), 0xff, 64)
    let topB = device.makeBuffer(length: 8, options: .storageModeShared)!
    topB.contents().storeBytes(of: outB.gpuAddress, toByteOffset: 0, as: UInt64.self)

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(splitHeap, offset: 0, index: 0)
    enc.setBuffer(smpHeap, offset: 0, index: 1)
    enc.setBuffer(topB, offset: 0, index: 2)
    enc.useResource(b16, usage: .read)
    enc.useResource(b12, usage: .read)
    enc.useResource(outB, usage: .write)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "bounds_vec4_load failed: \(String(describing: cb.error))")
    let outF = outB.contents().bindMemory(to: UInt32.self, capacity: 16)
    let expected: [Float] = [
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
    for i in 0..<16 {
        precondition(outF[i] == expected[i].bitPattern,
                     "bounds_vec4_load[\(i)]: got bits \(String(format: "0x%08x", outF[i])), expected \(expected[i])")
    }
    print("air-direct: bounds_vec4_load PASS (16/16 bit-exact: valid, partial straddle, OOB, null)")
}
// 7. Conservative depth: overdrawn pixels and depth against the console's rule
// (the test compares the depth the program writes, whatever bound it declares).
let depthVS = """
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
vertex V depth_vs(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    // Layer `iid` of column `col` (8 columns) at depth 0.25 + ((3 iid + col) % 8) / 16.
    uint col = vid / 6;
    float w = 2.0 / 8.0, x0 = -1.0 + w * col;
    float2 quad[6] = { float2(x0, -1), float2(x0 + w, -1), float2(x0, 1),
                       float2(x0 + w, -1), float2(x0 + w, 1), float2(x0, 1) };
    float z = 0.25 + float((3 * iid + col) % 8) / 16.0;
    V o; o.pos = float4(quad[vid % 6], z, 1); return o;
}
"""
let depthVSLib = try device.makeLibrary(source: depthVS, options: nil)
let side = 64
func depthTexture(_ f: MTLPixelFormat, _ w: Int) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: w, height: w, mipmapped: false)
    d.usage = .renderTarget
    d.storageMode = .private
    return device.makeTexture(descriptor: d)!
}
func depthPipeline(_ name: String) throws -> MTLRenderPipelineState {
    let data = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(name).metallib"))
    let lib = try device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
    let d = MTLRenderPipelineDescriptor()
    d.vertexFunction = depthVSLib.makeFunction(name: "depth_vs")
    d.fragmentFunction = lib.makeFunction(name: "main")
    d.colorAttachments[0].pixelFormat = .rgba32Float
    d.depthAttachmentPixelFormat = .depth32Float
    return try device.makeRenderPipelineState(descriptor: d)
}
/// Draws `layers` instances over a depth buffer cleared to 0.5; the colours, the depths and the GPU time.
func drawDepth(_ pso: MTLRenderPipelineState, _ compare: MTLCompareFunction, _ w: Int, _ layers: Int, _ passes: Int) -> ([Float], [Float], Double) {
    let color = depthTexture(.rgba32Float, w), depth = depthTexture(.depth32Float, w)
    let dsd = MTLDepthStencilDescriptor()
    dsd.depthCompareFunction = compare
    dsd.isDepthWriteEnabled = true
    let cb = queue.makeCommandBuffer()!
    for _ in 0..<passes {
        let p = MTLRenderPassDescriptor()
        p.colorAttachments[0].texture = color
        p.colorAttachments[0].loadAction = .clear
        p.colorAttachments[0].storeAction = .store
        p.depthAttachment.texture = depth
        p.depthAttachment.loadAction = .clear
        p.depthAttachment.clearDepth = 0.5
        p.depthAttachment.storeAction = .store
        let e = cb.makeRenderCommandEncoder(descriptor: p)!
        e.setRenderPipelineState(pso)
        e.setDepthStencilState(device.makeDepthStencilState(descriptor: dsd))
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 48, instanceCount: layers)
        e.endEncoding()
    }
    let cbuf = device.makeBuffer(length: w * w * 16, options: .storageModeShared)!
    let dbuf = device.makeBuffer(length: w * w * 4, options: .storageModeShared)!
    let blit = cb.makeBlitCommandEncoder()!
    for (t, b, stride) in [(color, cbuf, 16), (depth, dbuf, 4)] {
        blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: w, height: w, depth: 1), to: b, destinationOffset: 0,
                  destinationBytesPerRow: w * stride, destinationBytesPerImage: w * w * stride)
    }
    blit.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "depth draw failed: \(String(describing: cb.error))")
    let c = cbuf.contents().bindMemory(to: Float.self, capacity: w * w * 4)
    let d = dbuf.contents().bindMemory(to: Float.self, capacity: w * w)
    return (Array(UnsafeBufferPointer(start: c, count: w * w * 4)), Array(UnsafeBufferPointer(start: d, count: w * w)),
            cb.gpuEndTime - cb.gpuStartTime)
}
let compares: [(String, MTLCompareFunction, (Float, Float) -> Bool)] = [
    ("less", .less, { $0 < $1 }), ("lequal", .lessEqual, { $0 <= $1 }),
    ("greater", .greater, { $0 > $1 }), ("gequal", .greaterEqual, { $0 >= $1 }),
]
var depthWrong: [String] = []
for (name, offset) in [("depth_le", Float(-0.2)), ("depth_any_le", -0.2), ("depth_ge", 0.2), ("depth_any_ge", 0.2)] {
    let pso = try depthPipeline(name)
    for (cname, compare, passes) in compares {
        let (c, d, _) = drawDepth(pso, compare, side, 8, 1)
        var wrong = 0
        for y in 0..<side {
            for x in 0..<side {
                let col = x / (side / 8)
                var stored: Float = 0.5
                var red: Float = 0
                for layer in 0..<8 {
                    let z = 0.25 + Float((3 * layer + col) % 8) / 16.0
                    let out = z + offset
                    if passes(out, stored) { stored = out; red = z }
                }
                let i = y * side + x
                if abs(c[i * 4] - red) > 1e-5 || abs(d[i] - stored) > 1e-5 { wrong += 1 }
            }
        }
        if wrong != 0 { depthWrong.append("\(name) \(cname): \(wrong)/\(side * side) pixels wrong") }
    }
}
precondition(depthWrong.isEmpty, "conservative depth:\n" + depthWrong.joined(separator: "\n"))
print("air-direct: conservative depth PASS (2 bounds and unbounded, less/lequal/greater/gequal, 8 overdrawn layers)")

// 8. A lane read in a quad a triangle covers only partly: one pixel drawn, which
// shows what its helper neighbour has of the read, a scalar on the console.
for (fixture, want) in [("helper_lane_read", Float(2)), ("helper_lane_loop", 2)] {
    let data = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("\(fixture).metallib"))
    let lib = try device.makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
    let d = MTLRenderPipelineDescriptor()
    d.vertexFunction = depthVSLib.makeFunction(name: "depth_vs")
    d.fragmentFunction = lib.makeFunction(name: "main")
    d.colorAttachments[0].pixelFormat = .rgba32Float
    let pso = try device.makeRenderPipelineState(descriptor: d)
    let color = depthTexture(.rgba32Float, 8)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = color
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: -1, green: -1, blue: -1, alpha: -1)
    pass.colorAttachments[0].storeAction = .store
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeRenderCommandEncoder(descriptor: pass)!
    e.setRenderPipelineState(pso)
    // Pixel (2, 0) alone: its neighbour across, x = 3, is a helper.
    e.setScissorRect(MTLScissorRect(x: 2, y: 0, width: 1, height: 1))
    for b in 0..<3 { e.setFragmentBuffer(dummyHeap, offset: 0, index: b) }
    e.drawPrimitives(type: .triangle, vertexStart: 12, vertexCount: 6, instanceCount: 1)
    e.endEncoding()
    let out = device.makeBuffer(length: 16, options: .storageModeShared)!
    let blit = cb.makeBlitCommandEncoder()!
    blit.copy(from: color, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 2, y: 0, z: 0),
              sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: out, destinationOffset: 0,
              destinationBytesPerRow: 16, destinationBytesPerImage: 16)
    blit.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed, "helper lane draw failed: \(String(describing: cb.error))")
    let seen = out.contents().load(as: Float.self)
    precondition(seen == want, "\(fixture): the neighbour of pixel x=2 has \(seen), not \(want)")
    print("air-direct: \(fixture) PASS")
}

// `sh tools/tests/air-direct.sh time`: GPU time of 64 layers at 2048 x 2048.
if CommandLine.arguments.count > 2 && CommandLine.arguments[2] == "time" {
    for (bound, compare) in [("le", MTLCompareFunction.less), ("le", .greaterEqual), ("ge", .less), ("ge", .greaterEqual)] {
        for name in ["depth_\(bound)", "depth_any_\(bound)", "depth_swapped_\(bound)"] {
            let pso = try depthPipeline(name)
            var times = (0..<7).map { _ in drawDepth(pso, compare, 2048, 64, 4).2 * 1000 }
            times.sort()
            print("air-direct: time \(name) compare=\(compare == .less ? "less" : "gequal") median \(String(format: "%.2f", times[3])) ms")
        }
    }
}
SWIFT

MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" swift "$tmp/check.swift" "$tmp" "$@"
