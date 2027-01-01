// Runs one Direct-AIR compute probe of `emit::semantics_tests` on the Mac's GPU.
// usage: run <hair> <input> <output> <groups> <output bytes>
// The descriptor heap holds the input buffer (entry 0) and the output buffer (entry 1), 16 bytes each:
// { address, size }. The top-level argument buffer is all zeros (the probes' one table starts at entry 0).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 6) return 2;
        NSData *hair = [NSData dataWithContentsOfFile:@(argv[1])];
        NSData *input = [NSData dataWithContentsOfFile:@(argv[2])];
        if (hair.length < 16 || !input.length) return 2;
        uint32_t h[4];
        memcpy(h, hair.bytes, sizeof h);
        if (h[0] != 0x52494148u || (uint64_t)16 + h[1] + h[2] + h[3] != hair.length) return 2;
        const uint8_t *raw = hair.bytes;
        NSString *entry = [[NSString alloc] initWithBytes:raw + 16 length:h[1] encoding:NSUTF8StringEncoding];
        dispatch_data_t data = dispatch_data_create(raw + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
        id<MTLFunction> function = [library newFunctionWithName:entry];
        id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) {
            fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String ?: "no function");
            return 3;
        }
        NSUInteger groups = strtoul(argv[4], NULL, 10), bytes = strtoul(argv[5], NULL, 10);
        id<MTLBuffer> in = [device newBufferWithBytes:input.bytes length:input.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> heap = [device newBufferWithLength:64 * 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> top = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        memset(out.contents, 0, bytes);
        memset(heap.contents, 0, heap.length);
        memset(top.contents, 0, top.length);
        uint64_t *slot = heap.contents;
        slot[0] = in.gpuAddress;
        slot[1] = in.length;
        slot[2] = out.gpuAddress;
        slot[3] = out.length;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:heap offset:0 atIndex:0];
        [encoder setBuffer:heap offset:0 atIndex:1];
        [encoder setBuffer:top offset:0 atIndex:2];
        [encoder useResource:in usage:MTLResourceUsageRead];
        [encoder useResource:out usage:MTLResourceUsageWrite];
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "dispatch: %s\n", commands.error.localizedDescription.UTF8String ?: "failed");
            return 4;
        }
        [[NSData dataWithBytes:out.contents length:bytes] writeToFile:@(argv[3]) atomically:NO];
        return 0;
    }
}
