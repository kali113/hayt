// Runs the fuzzer's compute kernels. Each manifest line:
//   <metallib> <input> <output> <threads per group> <groups>
// One buffer holds input and output, the kernel's only root parameter. Several command buffers are in
// flight at a time.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

int main(int argc, const char **argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        dispatch_semaphore_t room = dispatch_semaphore_create(8);
        dispatch_group_t all = dispatch_group_create();
        __block int failed = 0;
        NSString *list = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
        for (NSString *line in [list componentsSeparatedByString:@"\n"]) {
            @autoreleasepool {
                NSArray<NSString *> *f = [line componentsSeparatedByString:@" "];
                if (f.count < 5) continue;
                NSError *e = nil;
                NSData *lib = [NSData dataWithContentsOfFile:f[0]];
                dispatch_data_t dd = dispatch_data_create(lib.bytes, lib.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                id<MTLLibrary> l = [dev newLibraryWithData:dd error:&e];
                id<MTLFunction> fn = [l newFunctionWithName:@"main"];
                id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                if (!p) {
                    printf("PIPELINE %s %s\n", f[0].UTF8String, e.localizedDescription.UTF8String);
                    continue;
                }
                NSData *in = [NSData dataWithContentsOfFile:f[1]];
                id<MTLBuffer> b = [dev newBufferWithBytes:in.bytes length:in.length options:MTLResourceStorageModeShared];
                dispatch_semaphore_wait(room, DISPATCH_TIME_FOREVER);
                if (failed) break;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p];
                // The translator reads a root UAV through a view in the resource
                // heap (address, texture, length): its index and the offset in
                // it are the program's user data.
                uint64_t heap[3] = {b.gpuAddress, 0, in.length};
                uint32_t user[4] = {0, 0, 0, 0};
                [enc setBytes:heap length:sizeof heap atIndex:0];
                [enc setBytes:user length:sizeof user atIndex:2];
                [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [enc dispatchThreadgroups:MTLSizeMake(f[4].integerValue, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(f[3].integerValue, 1, 1)];
                [enc endEncoding];
                NSString *out = f[2], *name = f[0];
                NSUInteger length = in.length;
                dispatch_group_enter(all);
                [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    if (done.status != MTLCommandBufferStatusCompleted) {
                        printf("GPU %s %s\n", name.UTF8String, done.error.localizedDescription.UTF8String);
                        failed = 1;
                    } else {
                        [[NSData dataWithBytesNoCopy:b.contents length:length freeWhenDone:NO] writeToFile:out atomically:NO];
                    }
                    dispatch_semaphore_signal(room);
                    dispatch_group_leave(all);
                }];
                [cb commit];
            }
        }
        dispatch_group_wait(all, DISPATCH_TIME_FOREVER);
        return failed ? 2 : 0;
    }
}
