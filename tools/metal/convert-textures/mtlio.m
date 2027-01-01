// SPDX-License-Identifier: GPL-3.0-or-later
// A test, not part of the runtime: would textures converted once (untiled, in
// a format Metal's fast loading unpacks itself) load cheaper than unpacking and
// untiling them at run time? This half makes the textures from this Mac's own
// desktop pictures (noise where there are none), packs them with each of the
// formats and times MTLIO loading them straight into GPU textures.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/MTLIOCompressor.h>
#import <Metal/Metal.h>
#include <sys/resource.h>
#include <sys/stat.h>

enum { SIZE = 4096, MIPS = 13, TEXTURES = 48, RUNS = 3 };

static double now(void) { return NSProcessInfo.processInfo.systemUptime; }
static double cpu(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
}
static void fail(const char *what, NSError *e) {
    fprintf(stderr, "FAILED: %s %s\n", what, e ? e.localizedDescription.UTF8String : "");
    exit(1);
}

// A plain BC1 block: the corners of the colours' box, the nearest of four.
static void bc1(const uint8_t px[16][4], uint8_t out[8]) {
    int lo[3] = {255, 255, 255}, hi[3] = {0, 0, 0};
    for (int i = 0; i < 16; i++)
        for (int c = 0; c < 3; c++) {
            lo[c] = MIN(lo[c], px[i][c]);
            hi[c] = MAX(hi[c], px[i][c]);
        }
    uint16_t c0 = (hi[0] >> 3) << 11 | (hi[1] >> 2) << 5 | hi[2] >> 3;
    uint16_t c1 = (lo[0] >> 3) << 11 | (lo[1] >> 2) << 5 | lo[2] >> 3;
    uint32_t bits = 0;
    int d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    int len = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    static const uint32_t order[4] = {1, 3, 2, 0}; // from c1 up to c0
    for (int i = 0; i < 16 && c0 != c1; i++) {
        int t = (px[i][0] - lo[0]) * d[0] + (px[i][1] - lo[1]) * d[1] + (px[i][2] - lo[2]) * d[2];
        int step = len ? (t * 3 + len / 2) / len : 0;
        bits |= order[MAX(0, MIN(3, step))] << (2 * i);
    }
    memcpy(out, &c0, 2);
    memcpy(out + 2, &c1, 2);
    memcpy(out + 4, &bits, 4);
}

static void put(uint64_t w[2], int *at, uint32_t v, int n) {
    for (int i = 0; i < n; i++, (*at)++)
        w[*at >> 6] |= (uint64_t)((v >> i) & 1) << (*at & 63);
}

// A plain BC7 mode 6 block: one pair of endpoints, sixteen 4-bit indices.
static void bc7(const uint8_t px[16][4], uint8_t out[16]) {
    int lo[4] = {255, 255, 255, 255}, hi[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++)
        for (int c = 0; c < 4; c++) {
            lo[c] = MIN(lo[c], px[i][c]);
            hi[c] = MAX(hi[c], px[i][c]);
        }
    int d[4], len = 0, index[16];
    for (int c = 0; c < 4; c++) {
        d[c] = hi[c] - lo[c];
        len += d[c] * d[c];
    }
    for (int i = 0; i < 16; i++) {
        int t = 0;
        for (int c = 0; c < 4; c++) t += (px[i][c] - lo[c]) * d[c];
        index[i] = len ? MAX(0, MIN(15, (int)(((int64_t)t * 15 + len / 2) / len))) : 0;
    }
    int *a = lo, *b = hi;
    if (index[0] >= 8) { // the first index has no top bit
        a = hi;
        b = lo;
        for (int i = 0; i < 16; i++) index[i] = 15 - index[i];
    }
    uint64_t w[2] = {0, 0};
    int at = 0;
    put(w, &at, 0x40, 7);
    for (int c = 0; c < 4; c++) {
        put(w, &at, a[c] >> 1, 7);
        put(w, &at, b[c] >> 1, 7);
    }
    put(w, &at, a[0] & 1, 1);
    put(w, &at, b[0] & 1, 1);
    for (int i = 0; i < 16; i++) put(w, &at, index[i], i ? 4 : 3);
    memcpy(out, w, 16);
}

static NSArray<NSURL *> *pictures(void) {
    NSString *dir = NSProcessInfo.processInfo.environment[@"PICTURES"] ?: @"/System/Library/Desktop Pictures";
    NSMutableArray *found = [NSMutableArray array];
    for (NSString *name in [NSFileManager.defaultManager subpathsAtPath:dir]) {
        NSString *ext = name.pathExtension.lowercaseString;
        if ([@[ @"heic", @"jpg", @"jpeg", @"png" ] containsObject:ext])
            [found addObject:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:name]]];
    }
    [found sortUsingComparator:^(NSURL *x, NSURL *y) { return [x.path compare:y.path]; }];
    return found;
}

// Texture `n`: a picture stretched to SIZE, turned another way each time round.
static void paint(NSArray<NSURL *> *from, int n, uint8_t *rgba) {
    CGImageRef image = NULL;
    if (from.count) {
        CGImageSourceRef s = CGImageSourceCreateWithURL((__bridge CFURLRef)from[n % from.count], NULL);
        if (s) {
            image = CGImageSourceCreateImageAtIndex(s, 0, NULL);
            CFRelease(s);
        }
    }
    if (!image) {
        uint32_t r = 2463534242u + n;
        for (int y = 0; y < SIZE; y++)
            for (int x = 0; x < SIZE; x++) {
                r ^= r << 13, r ^= r >> 17, r ^= r << 5;
                uint8_t *p = rgba + (size_t)(y * SIZE + x) * 4;
                p[0] = (x / 16 + n * 7 + (r & 7)), p[1] = (y / 16 + (r >> 8 & 7)), p[2] = ((x ^ y) / 32), p[3] = 255;
            }
        return;
    }
    CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba, SIZE, SIZE, 8, SIZE * 4, space, (uint32_t)kCGImageAlphaPremultipliedLast);
    int turn = from.count ? n / (int)from.count : 0;
    CGContextTranslateCTM(ctx, SIZE / 2, SIZE / 2);
    CGContextRotateCTM(ctx, turn % 4 * M_PI_2);
    CGContextDrawImage(ctx, CGRectMake(-SIZE / 2, -SIZE / 2, SIZE, SIZE), image);
    CGContextRelease(ctx);
    CGColorSpaceRelease(space);
    CGImageRelease(image);
}

static size_t mipBytes(int mip, int unit) {
    size_t blocks = (MAX(SIZE >> mip, 1) + 3) / 4;
    return blocks * blocks * unit;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) fail("usage: mtlio <folder>", nil);
        NSString *out = @(argv[1]);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) fail("no Metal device", nil);
        NSArray<NSURL *> *from = pictures();
        printf("%s, %d textures of %dx%d (BC7 and BC1 by turns) from %lu desktop pictures%s\n", device.name.UTF8String,
               TEXTURES, SIZE, SIZE, (unsigned long)from.count, from.count ? "" : " (none found: made-up noise)");

        size_t offsets[TEXTURES + 1];
        offsets[0] = 0;
        for (int n = 0; n < TEXTURES; n++) {
            size_t bytes = 0;
            for (int m = 0; m < MIPS; m++) bytes += mipBytes(m, n % 2 ? 8 : 16);
            offsets[n + 1] = offsets[n] + bytes;
        }
        size_t total = offsets[TEXTURES];
        uint8_t *raw = malloc(total);
        size_t *starts = offsets;
        dispatch_apply(TEXTURES, DISPATCH_APPLY_AUTO, ^(size_t n) {
            @autoreleasepool {
                int unit = n % 2 ? 8 : 16;
                uint8_t *rgba = calloc(SIZE * SIZE, 4), *to = raw + starts[n];
                paint(from, (int)n, rgba);
                for (int m = 0; m < MIPS; m++) {
                    int w = MAX(SIZE >> m, 1), blocks = (w + 3) / 4;
                    for (int by = 0; by < blocks; by++)
                        for (int bx = 0; bx < blocks; bx++) {
                            uint8_t px[16][4];
                            for (int i = 0; i < 16; i++) {
                                int x = MIN(bx * 4 + i % 4, w - 1), y = MIN(by * 4 + i / 4, w - 1);
                                memcpy(px[i], rgba + (size_t)(y * w + x) * 4, 4);
                            }
                            if (unit == 8) bc1(px, to);
                            else bc7(px, to);
                            to += unit;
                        }
                    // The next mip, in place.
                    int half = MAX(w / 2, 1);
                    for (int y = 0; w > 1 && y < half; y++)
                        for (int x = 0; x < half; x++)
                            for (int c = 0; c < 4; c++)
                                rgba[(size_t)(y * half + x) * 4 + c] =
                                    (rgba[(size_t)(2 * y * w + 2 * x) * 4 + c] + rgba[(size_t)(2 * y * w + 2 * x + 1) * 4 + c] +
                                     rgba[(size_t)((2 * y + 1) * w + 2 * x) * 4 + c] + rgba[(size_t)((2 * y + 1) * w + 2 * x + 1) * 4 + c] + 2) / 4;
                }
                free(rgba);
            }
        });
        NSString *rawPath = [out stringByAppendingPathComponent:@"textures.raw"];
        if (![[NSData dataWithBytesNoCopy:raw length:total freeWhenDone:NO] writeToFile:rawPath atomically:NO])
            fail("writing the raw textures", nil);

        NSMutableArray<id<MTLTexture>> *textures = [NSMutableArray array];
        for (int n = 0; n < TEXTURES; n++) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:n % 2 ? MTLPixelFormatBC1_RGBA : MTLPixelFormatBC7_RGBAUnorm
                                             width:SIZE height:SIZE mipmapped:YES];
            d.storageMode = MTLStorageModePrivate;
            id<MTLTexture> t = [device newTextureWithDescriptor:d];
            if (!t) fail("making a texture", nil);
            [textures addObject:t];
        }
        MTLIOCommandQueueDescriptor *qd = [MTLIOCommandQueueDescriptor new];
        qd.type = MTLIOCommandQueueTypeConcurrent;
        NSError *error = nil;
        id<MTLIOCommandQueue> io = [device newIOCommandQueueWithDescriptor:qd error:&error];
        if (!io) fail("no IO queue", error);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> back = [device newBufferWithLength:total options:MTLResourceStorageModeShared];

        struct { const char *name; int method; } kinds[] = {
            {"not packed", -1},
            {"lz4", MTLIOCompressionMethodLZ4},
            {"lzbitmap", MTLIOCompressionMethodLZBitmap},
            {"lzfse", MTLIOCompressionMethodLZFSE},
            {"zlib", MTLIOCompressionMethodZlib},
        };
        NSMutableString *table = [NSMutableString string];
        printf("\n%-11s %10s %7s %12s %12s %12s\n", "packed as", "on disk", "of raw", "convert", "load", "processor");
        for (int k = 0; k < 5; k++) {
            @autoreleasepool {
                NSString *path = rawPath;
                double converted = 0;
                if (kinds[k].method >= 0) {
                    path = [out stringByAppendingPathComponent:[NSString stringWithFormat:@"textures.%s", kinds[k].name]];
                    unlink(path.fileSystemRepresentation);
                    double t0 = now();
                    MTLIOCompressionContext c = MTLIOCreateCompressionContext(
                        path.fileSystemRepresentation, (MTLIOCompressionMethod)kinds[k].method, MTLIOCompressionContextDefaultChunkSize());
                    if (!c) fail("no compression context", nil);
                    MTLIOCompressionContextAppendData(c, raw, total);
                    if (MTLIOFlushAndDestroyCompressionContext(c) != MTLIOCompressionStatusComplete) fail("packing", nil);
                    converted = now() - t0;
                }
                struct stat st;
                if (stat(path.fileSystemRepresentation, &st)) fail("stat", nil);
                NSURL *url = [NSURL fileURLWithPath:path];
                id<MTLIOFileHandle> file = kinds[k].method < 0
                    ? [device newIOFileHandleWithURL:url error:&error]
                    : [device newIOFileHandleWithURL:url compressionMethod:(MTLIOCompressionMethod)kinds[k].method error:&error];
                if (!file) fail("opening the packed file", error);
                double wall = 1e9, used = 1e9;
                for (int run = 0; run < RUNS; run++) {
                    @autoreleasepool {
                        double t0 = now(), c0 = cpu();
                        NSMutableArray<id<MTLIOCommandBuffer>> *sent = [NSMutableArray array];
                        for (int n = 0; n < TEXTURES; n++) {
                            int unit = n % 2 ? 8 : 16;
                            id<MTLIOCommandBuffer> cb = [io commandBuffer];
                            size_t at = offsets[n];
                            for (int m = 0; m < MIPS; m++) {
                                int w = MAX(SIZE >> m, 1);
                                [cb loadTexture:textures[n] slice:0 level:m size:MTLSizeMake(w, w, 1)
                                    sourceBytesPerRow:(w + 3) / 4 * unit sourceBytesPerImage:mipBytes(m, unit)
                                    destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:file sourceHandleOffset:at];
                                at += mipBytes(m, unit);
                            }
                            [cb commit];
                            [sent addObject:cb];
                        }
                        for (id<MTLIOCommandBuffer> cb in sent) {
                            [cb waitUntilCompleted];
                            if (cb.status != MTLIOStatusComplete) fail("loading", cb.error);
                        }
                        wall = MIN(wall, now() - t0);
                        used = MIN(used, cpu() - c0);
                    }
                }
                // What landed in the textures is what was packed.
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (int n = 0; n < TEXTURES; n++) {
                    int unit = n % 2 ? 8 : 16;
                    size_t at = offsets[n];
                    for (int m = 0; m < MIPS; m++) {
                        int w = MAX(SIZE >> m, 1);
                        [blit copyFromTexture:textures[n] sourceSlice:0 sourceLevel:m sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(w, w, 1) toBuffer:back destinationOffset:at
                       destinationBytesPerRow:(w + 3) / 4 * unit destinationBytesPerImage:mipBytes(m, unit)];
                        at += mipBytes(m, unit);
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (memcmp(back.contents, raw, total)) fail("the loaded textures differ from the packed ones", nil);
                memset(back.contents, 0, total);
                printf("%-11s %7.0f MB %6.0f%% %10.1f s %10.3f s %10.3f s\n", kinds[k].name, st.st_size / 1e6,
                       100.0 * st.st_size / total, converted, wall, used);
                [table appendFormat:@"%s\t%lld\t%f\t%f\n", kinds[k].name, (long long)st.st_size, wall, used];
            }
        }
        [table writeToFile:[out stringByAppendingPathComponent:@"mtlio.tsv"] atomically:NO encoding:NSUTF8StringEncoding error:nil];
        free(raw);
    }
    return 0;
}
