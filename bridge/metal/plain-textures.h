// Always on in this A/B branch (Apple GPU family 10 / M5 only, kinds=7, no switch):
// textures the GPU keeps as plain texels, without lossless compression.
// From family 10 on the GPU also compresses compute-written textures, which saves bandwidth
// for coherent access but can hurt scattered writes (read-modify-repack per block).
// 1: compute-written 3D volumes; 2: read-only 3D volumes; 4: compute-written non-RT 2D textures.
#pragma once

enum { TEX_PLAIN_VOLUMES_WRITTEN = 1, TEX_PLAIN_VOLUMES_READ = 2, TEX_PLAIN_FLAT_WRITTEN = 4 };
static const unsigned TEX_PLAIN_KINDS = TEX_PLAIN_VOLUMES_WRITTEN | TEX_PLAIN_VOLUMES_READ | TEX_PLAIN_FLAT_WRITTEN;

// Whether a texture is to be plain: `family` as hayt_family gives it (1010: Apple 10 / M5),
// `volume` for a 3D texture, `usage` as MTLTextureUsage (1 read, 2 write, 4 render target).
static int tex_plain(unsigned kinds, int family, int volume, unsigned long usage, unsigned long samples)
{
    if (!kinds || family < 1010 || samples > 1 || (usage & 4)) return 0;
    if (volume) return (kinds & ((usage & 2) ? TEX_PLAIN_VOLUMES_WRITTEN : TEX_PLAIN_VOLUMES_READ)) != 0;
    return (kinds & TEX_PLAIN_FLAT_WRITTEN) != 0 && (usage & 2) != 0;
}

#ifdef __OBJC__
// Applies plain storage to a texture's descriptor (and its heap size query).
static void tex_plain_apply(MTLTextureDescriptor *d)
{
    static dispatch_once_t once;
    static int is_family10;
    dispatch_once(&once, ^{
        is_family10 = hayt_family(device) >= 1010;
        if (is_family10) {
            fprintf(stderr, "hayt_metal: plain textures enabled on Apple GPU family 10+ (kinds=%u)\n", TEX_PLAIN_KINDS);
        }
    });
    if (is_family10 && tex_plain(TEX_PLAIN_KINDS, hayt_family(device), d.textureType == MTLTextureType3D, d.usage, d.sampleCount)) {
        d.allowGPUOptimizedContents = NO;
    }
}
#endif
