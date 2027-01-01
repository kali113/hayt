// Random pass sequences through the bridge's command stream, compared byte for byte with the same
// commands run one at a time. Built and run by pass-race.sh, which puts the bridge's structs first.
//
// A case is a list of operations (render, multisample, compute, copies, clears, uploads, resolves,
// aliasing) on colour, depth, 3D, multisample and aliased textures and on buffers, from its seed.
// The reference runs every operation in a command buffer of its own and waits, on targets made so
// that the GPU does not compress them. The product stream has only the barriers the operations need
// (scoped, placed anywhere between the two uses), is cut into random submissions, and several copies
// of it are in flight at once on textures of their own.
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "pass-race: line %d: %s (seed %u)\n", __LINE__, #x, g_seed); exit(2); } } while (0)

enum { NCOL = 10, MAXMIP = 3, MAXLAYER = 3, NBUF = 3, MAXOPS = 220, SETS = 3 };
// Colour textures 0-3: group 0; 4-7: group 1; 8, 9: two textures over the same memory (group 0's shape).
enum { T_ALIAS_X = 8, T_ALIAS_Y = 9, R_DEPTH0 = NCOL, R_DEPTH1, R_MS, R_VOL, R_BUF0, R_BUF1, R_BUF2, R_ARGS, R_QHEAP, NRES };
enum { S_D = 1, S_B = 2, S_R = 8 };
static const size_t BUF = 1 << 20, USRC = 20 << 20, OUT = 40 << 20;

static unsigned g_seed;
static uint32_t (**calls)(void *);
static id<MTLDevice> dev;
static _Atomic u64 completion, errors, gpu_ns;

struct fmt { unsigned pf, bpp; int uint_, blend, cls; }; // cls: how upload data must look
static const struct fmt FMTS[] = {
    {70, 4, 0, 1, 0}, {71, 4, 0, 1, 0}, {80, 4, 0, 1, 0}, {10, 1, 0, 1, 0}, {20, 2, 0, 1, 0}, {90, 4, 0, 1, 0},
    {65, 4, 0, 1, 1}, {115, 8, 0, 1, 1}, {55, 4, 0, 0, 2}, {105, 8, 0, 0, 2}, {125, 16, 0, 0, 2}, {92, 4, 0, 1, 3},
    {53, 4, 1, 0, 0}, {73, 4, 1, 0, 0}, {123, 16, 1, 0, 0},
};
enum { NFMT = sizeof(FMTS) / sizeof(*FMTS) };

static uint64_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static uint32_t below(uint32_t n) { return n ? rnd() % n : 0; }
static int chance(unsigned pct) { return below(100) < pct; }
static void seed_rng(uint64_t s) { rs = s * 0x9E3779B97F4A7C15ull + 1; for (int i = 0; i < 8; i++) rnd(); }

// ---- the shape of a case ----
struct shape { unsigned w, h, mips, layers, depth_fmt; };
static struct shape grp[2];
static unsigned tfmt[NCOL], tsw[NCOL], volw, volh, vold, volfmt;

static void choose_shape(void) {
    const unsigned pal[3] = { below(NFMT), below(NFMT), below(NFMT) };
    for (int g = 0; g < 2; g++) {
        grp[g] = (struct shape){ 0, 0, 1 + below(MAXMIP), chance(30) ? 2 + below(MAXLAYER - 1) : 1, chance(40) ? 260u : 252u };
        grp[g].w = 33 + below(chance(20) ? 420 : 224);
        grp[g].h = 33 + below(chance(20) ? 250 : 160);
    }
    for (int i = 0; i < NCOL; i++) {
        tfmt[i] = chance(85) ? pal[below(3)] : below(NFMT);
        tsw[i] = chance(50);
    }
    // The multisample target resolves into texture 0, which therefore has a format that resolves.
    while (FMTS[tfmt[0]].uint_ || FMTS[tfmt[0]].pf == 125 || FMTS[tfmt[0]].pf == 55 || FMTS[tfmt[0]].pf == 105) tfmt[0] = below(NFMT);
    tfmt[T_ALIAS_Y] = tfmt[T_ALIAS_X]; tsw[T_ALIAS_Y] = tsw[T_ALIAS_X];
    volw = 20 + below(100); volh = 20 + below(100); vold = 2 + below(7);
    volfmt = tfmt[below(8)];
}
static const struct shape *shape_of(int t) { return &grp[t >= 4 && t < 8]; }
static unsigned mipdim(unsigned v, unsigned m) { return v >> m ? v >> m : 1; }

// ---- the resources of a copy of the case ----
struct set { u64 tex[NCOL], view[NCOL], depth[2], ms, vol, heap; u64 vid[NCOL], did[2], vlevel[NCOL], vslice[NCOL];
             struct new_buffer_args buf[NBUF], args, out, idx, qh; int made; };

static u64 make_tex(unsigned type, unsigned pf, unsigned w, unsigned h, unsigned d, unsigned layers, unsigned levels,
                    unsigned samples, unsigned usage, u64 *rid) {
    struct texture_args t = { .type = type, .format = pf, .width = w, .height = h, .depth = d, .layers = layers,
                              .levels = levels, .samples = samples, .usage = usage, .storage = 2 };
    CHECK(!calls[9](&t) && t.ok);
    if (rid) *rid = t.resource_id;
    return t.handle;
}
static void release(u64 h) { struct release_args a = { h }; if (h) calls[5](&a); }

static void set_release(struct set *s) {
    if (!s->made) return;
    for (int i = 0; i < NCOL; i++) { release(s->view[i]); release(s->tex[i]); }
    release(s->depth[0]); release(s->depth[1]); release(s->ms); release(s->vol); release(s->heap);
    for (int i = 0; i < NBUF; i++) release(s->buf[i].handle);
    release(s->args.handle); release(s->out.handle); release(s->idx.handle); release(s->qh.handle);
    s->made = 0;
}

static void set_make(struct set *s, int reference) {
    memset(s, 0, sizeof(*s));
    const unsigned plain = reference ? 0x10 : 0; // a pixel format view: no lossless compression
    struct placed_args q;
    {
        const struct shape *sh = shape_of(T_ALIAS_X);
        q = (struct placed_args){ .op = 0, .type = 3, .format = FMTS[tfmt[T_ALIAS_X]].pf, .width = sh->w, .height = sh->h, .depth = 1,
                                  .layers = sh->layers, .levels = sh->mips, .samples = 1, .usage = (tsw[T_ALIAS_X] ? 7 : 5) | plain };
        CHECK(!calls[21](&q) && q.ok);
        struct placed_args hp = { .op = 1, .size = q.size * 2 };
        CHECK(!calls[21](&hp) && hp.ok);
        s->heap = hp.handle;
    }
    for (int i = 0; i < NCOL; i++) {
        const struct shape *sh = shape_of(i);
        const unsigned usage = (tsw[i] ? 7 : 5) | plain;
        if (i >= T_ALIAS_X) {
            struct placed_args p = q;
            p.op = 2; p.heap = s->heap; p.offset = 0; p.ok = 0;
            CHECK(!calls[21](&p) && p.ok);
            s->tex[i] = p.handle; s->vid[i] = p.resource_id;
        } else {
            s->tex[i] = make_tex(3, FMTS[tfmt[i]].pf, sh->w, sh->h, 1, sh->layers, sh->mips, 1, usage, &s->vid[i]);
        }
        // A view of one subresource, for copies that name the same memory another way.
        s->vlevel[i] = (g_seed + i) % sh->mips; s->vslice[i] = (g_seed / 7 + i) % sh->layers;
        struct view_args v = { .texture = s->tex[i], .format = FMTS[tfmt[i]].pf, .type = 2, .level = s->vlevel[i], .levels = 1,
                               .slice = s->vslice[i], .slices = 1 };
        CHECK(!calls[14](&v) && v.ok);
        s->view[i] = v.handle;
    }
    for (int g = 0; g < 2; g++)
        s->depth[g] = make_tex(3, grp[g].depth_fmt, grp[g].w, grp[g].h, 1, grp[g].layers, grp[g].mips, 1, 5 | plain, &s->did[g]);
    s->ms = make_tex(4, FMTS[tfmt[0]].pf, grp[0].w, grp[0].h, 1, 1, 1, 4, 5 | plain, NULL);
    s->vol = make_tex(7, FMTS[volfmt].pf, volw, volh, vold, 1, 1, 1, 7 | plain, NULL);
    for (int i = 0; i < NBUF; i++) { s->buf[i] = (struct new_buffer_args){ .len = BUF }; CHECK(!calls[16](&s->buf[i]) && s->buf[i].ok); }
    s->args = (struct new_buffer_args){ .len = 4096 }; CHECK(!calls[16](&s->args) && s->args.ok);
    s->out = (struct new_buffer_args){ .len = OUT }; CHECK(!calls[16](&s->out) && s->out.ok);
    s->idx = (struct new_buffer_args){ .len = 65536 }; CHECK(!calls[16](&s->idx) && s->idx.ok);
    s->qh = (struct new_buffer_args){ .len = 4096 }; CHECK(!calls[16](&s->qh) && s->qh.ok);
    uint32_t *ix = (uint32_t *)(uintptr_t)s->idx.cpu;
    for (unsigned i = 0; i < 16384; i++) ix[i] = i ^ (i % 7 == 0 ? 3 : 0);
    s->made = 1;
}

// ---- programs ----
static NSMutableDictionary *cache;
static u64 usrc;

static NSString *const HEAD = @"#include <metal_stdlib>\nusing namespace metal;\n"
 "uint scr(uint x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}\n";

static id<MTLLibrary> library(NSString *src) {
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    id<MTLLibrary> l = [dev newLibraryWithSource:src options:o error:&e];
    if (!l) { fprintf(stderr, "%s\n%s\n", e.localizedDescription.UTF8String, src.UTF8String); exit(2); }
    return l;
}
static u64 keep(NSString *key, id o) { CHECK(o); cache[key] = o; return (u64)(uintptr_t)(__bridge void *)o; }
static u64 have(NSString *key) { id o = cache[key]; return o ? (u64)(uintptr_t)(__bridge void *)o : 0; }

// src kind: 0 none, 1 float, 2 uint, 3 depth.
static NSString *src_decl(int kind) { return kind == 3 ? @"depth2d_array<float, access::read>" : kind == 2 ? @"texture2d_array<uint, access::read>" : @"texture2d_array<float, access::read>"; }
static NSString *src_read(int kind) {
    if (!kind) return @"uint s=0;";
    NSString *g = @"uint2(p)%uint2(a.src.get_width(a.smip),a.src.get_height(a.smip)),a.sslice,a.smip";
    if (kind == 3) return [NSString stringWithFormat:@"uint s=as_type<uint>(a.src.read(%@));", g];
    return [NSString stringWithFormat:@"uint4 t=%@(a.src.read(%@)); uint s=t.x^(t.y*3u)^(t.z*5u)^(t.w*7u);", kind == 2 ? @"" : @"as_type<uint4>", g];
}

// Render: `n` colour outputs of the given classes. uav: the fragment adds into buffer 1.
static u64 render_pso(const unsigned *pfs, const int *uints, int n, unsigned dfmt, int samples, int skind, int blend, int uav) {
    NSMutableString *key = [NSMutableString stringWithFormat:@"r %u %d %d %d %d", dfmt, samples, skind, blend, uav];
    for (int i = 0; i < n; i++) [key appendFormat:@" %u", pfs[i]];
    u64 h = have(key);
    if (h) return h;
    NSMutableString *s = [HEAD mutableCopy];
    [s appendFormat:@"struct A{uint seed; float w,h; uint mode; uint smip,sslice; uint2 pad; %@ src;};\n", src_decl(skind)];
    // Triangles in pixels: some small and aligned to tiles, some large.
    [s appendString:@"struct V{float4 pos [[position]]; uint label [[flat]];};\n"
      "vertex V vs(uint v [[vertex_id]], uint inst [[instance_id]], constant A &a [[buffer(2)]]){\n"
      " uint t=v/3u,k=v%3u; uint hs=scr(a.seed^scr(t+inst*977u)),g=scr(hs+13u);\n"
      " float2 sz=float2(a.w,a.h); float2 c; float e;\n"
      " if(a.mode==0){e=float(6+(g>>24)%24u); c=float2((hs%(uint(a.w)/16u+1u))*16u+(hs>>20)%10u,(g%(uint(a.h)/16u+1u))*16u+(g>>20)%10u);}\n"
      " else if(a.mode==1){e=float(20+(g>>24)%90u); c=float2(hs%uint(a.w),g%uint(a.h))-e*0.4f;}\n"
      " else {e=2.5f*max(a.w,a.h); c=float2(-float((hs>>8)%16u),-float((g>>8)%16u));}\n"
      " float2 q=c+float2(k==1u?e:0.f,k==2u?e:0.f);\n"
      " V o; o.pos=float4(q.x/sz.x*2.f-1.f,1.f-q.y/sz.y*2.f,float(scr(hs+7u)&0xffffu)/65536.f,1.f); o.label=hs; return o; }\n"];
    if (n) {
        [s appendString:@"struct O{"];
        for (int i = 0; i < n; i++) [s appendFormat:@"%@ c%d [[color(%d)]];", uints[i] ? @"uint4" : @"float4", i, i];
        [s appendString:@"};\n"];
    }
    [s appendFormat:@"fragment %@ fs(V v [[stage_in]], constant A &a [[buffer(2)]], device const uint *b [[buffer(0)]]%@){\n",
        n ? @"O" : @"void", uav ? @", device atomic_uint *u [[buffer(1)]]" : @""];
    [s appendFormat:@" uint2 p=uint2(v.pos.xy); %@\n uint h=scr(v.label^s)+b[(p.x+p.y*37u)&4095u];\n", src_read(skind)];
    if (uav) [s appendString:@" atomic_fetch_add_explicit(&u[(p.x/8u+p.y*5u)&4095u], h&0xffffu, memory_order_relaxed);\n"];
    if (n) {
        [s appendString:@" O o;\n"];
        for (int i = 0; i < n; i++) {
            if (uints[i]) [s appendFormat:@" {uint x=scr(h+%du); o.c%d=uint4(x&255u,(x>>8)&255u,(x>>16)&255u,x>>24);}\n", i, i];
            else [s appendFormat:@" {uint x=scr(h+%du); o.c%d=float4(uint4(x&255u,(x>>8)&255u,(x>>16)&255u,x>>24))/255.f;}\n", i, i];
        }
        [s appendString:@" return o;"];
    }
    [s appendString:@"}\n"];
    id<MTLLibrary> l = library(s);
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [l newFunctionWithName:@"vs"];
    d.fragmentFunction = [l newFunctionWithName:@"fs"];
    for (int i = 0; i < n; i++) {
        d.colorAttachments[i].pixelFormat = (MTLPixelFormat)pfs[i];
        int can = 0;
        for (int f = 0; f < NFMT; f++) if (FMTS[f].pf == pfs[i]) can = FMTS[f].blend;
        if (blend && can) {
            d.colorAttachments[i].blendingEnabled = YES;
            d.colorAttachments[i].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[i].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
    }
    if (dfmt) d.depthAttachmentPixelFormat = (MTLPixelFormat)dfmt;
    if (dfmt == 260) d.stencilAttachmentPixelFormat = (MTLPixelFormat)dfmt;
    d.rasterSampleCount = (NSUInteger)samples;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) fprintf(stderr, "%s\n%s\n", e.localizedDescription.UTF8String, s.UTF8String);
    return keep(key, p);
}

static u64 depth_state(int dwrite, int cmp, int stencil) {
    NSString *key = [NSString stringWithFormat:@"d %d %d %d", dwrite, cmp, stencil];
    u64 h = have(key);
    if (h) return h;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthWriteEnabled = dwrite;
    d.depthCompareFunction = (MTLCompareFunction)cmp;
    if (stencil) {
        MTLStencilDescriptor *f = [MTLStencilDescriptor new];
        f.stencilCompareFunction = stencil == 1 ? MTLCompareFunctionAlways : MTLCompareFunctionGreaterEqual;
        f.depthStencilPassOperation = stencil == 1 ? MTLStencilOperationReplace : MTLStencilOperationIncrementWrap;
        f.depthFailureOperation = MTLStencilOperationInvert;
        d.frontFaceStencil = f; d.backFaceStencil = f;
    }
    return keep(key, [dev newDepthStencilStateWithDescriptor:d]);
}

// Compute: read a source, write a texture (dst 1 float, 2 uint) or a buffer (dst 0), or indirect draw arguments (3).
static u64 compute_pso(int skind, int dkind) {
    NSString *key = [NSString stringWithFormat:@"c %d %d", skind, dkind];
    u64 h = have(key);
    if (h) return h;
    NSMutableString *s = [HEAD mutableCopy];
    [s appendFormat:@"struct A{uint seed,w,h,mode; uint smip,sslice,dmip,dslice; %@ src;%@};\n", src_decl(skind),
        dkind == 1 ? @" texture2d_array<float, access::write> dst;" : dkind == 2 ? @" texture2d_array<uint, access::write> dst;" : @""];
    [s appendString:@"kernel void k(constant A &a [[buffer(2)]], device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint2 p [[thread_position_in_grid]]){\n"];
    if (dkind == 3) {
        [s appendString:@" if(p.x>=16u||p.y) return; uint x=scr(a.seed+p.x+in[p.x]);\n"
          " out[p.x*4u]=3u*(1u+x%60u); out[p.x*4u+1u]=1u+(x>>8)%3u; out[p.x*4u+2u]=3u*((x>>12)%500u); out[p.x*4u+3u]=0; uint y=scr(x); out[256u+p.x*3u]=y%5u; out[257u+p.x*3u]=1u+(y>>8)%4u; out[258u+p.x*3u]=1u; }\n"];
    } else {
        [s appendFormat:@" if(p.x>=a.w||p.y>=a.h) return; %@\n uint x=scr(a.seed^s^scr(p.x+p.y*4099u))+in[(p.x+p.y*a.w)&4095u];\n", src_read(skind)];
        if (dkind == 1) [s appendString:@" a.dst.write(float4(uint4(x&255u,(x>>8)&255u,(x>>16)&255u,x>>24))/255.f, p, a.dslice, a.dmip); }\n"];
        else if (dkind == 2) [s appendString:@" a.dst.write(uint4(x&255u,(x>>8)&255u,(x>>16)&255u,x>>24), p, a.dslice, a.dmip); }\n"];
        else if (dkind == 4) [s appendString:@" out[(p.x+p.y*a.w)%(262144u)]=x; }\n"]; // records of one indirect dispatch overlap: the same value from each
        else [s appendString:@" uint i=(p.x+p.y*a.w)%(262144u); out[i]=out[i]*31u+x; }\n"];
    }
    id<MTLLibrary> l = library(s);
    NSError *e = nil;
    return keep(key, [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e]);
}

// ---- operations ----
enum { OP_PASS, OP_MSPASS, OP_COMPUTE, OP_ARGSWRITE, OP_COPYTEX, OP_UPLOAD, OP_DOWNLOAD, OP_BUFCOPY, OP_FILL, OP_CLEARRECT, OP_CLEARUAV, OP_RESOLVE, OP_ALIAS, OP_CLEARPASS, OP_DISCARD, OP_INDCOMPUTE, OP_QRESOLVE, OP_CLEARBUF, NOPS };
static const char *OPNAME[] = { "pass", "mspass", "compute", "argswrite", "copytex", "upload", "download", "bufcopy", "fill", "clearrect", "clearuav", "resolve", "alias", "clearpass", "discard", "indcompute", "qresolve", "clearbuf" };

// An operation is a seed and a kind; what it does follows from them and from what is valid when it comes.
struct op { int kind; uint32_t seed; int off; };
struct use { int res, stage, write; };
enum { WORDS = 1 << 18, ARENA = 1 << 19 };
struct stream { u64 w[WORDS]; u64 n; uint8_t arena[ARENA]; size_t used; };
struct built { struct use use[16]; int nuse; };

struct valid { uint8_t v[NRES][MAXMIP][MAXLAYER]; uint8_t st[2][MAXMIP][MAXLAYER]; };
// The last pass's targets, which a discard prefers: what the queue looks ahead for.
static int last_rt[9], n_last_rt;
static int all_valid(const struct valid *v, int r) {
    const struct shape *sh = r < NCOL ? shape_of(r) : &grp[r == R_DEPTH1];
    for (unsigned m = 0; m < sh->mips; m++) for (unsigned l = 0; l < sh->layers; l++) if (!v->v[r][m][l]) return 0;
    return 1;
}
static void use(struct built *b, int res, int stage, int write) {
    for (int i = 0; i < b->nuse; i++)
        if (b->use[i].res == res) { b->use[i].stage |= stage; b->use[i].write |= write; return; }
    CHECK(b->nuse < 16);
    b->use[b->nuse++] = (struct use){ res, stage, write };
}
static void put(struct stream *s, u64 kind, const u64 *ops, u64 n) {
    CHECK(s->n + n + 1 < WORDS);
    s->w[s->n++] = kind | ((n + 1) << 16);
    for (u64 i = 0; i < n; i++) s->w[s->n++] = ops[i];
}
#define PUT(s, k, ...) do { const u64 _o[] = { __VA_ARGS__ }; put(s, k, _o, sizeof(_o) / 8); } while (0)
static u64 arena(struct stream *s, const void *p, size_t n) {
    s->used = (s->used + 15) & ~(size_t)15;
    CHECK(s->used + n <= ARENA);
    memcpy(s->arena + s->used, p, n);
    s->used += n;
    return (u64)(uintptr_t)(s->arena + s->used - n);
}
static u64 f2(float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return (u64)x | (u64)y << 32; }

// A clear colour that converts the same whichever way the hardware converts it: compressed and
// uncompressed targets round 8-bit sRGB and 10-bit values differently (seen on an M5 Pro).
static u64 clear_pair(int t_fmt) {
    if (FMTS[t_fmt].uint_) { const unsigned a = below(200), b = below(200); return f2((float)a, (float)b); }
    const int exact = FMTS[t_fmt].cls != 0 ? 8 : 1;
    const unsigned a = below(exact + 1), b = below(exact + 1);
    return f2((float)a / exact, (float)b / exact);
}

// A colour texture or depth buffer to read in a shader, not one the operation writes. Returns its resource or -1.
static int pick_source(const struct valid *v, unsigned avoid_mask, unsigned *smip, unsigned *sslice, int *skind) {
    for (int tries = 0; tries < 6; tries++) {
        int r = chance(15) ? R_DEPTH0 + (int)below(2) : (int)below(NCOL);
        if (avoid_mask >> r & 1 || !all_valid(v, r)) continue;
        const struct shape *sh = r < NCOL ? shape_of(r) : &grp[r - R_DEPTH0];
        *smip = below(sh->mips); *sslice = below(sh->layers);
        *skind = r >= NCOL ? 3 : FMTS[tfmt[r]].uint_ ? 2 : 1;
        return r;
    }
    *smip = *sslice = 0; *skind = 0;
    return -1;
}
static u64 res_id(const struct set *s, int r) { return r < 0 ? 0 : r < NCOL ? s->vid[r] : s->did[r - R_DEPTH0]; }

struct rargs { uint32_t seed; float w, h; uint32_t mode, smip, sslice, pad[2]; u64 src; };
struct cargs { uint32_t seed, w, h, mode, smip, sslice, dmip, dslice; u64 src, dst; };

// The draws of a pass into `ncol` targets of `pfs`, w x h. Reads are added to `b`.
static void draws(struct stream *s, const struct set *set, struct built *b, const struct valid *v, unsigned avoid,
                  const unsigned *pfs, const int *uints, int ncol, unsigned dfmt, int samples, unsigned w, unsigned h) {
    unsigned smip, sslice; int skind;
    const int src = pick_source(v, avoid, &smip, &sslice, &skind);
    if (src >= 0) use(b, src, S_R, 0);
    const int bi = R_BUF0 + (int)below(NBUF);
    int uav = chance(12), ui = R_BUF0 + (int)((bi - R_BUF0 + 1 + below(NBUF - 1)) % NBUF);
    use(b, bi, S_R, 0);
    if (uav) use(b, ui, S_R, 1);
    PUT(s, K_VIEWPORTS, 1, f2(0, 0), f2((float)w, (float)h), f2(0, 1));
    PUT(s, K_SCISSORS, 1, 0, (u64)w | (u64)h << 32);
    const int groups = 1 + (int)below(4);
    for (int g = 0; g < groups; g++) {
        const int blend = chance(30);
        const u64 pso = render_pso(pfs, uints, ncol, dfmt, samples, skind, blend, uav);
        u64 ds = 0;
        if (dfmt) {
            const int stencil = dfmt == 260 && chance(50) ? 1 + (int)below(2) : 0;
            ds = depth_state(chance(70), chance(40) ? MTLCompareFunctionAlways : chance(50) ? MTLCompareFunctionLess : MTLCompareFunctionGreater, stencil);
        }
        PUT(s, K_RENDER_PIPELINE, pso, ds);
        if (dfmt == 260) PUT(s, K_STENCIL_REF, below(4), below(4));
        if (chance(25)) {
            const u64 x = below(w), y = below(h), sw = 1 + below(w - (uint32_t)x), sh = 1 + below(h - (uint32_t)y);
            PUT(s, K_SCISSORS, 1, x | y << 32, sw | sh << 32);
        }
        const int query = chance(15) ? (int)below(64) : -1;
        if (query >= 0) PUT(s, K_QUERY_BEGIN, set->qh.handle, (u64)query);
        const int n = 1 + (int)below(chance(10) ? 40 : 6);
        for (int d = 0; d < n; d++) {
            struct rargs a = { .seed = rnd(), .w = (float)w, .h = (float)h, .mode = chance(6) ? 2 : below(2), .smip = smip, .sslice = sslice,
                               .src = res_id(set, src) };
            if (!d || chance(40)) {
                const u64 p = arena(s, &a, sizeof(a));
                for (int stage = 0; stage < 2; stage++)
                    PUT(s, K_ARGS, stage, p, sizeof(a), set->buf[bi - R_BUF0].handle, uav ? set->buf[ui - R_BUF0].handle : 0);
            }
            const unsigned verts = 3 * (1 + below(chance(5) ? 300 : 20));
            const unsigned how = below(100);
            if (how < 70) PUT(s, K_DRAW, MTLPrimitiveTypeTriangle, 3 * below(1000), verts, 1 + below(3) * chance(20), 0);
            else if (how < 85) PUT(s, K_DRAW_INDEXED, MTLPrimitiveTypeTriangle, verts, 1, set->idx.handle, 12 * below(100), 1, 3 * below(20), 0);
            else {
                use(b, R_ARGS, S_R | S_D, 0);
                const u64 recs = 1 + below(4);
                // kind, records, offset, stride, most, count, offset, widest, primitive, vertices, ...
                PUT(s, K_INDIRECT, 0, set->args.handle, 16 * below(16 - (uint32_t)recs), 16, recs, 0, 0, 0, MTLPrimitiveTypeTriangle, 0, 0, 0, 0, 0, 0, 0);
            }
        }
        const int across = query >= 0 && uav && chance(50);
        if (query >= 0 && !across) PUT(s, K_QUERY_END, set->qh.handle, (u64)query);
        // A barrier inside the pass, then draws that read what the fragment shader added up.
        if (uav && chance(70)) {
            PUT(s, K_BARRIER, 8 | 128 | 256);
            const u64 pso2 = render_pso(pfs, uints, ncol, dfmt, samples, skind, 0, 0);
            PUT(s, K_RENDER_PIPELINE, pso2, ds);
            struct rargs a = { .seed = rnd(), .w = (float)w, .h = (float)h, .mode = 2, .smip = smip, .sslice = sslice, .src = res_id(set, src) };
            const u64 p = arena(s, &a, sizeof(a));
            for (int stage = 0; stage < 2; stage++) PUT(s, K_ARGS, stage, p, sizeof(a), set->buf[ui - R_BUF0].handle, 0);
            PUT(s, K_DRAW, MTLPrimitiveTypeTriangle, 0, 3, 1, 0);
            uav = 0;
        }
        if (across) PUT(s, K_QUERY_END, set->qh.handle, (u64)query);
    }
}

static void upload_region(struct stream *s, u64 tex, int cls, unsigned bpp, unsigned level, unsigned slice,
                          unsigned x, unsigned y, unsigned z, unsigned w, unsigned h, unsigned d) {
    const u64 row = ((u64)w * bpp + 255) & ~255ull, image = row * h;
    const u64 seg = USRC / 4, room = seg - image * d - 256;
    CHECK(image * d + 256 < seg);
    const u64 off = seg * cls + (below((uint32_t)(room / 256)) * 256ull);
    PUT(s, K_UPLOAD, usrc, off, row, image, tex, level, slice, x, y, z, w, h, d);
}

// Appends operation `o` to the stream; 0 if it cannot be done with what is valid now.
static int build(struct stream *s, const struct set *set, const struct op *o, struct valid *v, struct built *b) {
    seed_rng((uint64_t)o->seed << 8 | (unsigned)o->kind);
    b->nuse = 0;
    switch (o->kind) {
    case OP_PASS: case OP_CLEARPASS: {
        const int g = (int)below(2);
        unsigned mip = below(grp[g].mips), layer = below(grp[g].layers);
        u64 p[52] = { 0 };
        unsigned pfs[8] = { 0 }, avoid = 0;
        int uints[8] = { 0 }, n = 0;
        int cand[8], nc = 0;
        for (int i = g * 4; i < g * 4 + 4; i++) cand[nc++] = i;
        if (!g && all_valid(v, T_ALIAS_X)) cand[nc++] = T_ALIAS_X;
        if (!g && all_valid(v, T_ALIAS_Y)) cand[nc++] = T_ALIAS_Y;
        for (int i = 0; i < nc; i++) { const int j = i + (int)below((uint32_t)(nc - i)), t = cand[i]; cand[i] = cand[j]; cand[j] = t; }
        const int want = 1 + (int)below(chance(30) ? 6 : 2);
        const int with_depth = chance(45);
        const int cleared = o->kind == OP_CLEARPASS || chance(15);
        for (int i = 0; i < nc && n < want; i++) {
            const int t = cand[i];
            const int load = cleared || !v->v[t][mip][layer] || chance(15) ? 1 : 0;
            p[5 * n] = set->tex[t];
            p[5 * n + 1] = mip | (u64)layer << 16;
            p[5 * n + 2] = (u64)load;
            p[5 * n + 3] = clear_pair((int)tfmt[t]); p[5 * n + 4] = clear_pair((int)tfmt[t]);
            pfs[n] = FMTS[tfmt[t]].pf; uints[n] = FMTS[tfmt[t]].uint_; n++;
            avoid |= 1u << t;
            use(b, t, S_R, 1);
            v->v[t][mip][layer] = 1;
        }
        unsigned dfmt = 0;
        if (with_depth || !n) {
            const int r = R_DEPTH0 + g;
            dfmt = grp[g].depth_fmt;
            const int load = cleared || !v->v[r][mip][layer] || chance(20) ? 1 : 0;
            const int sload = cleared || !v->st[g][mip][layer] || chance(20) ? 1 : 0;
            p[40] = set->depth[g]; p[41] = mip | (u64)layer << 16; p[42] = (u64)load; p[43] = f2(below(5) / 4.f, 0) & 0xffffffffu;
            if (dfmt == 260) { p[44] = set->depth[g]; p[45] = p[41]; p[46] = (u64)sload; p[47] = below(4); v->st[g][mip][layer] = 1; }
            avoid |= 1u << r;
            use(b, r, S_R, 1);
            v->v[r][mip][layer] = 1;
        }
        const unsigned w = mipdim(grp[g].w, mip), h = mipdim(grp[g].h, mip);
        p[48] = w; p[49] = h; p[50] = 1; p[51] = 1;
        n_last_rt = 0;
        for (int t = 0; t < NCOL; t++) if (avoid >> t & 1) last_rt[n_last_rt++] = t;
        if (dfmt) last_rt[n_last_rt++] = R_DEPTH0 + g;
        put(s, K_PASS, p, 52);
        if (o->kind == OP_PASS) draws(s, set, b, v, avoid, pfs, uints, n, dfmt, 1, w, h);
        put(s, K_END_PASS, NULL, 0);
        return 1;
    }
    case OP_MSPASS: {
        u64 p[52] = { 0 };
        unsigned pfs[8] = { FMTS[tfmt[0]].pf };
        int uints[8] = { 0 };
        const int load = !v->v[R_MS][0][0] || chance(30);
        p[0] = set->ms; p[2] = (u64)load; p[3] = clear_pair((int)tfmt[0]); p[4] = clear_pair((int)tfmt[0]);
        p[48] = grp[0].w; p[49] = grp[0].h; p[50] = 4; p[51] = 1;
        put(s, K_PASS, p, 52);
        use(b, R_MS, S_R, 1);
        v->v[R_MS][0][0] = 1;
        draws(s, set, b, v, 0, pfs, uints, 1, 0, 4, grp[0].w, grp[0].h);
        put(s, K_END_PASS, NULL, 0);
        return 1;
    }
    case OP_RESOLVE: {
        if (!v->v[R_MS][0][0]) return 0;
        const unsigned layer = below(grp[0].layers);
        use(b, R_MS, S_R, 0); use(b, 0, S_R, 1);
        PUT(s, K_RESOLVE, set->ms, 0, 0, set->tex[0], layer, 0);
        v->v[0][0][layer] = 1;
        return 1;
    }
    case OP_COMPUTE: {
        int dst = -1;
        if (chance(70)) {
            const int t = (int)below(NCOL);
            if (tsw[t] && (t < T_ALIAS_X || all_valid(v, t))) dst = t;
        }
        unsigned smip, sslice; int skind;
        const int src = pick_source(v, dst >= 0 ? 1u << dst : 0, &smip, &sslice, &skind);
        const int in = R_BUF0 + (int)below(NBUF), out = R_BUF0 + (int)((in - R_BUF0 + 1 + below(NBUF - 1)) % NBUF);
        struct cargs a = { .seed = rnd(), .smip = smip, .sslice = sslice, .src = res_id(set, src) };
        int dkind = 0;
        if (dst >= 0) {
            const struct shape *sh = shape_of(dst);
            a.dmip = below(sh->mips); a.dslice = below(sh->layers);
            a.w = mipdim(sh->w, a.dmip); a.h = mipdim(sh->h, a.dmip);
            a.dst = set->vid[dst];
            dkind = FMTS[tfmt[dst]].uint_ ? 2 : 1;
            use(b, dst, S_D, 1);
            v->v[dst][a.dmip][a.dslice] = 1; // written whole
        } else {
            a.w = 16 + below(400); a.h = 1 + below(200);
            use(b, out, S_D, 1);
        }
        if (src >= 0) use(b, src, S_D, 0);
        use(b, in, S_D, 0);
        const u64 pso = compute_pso(skind, dkind);
        const u64 p = arena(s, &a, sizeof(a));
        PUT(s, K_DISPATCH, pso, set->buf[in - R_BUF0].handle, set->buf[out - R_BUF0].handle, p, sizeof(a), (a.w + 7) / 8, (a.h + 7) / 8, 1, 8, 8, 1);
        return 1;
    }
    case OP_ARGSWRITE: {
        const int in = R_BUF0 + (int)below(NBUF);
        struct cargs a = { .seed = rnd() };
        use(b, in, S_D, 0); use(b, R_ARGS, S_D, 1);
        const u64 p = arena(s, &a, sizeof(a));
        const u64 pso = compute_pso(0, 3);
        PUT(s, K_DISPATCH, pso, set->buf[in - R_BUF0].handle, set->args.handle, p, sizeof(a), 2, 1, 1, 8, 8, 1);
        return 1;
    }
    case OP_COPYTEX: {
        // 3D and colour of its format, or colour to colour of the same format, some through the views.
        if (chance(20)) {
            if (!v->v[R_VOL][0][0]) return 0;
            const int t = (int)below(8);
            if (FMTS[tfmt[t]].pf != FMTS[volfmt].pf) return 0;
            const struct shape *sh = shape_of(t);
            const unsigned m = below(sh->mips), l = below(sh->layers), tw = mipdim(sh->w, m), th = mipdim(sh->h, m);
            const unsigned w = 1 + below(tw < volw ? tw : volw), h = 1 + below(th < volh ? th : volh);
            const unsigned vx = below(volw - w + 1), vy = below(volh - h + 1), vz = below(vold), tx = below(tw - w + 1), ty = below(th - h + 1);
            if (!v->v[t][m][l]) return 0;
            if (chance(50)) {
                use(b, t, S_B, 0); use(b, R_VOL, S_B, 1);
                PUT(s, K_COPY_TEXTURE, set->tex[t], l, m, tx, ty, 0, w, h, 1, set->vol, 0, 0, vx, vy, vz);
            } else {
                use(b, t, S_B, 1); use(b, R_VOL, S_B, 0);
                PUT(s, K_COPY_TEXTURE, set->vol, 0, 0, vx, vy, vz, w, h, 1, set->tex[t], l, m, tx, ty, 0);
            }
            return 1;
        }
        const int a = (int)below(NCOL);
        int c[NCOL], n = 0;
        for (int i = 0; i < NCOL; i++) if (i != a && FMTS[tfmt[i]].pf == FMTS[tfmt[a]].pf && !(a >= 8 && i >= 8)) c[n++] = i;
        if (!n) return 0;
        const int d = c[below((uint32_t)n)];
        const struct shape *sa = shape_of(a), *sd = shape_of(d);
        const int va = chance(20), vd = chance(20);
        const unsigned am = va ? (unsigned)set->vlevel[a] : below(sa->mips), al = va ? (unsigned)set->vslice[a] : below(sa->layers);
        const unsigned dm = vd ? (unsigned)set->vlevel[d] : below(sd->mips), dl = vd ? (unsigned)set->vslice[d] : below(sd->layers);
        if (!v->v[a][am][al] || !v->v[d][dm][dl]) return 0;
        const unsigned aw = mipdim(sa->w, am), ah = mipdim(sa->h, am), dw = mipdim(sd->w, dm), dh = mipdim(sd->h, dm);
        const unsigned w = 1 + below(aw < dw ? aw : dw), h = 1 + below(ah < dh ? ah : dh);
        const unsigned ax = below(aw - w + 1), ay = below(ah - h + 1), dx = below(dw - w + 1), dy = below(dh - h + 1);
        use(b, a, S_B, 0); use(b, d, S_B, 1);
        PUT(s, K_COPY_TEXTURE, va ? set->view[a] : set->tex[a], va ? 0 : al, va ? 0 : am, ax, ay, 0, w, h, 1,
            vd ? set->view[d] : set->tex[d], vd ? 0 : dl, vd ? 0 : dm, dx, dy, 0);
        return 1;
    }
    case OP_UPLOAD: {
        if (chance(20)) {
            const struct fmt *f = &FMTS[volfmt];
            const unsigned w = 1 + below(volw), h = 1 + below(volh), d = 1 + below(vold);
            const unsigned x = below(volw - w + 1), y = below(volh - h + 1), z = below(vold - d + 1);
            use(b, R_VOL, S_B, 1);
            upload_region(s, set->vol, f->cls, f->bpp, 0, 0, x, y, z, w, h, d);
            return 1;
        }
        const int t = (int)below(NCOL);
        const struct shape *sh = shape_of(t);
        const int view = chance(20);
        const unsigned m = view ? (unsigned)set->vlevel[t] : below(sh->mips), l = view ? (unsigned)set->vslice[t] : below(sh->layers);
        if (!v->v[t][m][l]) return 0;
        const unsigned tw = mipdim(sh->w, m), th = mipdim(sh->h, m), w = 1 + below(tw), h = 1 + below(th);
        const unsigned x = below(tw - w + 1), y = below(th - h + 1);
        use(b, t, S_B, 1);
        upload_region(s, view ? set->view[t] : set->tex[t], FMTS[tfmt[t]].cls, FMTS[tfmt[t]].bpp, view ? 0 : m, view ? 0 : l, x, y, 0, w, h, 1);
        return 1;
    }
    case OP_DOWNLOAD: {
        const int t = chance(20) ? R_VOL : (int)below(NCOL);
        const struct shape *sh = t == R_VOL ? NULL : shape_of(t);
        const unsigned m = sh ? below(sh->mips) : 0, l = sh ? below(sh->layers) : 0;
        if (!v->v[t][m][l]) return 0;
        const unsigned bpp = FMTS[t == R_VOL ? volfmt : tfmt[t]].bpp;
        const unsigned tw = sh ? mipdim(sh->w, m) : volw, th = sh ? mipdim(sh->h, m) : volh;
        const unsigned w = 1 + below(tw), h = 1 + below(th);
        const u64 row = (u64)w * bpp, image = row * h;
        if (image > BUF / 2) return 0;
        const int bi = (int)below(NBUF);
        const unsigned x = below(tw - w + 1), y = below(th - h + 1), z = t == R_VOL ? below(vold) : 0;
        const u64 off = 16 * below((uint32_t)((BUF - image) / 16));
        use(b, t, S_B, 0); use(b, R_BUF0 + bi, S_B, 1);
        PUT(s, K_DOWNLOAD, t == R_VOL ? set->vol : set->tex[t], m, l, x, y, z, w, h, 1, set->buf[bi].handle, off, row, image);
        return 1;
    }
    case OP_BUFCOPY: {
        const int a = (int)below(NBUF), d = (int)((a + 1 + below(NBUF - 1)) % NBUF);
        const u64 n = 4 * (1 + below(chance(80) ? 4096 : 60000));
        const u64 from = 4 * below((uint32_t)(chance(60) ? 4096 : (BUF - n) / 4)), to = 4 * below((uint32_t)(chance(60) ? 4096 : (BUF - n) / 4));
        use(b, R_BUF0 + a, S_B, 0); use(b, R_BUF0 + d, S_B, 1);
        PUT(s, K_COPY, set->buf[a].handle, from, set->buf[d].handle, to, n);
        return 1;
    }
    case OP_FILL: {
        const int d = (int)below(NBUF);
        const u64 n = 4 * (1 + below(5000)), at = 4 * below(6000), val = below(256);
        use(b, R_BUF0 + d, S_B, 1);
        PUT(s, K_FILL, set->buf[d].handle, at, n, val);
        return 1;
    }
    case OP_CLEARRECT: {
        const int t = chance(15) ? R_VOL : (int)below(NCOL);
        const struct shape *sh = t == R_VOL ? NULL : shape_of(t);
        const unsigned m = sh ? below(sh->mips) : 0, l = sh ? below(sh->layers) : below(vold);
        if (!v->v[t][m][sh ? l : 0]) return 0;
        const struct fmt *f = &FMTS[t == R_VOL ? volfmt : tfmt[t]];
        const unsigned tw = sh ? mipdim(sh->w, m) : volw, th = sh ? mipdim(sh->h, m) : volh;
        u64 c0, c1;
        if (f->uint_) { c0 = below(200) | (u64)below(200) << 32; c1 = below(200) | (u64)below(200) << 32; }
        else { c0 = clear_pair((int)(f - FMTS)); c1 = clear_pair((int)(f - FMTS)); }
        const u64 x = below(tw), y = below(th), w = 1 + below(tw), h = 1 + below(th);
        use(b, t, S_R, 1);
        PUT(s, K_CLEAR_RECT, t == R_VOL ? set->vol : set->tex[t], l, m, 1, f->uint_ ? 1 : 0, x | y << 32, w | h << 32, c0, c1);
        return 1;
    }
    case OP_CLEARUAV: {
        const int t = (int)below(NCOL);
        if (!tsw[t]) return 0;
        const struct shape *sh = shape_of(t);
        const unsigned layer = below(sh->layers);
        if (!v->v[t][0][layer]) return 0;
        const struct fmt *f = &FMTS[tfmt[t]];
        u64 c0, c1;
        if (f->uint_) { c0 = below(200) | (u64)below(200) << 32; c1 = below(200) | (u64)below(200) << 32; }
        else { c0 = clear_pair((int)tfmt[t]); c1 = clear_pair((int)tfmt[t]); }
        const u64 x = below(sh->w), y = below(sh->h), w = 1 + below(sh->w - (uint32_t)x), h = 1 + below(sh->h - (uint32_t)y);
        use(b, t, S_D, 1);
        // Mode 4/5: an array's `slices` (the high half of p3, here 1) slices from p4, at level 0.
        PUT(s, K_CLEAR_UAV, f->uint_ ? 5 : 4, set->tex[t], x | y << 32, w | h << 32, layer, c0, c1);
        return 1;
    }
    case OP_DISCARD: {
        const int t = n_last_rt && chance(75) ? last_rt[below((uint32_t)n_last_rt)] : chance(80) ? (int)below(8) : R_DEPTH0 + (int)below(2);
        const struct shape *sh = t < NCOL ? shape_of(t) : &grp[t - R_DEPTH0];
        unsigned m0 = 0, nm = sh->mips, l0 = 0, nl = sh->layers;
        u64 packed = ~0ull;
        if (chance(60)) {
            m0 = below(sh->mips); nm = 1 + below(sh->mips - m0); l0 = below(sh->layers); nl = 1 + below(sh->layers - l0);
            packed = m0 | (u64)nm << 16 | (u64)l0 << 32 | (u64)nl << 48;
        }
        u64 aspect = 1;
        if (t >= NCOL) aspect = grp[t - R_DEPTH0].depth_fmt == 260 ? (chance(40) ? 2 : chance(50) ? 4 : 6) : 2;
        use(b, t, S_R, 1);
        PUT(s, K_DISCARD, t < NCOL ? set->tex[t] : set->depth[t - R_DEPTH0], packed, aspect);
        for (unsigned m = m0; m < m0 + nm; m++)
            for (unsigned l = l0; l < l0 + nl; l++) {
                if (aspect & 3) v->v[t][m][l] = 0;
                if (aspect & 4) v->st[t - R_DEPTH0][m][l] = 0;
            }
        return 1;
    }
    case OP_INDCOMPUTE: {
        const int in = R_BUF0 + (int)below(NBUF), out = R_BUF0 + (int)((in - R_BUF0 + 1 + below(NBUF - 1)) % NBUF);
        struct cargs a = { .seed = rnd(), .w = 16 + below(100), .h = 1 + below(100) };
        use(b, in, S_D, 0); use(b, out, S_D, 1); use(b, R_ARGS, S_D, 0);
        const u64 p = arena(s, &a, sizeof(a)), pso = compute_pso(0, 4);
        const u64 most = chance(75) ? 1 : 2 + below(3);
        PUT(s, K_INDIRECT, 2, set->args.handle, 1024 + 12 * below(12), 12, most, 0, 0, 65535, pso,
            set->buf[in - R_BUF0].handle, set->buf[out - R_BUF0].handle, p, sizeof(a), 8, 8, 1);
        return 1;
    }
    case OP_QRESOLVE: {
        const int d = (int)below(NBUF);
        const u64 first = below(40), count = 1 + below(24), off = 8 * below(2000), kind = below(2);
        use(b, R_BUF0 + d, S_B, 1);
        PUT(s, K_QUERY_RESOLVE, set->qh.handle, kind, first, count, set->buf[d].handle, off);
        return 1;
    }
    case OP_CLEARBUF: {
        const int d = (int)below(NBUF);
        const u64 at = 4 * below(6000), n = 1 + below(5000), c0 = rnd(), c1 = rnd();
        use(b, R_BUF0 + d, S_D, 1);
        PUT(s, K_CLEAR_UAV, 0, set->buf[d].handle, at, n | 1ull << 32, 0, c0, c1);
        return 1;
    }
    case OP_ALIAS: {
        const int t = chance(50) ? T_ALIAS_X : T_ALIAS_Y, other = t == T_ALIAS_X ? T_ALIAS_Y : T_ALIAS_X;
        const struct shape *sh = shape_of(t);
        // Both names are used; then the alias barrier, then every subresource is cleared.
        use(b, t, S_R, 1); use(b, other, S_R, 1);
        PUT(s, K_BARRIER, 0x0f | 0xf0 | 256 | 512);
        for (unsigned m = 0; m < sh->mips; m++)
            for (unsigned l = 0; l < sh->layers; l++) {
                u64 p[52] = { 0 };
                p[0] = set->tex[t]; p[1] = m | (u64)l << 16; p[2] = 1;
                p[3] = clear_pair((int)tfmt[t]);
                p[48] = mipdim(sh->w, m); p[49] = mipdim(sh->h, m); p[50] = 1; p[51] = 1;
                put(s, K_PASS, p, 52);
                put(s, K_END_PASS, NULL, 0);
                v->v[t][m][l] = 1;
                v->v[other][m][l] = 0;
            }
        return 1;
    }
    }
    return 0;
}

// ---- a case ----
static struct op ops[MAXOPS];
static int nops;

static void make_ops(uint32_t seed) {
    seed_rng((uint64_t)seed ^ 0x5151515151ull);
    nops = 20 + (int)below(chance(10) ? 190 : 70);
    static const int W[NOPS] = { 38, 6, 14, 6, 10, 6, 5, 5, 3, 4, 3, 3, 3, 5, 6, 5, 4, 3 };
    int total = 0;
    for (int i = 0; i < NOPS; i++) total += W[i];
    // Some cases are mostly one or two kinds: long runs of the same.
    int boost = chance(40) ? (int)below(NOPS) : -1;
    for (int i = 0; i < nops; i++) {
        int x = (int)below((uint32_t)total), k = 0;
        while (x >= W[k]) x -= W[k++];
        if (boost >= 0 && chance(40)) k = boost;
        ops[i] = (struct op){ k, rnd(), 0 };
        // The same pass again, loading: what the queue merges.
        if (i && ops[i - 1].kind == OP_PASS && chance(25)) ops[i] = ops[i - 1];
    }
}

// Everything every texture holds at the start: cleared, or uploaded.
static void prologue(struct stream *s, const struct set *set, struct valid *v) {
    seed_rng((uint64_t)g_seed ^ 0xabcdef);
    memset(v, 0, sizeof(*v));
    n_last_rt = 0;
    PUT(s, K_FILL, set->qh.handle, 0, 4096, 0);
    for (int i = 0; i < T_ALIAS_X; i++) {
        const struct shape *sh = shape_of(i);
        for (unsigned m = 0; m < sh->mips; m++)
            for (unsigned l = 0; l < sh->layers; l++) {
                upload_region(s, set->tex[i], FMTS[tfmt[i]].cls, FMTS[tfmt[i]].bpp, m, l, 0, 0, 0, mipdim(sh->w, m), mipdim(sh->h, m), 1);
                v->v[i][m][l] = 1;
            }
    }
    upload_region(s, set->vol, FMTS[volfmt].cls, FMTS[volfmt].bpp, 0, 0, 0, 0, 0, volw, volh, vold);
    v->v[R_VOL][0][0] = 1;
    for (int i = 0; i < NBUF; i++) PUT(s, K_COPY, usrc, 4096ull * below(64) + (u64)i * BUF, set->buf[i].handle, 0, BUF);
    PUT(s, K_FILL, set->args.handle, 0, 4096, 0);
    for (int g = 0; g < 2; g++)
        for (unsigned m = 0; m < grp[g].mips; m++)
            for (unsigned l = 0; l < grp[g].layers; l++) {
                u64 p[52] = { 0 };
                p[40] = set->depth[g]; p[41] = m | (u64)l << 16; p[42] = 1; p[43] = f2(0.5f, 0) & 0xffffffffu;
                if (grp[g].depth_fmt == 260) { p[44] = p[40]; p[45] = p[41]; p[46] = 1; p[47] = 1; }
                p[48] = mipdim(grp[g].w, m); p[49] = mipdim(grp[g].h, m); p[50] = 1; p[51] = 1;
                put(s, K_PASS, p, 52);
                put(s, K_END_PASS, NULL, 0);
                v->v[R_DEPTH0 + g][m][l] = 1;
                v->st[g][m][l] = 1;
            }
    put(s, K_BARRIER, NULL, 0);
}

static size_t out_len;
static char out_what[256][48];
static size_t out_at[257];
static int nout;

// Everything still valid, downloaded to the set's output buffer.
static void epilogue(struct stream *s, const struct set *set, const struct valid *v) {
    put(s, K_BARRIER, NULL, 0);
    size_t at = 0;
    nout = 0;
#define OUT_PART(len, ...) do { out_at[nout] = at; snprintf(out_what[nout], 48, __VA_ARGS__); at += ((len) + 255) & ~(size_t)255; nout++; CHECK(at < OUT && nout < 256); } while (0)
    for (int i = 0; i < NCOL; i++) {
        const struct shape *sh = shape_of(i);
        for (unsigned m = 0; m < sh->mips; m++)
            for (unsigned l = 0; l < sh->layers; l++) {
                if (!v->v[i][m][l]) continue;
                const u64 w = mipdim(sh->w, m), h = mipdim(sh->h, m), row = w * FMTS[tfmt[i]].bpp;
                PUT(s, K_DOWNLOAD, set->tex[i], m, l, 0, 0, 0, w, h, 1, set->out.handle, at, row, row * h);
                OUT_PART(row * h, "tex%d mip%u slice%u w%u", i, m, l, (unsigned)w);
            }
    }
    for (int g = 0; g < 2; g++)
        for (unsigned m = 0; m < grp[g].mips; m++)
            for (unsigned l = 0; l < grp[g].layers; l++) {
                if (!v->v[R_DEPTH0 + g][m][l]) continue;
                const u64 w = mipdim(grp[g].w, m), h = mipdim(grp[g].h, m), row = w * 4;
                PUT(s, K_DOWNLOAD, set->depth[g], m, l, 0, 0, 0, w, h, 1, set->out.handle, at, row, row * h);
                OUT_PART(row * h, "depth%d mip%u slice%u w%u", g, m, l, (unsigned)w);
            }
    {
        const u64 row = (u64)volw * FMTS[volfmt].bpp;
        PUT(s, K_DOWNLOAD, set->vol, 0, 0, 0, 0, 0, volw, volh, vold, set->out.handle, at, row, row * volh);
        OUT_PART(row * volh * vold, "vol w%u", volw);
    }
    for (int i = 0; i < NBUF; i++) { PUT(s, K_COPY, set->buf[i].handle, 0, set->out.handle, at, BUF); OUT_PART(BUF, "buf%d", i); }
    PUT(s, K_COPY, set->args.handle, 0, set->out.handle, at, 4096); OUT_PART(4096, "args");
    PUT(s, K_COPY, set->qh.handle, 0, set->out.handle, at, 4096); OUT_PART(4096, "queries");
    out_at[nout] = at;
    out_len = at;
}

static u64 submit(const u64 *w, u64 n) {
    struct submit_args a = { .stream = (u64)(uintptr_t)w, .words = n };
    CHECK(!calls[7](&a) && a.ok);
    return a.serial;
}
static void finish(u64 serial) {
    struct wait_args a = { .serial = serial, .timeout_ms = 20000 };
    CHECK(!calls[8](&a) && a.done >= serial);
    CHECK(!atomic_load(&errors));
}

static struct stream S;
static unsigned long long op_counts[NOPS], n_passes;

// The reference: one command buffer an operation, each waited for.
static void run_reference(const struct set *set) {
    struct valid v;
    struct built b;
    S.n = S.used = 0;
    prologue(&S, set, &v);
    finish(submit(S.w, S.n));
    for (int i = 0; i < nops; i++) {
        if (ops[i].off) continue;
        S.n = S.used = 0;
        put(&S, K_BARRIER, NULL, 0);
        if (!build(&S, set, &ops[i], &v, &b)) continue;
        put(&S, K_BARRIER, NULL, 0);
        finish(submit(S.w, S.n));
    }
    S.n = S.used = 0;
    epilogue(&S, set, &v);
    finish(submit(S.w, S.n));
}

// The product: barriers only where one operation's use of a resource needs it after another's.
struct bar { int slot; u64 flags; };
struct state { int wstage, rstage, last; };
static struct bar bars[4096];
static int nbars;
static struct { u64 from, to; } span[MAXOPS];
static struct stream B; // the operations' words, then put together with the barriers

static void need(int from, int at, u64 flags, int exact) {
    CHECK(nbars < 4096);
    int slot = at;
    if (!exact && chance(50)) slot = from + (int)below((uint32_t)(at - from + 1));
    bars[nbars++] = (struct bar){ slot, flags };
}
static u64 after_bits(int stages) { return (stages & S_D ? 16u : 0u) | (stages & S_B ? 32u : 0u) | (stages & S_R ? 128u : 0u); }

// PASS_RACE_NO_BARRIERS=1 leaves them out, to see that the comparison catches what that breaks.
static int no_barriers;

// Puts the product stream into `S` and the ends of its submissions into `cuts`; returns how many.
static int run_emit(const struct set *set, uint64_t how, u64 *cuts, int maxcuts) {
    struct valid v;
    static struct state st[NRES];
    memset(st, 0, sizeof(st));
    for (int r = 0; r < NRES; r++) st[r].last = -1;
    B.n = B.used = 0;
    prologue(&B, set, &v);
    const u64 pro = B.n;
    nbars = 0;
    // Build every operation first, with the uses it makes.
    static struct built uses[MAXOPS];
    static int done[MAXOPS];
    for (int i = 0; i < nops; i++) {
        span[i].from = B.n;
        done[i] = !ops[i].off && build(&B, set, &ops[i], &v, &uses[i]);
        if (!done[i]) B.n = span[i].from;
        span[i].to = B.n;
        if (!done[i]) continue;
        op_counts[ops[i].kind]++;
        for (u64 j = span[i].from; j < span[i].to; j += B.w[j] >> 16 & 0xffff)
            if ((B.w[j] & 0xffff) == K_PASS) n_passes++;
    }
    const u64 ep = B.n;
    epilogue(&B, set, &v);
    // What must go between them.
    seed_rng(how);
    for (int i = 0; i < nops; i++) {
        if (!done[i]) continue;
        for (int u = 0; u < uses[i].nuse; u++) {
            const struct use *x = &uses[i].use[u];
            struct state *r = &st[x->res];
            const int from = r->last + 1;
            if (x->write) {
                if (r->rstage) need(from, i, (u64)r->rstage | after_bits(x->stage) | 256, 0);
                else if (r->wstage) {
                    // The same stage writing again: rendering keeps its order, copies are the queue's to order.
                    const int same = r->wstage == x->stage && ((x->stage == S_B && !chance(30)) || (x->stage == S_R && x->res < R_BUF0));
                    if (!same) need(from, i, (u64)r->wstage | after_bits(x->stage) | 256, 0);
                }
                r->wstage = x->stage; r->rstage = 0;
            } else {
                const int fresh = x->stage & ~r->rstage;
                if (fresh && r->wstage) {
                    // The first read waits for the write; a read by another stage after it is a transition
                    // between read states, which the title's layer records as a chained one.
                    if (!r->rstage) need(from, i, (u64)r->wstage | after_bits(x->stage) | 256, 0);
                    else need(from, i, (u64)r->rstage | after_bits(fresh) | 256 | 1024, 1);
                }
                r->rstage |= x->stage;
            }
            r->last = i;
        }
    }
    // Together: the prologue, then each operation behind the barriers of its slot, then the epilogue.
    int ncuts = 0;
    memcpy(S.w, B.w, pro * 8); S.n = pro;
    for (int i = 0; i <= nops; i++) {
        if (i && ncuts < maxcuts - 1 && chance(8)) cuts[ncuts++] = S.n;
        // A chained record goes after the others of its slot.
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < nbars; k++)
                if (!no_barriers && bars[k].slot == i && !!(bars[k].flags & 1024) == pass) put(&S, K_BARRIER, &bars[k].flags, 1);
        if (i == nops) break;
        if (ncuts < maxcuts - 1 && chance(2)) cuts[ncuts++] = S.n;
        if (chance(1)) PUT(&S, K_DRAIN, 0);
        CHECK(S.n + (span[i].to - span[i].from) < WORDS);
        memcpy(S.w + S.n, B.w + span[i].from, (span[i].to - span[i].from) * 8);
        S.n += span[i].to - span[i].from;
    }
    CHECK(S.n + (B.n - ep) < WORDS);
    memcpy(S.w + S.n, B.w + ep, (B.n - ep) * 8);
    S.n += B.n - ep;
    cuts[ncuts++] = S.n;
    return ncuts;
}

static struct set refset, sets[SETS];
static uint8_t *want;

static u64 submit_product(const struct set *set, uint64_t how) {
    static u64 cuts[64];
    const int n = run_emit(set, how, cuts, 64);
    u64 at = 0, serial = 0;
    for (int i = 0; i < n; i++) {
        if (cuts[i] > at) serial = submit(S.w + at, cuts[i] - at);
        at = cuts[i];
    }
    return serial;
}

static int compare(const struct set *set, int say) {
    const uint8_t *got = (const uint8_t *)(uintptr_t)set->out.cpu;
    // The parts only: what lies between them is not written.
    int differ = 0;
    for (int p = 0; p < nout; p++) {
        const size_t a = out_at[p], n = out_at[p + 1] - a;
        if (!memcmp(got + a, want + a, n)) continue;
        differ = 1;
        if (!say) break;
        size_t first = 0, last = 0, count = 0;
        for (size_t i = 0; i < n; i++) if (got[a + i] != want[a + i]) { if (!count) first = i; last = i; count++; }
        printf("  differs: %s: %zu bytes, first %zu (want %02x got %02x), last %zu\n", out_what[p], count, first, want[a + first], got[a + first], last);
    }
    return differ;
}

// `reps` product runs of the case against its reference; returns how many differed.
static int run_case(uint32_t seed, int reps, int say, uint64_t *bad_how) {
    g_seed = seed;
    seed_rng(seed);
    choose_shape();
    // The resources a previous case used are released after its work is done.
    set_release(&refset);
    for (int i = 0; i < SETS; i++) set_release(&sets[i]);
    set_make(&refset, 1);
    memset((void *)(uintptr_t)refset.out.cpu, 0, OUT);
    run_reference(&refset);
    want = realloc(want, out_len);
    memcpy(want, (const void *)(uintptr_t)refset.out.cpu, out_len);
    u64 serial[SETS] = { 0 };
    uint64_t how[SETS] = { 0 };
    int used[SETS] = { 0 };
    int bad = 0;
    for (int r = 0; r < reps + SETS; r++) {
        const int k = r % SETS;
        if (serial[k]) {
            finish(serial[k]);
            serial[k] = 0;
            if (compare(&sets[k], say && !bad)) { bad++; if (bad_how) *bad_how = how[k]; }
        }
        if (r >= reps) continue;
        // Made anew now and then: released right after use, with other copies' work in flight.
        if (used[k] == 3) { set_release(&sets[k]); used[k] = 0; }
        if (!sets[k].made) set_make(&sets[k], 0);
        // Padding between the parts is not written: start from what the reference started from.
        memset((void *)(uintptr_t)sets[k].out.cpu, 0, out_len);
        used[k]++;
        how[k] = (uint64_t)seed * 1000003u + (uint64_t)r;
        serial[k] = submit_product(&sets[k], how[k]);
    }
    return bad;
}

// Drops operations while the difference stays.
static void minimise(uint32_t seed, int reps) {
    for (int chunk = nops / 2; chunk >= 1; chunk /= 2) {
        for (int at = 0; at < nops; at += chunk) {
            int changed = 0;
            static int was[MAXOPS];
            for (int i = at; i < at + chunk && i < nops; i++) { was[i] = ops[i].off; changed |= !ops[i].off; ops[i].off = 1; }
            if (!changed) continue;
            if (!run_case(seed, reps, 0, NULL)) for (int i = at; i < at + chunk && i < nops; i++) ops[i].off = was[i];
        }
    }
    printf("minimised:");
    for (int i = 0; i < nops; i++) if (!ops[i].off) printf(" %d:%s", i, OPNAME[ops[i].kind]);
    printf("\n");
}

static void dump_stream(uint32_t seed, uint64_t how) {
    static u64 cuts[64];
    g_seed = seed;
    const int n = run_emit(&sets[0], how, cuts, 64);
    int c = 0;
    for (u64 i = 0; i < S.n;) {
        const u64 k = S.w[i] & 0xffff, l = S.w[i] >> 16 & 0xffff;
        while (c < n && cuts[c] <= i) { printf("  -- submit\n"); c++; }
        printf("  k%llu", k);
        for (u64 j = 1; j < l && j < 17; j++) printf(" %llx", S.w[i + j]);
        printf("\n");
        i += l;
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0);
        dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7] || !dev.newMTL4CommandQueue) {
            puts("pass-race: no Metal 4 device; skipping");
            return 0;
        }
        CHECK(argc >= 2);
        const char *e;
        const uint32_t first = (e = getenv("PASS_RACE_SEED")) ? (uint32_t)strtoul(e, 0, 10) : 1;
        const uint32_t count = (e = getenv("PASS_RACE_CASES")) ? (uint32_t)strtoul(e, 0, 10) : 20;
        const int reps = (e = getenv("PASS_RACE_REPS")) ? atoi(e) : 8;
        no_barriers = getenv("PASS_RACE_NO_BARRIERS") != NULL;
        const double seconds = (e = getenv("PASS_RACE_SECONDS")) ? atof(e) : 0;
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        CHECK(calls);
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&completion, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok);
        cache = [NSMutableDictionary new];
        struct new_buffer_args u = { .len = USRC };
        CHECK(!calls[16](&u) && u.ok);
        usrc = u.handle;
        {
            uint32_t *w = (uint32_t *)(uintptr_t)u.cpu;
            const size_t seg = USRC / 16;
            seed_rng(12345);
            for (size_t i = 0; i < seg; i++) {
                w[i] = rnd();
                w[seg + i] = rnd() & 0x3bff3bffu;               // halves below 1, none negative, infinite or NaN
                w[2 * seg + i] = 0x3f000000u | (rnd() & 0x7fffffu); // floats in [0.5, 1)
                w[3 * seg + i] = rnd() & ~((1u << 10) | (1u << 21) | (1u << 31)); // 11/10-bit floats, exponents below 16
            }
        }
        const CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        uint32_t cases = 0, failed = 0;
        unsigned long long runs = 0;
        for (uint32_t seed = first; seed < first + count; seed++) {
            if (seconds > 0 && CFAbsoluteTimeGetCurrent() - t0 > seconds) break;
            @autoreleasepool {
                make_ops(seed);
                if ((e = getenv("PASS_RACE_ONLY"))) { // a list of operation numbers
                    for (int i = 0; i < nops; i++) ops[i].off = 1;
                    for (const char *p = e; *p;) { ops[atoi(p)].off = 0; while (*p && *p != ',') p++; if (*p) p++; }
                }
                if (getenv("PASS_RACE_TRACE")) printf("seed %u, %d operations\n", seed, nops);
                uint64_t how = 0;
                const int bad = run_case(seed, reps, 1, &how);
                cases++; runs += reps;
                if (bad) {
                    failed++;
                    printf("FAIL seed %u: %d of %d runs differ (%d operations)\n", seed, bad, reps, nops);
                    if (!getenv("PASS_RACE_NO_MIN")) minimise(seed, reps < 8 ? 8 : reps);
                    if (getenv("PASS_RACE_DUMP") && run_case(seed, 16, 1, &how)) dump_stream(seed, how);
                    if (failed >= 3) break;
                }
            }
        }
        printf("pass-race: seeds %u..%u: %u cases, %llu product runs, %llu passes, %u failed, %llu errors, %.0f s\n",
               first, first + cases - 1, cases, runs, n_passes, failed, (unsigned long long)atomic_load(&errors), CFAbsoluteTimeGetCurrent() - t0);
        printf("pass-race: %lu MB of Metal memory\n", (unsigned long)(dev.currentAllocatedSize >> 20));
        printf("pass-race: operations run:");
        for (int i = 0; i < NOPS; i++) printf(" %s %llu", OPNAME[i], op_counts[i]);
        printf("\n%s\n", failed ? "pass-race: FAIL" : "pass-race: PASS");
        return failed != 0;
    }
}
