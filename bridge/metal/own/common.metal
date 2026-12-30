// SPDX-License-Identifier: GPL-3.0-or-later
// What the compute programs of our own share: how a title's descriptors are reached, as the Direct-AIR translation
// reaches them (`emit::air::lower`). Buffer 0 is the view heap's twin (16 bytes a slot: the buffer half, then from
// HEAP_VIEWS on the texture half), buffer 2 the user data and, behind it, the address of the static samplers' table.
// A table's user-data dword is its byte offset in the title's heap, 32 bytes a descriptor. Adapted from earlier
// GPL-3.0-or-later projects (see NOTICE).
#include <metal_stdlib>
using namespace metal;

constant uint HEAP_SLOTS = 1u << 21;                    // emit::HEAP_VIEWS

struct BufferSlot { device const uint *words; ulong bytes; };
struct Tex2 { texture2d<float> t; float min_lod; uint pad; };
struct Tex3 { texture3d<float> t; float min_lod; uint pad; };
struct Tex2Array { texture2d_array<float> t; float min_lod; uint pad; };
struct Out2 { texture2d<float, access::write> t; ulong pad; };
struct Out3 { texture3d<float, access::write> t; ulong pad; };
struct InOut2 { texture2d<float, access::read_write> t; ulong pad; };
struct SamplerSlot { sampler s; float bias; uint pad; };
// The programs that reach typed buffers have the view-stride table's address before the samplers' (the root SRV), but
// not with TYPED_ONE: they declare their own.
struct Top { uint ud[8]; constant SamplerSlot *samplers; };

static uint slot_of(uint table, uint at) { return min((table + at) >> 5, HEAP_SLOTS - 1); }

template <typename T> static device const T &entry(device const uchar *heap, uint base, uint table, uint at)
{
    return *(device const T *)(heap + ((ulong)(base + slot_of(table, at)) << 4));
}
// The descriptor `at` bytes into the table: a buffer (a view of memory or a constant buffer), or a texture.
static BufferSlot buffer_at(device const uchar *heap, uint table, uint at) { return entry<BufferSlot>(heap, 0, table, at); }
#define TEXTURE(kind, table, at) entry<kind>(heap, HEAP_SLOTS, table, at)

// A read past a view's end gives zeros, as in the translation.
static uint word(BufferSlot b, uint off)
{
    return b.words != nullptr && (ulong)off + 4 <= b.bytes ? b.words[off >> 2] : 0u;
}
static float load1(BufferSlot b, uint off) { return as_type<float>(word(b, off)); }
static float2 load2(BufferSlot b, uint off) { return float2(load1(b, off), load1(b, off + 4)); }
static float3 load3(BufferSlot b, uint off) { return float3(load2(b, off), load1(b, off + 8)); }
static float4 load4(BufferSlot b, uint off) { return float4(load3(b, off), load1(b, off + 12)); }

// HLSL's clamp where the ends may cross, which MSL's leaves undefined.
static float held(float x, float lo, float hi) { return fmin(fmax(x, lo), hi); }

// --- Typed buffers ----------------------------------------------------------------------------------------------
// As the translation reads and writes them (`emit::lower::buffer`, `typed_kind`): the view-stride table (root SRV
// t255, a dword a heap slot) says by bit 31 that a view has an integer format, and such a view goes through the
// signed integer overload, whether the format is signed or not; every other view through the float one. Bits 22 to
// 29 are a gap in elements (`Options::typed_gap`; zero without it). With `clean::TYPED_ONE` (TYPED_ONE here) the
// translation asks no table and takes the float overload for every view; so does this.

template <typename T, access A> struct TypedSlot { texture_buffer<T, A> t; ulong pad; };

#ifdef TYPED_ONE
struct Strides {};
#else
struct Strides { device const uint *words; };
#endif

// Whether the view `at` bytes into the table is an integer one; its gap is added to `index`.
static bool integer_view(Strides strides, uint table, uint at, thread uint &index)
{
#ifdef TYPED_ONE
    return false;
#else
    const uint word = strides.words[slot_of(table, at)];
    index += (word >> 22) & 0xff;
    return (word >> 31) != 0;
#endif
}

// The element's four channels as bits. `A`: read for a shader resource view, read_write for an unordered one.
template <access A>
static uint4 typed_load(device const uchar *heap, Strides strides, uint table, uint at, uint index)
{
    typedef TypedSlot<float, A> Real;
    typedef TypedSlot<int, A> Whole;
    if (integer_view(strides, table, at, index))
        return as_type<uint4>(TEXTURE(Whole, table, at).t.read(index));
    return as_type<uint4>(TEXTURE(Real, table, at).t.read(index));
}

static void typed_store(device const uchar *heap, Strides strides, uint table, uint at, uint index, uint4 value)
{
    typedef TypedSlot<float, access::read_write> Real;
    typedef TypedSlot<int, access::read_write> Whole;
    if (integer_view(strides, table, at, index))
        TEXTURE(Whole, table, at).t.write(as_type<int4>(value), index);
    else
        TEXTURE(Real, table, at).t.write(as_type<float4>(value), index);
}
