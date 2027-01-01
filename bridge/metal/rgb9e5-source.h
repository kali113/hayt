#pragma once
// RGB9E5 as the title keeps its bright picture: three 9-bit parts and one exponent, packed in and out of R32Uint.
// The exponent is read from the float's own bits and the scale is put together as bits, with no log2, exp2 or division.
// A part rounds to nearest, halves up, in whole numbers: twice the scaled value cut to a whole number, plus one, halved.
// Adding 0.5 as a float instead gives 1 for the float just under one half (the form before this did that too).
// The result is the format's exact one (tools/tests/rgb9e5-pack.sh, on the graphics chip of Apple family 10 only), and
// no Apple family needs its own form.
//
// `max_c` is never negative, but may be -0: hence the mask. 152 - e: 2^(25 - e), twice the scale, with the bias of 127.
#define PACK_RGB9E5_SOURCE \
    "static inline uint pack_rgb9e5(float3 v) {\n" \
    "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n" \
    "    float max_c = max(c.x, max(c.y, c.z));\n" \
    "    int e = max(-16, int((as_type<uint>(max_c) >> 23u) & 255u) - 127) + 16;\n" \
    "    float scale = as_type<float>(uint(152 - e) << 23u);\n" \
    "    if (max_c * scale >= 1023.0f) { scale *= 0.5f; e += 1; }\n" \
    "    uint3 q = min(uint3(511u), (uint3(c * scale) + 1u) >> 1u);\n" \
    "    return q.x | (q.y << 9u) | (q.z << 18u) | (uint(min(e, 31)) << 27u);\n" \
    "}\n"
// 2^(e - 24) for the exponent e in the top 5 bits.
#define UNPACK_RGB9E5_SOURCE \
    "static inline float3 unpack_rgb9e5(uint v) {\n" \
    "    float s = as_type<float>(((v >> 27u) + 103u) << 23u);\n" \
    "    return float3(float(v & 511u), float((v >> 9u) & 511u), float((v >> 18u) & 511u)) * s;\n" \
    "}\n"
