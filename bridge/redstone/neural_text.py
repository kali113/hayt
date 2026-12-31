# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 bobaknabe (https://github.com/TheHandsomeShr3k). Additional terms: NOTICE
"""neural_text.py: was die Karte tut, wenn die beiden Netze auf der Neural Engine rechnen (neural.py): vier kleine Kerne, die Zahlen zwischen dem Arbeitspuffer und den Flaechen
der Neural Engine umlegen, und die Schritte in drei Akten, dazwischen rechnet jemand anderes. Idee und erste Fassung, die lief: 6e656f73, issue 73."""
import re

import layout
import plan

SOURCE = {'file': 'neural.metal', 'std': [3, 1]}
ZERO_SCRATCH_SOURCE = {'file': 'neural.metal', 'std': [3, 1], 'functions': 'fast'}

TEXT = r'''// Kernels of our own between the graphics chip's working memory and the surfaces the Neural Engine reads and writes (redstone-neural.h). Nothing of AMD's is in here.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <metal_stdlib>
using namespace metal;
#ifndef RS_W
#define RS_W 1920
#define RS_H 1080
#endif
// The first network works in squares of 256 pixels shown, the second in squares of 16. A surface has one channel's rows below the other's.
// Whoever moves numbers in or out of a surface runs 32 points of a row at once: so each of its writes is one piece of a row, and what it reads of a point lies side by side.
constant constexpr uint2 FIRST = uint2((RS_W + 255) / 256 * 32, (RS_H + 255) / 256 * 32), SECOND = uint2((RS_W + 15) / 16 * 4, (RS_H + 15) / 16 * 4), WAY = uint2((RS_W + 7) / 8, (RS_H + 7) / 8);

// Both pictures as step 0 leaves them, into the first network
kernel void rs_neural_pictures(const device half *s [[buffer(0)]], texture2d<half, access::write> to [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
    if (any(p >= FIRST)) return;
    const device half2 *from = (const device half2 *)(s + (p.y + 1) * (17352 / 2) + (p.x + 1) * (36 / 2));
    for (uint c = 0; c < 6; c += 2) {
        const half2 v = from[c / 2];
        to.write(half4(v.x, 0.0h, 0.0h, 0.0h), uint2(p.x, p.y + c * FIRST.y));
        to.write(half4(v.y, 0.0h, 0.0h, 0.0h), uint2(p.x, p.y + (c + 1) * FIRST.y));
    }
}
// The way it has found, as step 151 leaves it: in shares of the picture
kernel void rs_neural_way(texture2d<half, access::read> way [[texture(0)]], texture2d<half, access::write> before [[texture(1)]], texture2d<half, access::write> now [[texture(2)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (any(p >= WAY)) return;
    float v[4];
    for (uint c = 0; c < 4; c++) v[c] = float(way.read(uint2(p.x, p.y + c * FIRST.y)).x);
    before.write(half4(half2(float2(v[0], v[1]) / float2(WAY)), 0.0h, 0.0h), p);
    now.write(half4(half2(float2(v[2], v[3]) / float2(WAY)), 0.0h, 0.0h), p);
}
// What step 152 makes, into the second network
kernel void rs_neural_warped(const device half *s [[buffer(0)]], texture2d<half, access::write> to [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
    if (any(p >= SECOND)) return;
    const device half4 *from = (const device half4 *)(s + (p.y + 1) * (46176 / 2) + (p.x + 1) * (48 / 2));
    for (uint c = 0; c < 24; c += 4) {
        const half4 v = from[c / 4];
        for (uint k = 0; k < 4; k++) to.write(half4(v[k], 0.0h, 0.0h, 0.0h), uint2(p.x, p.y + (c + k) * SECOND.y));
    }
}
// Its five shares, where step 190 reads them
kernel void rs_neural_shares(device half *s [[buffer(0)]], texture2d<half, access::read> from [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
    if (any(p >= SECOND)) return;
    device half *to = s + (p.y + 1) * (11544 / 2) + (p.x + 1) * (12 / 2);
    for (uint c = 0; c < 5; c++) to[c] = from.read(uint2(p.x, p.y + c * SECOND.y)).x;
    to[5] = 0.0h;
}
'''


def surfaces(display):
    """Was die Neural Engine liest und schreibt: Kanaele, Breite, Hoehe. Die Karte sieht es als Bild mit einem FP16-Wert je Punkt, alle Kanaele untereinander."""
    (x, y), (u, v) = layout.first(display), layout.second(display)
    return {'pictures': (6, 32*x, 32*y), 'way': (4, 32*x, 32*y), 'warped': (24, 4*u, 4*v), 'shares': (5, 4*u, 4*v)}


def _extract_ns(text, num):
    marker = 'namespace rs_step_%d {\n' % num
    start = text.index(marker)
    brace = text.index('{', start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise ValueError('unclosed namespace rs_step_%d' % num)


def _sub_exact(text, pattern, repl, count, label):
    out, n = re.subn(pattern, repl, text)
    if n != count:
        raise ValueError('%s: matched %d times instead of %d' % (label, n, count))
    return out


SHARE_HELPER = r'''
inline uint rs_neural_share_pair(texture2d<half, access::read> shares, int2 p, uint z) {
    constexpr uint2 S = uint2((RS_W + 15) / 16 * 4, (RS_H + 15) / 16 * 4);
    const bool ok = p.x >= 0 && p.y >= 0 && uint(p.x) < S.x && uint(p.y) < S.y;
    const uint c = z & ~1u;
    const half lo = (ok && c < 5u) ? shares.read(uint2(uint(p.x), uint(p.y) + c * S.y)).x : 0.0h;
    const half hi = (ok && (c + 1u) < 5u) ? shares.read(uint2(uint(p.x), uint(p.y) + (c + 1u) * S.y)).x : 0.0h;
    return as_type<uint>(half2(lo, hi));
}
'''


def zero_scratch_metal(picture_metal):
    """Build zero-scratch neural.metal directly from an existing picture.metal (no spirv-cross needed).
    Fuses step 0 -> neural_pictures, step 152 -> neural_warped, and neural_shares -> step 190."""
    head = picture_metal[:picture_metal.index('namespace rs_step_0 {\n')]
    ns0 = _extract_ns(picture_metal, 0)
    ns152 = _extract_ns(picture_metal, 152)
    ns190 = _extract_ns(picture_metal, 190)

    # Step 0 -> rs_look_neural (direct write to planar neural_pictures at texture(6))
    ns0 = _sub_exact(ns0, r'\[\[host_name\("rs_look"\)\]\] kernel void rs_look\(device uint\* ScratchBuffer \[\[buffer\(0\)\]\], ',
                     '[[host_name("rs_look_neural")]] kernel void rs_look_neural(', 1, 'step 0 sig')
    ns0 = _sub_exact(ns0, r'(sampler g_sampler_linear \[\[sampler\(0\)\]\], uint3 gl_GlobalInvocationID)',
                     r'texture2d<half, access::write> neural_pictures [[texture(6)]], \1', 1, 'step 0 tex')
    store0 = (
        r'uint _253 = uint\((_\d+)\.x\);\s+uint _254 = uint\(\1\.y\);\s+'
        r'uint4 _\d+ = uint4\(_253, _254, 0u, 0u\) \+ uint4\(1u, 1u, 0u, 0u\);\s+'
        r'ScratchBuffer\[[^\]]+\] = as_type<uint>\(half2\(float2\(float\((_\d+\.x)\), 0\.0\)\)\) \| \(as_type<uint>\(half2\(float2\(float\((_\d+\.y)\), 0\.0\)\)\) << 16u\);\s+'
        r'uint4 _\d+ = uint4\(_253, _254, 2u, 0u\) \+ uint4\(1u, 1u, 0u, 0u\);\s+'
        r'ScratchBuffer\[[^\]]+\] = as_type<uint>\(half2\(float2\(float\((_\d+\.z)\), 0\.0\)\)\) \| \(as_type<uint>\(half2\(float2\(float\((_\d+\.x)\), 0\.0\)\)\) << 16u\);\s+'
        r'uint4 _\d+ = uint4\(_253, _254, 4u, 0u\) \+ uint4\(1u, 1u, 0u, 0u\);\s+'
        r'ScratchBuffer\[[^\]]+\] = as_type<uint>\(half2\(float2\(float\((_\d+\.y)\), 0\.0\)\)\) \| \(as_type<uint>\(half2\(float2\(float\((_\d+\.z)\), 0\.0\)\)\) << 16u\);\s+'
        r'(?:uint4 _\d+ = uint4\(_253, _254, \d+u, 0u\) \+ uint4\(1u, 1u, 0u, 0u\);\s+(?:uint _\d+ = [^;]+;\s+)*ScratchBuffer\[[^\]]+\] = _\d+;\s*){6}'
    )
    ns0 = _sub_exact(ns0, store0,
                     'constexpr uint2 FIRST = uint2((RS_W + 255) / 256 * 32, (RS_H + 255) / 256 * 32);\n'
                     '        if (uint(\\1.x) < FIRST.x && uint(\\1.y) < FIRST.y) {\n'
                     '            const uint px = uint(\\1.x), py = uint(\\1.y);\n'
                     '            neural_pictures.write(half4(\\2, 0.0h, 0.0h, 0.0h), uint2(px, py + 0u * FIRST.y));\n'
                     '            neural_pictures.write(half4(\\3, 0.0h, 0.0h, 0.0h), uint2(px, py + 1u * FIRST.y));\n'
                     '            neural_pictures.write(half4(\\4, 0.0h, 0.0h, 0.0h), uint2(px, py + 2u * FIRST.y));\n'
                     '            neural_pictures.write(half4(\\5, 0.0h, 0.0h, 0.0h), uint2(px, py + 3u * FIRST.y));\n'
                     '            neural_pictures.write(half4(\\6, 0.0h, 0.0h, 0.0h), uint2(px, py + 4u * FIRST.y));\n'
                     '            neural_pictures.write(half4(\\7, 0.0h, 0.0h, 0.0h), uint2(px, py + 5u * FIRST.y));\n'
                     '        }\n', 1, 'step 0 stores')
    if 'ScratchBuffer' in ns0:
        raise ValueError('step 0 still references ScratchBuffer')

    # Step 152 -> rs_second_neural (direct write to planar neural_warped at texture(6))
    ns152 = _sub_exact(ns152, r'\[\[host_name\("rs_second"\)\]\] kernel void rs_second\(device uint\* ScratchBuffer \[\[buffer\(0\)\]\], ',
                       '[[host_name("rs_second_neural")]] kernel void rs_second_neural(', 1, 'step 152 sig')
    ns152 = _sub_exact(ns152, r'(sampler g_sampler_linear \[\[sampler\(0\)\]\], uint3 gl_GlobalInvocationID)',
                       r'texture2d<half, access::write> neural_warped [[texture(6)]], \1', 1, 'step 152 tex')
    pat152 = (
        r'uint4 _\d+ = uint4\(int4\((_\d+), (_\d+\.y), (\d+), 0\)\) \+ uint4\(1u, 1u, 0u, 0u\);\s+'
        r'uint (_\d+) = [^\n]+;\s+'
        r'ScratchBuffer\[\4\] = as_type<uint>\(half2\(float2\(float\((_\d+)\), 0\.0\)\)\) \| \(as_type<uint>\(half2\(float2\(float\((_\d+)\), 0\.0\)\)\) << 16u\);\s+'
        r'ScratchBuffer\[\4 \+ 1u\] = as_type<uint>\(half2\(float2\(float\((_\d+)\), 0\.0\)\)\) \| \(as_type<uint>\(half2\(float2\(float\((_\d+)\), 0\.0\)\)\) << 16u\);\s*'
    )
    m_all = list(re.finditer(pat152, ns152))
    if len(m_all) != 6:
        raise ValueError('step 152: expected 6 packed 4-channel stores, got %d' % len(m_all))
    lines152 = ['constexpr uint2 SECOND = uint2((RS_W + 15) / 16 * 4, (RS_H + 15) / 16 * 4);',
                '        const uint px = uint(%s), py = uint(%s);' % (m_all[0].group(1), m_all[0].group(2)),
                '        if (px < SECOND.x && py < SECOND.y) {']
    for m in m_all:
        base_c = int(m.group(3))
        for k, v in enumerate((m.group(5), m.group(6), m.group(7), m.group(8))):
            lines152.append('            neural_warped.write(half4(%s, 0.0h, 0.0h, 0.0h), uint2(px, py + %du * SECOND.y));' % (v, base_c + k))
    lines152.append('        }\n        ')
    ns152 = ns152[:m_all[0].start()] + '\n'.join(lines152) + ns152[m_all[-1].end():]
    if 'ScratchBuffer' in ns152:
        raise ValueError('step 152 still references ScratchBuffer')

    # Step 190 -> rs_blend_neural (direct read from planar neural_shares at texture(6))
    ns190 = _sub_exact(ns190, r'\[\[host_name\("rs_blend"\)\]\] kernel void rs_blend\(const device uint\* ScratchBuffer \[\[buffer\(0\)\]\], ',
                       SHARE_HELPER + '\n[[host_name("rs_blend_neural")]] kernel void rs_blend_neural(', 1, 'step 190 sig')
    ns190 = _sub_exact(ns190, r'(texture2d<float, access::write> rw_prediction \[\[texture\(7\)\]\],)',
                       r'texture2d<half, access::read> neural_shares [[texture(6)]], \1', 1, 'step 190 tex')
    ns190 = _sub_exact(ns190,
                       r'const uint (_\d+) = 3u \* \(962u \* \(uint\((_\d+)\.y\) \+ 1u\) \+ uint\(\2\.x\) \+ 1u\) \+ \(uint\((_\d+)\.z\) >> 1u\);',
                       r'const uint \1 = rs_neural_share_pair(neural_shares, int2(\2.xy), uint(\3.z));', 4, 'step 190 share addr')
    ns190 = _sub_exact(ns190, r'ScratchBuffer\[(_\d+)\]', r'\1', 8, 'step 190 share load')
    if 'ScratchBuffer' in ns190:
        raise ValueError('step 190 still references ScratchBuffer')

    way_kernel = TEXT[TEXT.index('kernel void rs_neural_way('):TEXT.index('// What step 152 makes')]
    way_head = 'constant constexpr uint2 FIRST = uint2((RS_W + 255) / 256 * 32, (RS_H + 255) / 256 * 32), WAY = uint2((RS_W + 7) / 8, (RS_H + 7) / 8);\n'
    return head + ns0 + '\n\n' + ns152 + '\n\n' + ns190 + '\n\n' + way_head + way_kernel


def zero_scratch_clean_metal(clean_metal):
    """Build zero-scratch rs_clean_other_neural inside a dedicated namespace from clean.metal.
    Keeps rs_clean_begin/rs_clean_sort/rs_clean_calm in clean.metal without symbol collisions."""
    start = clean_metal.index('namespace rs_step_190 {\n')
    body = clean_metal[start:]
    body = _sub_exact(body, r'namespace rs_step_190 \{', 'namespace rs_clean_step_190 {', 1, 'clean ns190')
    body = _sub_exact(body, r'rs_step_190::blend\(scratch,', 'rs_clean_step_190::blend(neural_shares,', 1, 'clean call blend')
    body = _sub_exact(body, r'inline void blend\(const device uint\* ScratchBuffer,',
                      'inline void blend(texture2d<half, access::read> neural_shares,', 1, 'clean blend sig')
    body = _sub_exact(body,
                      r'const uint (_\d+) = 3u \* \(962u \* \(uint\((_\d+)\.y\) \+ 1u\) \+ uint\(\2\.x\) \+ 1u\) \+ \(uint\((_\d+)\.z\) >> 1u\);',
                      r'const uint \1 = rs_step_190::rs_neural_share_pair(neural_shares, int2(\2.xy), uint(\3.z));', 4, 'clean share addr')
    body = _sub_exact(body, r'ScratchBuffer\[(_\d+)\]', r'\1', 8, 'clean share load')
    body = _sub_exact(body,
                      r'inline float3 rs_network\(device uint \*scratch,',
                      'inline float3 rs_network(texture2d<half, access::read> neural_shares,', 1, 'clean rs_network sig')
    body = _sub_exact(body,
                      r'kernel void rs_clean_other\(RS_PICTURES, device uint \*scratch \[\[buffer\(0\)\]\],',
                      '[[host_name("rs_clean_other_neural")]] kernel void rs_clean_other_neural(RS_PICTURES, texture2d<half, access::read> neural_shares [[texture(6)]],',
                      1, 'clean other sig')
    body = _sub_exact(body, r'rs_network\(scratch,', 'rs_network(neural_shares,', 2, 'clean call network')
    if 'ScratchBuffer' in body or 'scratch' in body:
        raise ValueError('clean.metal rewrite still references scratch')
    # Strip the three non-neural kernels already loaded from clean.metal.
    begin_idx = body.index('kernel void rs_clean_begin(')
    other_idx = body.index('[[host_name("rs_clean_other_neural")]]')
    before_begin = body[:begin_idx]
    # Keep helper declarations (Hard, Tile, Lists, WAYS, etc.) between rs_clean_begin and rs_clean_other by dropping only kernel bodies.
    keep_helpers = body[body.index('struct Tile {'):body.index('kernel void rs_clean_begin(')]
    before_tile = body[:body.index('struct Tile {')]
    only_light_idx = body.index('inline bool only_light(')
    other_part = body[only_light_idx:]
    return '\nnamespace rs_clean_neural {\n' + before_tile + keep_helpers + other_part + '\n}\n'


def acts(display, way='simd', zero_scratch=False, has_clean=False):
    """Drei Listen von Schritten in der Sprache von plan.py. Nach der ersten rechnet das erste Netz (samt dem Verschieben dazwischen, redstone-moves.h), nach der zweiten das zweite."""
    net = {s['at']: s for s in plan.network(way, {'model': 0, 'decoder': 0, 'edge': 0}, display) if s['at'] in ('0', '152')}

    def own(kernel, size, textures, scratch=False):
        groups, threads = (plan.up(size[:1], 32)+[size[1], 1], [32, 1, 1]) if scratch else (plan.up(size, 8)+[1], plan.EIGHT)
        return {'at': 'neural', 'source': 'neural', 'kernel': kernel, 'groups': groups, 'threads': threads, 'any_width': True, 'when': 'always',
                'bind': plan.bind(textures, [('buffer', 0, 'scratch')] if scratch else [])}
    size = {name: s[1:] for name, s in surfaces(display).items()}
    if zero_scratch:
        s0 = dict(net['0'], source='neural', kernel='rs_look_neural',
                  bind=[b for b in net['0']['bind'] if not (b[0] == 'buffer' and b[2] == 'scratch')] + [['texture', 6, 'neural_pictures']])
        s152 = dict(net['152'], source='neural', kernel='rs_second_neural',
                    bind=[b for b in net['152']['bind'] if not (b[0] == 'buffer' and b[2] == 'scratch')] + [['texture', 6, 'neural_warped']])
        last_steps = [dict({'when': 'always'}, **s) for s in plan.last(display)]
        clean_here = has_clean and any(s['at'] == 'clean' for s in last_steps)
        fused_last = []
        for s in last_steps:
            if s['at'] == '190':
                s = dict(s, source='neural', kernel='rs_blend_neural', when='first' if clean_here else 'always',
                         bind=[b for b in s['bind'] if not (b[0] == 'buffer' and b[2] == 'scratch')] + [['texture', 6, 'neural_shares']])
            elif s['at'] == 'clean':
                if not clean_here:
                    continue
                if s['kernel'] == 'rs_clean_other':
                    s = dict(s, source='neural', kernel='rs_clean_other_neural',
                             bind=[b for b in s['bind'] if not (b[0] == 'buffer' and b[2] == 'scratch')] + [['texture', 6, 'neural_shares']])
            fused_last.append(s)
        return [[dict({'when': 'always'}, **s) for s in plan.before(way, display) + [s0]],
                [own('rs_neural_way', layout.flow(display), [(0, 'neural_way'), (1, 'flow_before'), (2, 'flow_now')]), dict({'when': 'always'}, **s152)],
                fused_last]
    out = [plan.before(way, display)+[net['0'], own('rs_neural_pictures', size['pictures'], [(0, 'neural_pictures')], True)],
           [own('rs_neural_way', layout.flow(display), [(0, 'neural_way'), (1, 'flow_before'), (2, 'flow_now')]), net['152'],
            own('rs_neural_warped', size['warped'], [(0, 'neural_warped')], True)],
           [own('rs_neural_shares', size['shares'], [(0, 'neural_shares')], True)]+plan.last(display)]
    return [[dict({'when': 'always'}, **s) for s in act] for act in out]


def written(display, of, zero_scratch=False, has_clean=False):
    """neural/BREITExHOEHE/plan.json: die drei Akte einer Ausgabe."""
    return {'v': 1, 'display': list(display), 'of': of, 'sources': {'neural': ZERO_SCRATCH_SOURCE if zero_scratch else SOURCE},
            'surfaces': {'neural_'+name: [w, c*h] for name, (c, w, h) in surfaces(display).items()},
            'acts': acts(display, zero_scratch=zero_scratch, has_clean=has_clean)}
