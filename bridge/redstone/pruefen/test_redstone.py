# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 bobaknabe (https://github.com/TheHandsomeShr3k). Additional terms: NOTICE
"""Der Umwandler fuer AMDs ML Frame Generation, ohne Grafikkarte und ohne AMDs Datei: mit einem kleinen eigenen SPIR-V-Programm, einem ausgedachten Modell und einer Attrappe
fuer spirv-cross.   /usr/bin/python3 -I -B bridge/redstone/pruefen/test_redstone.py
REDSTONE_DLL=/pfad/amd_fidelityfx_framegeneration_vk.dll nimmt die echte Datei dazu (nur gelesen; REDSTONE_SPIRV_CROSS nennt ein anderes spirv-cross)."""
from array import array
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import amd                                                           # noqa: E402
import clean_text                                                    # noqa: E402
import convert                                                       # noqa: E402
import layout                                                        # noqa: E402
import net_text                                                      # noqa: E402
import picture                                                       # noqa: E402
import picture_text                                                  # noqa: E402
import plan                                                          # noqa: E402
import sums                                                          # noqa: E402
import weights                                                       # noqa: E402

DLL, CROSS = os.environ.get('REDSTONE_DLL'), os.environ.get('REDSTONE_SPIRV_CROSS')
# Die Gewichte aus der echten Datei, wie sie gegen eine zweite, von Hand geschriebene Umordnung in C++ verglichen sind
BANKS = {'weights-m5.bin': '8942233bf0936d333ebbadfb3a30aa2dae083fbf5a7b34e01f2edeb2f4bf833e',
         'weights-simd.bin': '590d4d4a6952d7fce5d4099f6836c1d9f2394b36f54a06c40f26c1632bf492b6'}
# Zu jeder Ausgabe die Summe ueber die 92 Feldgroessen (je zwei uint32) und die Gruppen der Schritte, die Bilder lesen oder schreiben. Beides kommt aus einer zweiten Rechnung,
# die an 26 Einstellungen gegen das verglichen ist, was AMDs eigenes Programm verlangt.
KNOWN = {(1920, 1080): ('57f40cef24459900eff36390bde2da3457d6d0450971149dc1d46b4f13fffab3', {0: [32, 20], 18: [8, 5], 54: [4, 80], 83: [8, 160], 112: [8, 160], 149: [8, 160], 150: [189, 1], 151: [30, 17], 152: [60, 34], 190: [240, 135], 388: [80, 45], 391: [80, 45], 392: [80, 45]}),
         (2560, 1440): ('5a1e5e238dc7c092debf729bd089b6b269310e3dc12293499b244c4d56bad1a1', {0: [40, 24], 18: [10, 6], 54: [5, 96], 83: [10, 192], 112: [10, 192], 149: [10, 192], 150: [227, 1], 151: [40, 23], 152: [80, 45], 190: [320, 180], 388: [107, 60], 391: [107, 60], 392: [107, 60]}),
         (3840, 2160): ('147b202c44945f34ff6d78d61ca1a40e6187c9885956e0ec2b6adca13d4eb69f', {0: [60, 36], 18: [15, 9], 54: [8, 144], 83: [15, 288], 112: [15, 288], 149: [15, 288], 150: [49, 1], 151: [60, 34], 152: [120, 68], 190: [480, 270], 388: [160, 90], 391: [160, 90], 392: [160, 90]})}
RENDERED = ((1280, 720), (1472, 828), (1664, 936), (1920, 1080), (2560, 1440))
METAL = shutil.which('xcrun') and not subprocess.run(['xcrun', 'metal', '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode


def macros(display, render=layout.RENDER):
    """Was die Bruecke dem Uebersetzer sagt"""
    return ['-D%s=%d' % x for x in zip(('RS_W', 'RS_H', 'RS_RW', 'RS_RH'), display+render)]


def run(*args):
    r = subprocess.run((sys.executable, '-E', '-s', '-B', str(HERE/'convert.py'))+args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.returncode, r.stdout.decode()


def atomic_program():
    """Ein eigenes kleines Programm: jeder Punkt haelt in einem Bild mit 64 Bit je Punkt den groessten Wert"""
    rows = []

    def op(number, *args):
        rows.append(((len(args)+1) << 16 | number,)+args)

    def text(s):
        b = s.encode()+b'\0'
        return struct.unpack('<%dI' % (len(b)//4+(len(b) % 4 > 0)), b+bytes(-len(b) % 4))
    for c in (1, 11, 12, 5016):
        op(17, c)
    op(10, *text('SPV_EXT_shader_image_int64'))
    op(14, 0, 1)
    op(15, 5, 20, *text('main'), 9)
    op(16, 20, 17, 8, 8, 1)
    op(71, 9, 11, 28)
    op(71, 8, 34, 0)
    op(71, 8, 33, 0)
    op(19, 1)
    op(33, 2, 1)
    op(21, 3, 32, 0)
    op(21, 4, 64, 0)
    op(23, 5, 3, 2)
    op(23, 6, 3, 3)
    op(25, 7, 4, 1, 0, 0, 0, 2, 40)
    op(32, 10, 0, 7)
    op(32, 11, 1, 6)
    op(32, 12, 11, 4)
    op(59, 10, 8, 0)
    op(59, 11, 9, 1)
    op(43, 3, 13, 1)
    op(43, 3, 14, 0)
    op(54, 1, 20, 0, 2)
    op(248, 21)
    op(61, 6, 22, 9)
    op(79, 5, 23, 22, 22, 0, 1)
    op(124, 4, 24, 23)
    op(60, 12, 25, 8, 23, 14)
    op(239, 4, 26, 25, 13, 14, 24)
    op(253)
    op(56)
    flat = [w for r in rows for w in r]
    return struct.pack('<%dI' % (5+len(flat)), 0x07230203, 0x10300, 0, 27, 0, *flat)


class Spirv(unittest.TestCase):
    def test_atomics(self):
        """Aus dem Atomic mit 64 Bit wird ein Schreiben von zweimal 32 Bit, sonst bleibt alles."""
        before = atomic_program()
        after = amd.without_atomics(before)
        a, b = list(amd.instructions(amd.words(before))), list(amd.instructions(amd.words(after)))
        self.assertEqual([op for op, _ in b].count(amd.IMAGE_WRITE), 1)
        self.assertFalse({op for op, _ in b} & {amd.ATOMIC_MAX, amd.TEXEL_POINTER, amd.EXTENSION})
        image = next(r for op, r in b if op == amd.TYPE_IMAGE)
        self.assertEqual((image[2], image[8]), (3, amd.RG32UI))
        changed = {amd.ATOMIC_MAX, amd.TEXEL_POINTER, amd.EXTENSION, amd.CAPABILITY, amd.TYPE_IMAGE, amd.IMAGE_WRITE, amd.LOAD, amd.BITCAST}
        self.assertEqual([r for op, r in a if op not in changed], [r for op, r in b if op not in changed])
        ids = [r[2] for op, r in b if op in (amd.LOAD, amd.BITCAST)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertLess(max(ids), amd.words(after)[3])
        cross, valid = CROSS or shutil.which('spirv-cross'), shutil.which('spirv-val')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'a.spv'
            path.write_bytes(after)
            if valid:
                self.assertEqual(subprocess.run([valid, str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode(), '')
            if cross:
                text = subprocess.run((cross, str(path))+convert.OPTIONS, stdout=subprocess.PIPE, check=True).stdout.decode()
                self.assertIn('texture2d<uint, access::write>', text)
                self.assertEqual(text.count('.write('), 1)

    def test_broken(self):
        good = atomic_program()
        for bad in (b'', b'1234'*9, good[:-2], good[:20]+struct.pack('<I', 0)+good[24:], good[:-4]+struct.pack('<I', 9 << 16)):
            with self.assertRaises(amd.Wrong):
                amd.without_atomics(bad)
        with self.assertRaises(amd.Wrong):                          # ohne das Atomic gibt es nichts zu aendern
            amd.without_atomics(amd.without_atomics(good))
        with self.assertRaises(amd.Wrong):
            amd.from_dll(b'MZ')


class Edits(unittest.TestCase):
    def test_count(self):
        """Eine Stelle, die fehlt oder oefter da ist, bricht ab."""
        t = picture.Text(1, 'one two two')
        t.swap('one', 'three')
        t.change('two', 'four', 2)
        self.assertEqual(t.text, 'three four four')
        for wrong in (lambda: t.swap('one', ''), lambda: t.swap('four', ''), lambda: t.change('fo.r', '', 1), lambda: t.size('picture', 1, 1, 1)):
            with self.assertRaises(picture.Odd):
                wrong()

    def test_sum(self):
        t = picture.Text(1, 'half _1 = half(a + b) + half(2.0);\nhalf _2 = _1 + f(c, (d + e));\nhalf _3 = q;')
        self.assertEqual(picture.summands(t, '((_2 + _3))'), ['half(a + b)', 'half(2.0)', 'f(c, (d + e))', '_3'])
        with self.assertRaises(picture.Odd):
            picture.closing('((a)', 0)

    def test_places(self):
        """Aus einem gerechneten Ort im Arbeitspuffer wird ein Zeiger auf denselben Ort."""
        text = ('uint4 _1 = uint4(_9 + int4(0, 0, 4, 0)) + uint4(1u, 2u, 0u, 0u);\n        uint _2 = (((((8u * _1.x) + (800u * _1.y)) + (2u * _1.z)) + (90000u * _1.w)) + 640u) >> 2u;\n'
                '        uint _3 = _2 + 1u;\n        x = ScratchBuffer[_2] + ScratchBuffer[_3] + ScratchBuffer[_2 + 3u];')
        t = picture.Text(-1, text)
        picture.POINTERS[-1] = 1
        try:
            picture.pointers(t)
        finally:
            del picture.POINTERS[-1]
        self.assertNotIn('ScratchBuffer[', t.text)
        place = re.search(r'device uint\* _2 = ScratchBuffer \+ (.*);', t.text)[1]
        for x, y in ((0, 0), (5, 7), (99, 31)):
            want = (8*(x+1)+800*(y+2)+2*4+640) >> 2
            self.assertEqual(eval(re.sub(r'(\d)u\b', r'\1', place).replace('uint(_9.x)', str(x)).replace('uint(_9.y)', str(y))), want)
        self.assertIn('x = _2[0] + _3[0] + _2[3];', t.text)


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = random.Random(5).getrandbits(8*amd.MODEL[1]).to_bytes(amd.MODEL[1], 'little')
        cls.m5, cls.simd = weights.m5(cls.model), weights.simd(cls.model)

    def test_fp8(self):
        """Jeder der 256 Werte, gegen die Festlegung des Formats gerechnet"""
        got = struct.unpack('<256e', weights.wide(bytes(range(256))).tobytes())
        for b, v in enumerate(got):
            e, m = b >> 3 & 15, b & 7
            if b & 127 == 127:
                self.assertNotEqual(v, v)
                continue
            want = (1+m/8)*2.0**(e-7) if e else m/8*2.0**-6
            self.assertEqual(struct.pack('<d', v), struct.pack('<d', -want if b > 127 else want))

    def test_nothing_lost(self):
        """Umordnen heisst: jeder Wert ist noch da."""
        data, where = self.m5
        half = array('H', self.model)
        for l in layout.BLOCKS:
            at, n = l.model//2, l.inputs*l.outputs*l.taps
            to = (where['blocks']+l.model-layout.BLOCKS[0].model)//2
            self.assertEqual(sorted(half[at:at+n]), sorted(array('H', data[2*to:2*(to+n)])), l.step)
        self.assertEqual(sorted(array('H', self.model[:4096])), sorted(array('H', data[:4096])))
        data, where = self.simd
        self.assertEqual(where['model'], 0)
        for l in layout.LAYERS:
            at, n = l.model, 2*l.inputs*l.outputs*l.taps
            for tile in (at, at+n-512):
                self.assertEqual(array('H', data[tile:tile+512]), array('H', [array('H', self.model[tile:tile+512])[k] for k in weights.LANES]))
        self.assertEqual(sorted(weights.LANES), list(range(256)))

    def test_places(self):
        for data, where in (self.m5, self.simd):
            self.assertTrue(all(at % 256 == 0 and at < len(data) for at in where.values()))


class Sizes(unittest.TestCase):
    def test_table(self):
        """Feldgroessen und Gruppen jeder Ausgabe gegen die zweite Rechnung"""
        self.assertTrue(set(KNOWN).issubset(set(layout.DISPLAYS)))
        bank = {k: 0 for k in ('pyramid', 'edge', 'blocks', 'lift', 'residual', 'decoder', 'model')}
        for display in layout.DISPLAYS:
            table = layout.sizes(display)
            self.assertEqual(len(table), 92, display)
            self.assertTrue(all(w > 0 and h > 0 for w, h in table), display)
        for display, (sha, groups) in KNOWN.items():
            table = layout.sizes(display)
            self.assertEqual(len(table), 92)
            self.assertEqual(hashlib.sha256(struct.pack('<184I', *[n for size in table for n in size])).hexdigest(), sha, display)
            seen = set()
            for way in ('m5', 'simd', 'simd32'):
                for s in plan.before(way, display)+plan.network(way, bank, display)+plan.last(display):
                    if s['source'].startswith('picture'):
                        at = int(s['at'].split()[0])
                        seen.add(at)
                        self.assertEqual(s['groups'][:2], groups[at], (display, way, s['at']))
            self.assertEqual(seen, set(groups))

    def test_one_size(self):
        """Ohne Vorgaben sind die Texte die fuer 1920x1080 aus 1280x720."""
        self.assertEqual((layout.DISPLAYS[0], layout.RENDER), ((1920, 1080), (1280, 720)))
        for name, n in zip(('RS_W', 'RS_H'), layout.DISPLAYS[0]):
            self.assertIn('#define %s %d\n' % (name, n), net_text.COMMON)

    def test_borders(self):
        """Ein 3x3 liest einen Punkt neben seinem Feld, und das letzte Stueck einer Zeile noch weiter. So breit muss der Rand sein, den ein Schritt davor geleert hat."""
        def cleared(display, step, base, size, pixel, row):         # Punkte rechts neben einer Zeile: border zaehlt den einen links mit
            return [layout.border(f)[1]-1 for at, fields in layout.borders(display).items() if at < step for f in fields
                    if (f.base, f.width, f.height, f.pixel, f.row) == (base,)+size+(pixel, row)]
        for display in layout.DISPLAYS:
            (x, y), (u, v) = layout.first(display), layout.second(display)
            for l in layout.LAYERS:
                if l.taps != 9:
                    continue
                size = l.each*x, l.each*y
                there = cleared(display, l.step, l.source, size, l.into.pixel, l.into.row)
                self.assertTrue(there, (display, l.step))
                for points in (layout.tile(l)[0], layout.simd_tile(l)[0]):
                    self.assertGreaterEqual(min(there), -size[0] % points+1, (display, l.step, points))
            for at, half, source, _, _ in net_text.SMALLS:
                each, surface = (2, layout.F8_240) if half == 3 else (1, layout.F8_120)
                there = cleared(display, at, source, (each*u, each*v), surface.pixel, surface.row)
                self.assertTrue(there, (display, at))
                self.assertGreaterEqual(min(there), -(each*u) % 16+1, (display, at))
            for at, fields in layout.borders(display).items():
                for f in fields:
                    self.assertGreaterEqual(layout.border(f)[1], 2, (display, at))
                    self.assertLessEqual((f.width+layout.border(f)[1])*f.pixel, f.row, (display, at))
                    end = f.base+(f.planes-1)*f.plane+(f.height+1)*f.row+(f.width+layout.border(f)[1])*f.pixel
                    self.assertLessEqual(end, layout.SCRATCH, (display, at))


class Plan(unittest.TestCase):
    def test_plan(self):
        """Der Plan nennt nur, was es gibt: Programme, Bilder, Puffer, Konstanten."""
        texts = {'picture': '\n'.join('kernel void %s(' % k for n, k in picture.NAMES.items() if n not in (54, 392))+picture_text.WARP, 'picture-64': picture_text.SPLAT_64,
                 'picture-32': picture_text.SPLAT_32, 'clean': clean_text.METAL, 'net-m5': net_text.m5(), 'net-simd': net_text.simd()}
        kernels = {name: set(re.findall(r'kernel void (\w+)\(', text)) for name, text in texts.items()}
        model = bytes(amd.MODEL[1])
        banks = {'m5': weights.m5(model)[1], 'simd': weights.simd(model)[1]}
        whole = plan.plan(banks, {name: {'file': name+'.metal'} for name in texts})
        self.assertEqual(whole, json.loads(json.dumps(whole)))
        self.assertEqual(list(whole['displays']), ['%dx%d' % d for d in layout.DISPLAYS])
        self.assertEqual([size for size, p in whole['displays'].items() if 'clean' in p], ['1920x1080'])
        for p in whole['displays'].values():
            self.one_size(p, texts, kernels)
        self.assertNotIn('ulong,', texts['picture-32'])

    def one_size(self, p, texts, kernels):
        outside = {'color', 'color_before', 'depth', 'depth_before_full', 'motion', 'output'}
        self.assertEqual(set(p['ways']), {'m5', 'simd', 'simd32'})
        for way, w in p['ways'].items():
            self.assertEqual([s['when'] for s in w['steps'] if s['source'] == 'clean'], ['history']*4 if 'clean' in p else [])
            for s in w['steps']:
                self.assertIn(s['source'], texts)
                if not s['source'].startswith('net'):               # deren Namen setzt der Praeprozessor zusammen: test_kernels
                    self.assertIn(s['kernel'], kernels[s['source']])
                self.assertIn(s['when'], ('always', 'history', 'first'))
                self.assertEqual(sum(k in s for k in ('groups', 'grid', 'indirect')), 1)
                self.assertTrue(all(0 < n < 1000 for n in s['threads']+s.get('groups', [])+s.get('grid', [])), s)
                for kind, _, name, *at in s['bind']:
                    known = {'texture': outside | set(p['textures']), 'buffer': {'weights', 'camera'} | set(p['buffers']), 'const': set(p['constants']),
                             'frame': set(p['frame']), 'sampler': {'nearest', 'color'}}[kind]
                    self.assertIn(name, known)
                    self.assertTrue(all(n % 256 == 0 for n in at))
            # Ein M1 oder M2 soll das Programm mit den 64-Bit-Atomics nie sehen.
            self.assertEqual({'picture-64', 'picture-32'} & {s['source'] for s in w['steps']}, {'picture-32' if way == 'simd32' else 'picture-64'})

    @unittest.skipUnless(METAL, 'no Metal compiler')
    def test_kernels(self):
        """Unsere Rechenkerne lassen sich fuer jede Ausgabe uebersetzen, und jeder, den der Plan nennt, ist da."""
        with tempfile.TemporaryDirectory() as d:
            for name, text, std in (('net-m5', net_text.m5(), '4.1'), ('net-simd', net_text.simd(), '3.1')):
                path = Path(d)/(name+'.metal')
                path.write_text(text)
                # Xcode before macOS 27 does not know Metal 4.1; the bridge does not take that way there either.
                if subprocess.run(['xcrun', 'metal', '-std=metal'+std, '-x', 'metal', '-fsyntax-only', os.devnull], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode:
                    self.assertEqual(std, '4.1')
                    continue
                for display in layout.DISPLAYS:
                    call = ['xcrun', 'metal', '-std=metal'+std, '-fno-fast-math']+macros(display)+[str(path)]
                    r = subprocess.run(call+['-E', '-P'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    self.assertEqual(r.returncode, 0, r.stderr.decode()[:2000])
                    there = set(re.findall(r'kernel void (\w+)\(', r.stdout.decode()))
                    bank = {k: 0 for k in ('pyramid', 'edge', 'blocks', 'lift', 'residual', 'decoder', 'model')}
                    self.assertEqual({s['kernel'] for s in plan.network(name[4:], bank, display) if s['source'] == name}-there, set())
                    r = subprocess.run(call+['-fsyntax-only'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    self.assertEqual(r.returncode, 0, r.stdout.decode()[:2000])


class Convert(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.folder), True)

    def test_check(self):
        f = self.folder/'redstone'
        files = {'plan.json': b'{}', 'amd/model.bin': b'numbers', 'amd/LICENSE.txt': b'words'}
        convert.write(files, f)
        self.assertEqual(run('--check', str(f))[0], 0)
        self.assertFalse('amd/LICENSE.txt' in json.loads((f/'redstone.json').read_text())['files'])
        self.assertEqual([p.name for p in self.folder.iterdir()], ['redstone'])
        with self.assertRaises(convert.Stop):                       # ueberschrieben wird nichts
            convert.write(files, f)
        text = (f/'redstone.json').read_text()
        (f/'redstone.json').write_text(text.replace(convert.made_by(), '0'*64))
        self.assertEqual(run('--check', str(f))[0], 3)
        for broken in ('', '[]', '{"v": 1}', text.replace('plan.json', '../plan.json'), text.replace('"v": 1', '"v": 2')):
            (f/'redstone.json').write_text(broken)
            self.assertEqual(run('--check', str(f))[0], 4, broken)
        (f/'redstone.json').write_text(text)
        (f/'plan.json').write_bytes(b'{ }')
        self.assertEqual(run('--check', str(f))[0], 4)
        self.assertEqual(run('--check', str(self.folder/'nothing'))[0], 4)

    def test_made_by(self):
        code, out = run('--made-by')
        self.assertEqual((code, out.strip()), (0, convert.made_by()))
        self.assertEqual(sorted(convert.PARTS), sorted(p.name for p in HERE.glob('*.py') if p.name not in ('setup.py', 'stuecke.py', 'coreml.py', 'neural.py', 'neural_text.py')))

    def test_wrong_file(self):
        (self.folder/'a.dll').write_bytes(b'MZ')
        code, out = run('--dll', str(self.folder/'a.dll'), '--to', str(self.folder/'out'))
        self.assertEqual((code, json.loads(out)['ok']), (1, False))
        self.assertEqual(run('--dll', str(self.folder/'none.dll'), '--to', str(self.folder/'out'))[0], 1)
        self.assertEqual(run('--from', str(self.folder), '--to', str(self.folder/'out'))[0], 1)
        self.assertFalse((self.folder/'out').exists())

    def test_other_spirv_cross(self):
        """Fehlt spirv-cross, geht es nicht, oder schreibt es anderen Text, ist die Rueckgabe 5: dann nimmt Setup ein anderes."""
        files = {'%d.spv' % n: atomic_program() for n in amd.PROGRAMS}
        tool = self.folder/'spirv-cross'
        for script in (None, '#!/bin/sh\nexit 1\n', '#!/bin/sh\necho other text\n', 'no program'):
            if script:
                tool.write_text(script)
                tool.chmod(0o755)
            with self.assertRaises(convert.Stop) as e:
                convert.translate(files, str(tool))
            self.assertEqual(e.exception.code, 5)
        tool.write_text('#!/bin/sh\necho text\n')
        known = dict(sums.RAW)
        try:
            sums.RAW.update({n: hashlib.sha256(b'text\n').hexdigest() for n in known})
            self.assertEqual(convert.translate(files, str(tool)), {n: 'text\n' for n in known})
        finally:
            sums.RAW.update(known)

    @unittest.skipUnless(DLL, 'REDSTONE_DLL names no file')
    def test_real_file(self):
        more = ('--spirv-cross', CROSS) if CROSS else ()
        a, b = self.folder/'a', self.folder/'b'
        code, out = run('--dll', DLL, '--to', str(a), *more)
        self.assertEqual(code, 0, out)
        self.assertEqual(run('--check', str(a))[0], 0)
        for name, sha in BANKS.items():
            self.assertEqual(hashlib.sha256((a/name).read_bytes()).hexdigest(), sha, name)
        (a/'amd/LICENSE.txt').write_text('the text Setup puts there')
        self.assertEqual(run('--from', str(a), '--to', str(b), *more)[0], 0)
        names = sorted(str(p.relative_to(a)) for p in a.rglob('*') if p.is_file())
        self.assertEqual(names, sorted(str(p.relative_to(b)) for p in b.rglob('*') if p.is_file()))
        for name in names:
            self.assertEqual((a/name).read_bytes(), (b/name).read_bytes(), name)
        shown = json.loads((a/'plan.json').read_text())
        for p in shown['displays'].values():
            for way in p['ways'].values():
                for s in way['steps']:
                    if s['source'].startswith('picture'):
                        self.assertIn(s['kernel'], re.findall(r'kernel void (\w+)\(', (a/shown['sources'][s['source']]['file']).read_text()))
        if not METAL:
            return
        for name, source in shown['sources'].items():                # Jeder Text laesst sich fuer jedes Paar von Ausgabe und innerer Groesse uebersetzen.
            for display in layout.DISPLAYS:
                for render in RENDERED:
                    if render[0] > display[0] or name.startswith('net') and render != layout.RENDER or name == 'clean' and (display, render) != (layout.DISPLAYS[0], layout.RENDER):
                        continue
                    r = subprocess.run(['xcrun', 'metal', '-std=metal%d.%d' % tuple(source['std']), '-fno-fast-math', '-fsyntax-only']+macros(display, render)+[str(a/source['file'])],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    self.assertEqual(r.returncode, 0, (name, display, render, r.stdout.decode()[:2000]))


if __name__ == '__main__':
    unittest.main()
