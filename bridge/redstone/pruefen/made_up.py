#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""made_up.py ORDNER: ein Redstone-Ordner ohne eine Zahl von AMD, nur so viel davon, wie neural.py liest. Die Gewichte sind Zufall, immer derselbe, und so gross, dass die Zahlen von Schicht zu Schicht
etwa gleich gross bleiben. So lassen sich die fuenf Modelle auf jedem Mac uebersetzen, rechnen und messen (tools/tests/neural-bench.sh). Bilder kommen dabei keine heraus."""
from array import array
import json
import math
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import amd                                                              # noqa: E402
import layout                                                           # noqa: E402
import neural                                                           # noqa: E402
from weights import wide                                                # noqa: E402

BYTES = amd.MODEL[1]


class Places(neural.Weights):
    """Merkt sich, wo welche Gewichte liegen und wie viele davon in eine Summe gehen"""

    def __init__(self, model):
        super().__init__(model)
        self.found = []

    def tiles(self, at, outputs, inputs, taps, small=False, up=False, used=None):
        n = outputs*inputs*taps
        self.found.append((at, n, small, inputs if up else inputs*taps))
        return array('H', bytes(2*math.prod((*(used or (outputs, inputs)), taps))))


def model():
    # Was niemand meldet, sind Summanden (bleiben 0) und eine Schicht im zweiten Netz, die neural.py selbst liest.
    p = Places(bytearray(BYTES))
    for name in neural.PARTS:
        neural.MAKE[name](p, layout.DISPLAYS[0])
    p.found.append((10579840, 4*48*64, True, 64))
    out, r = bytearray(BYTES), random.Random(4)
    eights = sorted((v, b) for b, v in enumerate(struct.unpack('<256e', wide(bytes(range(256))).tobytes())) if math.isfinite(v))
    for at, n, small, sums in p.found:
        few = [r.uniform(-1, 1)*math.sqrt(3/sums) for _ in range(4093)]                      # im Mittel gibt eine Summe so viel, wie hineingeht
        if small:
            data = bytes(min(eights, key=lambda e: abs(e[0]-v))[1] for v in few)
        else:
            data = struct.pack('<4093e', *few)
        size = n if small else 2*n
        out[at:at+size] = (data*(size//len(data)+1))[:size]
    return bytes(out)


if __name__ == '__main__':
    to = Path(sys.argv[1])
    (to/'amd').mkdir(parents=True)
    (to/'amd/model.bin').write_bytes(model())
    (to/'redstone.json').write_text(json.dumps({'v': 1, 'files': {'plan.json': 'ab'*32}}))
