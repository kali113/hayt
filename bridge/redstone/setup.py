# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 bobaknabe (https://github.com/TheHandsomeShr3k). Additional terms: NOTICE
"""AMD Redstone: ein Zwischenbild, das ein neuronales Netz rechnet (FSR ML Frame Generation 4.0.2), aus AMDs eigener Datei.

Bei uns liegt davon nichts. Setup laedt eine Datei aus AMDs FidelityFX SDK und nimmt daraus das Modell und die gebrauchten Programme. Sie wird nie
ausgefuehrt und danach geloescht. Unser Umwandler (bridge/redstone/convert.py) macht daraus auf diesem Mac Metal-Text und Gewichte in unserer
Anordnung, mit dem Uebersetzer spirv-cross von Khronos. Der muss genau die Fassung sein, mit der wir geprueft haben: Ein anderer schreibt anderen Text,
und das merkt der Umwandler an seinen Pruefsummen. Dann baut Setup diesen einen aus dem Quelltext, ohne Homebrew.

In neural/ darin liegen beide Netze noch einmal als Core-ML-Modelle fuer die Neural Engine, ein Ordner je Ausgabe (neural.py), und die Bibliothek, die sie rechnen laesst
(engine.sh). neural() macht und prueft sie. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

Alles liegt in ~/Library/Application Support/Hayt/redstone. In amd/ darin bleibt, was aus AMDs Datei gebraucht wird: So macht ein Update den Rest neu, ohne Frage und ohne Netz."""
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

import stuecke
from stuecke import Stueck

NAME, ORDNER, MARKE = 'AMD Redstone', 'redstone', 'redstone.json'
WERKZEUG = Path(__file__).resolve().parent
UMWANDELN, PROBE = WERKZEUG/'convert.py', WERKZEUG/'smoke.sh'
NEURAL_PROBE_V = 2  # welche Probe das war: dieselbe Zahl steht in redstone-neural.h (TESTED). Eine aeltere zaehlt nicht mehr
NEURAL, NEURAL_PROBE, NEURAL_BIBLIOTHEK, NEURAL_ORDNER = WERKZEUG/'neural.py', WERKZEUG/'neural.sh', WERKZEUG/'engine.sh', 'neural'
SDK = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/7539ae8b6568ad29ed78a753404351daf3b5cca7/'      # AMD FidelityFX SDK 2.4.0
DLL = Stueck("AMD's frame generation file", 'd002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4', 36806928, SDK+'Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_vk.dll')
LIZENZ = Stueck("AMD's licence", '410f9c138e766e846acf2dc93db768198def0293a017d7e3296815b451688dbe', 65681, SDK+'docs/license.md')      # nennt diese Datei unter der MIT-Lizenz
KHRONOS_MARKE = 'vulkan-sdk-1.4.363.0'
KHRONOS = 'https://raw.githubusercontent.com/KhronosGroup/SPIRV-Cross/f11ba9f0b21ba8fc15153d50a2a1ae31ab1cf8f7/'      # der Commit dieser Marke
# Nur was sein Programm fuer die Befehlszeile braucht: {Name: (Byte, SHA-256)}
KHRONOS_DATEIEN = {
    'GLSL.std.450.h': (3073, '6f56e094663fded4435ab1d3d8c24d72adb3bf82832fc002ecf0a0d4d96543e9'),
    'LICENSE': (11358, 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
    'NonSemanticShaderDebugInfo100.h': (7918, 'f22e8ce116c326c81ad4d0cc99b8da7b95f8fb800de77c11f7129bd04d251299'),
    'main.cpp': (94017, '80f8663f0529e278821da97851634636b071467d7818b9fedfb15c7cd36c4ff3'),
    'spirv.hpp': (311927, '2ea0dd70e12e289c77a0347dfe88b5e1b6481a70e1804fab1557423394120f9f'),
    'spirv_cfg.cpp': (17523, 'e565ab177ae4531db893917951d9ac4f1135799ee5bee384c8ad879de564a596'),
    'spirv_cfg.hpp': (4170, '75f5f76b2c2d5ad0bcae1dafe0cabf589df544cc0a7a5d254d29115cfb991b4a'),
    'spirv_common.hpp': (53912, 'ce6d77efebee0764f1747ee5e9acd3c57ed2642223a405c13dac453dd169e64d'),
    'spirv_cpp.cpp': (16085, '1e9824f798382296198e01243c4bb529b7d4acd42b09257eeb4edf15bffc32f4'),
    'spirv_cpp.hpp': (2637, '689fd45a5241b3f29c9702f566a2c9467d42748de4072e0849d602eae66ada06'),
    'spirv_cross.cpp': (181841, '5f33e6e22607c6dbaf0a285423d790900843ad973037f1f898e9b0c456ebb65f'),
    'spirv_cross.hpp': (53957, '503ad44a4bb5a2e71b7ac624804f2d2f9d73b73b94c2ed59593b02b165376bf8'),
    'spirv_cross_containers.hpp': (18023, '81c28e562046fc518a57be4e7eb9af836d3b05a6d9fb3f766a671638c275441f'),
    'spirv_cross_error_handling.hpp': (2700, 'af7ceaa02741ed3cb9a8c8dd347d428f7a27f82d41ac57dbc5ad0dbaab8a368f'),
    'spirv_cross_parsed_ir.cpp': (27408, 'eaff0515a162c50b96caf67fd5bfa59294c4b4404d742740905d0c4f9405102c'),
    'spirv_cross_parsed_ir.hpp': (9948, 'a724e129d3d1ba8b0bda3ee48cbf7d19bcc5d380b280269f33e0396080b3d808'),
    'spirv_cross_util.cpp': (2621, '9f9ce212e5d796c7833a20baba3898bd81083cc278a804996bda91718275d263'),
    'spirv_cross_util.hpp': (1402, '0942b0bae888eb986685adaf2d6741d15d4811711056d8dbc68fa80f40d18480'),
    'spirv_glsl.cpp': (701473, '7f211747e8e879700119baa7bdd05dc2103e70b5aec297bf751ecc5a3ba3e1c5'),
    'spirv_glsl.hpp': (54427, 'c3580710895edfabda19e4e70efa818b42a71460451ca024b747ebfd335ca43b'),
    'spirv_hlsl.cpp': (226379, '0d49da245ba031ab7292c85e5b1529702a257222049d2057d2a5138dd4722f41'),
    'spirv_hlsl.hpp': (17433, '34ac76c97052a40a3f5a7e5f4b0a2ba2fc439bee684a072b619db2c367368552'),
    'spirv_msl.cpp': (771405, '38c49916b4d62505c2669164f13eed8a302b6e594680b182374e8acc2cf498e0'),
    'spirv_msl.hpp': (70651, '8f6babc65539ad4751e2ba6273561ce61e6c5c325555ee0f07bbbe6e52e1be8f'),
    'spirv_parser.cpp': (44653, 'dc12191c69ee9eccad2921540cfe20fd8ef4454b84fc22660abe405a448e0974'),
    'spirv_parser.hpp': (2633, 'e5cc214ad1d87bd78183f2e72a902c0fb994dc18e7aa6e83e86cb2875708c2f2'),
    'spirv_reflect.cpp': (22622, '3b77c7e3e36535650cc1a1c02b1786e176e4876535878e4cf947aa3e74f4233c'),
    'spirv_reflect.hpp': (2548, '67e8a1a03f4f4e03a1a9fcd247b789c74488976d43be3d3ef0b442b94fa621ba'),
}


class Fehler(Exception):
    """Ein Grund in einem Satz, der so angezeigt werden kann."""


class AndererUebersetzer(Fehler):
    """Kein spirv-cross hier schreibt den Text, den wir geprueft haben. Der richtige muss erst gebaut werden."""


def khronos():
    return [Stueck(n, s, byte, KHRONOS+n) for n, (byte, s) in KHRONOS_DATEIEN.items()]


def moeglich():
    """Gehoert der Umwandler zu dieser Fassung?"""
    return UMWANDELN.is_file() and PROBE.is_file()


def lauf(cmd, grenze, **mehr):
    try:
        return sp.run([str(c) for c in cmd], capture_output=True, text=True, errors='replace', stdin=sp.DEVNULL, timeout=grenze, **mehr)
    except sp.TimeoutExpired:
        return sp.CompletedProcess(cmd, -9, '', 'not finished after %d s' % grenze)
    except OSError as e:
        return sp.CompletedProcess(cmd, 127, '', str(e))


def antwort(text):
    """Die letzte Zeile JSON, die ein Programm geschrieben hat, {} = keine"""
    for z in reversed(text.strip().splitlines()):
        try:
            d = json.loads(z)
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    return {}


def umwandler(*worte):
    r = lauf([sys.executable, '-E', '-s', '-B', UMWANDELN, *worte], 600)
    d = antwort(r.stdout)
    return r.returncode, d.get('why') or (r.stderr.strip().splitlines() or ['code %d' % r.returncode])[-1][-300:], r.stdout.strip()


GEMACHT = {}


def gemacht_von():
    """Die Pruefsumme unserer Erzeuger. Steht dieselbe in redstone.json, passt der Ordner zu dieser Fassung."""
    if str(UMWANDELN) not in GEMACHT:
        code, _, text = umwandler('--made-by')
        d = text.splitlines()[-1].strip() if text else ''
        with contextlib.suppress(ValueError, AttributeError):         # die Summe allein oder eine Zeile JSON
            d = json.loads(d).get('made_by')
        GEMACHT[str(UMWANDELN)] = '' if code else d or ''
    return GEMACHT[str(UMWANDELN)]


def lesen(o):
    try:
        d = json.loads((Path(o)/MARKE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def bereit(o):
    """Ein schneller Blick, fuer Liste und Fenster: zu dieser Fassung gemacht, auf der Karte geprueft, und jede Datei ist da. Die Pruefsummen vergleicht erst
    pruefen()."""
    o, d = Path(o), lesen(o)
    probe, dateien = d.get('tested'), d.get('files')
    if d.get('v') != 1 or not isinstance(probe, dict) or not probe or probe.get('ok') is False or not isinstance(dateien, dict) or not dateien or not moeglich():
        return False
    try:
        return all((o/n).stat().st_size > 0 for n in dateien) and d.get('made_by') == gemacht_von() != ''
    except OSError:
        return False


def pruefen(o):
    """'gut', 'alt' (neu zu machen aus dem, was da ist), 'kaputt' oder 'fehlt'"""
    if not (Path(o)/MARKE).is_file():
        return 'fehlt' if not (Path(o)/'amd/model.bin').is_file() else 'alt'
    return {0: 'gut', 3: 'alt'}.get(umwandler('--check', o)[0], 'kaputt')


# ---- Neural Engine ------------------------------------------------------------------------------------------------------
def dieser_mac():
    """Chip und Fassung von macOS, fuer die eine Probe gilt: dieselben Worte, die redstone-neural.h liest"""
    return {n: lauf(['/usr/sbin/sysctl', '-n', k], 10).stdout.strip() for n, k in (('chip', 'machdep.cpu.brand_string'), ('build', 'kern.osversion'))}


def neural_erlaubt(chip):
    """Apple 9 und neuer, also ab M3. Dieselbe Grenze wie redstone_neural_for_host in run_config.rs"""
    m = re.match(r'Apple M(\d+)\b', chip)
    return bool(m) and int(m.group(1)) >= 3


def neural_stand(o, groesse, mac):
    """'gut', 'nein' (hier schon geprobt, mit dieser Fassung und diesem macOS, und nicht genommen) oder 'offen'"""
    if lauf([sys.executable, '-E', '-s', '-B', NEURAL, '--check', o, groesse], 60).returncode:
        return 'offen'
    probe = lesen(Path(o)/NEURAL_ORDNER/groesse).get('tested')
    if not isinstance(probe, dict) or not mac['build'] or (probe.get('v'), probe.get('chip'), probe.get('build')) != (NEURAL_PROBE_V, mac['chip'], mac['build']):
        return 'offen'
    return 'gut' if probe.get('ok') is True else 'nein'


def neural_urteil(allein, daneben):
    """Was die beiden Proben ergeben. `allein`: neural.sh, die Netze allein im Takt eines Spiels. `daneben`: smoke.sh --neural, dieselben Bilder auf beiden Wegen.
    Das Spiel rechnet waehrenddessen weiter (redstone-late.h). Die Neural Engine muss also nicht schneller sein als die Karte, nur rechtzeitig fertig: ob sie das ist, sagt neural.sh, und in der Bruecke
    jedes Bild (redstone-turn.h). chip_ms: so lange hat die Karte je Bild dann nichts zu tun."""
    zahl = lambda x: x if isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < 1e4 else None
    for probe in (allein, daneben):
        if probe.get('ok') is not True:
            return {'ok': False, 'why': str(probe.get('why') or 'its test gave no answer')}
    n = daneben.get('neural') if isinstance(daneben.get('neural'), dict) else {}
    akte, rufe = [zahl(x) for x in n.get('acts') or ()], [zahl(x) for x in n.get('calls') or ()]
    ganz, takt = zahl(daneben.get('ms')), zahl(allein.get('paced'))
    if len(akte) != 3 or len(rufe) != 2 or None in (*akte, *rufe, ganz, takt):
        return {'ok': False, 'why': 'its test gave no times'}
    karte, dort = round(ganz-sum(akte), 3), round(max(sum(rufe), takt), 3)
    if karte <= 0:
        return {'ok': False, 'why': 'the graphics chip would not have less to do', 'chip_ms': 0, 'neural_ms': dort}
    return {'ok': True, 'why': '', 'chip_ms': karte, 'neural_ms': dort}


def neural_eine(o, groesse, mac):
    """Eine Ausgabe machen, proben, das Ergebnis eintragen. Rueckgabe: das Ergebnis"""
    proben = []
    for cmd in (['/bin/sh', NEURAL_PROBE, o, '--size', groesse, '--json'], ['/bin/sh', PROBE, o, '--size', groesse, '--json', '--neural']):
        r = lauf(cmd, 300)
        proben.append(antwort(r.stdout) or {'ok': False, 'why': (r.stderr.strip().splitlines() or ['code %d' % r.returncode])[-1][-300:]})
        if proben[-1].get('ok') is not True:
            break
    ergebnis = dict(neural_urteil(proben[0], proben[-1] if len(proben) > 1 else {'ok': True}), v=NEURAL_PROBE_V, **mac)
    if (Path(o)/NEURAL_ORDNER/groesse/MARKE).is_file():
        eintragen(Path(o)/NEURAL_ORDNER/groesse, ergebnis)
    return ergebnis


def neural(o, sag=print):
    """Nach dem Rest, und nichts davon haelt Redstone auf: Was nicht geht, rechnet die Karte wie immer."""
    import layout
    mac = dieser_mac()
    if not neural_erlaubt(mac['chip']):
        return
    n = Path(o)/NEURAL_ORDNER
    n.mkdir(exist_ok=True)
    neu = n/'redstone-engine.neu'
    r = lauf(['/bin/sh', NEURAL_BIBLIOTHEK, neu], 300)
    if r.returncode:
        neu.unlink(missing_ok=True)
        return sag('redstone: the Neural Engine is not used, its library was not built: %s' % (r.stderr.strip().splitlines() or ['code %d' % r.returncode])[0][:200])
    os.replace(neu, n/'redstone-engine.dylib')
    for w, h in layout.DISPLAYS:
        groesse = '%dx%d' % (w, h)
        stand = neural_stand(o, groesse, mac)
        if stand == 'offen':
            sag('redstone: testing both networks on the Neural Engine at %s' % groesse)
            neural_eine(o, groesse, mac)
            stand = neural_stand(o, groesse, mac)
        probe = lesen(n/groesse).get('tested') or {}
        if stand == 'gut':
            sag('redstone: %s: both networks can go to the Neural Engine: %.1f ms there, and the graphics chip has %.1f ms less to do for a made picture' % (groesse, probe['neural_ms'], probe['chip_ms']))
        else:
            sag('redstone: %s: both networks stay on the graphics chip: %s' % (groesse, probe.get('why') or 'the models could not be made'))


# ---- spirv-cross --------------------------------------------------------------------------------------------------------
def uebersetzer(eigener):
    """Jedes spirv-cross, das schon auf diesem Mac liegt, das eigene von Setup zuerst"""
    aus = [Path(eigener)]
    for o in (*os.environ.get('PATH', '').split(':'), '/opt/homebrew/bin', '/usr/local/bin'):
        p = Path(o)/'spirv-cross'
        if o and p not in aus:
            aus.append(p)
    return [p for p in aus if p.is_file() and os.access(p, os.X_OK)]


def behalten(p, eigener):
    """Hat ein fremdes spirv-cross gepasst, bleibt eine Kopie: Homebrew macht aus ihm eines Tages ein neueres, und ein Update soll nichts laden muessen.
    Nur, wenn es ohne fremde Bibliotheken auskommt."""
    if Path(p) == Path(eigener):
        return
    r = lauf(['/usr/bin/otool', '-L', p], 30)
    braucht = [z.strip() for z in r.stdout.splitlines()[1:]]
    if r.returncode or not braucht or any(not z.startswith(('/usr/lib/', '/System/')) for z in braucht):
        return
    neu = Path(eigener).with_name('spirv-cross.neu')
    neu.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, neu)
    neu.chmod(0o755)
    os.replace(neu, eigener)


def uebersetzer_bauen(vorrat, eigener, protokoll, kerne=None):
    """Khronos' Quelltext aus dem Vorrat bauen, mehrere Dateien zugleich. Rueckgabe: Sekunden"""
    t, bau = time.monotonic(), Path(vorrat)/'spirv-cross.bau'
    shutil.rmtree(bau, ignore_errors=True)
    bau.mkdir(parents=True)
    laufende = []

    def bauen(n):
        """Haelt jemand Setup an, soll nicht erst die laengste Datei zu Ende uebersetzt werden (unten, laufende)"""
        p = sp.Popen([*cc, '-c', str(bau/n), '-o', str(bau/(n+'.o'))], stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.PIPE, text=True, errors='replace', env=umwelt, start_new_session=True)
        laufende.append(p)
        fehler = p.communicate()[1]
        return sp.CompletedProcess(p.args, p.returncode, '', fehler)
    try:
        for s in khronos():
            (bau/s.name).write_bytes(stuecke.lesen(vorrat, s))
        cc = ['/usr/bin/clang++', '-std=c++17', '-O1', '-w', '-arch', 'arm64', '-mmacosx-version-min=26.0']
        umwelt = dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin', HOME=str(Path.home()), LC_ALL='C', **({'TMPDIR': os.environ['TMPDIR']} if os.environ.get('TMPDIR') else {}))
        quellen = sorted((n for n in KHRONOS_DATEIEN if n.endswith('.cpp')), key=lambda n: -KHRONOS_DATEIEN[n][0])      # die grossen zuerst
        with concurrent.futures.ThreadPoolExecutor(max(2, min(kerne or os.cpu_count() or 4, len(quellen)))) as pool:
            try:
                fertig = list(pool.map(bauen, quellen))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                for p in laufende:                                    # die Arbeit macht nicht clang selbst, sondern ein Prozess, den es startet
                    if p.poll() is None:
                        with contextlib.suppress(OSError):
                            os.killpg(p.pid, signal.SIGKILL)
                raise
        r = next((r for r in fertig if r.returncode), None) or lauf([*cc, *(bau/(n+'.o') for n in quellen), '-o', bau/'fertig'], 300, env=umwelt)
        Path(protokoll).parent.mkdir(parents=True, exist_ok=True)
        Path(protokoll).write_text('\n'.join(x.stderr for x in (*fertig, r)), encoding='utf-8')
        if r.returncode:
            raise Fehler('spirv-cross could not be built: %s  The whole output is in %s' % (re.sub(re.escape(str(bau))+'/?', '', (r.stderr.strip().splitlines() or ['code %d' % r.returncode])[0])[:200], protokoll))
        Path(eigener).parent.mkdir(parents=True, exist_ok=True)
        os.replace(bau/'fertig', eigener)
        return time.monotonic()-t
    finally:
        shutil.rmtree(bau, ignore_errors=True)


# ---- Umwandeln und proben -----------------------------------------------------------------------------------------------
def umwandeln(quelle, ziel, eigener):
    """`quelle`: AMDs Datei, oder ein frueherer Ordner, in dem amd/ liegt. Schreibt den ganzen Ordner nach `ziel`."""
    grund = 'there is none on this Mac'
    for p in uebersetzer(eigener):
        shutil.rmtree(ziel, ignore_errors=True)
        code, warum, _ = umwandler('--from' if Path(quelle).is_dir() else '--dll', quelle, '--to', ziel, '--spirv-cross', p)
        if not code:
            behalten(p, eigener)
            return
        if code != 5:
            raise Fehler("AMD's file could not be converted for Metal: %s" % warum)
        grund = warum
    raise AndererUebersetzer('The right spirv-cross is missing: %s' % grund)


def lizenz(vorrat, alt, ziel):
    """AMDs Lizenztext kommt mit, aus dem Vorrat oder aus dem Ordner von vorher. Der Umwandler legt sonst nur einen kurzen Satz von uns dazu hin."""
    p, vorher = Path(ziel)/'amd/LICENSE.txt', Path(alt or ziel)/'amd/LICENSE.txt'
    p.parent.mkdir(parents=True, exist_ok=True)
    if vorrat and stuecke.da(vorrat, LIZENZ):
        p.write_bytes(stuecke.lesen(vorrat, LIZENZ))
    elif vorher.is_file() and vorher != p:
        shutil.copyfile(vorher, p)


def eintragen(o, ergebnis):
    """Das Ergebnis der Probe kommt in redstone.json. Ohne es gilt der Ordner nicht."""
    p = Path(o)/MARKE
    neu = p.with_name(MARKE+'.neu')
    neu.write_text(json.dumps(dict(lesen(o), tested=ergebnis), indent=1, sort_keys=True)+'\n', encoding='utf-8')
    os.replace(neu, p)


def tauschen(wird, ziel):
    """Der fertige Ordner bekommt seinen Namen. Den von vorher hat Setup selbst gemacht, und in ihm steht nichts, was nicht auch im neuen steht: Er kommt weg.
    Etwas anderes unter diesem Namen fasst Setup nicht an (einrichten.py, weglegen)."""
    alt = ziel.with_name(ORDNER+'.alt')
    shutil.rmtree(alt, ignore_errors=True)
    if ziel.exists():
        os.rename(ziel, alt)
    os.rename(wird, ziel)
    shutil.rmtree(alt, ignore_errors=True)


def aufraeumen(ziel):
    """Fiel zwischen den beiden Umbenennungen der Strom aus, bekommt der Ordner von vorher seinen Namen zurueck"""
    alt = ziel.with_name(ORDNER+'.alt')
    if alt.is_dir() and not os.path.lexists(ziel):
        os.rename(alt, ziel)
    shutil.rmtree(alt, ignore_errors=True)
