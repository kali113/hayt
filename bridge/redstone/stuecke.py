# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 bobaknabe (https://github.com/TheHandsomeShr3k). Additional terms: NOTICE
"""Dateien und Stuecke von Dateien aus dem Netz, jedes mit fest eingetragener Pruefsumme.

Ein Stueck ist eine ganze Datei oder ein Teil einer groesseren: ein Eintrag eines ZIP-Archivs, die Zahlen eines Modells mitten in einer
Programmdatei. Geladen wird nur dieser Teil. Fertig und geprueft heisst ein Stueck im Vorrat wie seine Pruefsumme, vorher nie: Was halb da ist,
nimmt niemand. Reisst die Verbindung, wird der Strom abgeschaltet oder bricht jemand ab, geht es beim naechsten Mal dort weiter. Nichts davon
wird je ausgefuehrt."""
import collections
import errno
import hashlib
import http.client
import os
import shutil
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

VERSUCHE = 4
LUECKE = 32_000                                                      # so viel Ungebrauchtes zwischen zwei Teilen kostet weniger als eine zweite Anfrage
HAPPEN = 1 << 18
MELDEN = 8_000_000                                                   # ab dieser Groesse sagt es unterwegs, wie weit es ist

# byte: so gross ist das fertige Stueck. von, laenge: wo es in der Datei liegt, laenge 0 = es ist die ganze Datei. gepackt: so, wie ein ZIP es packt
Stueck = collections.namedtuple('Stueck', 'name sha256 byte adresse von laenge gepackt', defaults=(0, 0, False))


class Fehler(Exception):
    """Ein Grund in einem Satz, der so angezeigt werden kann."""


class Netz(Fehler):
    """Niemand antwortet, oder die Verbindung riss immer wieder. Noch einmal versuchen hilft."""


def summe(d):
    return hashlib.sha256(d).hexdigest()


def ort(vorrat, s):
    return Path(vorrat)/s.sha256


def da(vorrat, s):
    """Liegt das Stueck fertig und unveraendert im Vorrat?"""
    try:
        return summe(ort(vorrat, s).read_bytes()) == s.sha256
    except OSError:
        return False


def lesen(vorrat, s):
    d = ort(vorrat, s).read_bytes()
    if summe(d) != s.sha256:
        raise Fehler('%s was changed afterwards. It is not used.' % s.name)
    return d


def laenge(s):
    return s.laenge or s.byte


def anfragen(stuecke):
    """Welche Teile zusammen in eine Anfrage gehen: [[Stueck, …]], jedes Stueck einmal, nach Adresse und Ort"""
    aus = []
    for s in sorted({s.sha256: s for s in stuecke}.values(), key=lambda s: (s.adresse, s.von)):
        v = aus[-1][-1] if aus else None
        if v and v.adresse == s.adresse and 0 <= s.von-v.von-laenge(v) <= LUECKE:
            aus[-1].append(s)
        else:
            aus.append([s])
    return aus


def ladbar(stuecke):
    """So viele Byte kommen dafuer durch die Leitung"""
    return sum(a[-1].von+laenge(a[-1])-a[0].von for a in anfragen(stuecke))


def holen(stuecke, vorrat, sag=lambda text: None):
    """Laedt, was noch nicht im Vorrat liegt. Danach ist jedes Stueck da und geprueft, oder es gibt einen Fehler. Rueckgabe: geladene Byte"""
    vorrat = Path(vorrat)
    vorrat.mkdir(parents=True, exist_ok=True)
    fehlt, geladen = [s for s in stuecke if not da(vorrat, s)], 0
    for teile in anfragen(fehlt):
        for nochmal in (True, False):
            n, schlecht = _anfrage(teile, vorrat, sag)
            geladen += n
            if not schlecht:
                break
            if not nochmal:                                          # beim ersten Mal kann es ein altes halbes Stueck sein, das nicht mehr passt
                raise Fehler('%s is not the expected file (wrong checksum). It is not used.' % schlecht.name)
    return geladen


def _anfrage(teile, vorrat, sag):
    """Eine Anfrage laden, aufteilen und pruefen. Rueckgabe: (geladene Byte, das erste Stueck, das nicht stimmt)"""
    von, bis = teile[0].von, teile[-1].von+laenge(teile[-1])
    halb = vorrat/(summe(('%s %d %d' % (teile[0].adresse, von, bis)).encode())+'.teil')
    n = _laden(teile[0], von, bis, halb, sag)
    d, schlecht = halb.read_bytes(), None
    try:
        for s in teile:
            x = d[s.von-von:s.von-von+laenge(s)]
            if s.gepackt:
                try:
                    x = zlib.decompressobj(-15).decompress(x, s.byte+1)
                except zlib.error:
                    x = b''
            if summe(x) != s.sha256:
                schlecht = schlecht or s
                continue
            neu = ort(vorrat, s).with_suffix('.neu')
            neu.write_bytes(x)
            os.replace(neu, ort(vorrat, s))
    finally:
        halb.unlink(missing_ok=True)
    return n, schlecht


def _laden(s, von, bis, halb, sag):
    """Die Byte von…bis der Datei nach `halb`, dort weiter, wo es schon einmal war. Rueckgabe: geladene Byte"""
    ganz, geladen, fehler, gesagt = bis-von, 0, 0, 0
    while True:
        hat = halb.stat().st_size if halb.is_file() else 0
        if hat > ganz:
            halb.unlink()
            hat = 0
        if hat == ganz:
            return geladen
        kopf = {'Range': 'bytes=%d-%d' % (von+hat, bis-1)} if von or hat or not _ist_ganz(s, von, bis) else {}
        grund = 'the connection was cut off'
        try:
            a = urllib.request.urlopen(urllib.request.Request(s.adresse, headers=kopf), timeout=30)
        except (OSError, http.client.HTTPException) as e:            # auch HTTP-Fehler, Zeitueberschreitungen und Antworten, die keine sind
            if isinstance(e, urllib.error.HTTPError) and e.code in (404, 410):
                raise Fehler('%s is no longer where it was published (%s). Nothing of it is used.' % (s.name, s.adresse)) from e
            a, grund = None, str(getattr(e, 'reason', None) or e)
        vorher = geladen
        if a:
            with a:
                if s.adresse.startswith('https:') and not a.geturl().startswith('https:'):
                    raise Fehler('%s was sent over a connection without encryption. It is not used.' % s.name)
                if kopf and a.status != 206:
                    if not _ist_ganz(s, von, bis):                    # sonst kaeme die ganze Datei
                        raise Fehler('The server does not send single parts of %s.' % s.name)
                    hat = 0                                          # er faengt von vorn an, also wir auch
                try:
                    with open(halb, 'r+b' if hat else 'wb') as h:
                        h.seek(hat)
                        while hat < ganz:
                            try:
                                x = a.read(min(HAPPEN, ganz-hat))
                            except (OSError, http.client.HTTPException) as e:
                                grund = str(e) or grund
                                break
                            if not x:
                                break
                            h.write(x)
                            hat, geladen = hat+len(x), geladen+len(x)
                            if ganz >= MELDEN and hat*4//ganz > gesagt:
                                gesagt = hat*4//ganz
                                sag('%s: %d of %d MB' % (s.name, round(hat/1e6), round(ganz/1e6)))
                except OSError as e:
                    if e.errno in (errno.ENOSPC, errno.EDQUOT):       # die Platte ist voll: Das halbe Stueck macht wieder Platz
                        halb.unlink(missing_ok=True)
                    raise
        if hat < ganz:
            fehler = 0 if geladen > vorher else fehler+1             # solange etwas ankommt, geht es weiter
            if fehler == VERSUCHE:
                raise Netz('%s could not be loaded: %s.' % (s.name, grund.rstrip('.')))
            time.sleep(fehler)


def _ist_ganz(s, von, bis):
    return not s.laenge and von == 0 and bis == s.byte


def weg(vorrat):
    shutil.rmtree(vorrat, ignore_errors=True)
