#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# How well AMD Redstone's camera is found (tools/metal/bridge/redstone-camera.h): the graphics chip's own text on the processor, in made-up streets
# whose camera is known, with traffic, one's own car and people in them. No graphics chip, no file of a game.
#   camera-test.sh [ROUNDS [NOISE_IN_PIXELS [WRONG_VIEW_FACTOR]]]
set -e
here="$(cd "$(dirname "$0")/../../bridge/metal" && pwd)"
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
cat > "$work/test.cpp" <<'CPP'
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
using namespace std;
typedef unsigned uint;
#define thread
#define constant static constexpr
#define RS_CODE(...) __VA_ARGS__
#include "redstone-camera.h"
#undef thread
#undef constant

struct V { double x, y, z; };
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(V a, double k) { return {a.x * k, a.y * k, a.z * k}; }
static double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Cam { V pos; double yaw, pitch, roll, fov; };
struct Axes { V r, u, f; };
static Axes axes(const Cam &c)
{
    const double cy = cos(c.yaw), sy = sin(c.yaw), cp = cos(c.pitch), sp = sin(c.pitch), cr = cos(c.roll), sr = sin(c.roll);
    const V f{sy * cp, sp, cy * cp}, r0{cy, 0, -sy}, u0{-sy * sp, cp, -cy * sp};
    return {r0 * cr + u0 * sr, u0 * cr - r0 * sr, f};
}
static const double NAH = 0.1;
static bool project(const Cam &c, V p, double &x, double &y, double &d)
{
    const Axes a = axes(c);
    const V q = p - c.pos;
    const double z = dot(q, a.f), t = tan(c.fov / 2);
    if (z < 1e-3) return false;
    x = dot(q, a.r) / (z * t * 16 / 9);
    y = dot(q, a.u) / (z * t);
    d = NAH / z;
    return true;
}
struct Kiste { V lo, hi, geht; };     // a box; `geht`: how far it moves by itself until now
struct Szene { vector<Kiste> kisten; bool boden = true, himmel = true; };
// The first hit from c through (x, y): the point, and how far what it belongs to has moved since the picture before.
static bool strahl(const Szene &s, const Cam &c, double x, double y, V &p, V &geht)
{
    const Axes a = axes(c);
    const double t = tan(c.fov / 2);
    const V dir = a.f + a.r * (x * t * 16 / 9) + a.u * (y * t);
    double best = 1e30;
    geht = {0, 0, 0};
    if (s.boden && dir.y < -1e-6) best = -c.pos.y / dir.y;
    for (const auto &k : s.kisten) {
        double lo = 0, hi = 1e30;
        const double o[3] = {c.pos.x, c.pos.y, c.pos.z}, v[3] = {dir.x, dir.y, dir.z}, l[3] = {k.lo.x, k.lo.y, k.lo.z}, h[3] = {k.hi.x, k.hi.y, k.hi.z};
        for (int i = 0; i < 3; i++) {
            double p0 = (l[i] - o[i]) / v[i], p1 = (h[i] - o[i]) / v[i];
            if (p0 > p1) swap(p0, p1);
            lo = max(lo, p0); hi = min(hi, p1);
        }
        if (lo < hi && lo > 1e-3 && lo < best) { best = lo; geht = k.geht; }
    }
    if (best > 9000) { if (!s.himmel) return false; best = 9000; geht = {0, 0, 0}; }
    p = c.pos + dir * best;
    return true;
}
static float halb(double v) { return (float)(_Float16)v; }

struct Ergebnis { double anteil, fehler_still, p95, zurueck, p95z; bool gut; };
static Ergebnis lauf(const Szene &s, const Cam &jetzt, const Cam &davor, int runden, double rausch, unsigned saat, double falsch)
{
    mt19937 g(saat);
    normal_distribution<double> n(0, 1);
    // What the title says it sees, `falsch` times what it does.
    const float ty = tan(jetzt.fov / 2) * falsch, Ty = tan(davor.fov / 2) * falsch, tx = ty * 16 / 9, Tx = Ty * 16 / 9;
    const float pixels = 360 / Ty;
    vector<RsPoint> pp(RS_POINTS);
    double d2 = 0; int da = 0;
    for (int i = 0; i < RS_POINTS; i++) {
        const int px = (2 * (i % RS_COLUMNS) + 1) * 1280 / (2 * RS_COLUMNS), py = (2 * (i / RS_COLUMNS) + 1) * 720 / (2 * RS_ROWS);
        const double x = (px + 0.5) / 640 - 1, y = 1 - (py + 0.5) / 360;
        V p, geht; double X, Y, D;
        RsPoint q{float(x) * tx, float(y) * ty, -1, 0, 0};
        if (strahl(s, jetzt, x, y, p, geht) && project(davor, p - geht, X, Y, D)) {
            double x0, y0, d0; project(jetzt, p, x0, y0, d0);
            // Motion as the title writes it: pixels of the render size, half floats.
            const float mx = halb((X - x) * 640 + rausch * n(g)), my = halb((y - Y) * 360 + rausch * n(g));
            if (fabs(mx) < 1280 && fabs(my) < 720) { q.d = d0; q.X = (x + mx / 640) * Tx; q.Y = (y - my / 360) * Ty; }
        }
        if (q.d >= 0) { d2 += q.d * q.d; da++; }
        pp[i] = q;
    }
    const float ds = 1 / sqrt(max(d2 / max(da, 1), 1e-12));
    for (auto &q : pp) if (q.d >= 0) q.d *= ds;
    // As the kernel does it.
    RsPose c = rs_rest(); float best = -1;
    for (int guess = 0; guess < RS_GUESSES; guess++) {
        RsPoint drei[3]; for (int k = 0; k < 3; k++) drei[k] = pp[rs_pick(guess, k)];
        RsPose v;
        if (!rs_guess(drei, v)) continue;
        float zahl = 0;
        for (int i = 0; i < RS_POINTS / 4; i++) { const RsPoint &q = pp[i * 4 + ((i >> 3) & 3)]; if (q.d >= 0) zahl += rs_agrees(rs_off(v, q, pixels)); }
        if (zahl > best) { best = zahl; c = v; }
    }
    for (int runde = 0; runde < runden; runde++) {
        float sum[RS_SUMS] = {}, z[6];
        for (auto &q : pp) if (q.d >= 0) rs_add(sum, c, q, rs_weight(runde, rs_off(c, q, pixels)));
        if (!rs_solve(sum, z)) break;
        rs_move(c, z);
    }
    int drin = 0;
    for (auto &q : pp) if (q.d >= 0 && rs_off(c, q, pixels) < 1) drin++;
    float hin[16], her[16];
    rs_matrix(c, ds, tx, ty, Tx, Ty, hin);
    const RsPose zur = rs_back(c);
    rs_matrix(zur, ds, Tx, Ty, tx, ty, her);
    Ergebnis e{};
    e.anteil = double(drin) / pp.size();
    e.gut = true;
    // Against the truth, on other points than those looked at: from now to before, and from before to now with the depth of before.
    vector<double> f, fz;
    for (int r = 0; r < 60; r++) for (int cc = 0; cc < 100; cc++) {
        const double x = (cc + 0.5) / 50 - 1, y = 1 - (r + 0.5) / 30;
        V p, geht; double X, Y, D;
        auto mal = [](const float *M, double x, double y, double d, double &X, double &Y) {
            const double w = M[3] * x + M[7] * y + M[11] * d + M[15];
            X = (M[0] * x + M[4] * y + M[8] * d + M[12]) / w; Y = (M[1] * x + M[5] * y + M[9] * d + M[13]) / w;
            return (M[2] * x + M[6] * y + M[10] * d + M[14]) / w;
        };
        if (strahl(s, jetzt, x, y, p, geht) && dot(geht, geht) == 0 && project(davor, p, X, Y, D) && fabs(X) < 1.2 && fabs(Y) < 1.2) {
            double x0, y0, d0, X1, Y1; project(jetzt, p, x0, y0, d0); const double d1 = mal(hin, x, y, d0, X1, Y1);
            f.push_back(hypot((X1 - X) * 960, (Y1 - Y) * 540)); e.gut &= fabs(d1 / D - 1) < 0.03;
        }
        if (strahl(s, davor, x, y, p, geht) && dot(geht, geht) == 0 && project(jetzt, p, X, Y, D) && fabs(X) < 1.2 && fabs(Y) < 1.2) {
            double x0, y0, d0, X1, Y1; project(davor, p, x0, y0, d0); const double d1 = mal(her, x, y, d0, X1, Y1);
            fz.push_back(hypot((X1 - X) * 960, (Y1 - Y) * 540)); e.gut &= fabs(d1 / D - 1) < 0.03;
        }
    }
    sort(f.begin(), f.end()); sort(fz.begin(), fz.end());
    if (!f.empty()) { e.fehler_still = f[f.size() / 2]; e.p95 = f[f.size() * 95 / 100]; }
    if (!fz.empty()) { e.zurueck = fz[fz.size() / 2]; e.p95z = fz[fz.size() * 95 / 100]; }
    return e;
}

int main(int argc, char **argv)
{
    const int runden = argc > 1 ? atoi(argv[1]) : RS_ROUNDS;
    const double rausch = argc > 2 ? atof(argv[2]) : 0.03, falsch = argc > 3 ? atof(argv[3]) : 1;
    const double G = M_PI / 180;
    auto strasse = [](unsigned saat) {
        Szene s; mt19937 g(saat); uniform_real_distribution<double> u(0, 1);
        for (int i = 0; i < 26; i++) for (int seite = -1; seite <= 1; seite += 2) {
            const double z = -40 + i * 14, b = 9 + 4 * u(g), h = 5 + 30 * u(g) * u(g), x = seite * (9 + 3 * u(g));
            s.kisten.push_back({{min(x, x + seite * b), 0, z}, {max(x, x + seite * b), h, z + 10 + 3 * u(g)}, {0, 0, 0}});
        }
        return s;
    };
    int schlecht = 0;
    auto sag = [&](const char *was, const Szene &s, Cam j, Cam d, double grenze) {
        double a = 1, f = 0, p = 0, z = 0, pz = 0; bool gut = true;
        for (unsigned saat = 1; saat <= 5; saat++) {
            const auto e = lauf(s, j, d, runden, rausch, saat, falsch);
            a = min(a, e.anteil); f = max(f, e.fehler_still); p = max(p, e.p95); z = max(z, e.zurueck); pz = max(pz, e.p95z); gut &= e.gut;
        }
        const bool ok = gut && p < grenze && pz < grenze;
        schlecht += !ok;
        printf("%-44s fits %3.0f %%  now->before median %.3f p95 %.3f   before->now median %.3f p95 %.3f px  %s\n", was, a * 100, f, p, z, pz, ok ? "ok" : "BAD");
    };
    Szene s = strasse(7);
    Cam c{{0, 1.7, 0}, 0, -3 * G, 0, 45 * G};
    auto um = [&](Cam v, V schritt, double yaw, double pitch, double roll = 0, double fov = 0) { v.pos = v.pos - schritt; v.yaw -= yaw * G; v.pitch -= pitch * G; v.roll -= roll * G; v.fov -= fov * G; return v; };
    sag("nothing moves", s, c, c, 0.5);
    sag("slow turn, 0.2 degrees", s, c, um(c, {0, 0, 0}, 0.2, 0), 0.5);
    sag("turn of 2 degrees", s, c, um(c, {0, 0, 0}, 2, 0.3), 0.5);
    sag("fast turn of 6 degrees", s, c, um(c, {0, 0, 0}, 6, 0.5), 0.6);
    sag("walk", s, c, um(c, {0, 0, 0.05}, 0.1, 0), 0.5);
    sag("drive, 120 km/h", s, c, um(c, {0, 0, 1.1}, 0.1, 0), 0.6);
    sag("drive and turn", s, c, um(c, {0.05, 0, 0.8}, 1.5, 0.1, 0.2), 0.6);
    sag("zoom", s, c, um(c, {0, 0, 0.3}, 0.1, 0, 0, 1.0), 0.6);
    // The title's own car ahead of the camera, moving with it, and traffic.
    Szene a = s;
    a.kisten.push_back({{-1.0, 0.1, 5}, {1.0, 1.5, 9}, {0, 0, 1.1}});
    a.kisten.push_back({{-4.5, 0.1, 14}, {-2.6, 1.6, 18}, {0, 0, -0.9}});
    a.kisten.push_back({{2.6, 0.1, 20}, {4.6, 2.9, 28}, {0, 0, 0.7}});
    sag("drive behind one's own car, traffic", a, c, um(c, {0, 0, 1.1}, 0.1, 0), 0.6);
    sag("the same in a bend", a, c, um(c, {0.05, 0, 1.0}, 1.8, 0, 0.3), 0.6);
    Szene n = s;
    n.kisten.push_back({{-1.3, 0.1, 3.4}, {1.3, 1.65, 8}, {0, 0, 1.1}});
    sag("the car large before the camera", n, c, um(c, {0, 0, 1.1}, 0.4, 0), 0.6);
    // A person near the camera that turns around them.
    Szene p = s;
    p.kisten.push_back({{-0.75, 0, 2.2}, {0.05, 1.85, 2.6}, {0.08, 0, 0.02}});
    sag("person near, camera circles", p, c, um(c, {0.1, 0, 0.01}, 2.2, 0.2), 0.6);
    Szene w; w.boden = false; w.himmel = false; w.kisten.push_back({{-20, -20, 6}, {20, 20, 8}, {0, 0, 0}});
    sag("a wall alone", w, c, um(c, {0.1, 0, 0}, 1, 0), 0.6);
    Szene h; h.boden = false;
    sag("the sky alone", h, c, um(c, {0, 0, 1.1}, 1, 0.5), 0.6);
    Szene l = s; Cam o = c; o.pos.y = 120; o.pitch = -35 * G;
    sag("from above", l, o, um(o, {0, 0.3, 1.5}, 0.8, 0.2), 0.6);

    // Deterministic checks for 6-DOF forward extrapolation (`rs_extrap_pose`, T + 0.5).
    auto check_extrap = [&](const char *was, const Szene &sz, Cam now, V step, double yaw, double pitch, double roll, double tol) {
        Cam prev = um(now, step, yaw, pitch, roll);
        Cam future = um(now, step * -0.5, yaw * -0.5, pitch * -0.5, roll * -0.5);
        const Axes ap = axes(prev), an = axes(now);
        // Build exact ground-truth now -> before pose c
        RsPose exact;
        auto arow = [&](const Axes &a, int r) { return r == 0 ? a.r : r == 1 ? a.u : a.f; };
        for (int i = 0; i < 3; i++) {
            const V ai = arow(ap, i);
            for (int j = 0; j < 3; j++) exact.r[3 * i + j] = float(dot(ai, arow(an, j)));
            exact.t[i] = float(dot(now.pos - prev.pos, ai));
        }
        const RsPose ext = rs_extrap_pose(exact, 0.5f);
        const float ty = tan(now.fov / 2), tx = ty * 16 / 9;
        float M[16];
        rs_matrix(ext, 1.0f / float(NAH), tx, ty, tx, ty, M);
        vector<double> errs;
        for (int r = 0; r < 24; r++) for (int cc = 0; cc < 40; cc++) {
            const double x = (cc + 0.5) / 20 - 1, y = 1 - (r + 0.5) / 12;
            V p, geht; double xf, yf, df;
            if (strahl(sz, now, x, y, p, geht) && dot(geht, geht) == 0 && project(future, p, xf, yf, df) && fabs(xf) < 1.1 && fabs(yf) < 1.1) {
                double x0, y0, d0; project(now, p, x0, y0, d0);
                const double w = M[3] * x + M[7] * y + M[11] * d0 + M[15];
                const double xe = (M[0] * x + M[4] * y + M[8] * d0 + M[12]) / w;
                const double ye = (M[1] * x + M[5] * y + M[9] * d0 + M[13]) / w;
                errs.push_back(hypot((xe - xf) * 960, (ye - yf) * 540));
            }
        }
        sort(errs.begin(), errs.end());
        double med = errs.empty() ? 999 : errs[errs.size() / 2];
        double p95 = errs.empty() ? 999 : errs[errs.size() * 95 / 100];
        const bool ok = !errs.empty() && p95 < tol;
        schlecht += !ok;
        printf("%-44s extrap T+0.5 median %.4f p95 %.4f px  %s\n", was, med, p95, ok ? "ok" : "BAD");
    };
    check_extrap("extrap pure yaw 2 deg", s, c, {0, 0, 0}, 2.0, 0.0, 0.0, 0.01);
    check_extrap("extrap pure turn 2 deg (Euler)", s, c, {0, 0, 0}, 2.0, 0.3, 0.0, 0.10);
    check_extrap("extrap drive 120 km/h", s, c, {0, 0, 1.1}, 0.0, 0.0, 0.0, 0.01);
    check_extrap("extrap drive and turn (Euler)", s, c, {0.05, 0, 0.8}, 1.5, 0.1, 0.2, 0.10);
    check_extrap("extrap bend with parallax (Euler)", a, c, {0.05, 0, 1.0}, 1.8, 0.0, 0.3, 0.12);

    printf("%d bad\n", schlecht);
    return schlecht != 0;
}
CPP
c++ -std=c++20 -O2 -Wall -Wno-unused-function -I"$here" -o "$work/test" "$work/test.cpp"
"$work/test" "$@"
