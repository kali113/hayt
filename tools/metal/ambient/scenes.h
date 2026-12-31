// Made-up pictures for the estimated light's far/near gather: what a point of the picture sees, its distance and light.
// tools/tests/ambient-far.sh (arithmetic, any host) and tools/metal/ambient/run.sh far (a real GPU) use the same ones.
#ifndef HAYT_AMBIENT_SCENES_H
#define HAYT_AMBIENT_SCENES_H
#include <math.h>
#include <string.h>

enum { FAR_SCENES = 5, FAR_CELLS = 64 * 36, FAR_BLOCKS = 144, FAR_CELLS_LENGTH = (2 * FAR_CELLS + 2 + 5 * FAR_BLOCKS) * 16 };
static const char *const far_scene_names[FAR_SCENES] = { "street by day", "street with lamps", "room", "flat wall", "noise" };
static const float FAR_TAN_Y = 0.45f, FAR_ASPECT = 16.0f / 9.0f;

static float far_noise(float x, float y, float n)
{
    float v = sinf(x * 91.7f * n + y * 47.3f) * 43758.5f;
    return v - floorf(v);
}
static void far_put(float *z, float *light, float at, int inside, float r, float g, float b)
{
    if (!inside || !(at > 0.05f) || at >= *z) return;
    *z = at; light[0] = r; light[1] = g; light[2] = b;
}
// x to the right and y up, -1 to 1.
static float far_scene(int scene, float x, float y, float *light)
{
    float rx = x * FAR_TAN_Y * FAR_ASPECT, ry = y * FAR_TAN_Y, z = 1000.0f, n = far_noise(x, y, 1), m = far_noise(x, y, 2);
    float sky = scene == 1 ? 0.02f : 2.0f;
    light[0] = sky * (0.5f + 0.2f * n); light[1] = sky * (0.6f + 0.2f * m); light[2] = sky;
    if (scene <= 1) {
        float dim = scene ? 0.05f : 1.0f, road = dim * (0.15f + 0.1f * n);
        far_put(&z, light, -1.4f / ry, ry < 0, road, road, road);
        for (int i = 0; i < 9; i++) {
            float at = 6.0f + 9.0f * i, side = i % 2 ? -1.0f : 1.0f;
            far_put(&z, light, at, side * rx * at > 3 + 0.5f * i && ry * at < 4 + 3 * i && ry * at > -1.4f,
                    dim * (0.3f + 0.3f * m), dim * 0.3f * n, dim * 0.25f);
        }
        for (int i = 0; scene && i < 12; i++) {
            float at = 4.9f + 6.0f * i, lamp = i % 2 ? -2.4f : 2.4f;
            far_put(&z, light, at, fabsf(rx * at - lamp) < 0.25f && fabsf(ry * at - 2) < 0.2f, 60, 40, 15);
        }
    } else if (scene == 2) {
        float up = 1.4f / fabsf(ry), side = 2.5f / fabsf(rx), lamp = 1.35f / fabsf(ry);
        far_put(&z, light, up, 1, 0.3f + 0.1f * n, 0.3f, 0.3f);
        far_put(&z, light, side, 1, x < 0 ? 0.85f : 0.05f, 0.1f, x > 0 ? 0.85f : 0.05f);
        far_put(&z, light, 7, 1, 0.4f, 0.4f, 0.4f);
        far_put(&z, light, lamp, ry > 0 && fabsf(rx * lamp) < 0.3f && fmodf(lamp, 2) < 0.3f, 30, 30, 28);
    } else if (scene == 3) {
        z = 3.0f; light[0] = 0.2f + n; light[1] = 0.2f + m; light[2] = 0.4f;
    } else {
        // The worst for it: every block holds cells from 1 to 51 m, so nearly all count as near.
        z = 1.0f + 50.0f * n;
        for (int c = 0; c < 3; c++) light[c] = 40.0f * powf(far_noise(x, y, 2.0f + c), 6);
    }
    return z;
}

// How far `got` is from `want` (160x90 points of three float4: direction, then light, of a colour), as parts of the
// light's luminance at the point: the light and the direction, mean and most.
struct far_error { double light, light_most, turn, turn_most; };
static struct far_error far_compare(const float *want, const float *got)
{
    static const double part[3] = { 0.2126, 0.7152, 0.0722 };
    struct far_error e = { 0, 0, 0, 0 };
    for (int i = 0; i < 160 * 90; i++, want += 12, got += 12) {
        double whole = 1e-6, light = 0, turn = 0;
        for (int c = 0; c < 3; c++) {
            whole += part[c] * want[4 * c + 3];
            light += part[c] * fabs((double)got[4 * c + 3] - want[4 * c + 3]);
            double d2 = 0;
            for (int a = 0; a < 3; a++) d2 += pow((double)got[4 * c + a] - want[4 * c + a], 2);
            turn += part[c] * sqrt(d2);
        }
        light /= whole; turn /= whole;
        // Written this way round so that a NaN counts as the most.
        if (!(light <= e.light_most)) e.light_most = isfinite(light) ? light : 1e9;
        if (!(turn <= e.turn_most)) e.turn_most = isfinite(turn) ? turn : 1e9;
        e.light += light / (160 * 90); e.turn += turn / (160 * 90);
    }
    return e;
}
// 0.5% on average and 2% at most: a step of the final image's 9-bit light is up to 0.4% of it.
static int far_good(struct far_error e)
{
    return e.light <= 0.005 && e.turn <= 0.005 && e.light_most <= 0.02 && e.turn_most <= 0.02;
}
#endif
