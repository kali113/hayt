// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// System Settings, Game Controllers: a stick can act as the D-pad there, for every game at once. Nobody can walk in the
// title then, and nothing says why. So a stick stays a stick here. Everything else that is set there counts. All Macs.
//
// Mostly the D-pad is still the D-pad as well, and macOS passes on the larger value of the two. The D-pad gives all or
// nothing and a stick everything in between, and the same thumb has both: what it has begun with counts until it lets go.
// Changed for Hayt from earlier GPL-3.0-or-later projects (see NOTICE).
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { STICK_OFF, STICK_STICK, STICK_DPAD };
enum { STICK_OWN_MOVES = 4 };                   // so many values of its own, and the stick is left as it comes
enum { STICK_BIT_UP = 6 };                      // up, down, left, right from here on in the buttons (read_pad)

typedef struct {
    int turned;                                 // the stick macOS has put on the D-pad: 0 none, 1 left, 2 right
    int thumb;                                  // STICK_*, for that one
    float own_x, own_y;                         // where that stick itself said last that it is
    int own_moves;                              // how often it has gone on from there as only a stick can
} StickTurn;

// v: up, down, left, right of what the stick and the D-pad share.
static int stick_thumb(int before, const float v[4])
{
    bool off = true, whole = true;
    for (int i = 0; i < 4; i++) {
        if (v[i] < 0.1f) continue;              // a stick at rest trembles
        off = false;
        if (v[i] < 1.0f) whole = false;
    }
    if (off) return STICK_OFF;
    if (!whole) return STICK_STICK;
    return before == STICK_OFF ? STICK_DPAD : before;   // from rest to the end in one go
}

// A D-pad on a stick gives 0, 1 or a corner of the circle, and never this.
static bool stick_between(float v)
{
    v = fabsf(v);
    return v > 0.1f && v < 0.99f && fabsf(v - 0.7071f) > 0.01f;
}

// turned: 1 the left stick is on the D-pad, 2 the right one. shared: what the D-pad's element says. own_dpad: the D-pad is
// still the D-pad as well. swapped: what that stick's element says where the D-pad has gone there, else NULL. taken: the
// other stick is on that stick's element, which says nothing about this one then. sticks, buttons: as read_pad has them.
// 1: macOS has just made that stick the D-pad. 2: it only says so, the stick is left as it comes from here on.
static int stick_stays(StickTurn *s, int turned, const float shared[4], bool own_dpad, const float *swapped, bool taken,
                       double sticks[4], uint64_t *buttons)
{
    int news = 0;
    double *x = &sticks[turned == 2 ? 2 : 0], *y = &sticks[turned == 2 ? 3 : 1];
    if (turned != s->turned) {
        *s = (StickTurn){ .turned = turned, .own_x = (float)*x, .own_y = (float)*y };
        news = turned != 0;
    }
    if (!turned) return 0;
    // The stick itself says nothing new then: it stands where it was last, or the D-pad is on it. If it goes on like a
    // stick, macOS says that of it and does not do it, and everything is where it belongs.
    if (s->own_moves < STICK_OWN_MOVES && !taken && (*x != s->own_x || *y != s->own_y)) {
        s->own_x = (float)*x; s->own_y = (float)*y;
        if ((stick_between((float)*x) || stick_between((float)*y)) && ++s->own_moves == STICK_OWN_MOVES) news = 2;
    }
    if (s->own_moves == STICK_OWN_MOVES) return news;

    float stick[4], dpad[4] = {0};
    memcpy(stick, shared, sizeof stick);
    if (own_dpad) {
        s->thumb = stick_thumb(s->thumb, stick);
        if (s->thumb == STICK_DPAD) {
            memcpy(dpad, stick, sizeof dpad);
            memset(stick, 0, sizeof stick);
        }
    } else if (swapped) {
        memcpy(dpad, swapped, sizeof dpad);     // the two have changed places
    }
    *buttons &= ~(15ull << STICK_BIT_UP);
    for (int i = 0; i < 4; i++)
        if (dpad[i] > 0.5f) *buttons |= 1ull << (STICK_BIT_UP + i);
    *x = fmaxf(-1, fminf(1, stick[3] - stick[2]));
    *y = fmaxf(-1, fminf(1, stick[0] - stick[1]));
    return news;
}
