// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// The grid that lamps are sorted into is worked out by all cores of the GPU, not by two.
//
// To light a picture the title first notes which lamps reach which cell of a coarse grid, 40x23 cells at 720p. It draws what
// each lamp reaches into a pass without a target, and the pixel program writes the lamp into memory. An Apple GPU gives one
// tile to one core, and such a grid has two of them (32x32): however many cores there are, two do all of it.
//
// Here every drawing of such a pass goes to a layer of its own. There is no target, so a layer holds nothing and costs
// nothing, but each has tiles of its own, and so all cores take part. The title's programs stay as they are: the layer comes
// from the view mapping of vertex amplification with a count of 1. Metal follows it only in a pipeline that may amplify
// (maxVertexAmplificationCount 2). In another one everything stays on the first layer, as before.
//
// Where something is drawn, which cells it covers and what the program writes stay the same. Only which of two drawings
// writes first does not, and that was never given. The program file says which pipelines are meant (APART,
// crates/hayt-gpu/src/pipeline/metal.rs). Measured elsewhere, outside the game, with five draws for each lamp: 0.10 instead
// of 0.47 ms on Apple family 10 (M5 Pro), 0.15 instead of 0.64 on family 9 (A17 Pro), 0.23 instead of 0.92 on family 8 (M2),
// with the same cells to the last bit each time. Not run on family 7.
//
// HAYT_METAL_GRID_LAYERS=N: so many layers, at most 64, and the drawings take them in turn. 0: as before.
// Changed for Hayt from earlier GPL-3.0-or-later projects (see NOTICE).
#define APART (1ull << 37)                          // crates/hayt-metal-bridge/src/bridge.rs has the same
enum { LAMP_LAYERS_MOST = 64, LAMP_TILES = 32 };    // with more tiles than that all cores have work as it is

static int lamp_layers_set(void)
{
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("HAYT_METAL_GRID_LAYERS");
        const int asked = e ? atoi(e) : 0;
        n = asked < 2 ? 0 : asked > LAMP_LAYERS_MOST ? LAMP_LAYERS_MOST : asked;
    }
    return n;
}
// Whether the drawings of a pipeline may be sent to other layers.
static int lamp_layers_may(u64 kind) { return (kind & APART) && (kind & 0xffffffffull) == 1 && lamp_layers_set(); }
// How many layers a pass gets (its words: K_PASS), 0: it stays as it is.
static int lamp_layers_of(const u64 *o)
{
    for (int i = 0; i < 8; i++) if (o[5 * i]) return 0;
    if (o[40] || o[44] || o[50] > 1 || o[51] > 1 || !o[48] || !o[49]) return 0;
    return (o[48] + 31) / 32 * ((o[49] + 31) / 32) <= LAMP_TILES ? lamp_layers_set() : 0;
}
