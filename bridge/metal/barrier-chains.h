// Transitive barrier-wait tracking inside an open Metal 4 compute encoder.
//
// In D3D12, barriers on one resource compose transitively:
//   dispatch -> render (read), then render (read) -> dispatch
// requires the second dispatch to wait for the first. Inside an open compute
// encoder, the render stage has no GPU work to wait on, so without tracking the
// intermediate read-to-read transition, the two dispatches may overlap.
//
// Bit 10 (SCOPE_CHAINED) marks read-to-read tracking records emitted by
// list/metal.rs so they never collide with bit 9 (ResourceAlias visibility).
// A chained record is about read-only stages: it never needs a GPU barrier of
// its own. barrier_chains() only updates the transitive state and returns the
// stages a *following* barrier has to wait for (bits 0..3, plus bit 8 for
// device visibility when it added any). The caller decides what to emit: for a
// chained record, `add == 0` means nothing to wait for and no barrier is
// inserted; for a barrier record, the returned flags are the effective ones.
// Plain C so tools/tests/barrier-chains.sh tests it without a Metal device.

static u64 barrier_chains_seq;
static u64 barrier_chains_from[4][4];

static void barrier_chains_reset(void)
{
    memset(barrier_chains_from, 0, sizeof(barrier_chains_from));
}

// Records the transition described by `flags` and returns the stages it has to
// wait for: the stages of `flags` plus any earlier stages whose writes this
// transition makes visible to them (bits 0..3), and bit 8 when any were added.
// A chained record (bit 10) returns only the stages added by the transitive
// chain as the before stages (bits 0..3), its own after stages (bits 4..7) and
// bit 8 when any were added, or 0 when nothing was added: its read-only
// `before` stages never need a barrier of their own.
static u64 barrier_chains(u64 flags)
{
    const u64 seq = ++barrier_chains_seq;
    const int chained = (flags >> 10) & 1;
    u64 upto[4] = { 0 };
    u64 add = 0;
    for (int b = 0; b < 4; b++) {
        if (!(flags >> b & 1)) continue;
        for (int x = 0; x < 4; x++) {
            if (barrier_chains_from[b][x] > upto[x]) upto[x] = barrier_chains_from[b][x];
        }
    }
    if (!chained) {
        for (int x = 0; x < 4; x++) {
            if (flags >> x & 1) upto[x] = seq;
        }
    }
    for (int s = 0; s < 4; s++) {
        if (!(flags >> (4 + s) & 1)) continue;
        for (int x = 0; x < 4; x++) {
            if (upto[x] <= barrier_chains_from[s][x]) continue;
            barrier_chains_from[s][x] = upto[x];
            if (x < 3 && s < 3 && !(flags >> x & 1)) add |= 1ull << x;
        }
    }
    if (chained) return add ? (add | (flags & 0xf0ull) | (1ull << 8)) : 0;
    if (!add) return flags;
    return flags | add | (1ull << 8);
}
