// The bridge's side of crates/hayt-gpu/src/switch_in_play.rs (measuring only, always on in this branch): which of our
// ways the frames go now and which go as upstream's main has them, changed while the title runs.
//
// A submission takes the bits once, at its start, so it is encoded one way from end to end. Every flip leaves the order
// of the work and what waits for what as main has it. The Metal 4 command path only; on Metal 3 nothing flips.
#pragma once
#include <stdatomic.h>
#include <stdint.h>

// crates/hayt-gpu/src/switch_in_play.rs has the same.
enum {
    SIP_SERIAL = 1,     // no barrier of the bridge's own at a change of compute pipeline (HAYT_METAL_SERIAL_COMPUTE=0)
    SIP_REFIT = 2,      // Rust only
    SIP_LANE = 4,       // ray structures are built where the list has them (HAYT_MTL4_RT_LANE=0)
    SIP_HAND = 8,       // the title is not held at its look at the controller (and in Rust: no lists sent early)
    SIP_GRID = 16,      // the lamps' grid on one layer (HAYT_METAL_GRID_LAYERS=0)
};
static _Atomic uint32_t sip_wanted;
static uint32_t sip_now;                        // the submission's at hand; submit_lock
static _Atomic int sip_percent = -1;            // for the frame counter: how much of the test is done, -1: nothing said
