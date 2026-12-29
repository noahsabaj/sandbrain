#ifndef SB_DEVICE_TYPES_H
#define SB_DEVICE_TYPES_H
#if !defined(__METAL_VERSION__) && !defined(__CUDACC_RTC__)
#include "layout.h"
#endif
namespace sbx {
enum {MaxGroups=16, Chunk=256};
// Masks are recorded for the training objective only. No simulator data
// (including these flags) appears in the observation embedding.
struct Settings{
    U n,players,steps,seed; // worlds, players per world, unroll, key
    U groups,starts[MaxGroups+1];
    int view,objective;
    float valueScale,forecastScale,branchScale,lr;
    U fields,worldOffset,phase,update;
    int test;float decay;
};
struct Playback{
    History mem;
    unsigned char last[MaxGroups];
    int valid;
};
struct Sample {
    unsigned char code[MaxGroups],prior[MaxGroups]; // prior=255 for a fresh draw
    U enabled;
    int active,roundEnd,terminal,roundScore,episodeScore,forget;
    int probeGroup,alternative;
    float dRound,dMatch,roundTarget,matchTarget,factor;
    float sensoryError,staleError;
};
struct Telemetry {
    int shots,hits,stabs,cuts,swaps,rounds,won,lost,completed,victories,active;
    float dealt;
};
}
#endif
