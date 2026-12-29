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
    U replayWindows,blockSeed;float replayClip;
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
    int period,ordinal;
    float oldLog;
    int useRatio;
};
// A uniform reservoir of contiguous, causally ordered segments. Outcomes
// are attached after the episode has ended, independently of collection.
enum {Periods=96};
struct Episode {
    int finished,ticks,rounds,finalScore;
    int result[Periods];
    int paired,probe,group,alternate;
    int sampled,actual,allowed;
    float cfRound,cfMatch;
    float weight;
    U key;
};
struct Segment {
    int start;
    History initial;
};
struct Telemetry {
    int shots,hits,stabs,cuts,swaps,rounds,won,lost,completed,victories,active;
    float dealt;
};
}
#endif
