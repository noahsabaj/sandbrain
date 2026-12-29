// The sole data shared with the player. No opponent slots, world coordinates,
// names, sound events, wall distances or labels from auxiliary networks.
#ifndef SB_OBSERVATION_H
#define SB_OBSERVATION_H
#if !defined(__METAL_VERSION__) && !defined(__CUDACC_RTC__)
#include "portable.h"
#endif
namespace sbx {
enum { Width=32, Height=18, Pixels=Width*Height, Samples=64, Aux=32, Echo=64,
       PatchX=4,PatchY=3, TilesX=Width/PatchX,TilesY=Height/PatchY,Tiles=TilesX*TilesY,
       AudioWindows=8, AudioSpan=Samples*2/AudioWindows };
struct Frame {U pix[Pixels]; float pcm[Samples*2],hud[Aux],last[Echo];};
SB_FN int cell(int x,int y){
    return ((y/PatchY)*TilesX+x/PatchX)*(PatchX*PatchY)+(y%PatchY)*PatchX+x%PatchX;
}
SB_FN U byteOf(float x){return U(sat(x)*255.f+.5f);}
SB_FN U color(float r,float g,float b,float a){return byteOf(r)|(byteOf(g)<<8)|(byteOf(b)<<16)|(byteOf(a)<<24);}
SB_FN float channel(U v,int j){return float((v>>(j*8))&255u)*(1.f/255.f);}
}
#endif
