// Row-major parameter layout for a shared convolutional encoder and a gated
// recurrent actor. All device, optimizer, file and inference paths share it.
#ifndef SB_LAYOUT_H
#define SB_LAYOUT_H
#if !defined(__METAL_VERSION__) && !defined(__CUDACC_RTC__)
#include "observation.h"
#endif
namespace sbx {
enum { Filters=4, AudioFilters=4, Visual=Tiles*Filters, Auditory=AudioWindows*AudioFilters,
       Words=PatchX*PatchY*4, Sensory=Visual+Auditory+Aux, Inputs=Sensory+Echo,
       Hidden=64, GateRows=2*Hidden, Joined=Inputs+Hidden, Readout=2*Hidden,
       BranchWidth=64, Write=2*BranchWidth, Heads=Write+32, ForecastIn=Hidden+Echo,
       OffsetPicture=0, OffsetSound=Words*Filters, OffsetInput=OffsetSound+AudioSpan*AudioFilters,
       OffsetAction=OffsetInput+Joined*GateRows, OffsetForecast=OffsetAction+Readout*Heads,
       OffsetBias=OffsetForecast+ForecastIn*Hidden, OffsetY=OffsetBias+GateRows,
       Parameters=OffsetY+Heads,
       Value=60, Mix=61, ActionCount=58 };
struct Weights { float data[Parameters]; };
struct History {float h[Hidden];};
struct Features {float x[Joined];};
struct Gates {float p[GateRows];};
struct Projection {float p[Readout];};
struct Scores {float y[Heads];};
enum Objective {MatchOnly=0,RoundOnly=1,Equal=2,Adaptive=3};
SB_FN float roundShare(int condition,float score){
    return condition==MatchOnly?0.f:condition==RoundOnly?1.f:condition==Equal?.5f:sigmoid(score);
}
SB_FN float combine(float a,float b,float w){return b+w*(a-b);}
SB_FN float feature(float raw){return fastTanh(raw);}
SB_FN float derive(float y){return 1.f-y*y;}
SB_FN float normalizePixel(U p,int c){return channel(p,c)-.25f;}
SB_FN float visualFilter(SB_PTR const U*pix,SB_PTR const float*weights,int k){
    float sum=0;
    for(int j=0;j<PatchX*PatchY;j++){
        U p=pix[j];
        for(int c=0;c<4;c++)sum+=normalizePixel(p,c)*weights[(j*4+c)*Filters+k];
    }
    return feature(sum);
}
SB_FN float audioFilter(SB_PTR const float*pcm,SB_PTR const float*weights,int k){
    float sum=0;
    for(int j=0;j<AudioSpan;j++)sum+=pcm[j]*weights[j*AudioFilters+k];
    return feature(sum);
}
SB_FN void gateUpdate(float a,float b,float prior,SB_REF float&gate,SB_REF float&candidate,SB_REF float&h){
    gate=sigmoid(a);candidate=feature(b);h=prior+gate*(candidate-prior);
}
SB_FN void gateGrad(float gate,float candidate,float prior,float total,float direct,
                    SB_REF float&dz,SB_REF float&dv,SB_REF float&carry){
    dz=total*(candidate-prior)*gate*(1.f-gate);
    dv=(total*gate+direct)*derive(candidate);
    carry=total*(1.f-gate);
}
// Each command group has its own stochastic write gate, computed on every
// tick. Marginalize the retain/resample choice in the policy gradient.
// In a fork, the alternate command uses the same observation and write gate.
struct Credit {float roundAdv,matchAdv;};
struct Comparison {int other;float roundDiff,matchDiff;};
SB_FN float posterior(float p,float g,bool same){
    return same?g*p/hi(1.e-20f,1.f-g+g*p):1.f;
}
SB_FN float maxLogit(SB_PTR const float*y,int start,int count,float m){
    float high=-1.e30f;
    for(int i=start;i<start+count;i++)high=hi(high,combine(y[i],y[i+BranchWidth],m));
    return high;
}
SB_FN float logCommand(SB_PTR const float*y,int start,int count,int g,int chosen,int old,float m){
    float high=maxLogit(y,start,count,m),total=0;
    for(int i=start;i<start+count;i++)total+=fastExp(combine(y[i],y[i+BranchWidth],m)-high);
    int j=start+chosen;
    float p=fastExp(combine(y[j],y[j+BranchWidth],m)-high)/total;
    float open=old<0?1.f:sigmoid(y[Write+g]);
    return fastLog(hi(1e-20f,p*open+(chosen==old?1.f-open:0.f)));
}
SB_FN float groupLoss(SB_PTR const float*y,SB_PTR float*ds,int start,int count,int group,int chosen,
                       int old,float m,Credit a,Comparison cf){
    float high=maxLogit(y,start,count,m);
    float total=0;
    for(int i=start;i<start+count;i++){
        float value=fastExp(combine(y[i],y[i+BranchWidth],m)-high);
        ds[i]=value;total+=value;
    }
    float g=old<0?1.f:sigmoid(y[Write+group]);
    float factual=posterior(ds[start+chosen]/total,g,old==chosen);
    float alternate=cf.other<0?0:posterior(ds[start+cf.other]/total,g,old==cf.other);
    float gate=0;
    for(int i=start;i<start+count;i++){
        float p=ds[i]/total;
        float d=factual*(p-float(i==start+chosen)),e=alternate*(p-float(i==start+cf.other))-d;
        ds[i]=m*(d*a.roundAdv+e*cf.roundDiff);
        ds[i+BranchWidth]=(1.f-m)*(d*a.matchAdv+e*cf.matchDiff);
        gate+=(d*a.matchAdv+e*cf.matchDiff)*(y[i]-y[i+BranchWidth]);
    }
    ds[Write+group]=(g-factual)*combine(a.roundAdv,a.matchAdv,m)
                      +(factual-alternate)*combine(cf.roundDiff,cf.matchDiff,m);
    return gate;
}
SB_FN int propose(SB_PTR const float*y,int start,int n,float m,float draw){
    float high=maxLogit(y,start,n,m);
    float total=0;
    for(int i=start;i<start+n;i++)total+=fastExp(combine(y[i],y[i+BranchWidth],m)-high);
    float residual=draw*total;
    for(int i=start;i<start+n-1;i++){
        residual-=fastExp(combine(y[i],y[i+BranchWidth],m)-high);
        if(residual<0)return i-start;
    }
    return n-1;
}
SB_FN int selectCode(SB_PTR const float*y,int first,int n,int group,int old,float m,U key){
    if(old>=0&&randPair(key,99+group)>=sigmoid(y[Write+group]))return old;
    return propose(y,first,n,m,randPair(key,group));
}
}
#endif
