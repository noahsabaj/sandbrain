// Shared by the scalar reference, CUDA and Metal. Concatenate for runtime MSL.
#ifndef SB_PORTABLE_H
#define SB_PORTABLE_H
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
#define SB_FN inline
#define SB_CONST constant
#define SB_PTR device
#define SB_REF thread
#define SB_SMALL __attribute__((always_inline))
#else
#ifndef __CUDACC_RTC__
#include <cmath>
#include <cstdint>
#endif
#ifdef __CUDACC__
#define SB_FN __device__ inline
#define SB_CONST static __device__ __constant__
#else
#define SB_FN inline
#define SB_CONST inline constexpr
#endif
#define SB_PTR
#define SB_REF
#define SB_SMALL
#endif

namespace sbx {
using U = unsigned;
SB_FN float lo(float a, float b){return a<b?a:b;}
SB_FN float hi(float a, float b){return a>b?a:b;}
SB_FN float bound(float x, float a, float b){return lo(b,hi(a,x));}
SB_FN float sat(float x){return bound(x,0.f,1.f);}
SB_FN float mag(float x){return x<0?-x:x;}
#ifdef __METAL_VERSION__
SB_FN float root(float v){return precise::sqrt(v);}
SB_FN float rnd(float v){return rint(v);}
SB_FN float fastExp(float x){return exp(x);}
SB_FN float fastTanh(float x){return tanh(x);}
SB_FN float fastLog(float x){return log(x);}
#else
SB_FN float root(float v){return sqrtf(v);}
SB_FN float rnd(float v){return nearbyintf(v);}
SB_FN float fastExp(float x){return expf(x);}
SB_FN float fastTanh(float x){return tanhf(x);}
SB_FN float fastLog(float x){return logf(x);}
#endif
SB_FN float sigmoid(float x){return 1.f/(1.f+fastExp(-x));}
SB_FN U mixBits(U x){
    x^=x>>16;
    x*=0x7feb352du;
    x^=x>>15;
    x*=0x846ca68bu;
    return x^(x>>16);
}
SB_FN float unit(U h){return float(h>>8)*0x1p-24f;}
SB_FN float uniform01(U key){return unit(mixBits(key));}
SB_FN float randPair(U first,U second){return uniform01(first*0x9e3779b9u+second);}
SB_FN U pickUniform(U word,U n){return U(unit(mixBits(word))*n);}
} // namespace sbx
#endif
