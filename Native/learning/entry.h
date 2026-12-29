#ifdef __METAL_VERSION__
#define SB_ENTRY(N) kernel void N
#define SB_IN(T,N,I) device T* N [[buffer(I)]]
#define SB_SCALAR(N,I) constant unsigned& N [[buffer(I)]]
#define SB_BEGIN ,unsigned gid [[thread_position_in_grid]],unsigned lid [[thread_index_in_threadgroup]],unsigned bid [[threadgroup_position_in_grid]]) {
#define SB_SHARED threadgroup
#define SB_SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define SB_ENTRY(N) extern "C" __global__ void N
#define SB_IN(T,N,I) T* N
#define SB_SCALAR(N,I) unsigned N
#define SB_BEGIN ) { unsigned lid=threadIdx.x,bid=blockIdx.x,gid=bid*blockDim.x+lid;
#define SB_SHARED __shared__
#define SB_SYNC __syncthreads()
#endif
