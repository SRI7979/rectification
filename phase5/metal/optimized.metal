#include <metal_simdgroup_matrix>
// Four simdgroups compute eight rows by thirty-two outputs.
// Shared tiles convert physical BF16 parameters to FP32 before multiply-accumulate.
template<bool Proj> void tiled(device const ushort* h,device const float* z,device const ushort* W,
        device const int* ids,device const ushort* gates,device const ushort* bias,
        device float* out,constant P& p,uint2 g,uint i,
        threadgroup float* A,threadgroup float* B,threadgroup float* O){
    uint nr=Proj?p.t:p.n,K=Proj?p.d:32,cols=Proj?32:p.d;
    uint row0=g.y*8,col0=g.x*32,warp=i/32;
    simdgroup_float8x8 acc(0.f),left,right;
    for(uint k=0;k<K;k+=16){
        uint rr=i/16,kk=i%16;
        A[i]=row0+rr<nr?(Proj?bf(h[(row0+rr)*K+k+kk]):z[(row0+rr)*K+k+kk]):0;
        for(uint idx=i;idx<512;idx+=128)B[idx]=bf(W[(k+idx/32)*cols+col0+idx%32]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;j+=8){
            simdgroup_load(left,A+j,16);simdgroup_load(right,B+j*32+warp*8,32);
            simdgroup_multiply_accumulate(acc,left,right,acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc,O+warp*8,32);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint idx=i;idx<256;idx+=128){
        uint row=row0+idx/32,c=col0+idx%32;
        if(row>=nr)continue;
        float base=0;
        if(!Proj)for(uint s=0;s<8;s++){int e=ids[row*8+s];if(e>=0)base+=bf(gates[row*8+s])*bf(bias[e*p.d+c]);}
        out[row*cols+c]=O[idx]+base;
    }
}
kernel void tile_project(device const ushort* h [[buffer(0)]],device const ushort* V [[buffer(1)]],
                    device float* x [[buffer(2)]],constant P& p [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    threadgroup float A[128],B[512],O[256];
    tiled<true>(h,nullptr,V,nullptr,nullptr,nullptr,x,p,g,i,A,B,O);
}
kernel void tile_expand(device const float* z [[buffer(0)]],device const int* ids [[buffer(1)]],
                    device const ushort* gates [[buffer(2)]],device const ushort* U [[buffer(3)]],
                    device const ushort* bias [[buffer(4)]],device float* pred [[buffer(5)]],
                    constant P& p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    threadgroup float A[128],B[512],O[256];
    tiled<false>(nullptr,z,U,ids,gates,bias,pred,p,g,i,A,B,O);
}
