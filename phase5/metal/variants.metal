// BF16/Q8-transmitted predictor parameters. Replicas use the same BF16 reconstruction.
template<bool Q> float param(device const uchar* codes,device const half* scales,uint i,uint original){
    if(Q)return bf(bfr(float(((device const char*)codes)[i])*float(scales[original/64])));
    return bf(((device const ushort*)codes)[i]);
}
template<bool Q> void column_dot(device const ushort* h,device const uchar* V,device const half* scales,device float* x,
        constant P& p,uint2 g,uint i){
    uint r=g.x*8+i/32,k=i%32,row=g.y;
    float v0=0,v1=0;
    for(;k<p.d;k+=64){
        v0+=bf(h[row*p.d+k])*param<Q>(V,scales,r*p.d+k,k*p.rank+r);
        v1+=bf(h[row*p.d+k+32])*param<Q>(V,scales,r*p.d+k+32,(k+32)*p.rank+r);
    }
    float v=simd_sum(v0+v1);if(i%32==0)x[row*p.rank+r]=v;
}
#define PROJ(N,Q) kernel void N(device const ushort* h [[buffer(0)]],device const uchar* V [[buffer(1)]],device const half* scales [[buffer(2)]],device float* x [[buffer(3)]],constant P& p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){column_dot<Q>(h,V,scales,x,p,g,i);}
PROJ(dot_bf,false) PROJ(dot_q,true)
template<bool Q> void mix_r(device const float* x,device const int* which,device const int* ids,device const ushort* gates,
        device const uchar* C,device const half* scales,device float* z,constant P& p,uint row,uint r){
    float out=0;
    for(uint s=0;s<8;s++){
        int e=ids[row*8+s];if(e<0)continue;float v=0;
        for(uint k=0;k<p.rank;k++){uint j=(e*p.rank+k)*p.rank+r;v+=x[which[row]*p.rank+k]*param<Q>(C,scales,j,j);}
        out+=v*bf(gates[row*8+s]);
    }
    z[row*p.rank+r]=out;
}
#define MIX(N,Q) kernel void N(device const float* x [[buffer(0)]],device const int* which [[buffer(1)]],device const int* ids [[buffer(2)]],device const ushort* gates [[buffer(3)]],device const uchar* C [[buffer(4)]],device const half* scales [[buffer(5)]],device float* z [[buffer(6)]],constant P& p [[buffer(7)]],uint row [[threadgroup_position_in_grid]],uint r [[thread_index_in_threadgroup]]){mix_r<Q>(x,which,ids,gates,C,scales,z,p,row,r);}
MIX(mix_bf,false) MIX(mix_q,true)
template<bool Q> void expand_r(device const float* z,device const int* ids,device const ushort* gates,device const uchar* U,device const half* us,
                device const uchar* bias,device const half* bs,device float* pred,constant P& p,uint2 g,uint i){
    uint row=g.y,c=g.x*64+i;float v=0,b=0;
    for(uint k=0;k<p.rank;k++){uint j=k*p.d+c;v+=z[row*p.rank+k]*param<Q>(U,us,j,j);}
    for(uint k=0;k<8;k++){int e=ids[row*8+k];if(e>=0){uint j=e*p.d+c;b+=bf(gates[row*8+k])*param<Q>(bias,bs,j,j);}}
    pred[row*p.d+c]=v+b;
}
#define EXP(N,Q) kernel void N(device const float* z [[buffer(0)]],device const int* ids [[buffer(1)]],device const ushort* gates [[buffer(2)]],device const uchar* U [[buffer(3)]],device const half* us [[buffer(4)]],device const uchar* bias [[buffer(5)]],device const half* bs [[buffer(6)]],device float* pred [[buffer(7)]],constant P& p [[buffer(8)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){expand_r<Q>(z,ids,gates,U,us,bias,bs,pred,p,g,i);}
EXP(expand_bf,false) EXP(expand_q,true)
kernel void energy_gate(device const ushort* y [[buffer(0)]],device const float* pred [[buffer(1)]],device int4* route [[buffer(2)]],constant P& p [[buffer(3)]],uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    float v=0;for(uint j=i;j<p.d;j+=128){float s=pred[row*p.d+j];v+=s*(2.f*bf(y[row*p.d+j])-s);}
    v=simd_sum(v);threadgroup float part[4];if(i%32==0)part[i/32]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i==0)route[row].w=(part[0]+part[1]+part[2]+part[3])>=0?0:4;
}
