// Appended to the frozen codec.metal in the same strict-FP Metal library.
// The output projection is evaluated in each channel's registers and consumed immediately.
inline float fused_prediction(device const float* z,device const int* ids,device const ushort* gates,
                              device const ushort* U,device const ushort* bias,uint j,uint c,uint d) {
    float out=0.f,base=0.f;
    for(uint k=0;k<32;k++)out+=z[j*32+k]*bf(U[k*d+c]);
    for(uint s=0;s<8;s++){int e=ids[j*8+s];if(e>=0)base+=bf(gates[j*8+s])*bf(bias[e*d+c]);}
    return base+out;
}

template<bool History, bool Debug>
void fused_fit(device const ushort* y,device const int4* route,device uchar* wire,
               device char* mem,device half* scales,device const float* z,device const int* ids,
               device const ushort* gates,device const ushort* U,device const ushort* bias,
               device float* diagnostic,constant P& p,uint2 group,uint i,threadgroup float* peaks) {
    uint j=group.y,c=group.x*64+i,lane=i&31;int4 r=route[j];
    device uchar* row=wire+j*p.stride;
    if(c==0){
        *((device uint*)row)=uint(r.x);*((device ushort*)(row+4))=ushort(r.y);
        *((device ushort*)(row+6))=ushort(uint(r.x)%p.ranks);
        row[8]=uchar(p.layer);row[9]=2;row[10]=5;row[11]=2;
        *((device ushort*)(row+12))=ushort(p.d);*((device ushort*)(row+14))=0;
    }
    float pred=fused_prediction(z,ids,gates,U,bias,j,c,p.d);
    float u=bf(y[j*p.d+c])-pred;
    float old=0;
    if(History){
        old=float(mem[uint(r.z)*p.d+c])*float(scales[uint(r.z)*(p.d/64)+c/64]);
        u+=.75f*old;
    }
    float lo=simd_min(u),span=(simd_max(u)-lo)/3.f;
    float k=clamp(rint((u-lo)/max(span,1.e-20f)),0.f,3.f);
    float km=simd_sum(k)/32.f,center=simd_sum(u)/32.f,delta=k-km;
    float scale=float(half(max(0.f,simd_sum((u-center)*delta)/max(1.f,simd_sum(delta*delta)))));
    float offset=float(half(center-scale*km));
    uint code=uint(clamp(rint((u-offset)/max(scale,1.e-20f)),0.f,3.f));
    float reconstructed=float(code)*scale+offset;
    if(lane==0){
        hwrite(row+16+p.d/4+2*(c/32),scale);
        hwrite(row+16+p.d/4+2*(p.d/32+c/32),offset);
    }
    uint packed=code|(simd_shuffle_xor(code,1)<<2)|(simd_shuffle_xor(code,2)<<4)|(simd_shuffle_xor(code,3)<<6);
    if(!(i&3))row[16+c/4]=uchar(packed);
    if(History){
        float beta=3.f*.1f;
        float value=beta*old+(1.f-beta)*(u-reconstructed);
        float peak=simd_max(abs(value));if(lane==0)peaks[i/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float state_scale=float(half(max(peaks[0],peaks[1])/127.f));
        mem[uint(r.z)*p.d+c]=char(clamp(rint(value/(state_scale==0?1.f:state_scale)),-127.f,127.f));
        if(i==0)scales[uint(r.z)*(p.d/64)+c/64]=half(state_scale);
    }
    if(Debug){
        diagnostic[j*p.d+c]=pred;
        diagnostic[(p.n+j)*p.d+c]=reconstructed;
    }
}

template<bool Debug>
void fused_merge(device const uchar* wire,device const int* incoming,device const int* planned,
                 device const ushort* local,device ushort* output,device const float* z,
                 device const int* ids,device const ushort* gates,device const ushort* U,
                 device const ushort* bias,device float* diagnostic,constant P& p,uint2 group,uint i){
    uint c=group.x*64+i,t=group.y;
    float total=0.f;
    for(uint s=0;s<p.ranks;s++){
        int j=incoming[t*p.ranks+s];
        if(j==-1)continue;
        if(j==-2){total+=bf(local[t*p.d+c]);continue;}
        uint plan=uint(planned[t*p.ranks+s]);
        device const uchar* row=wire+uint(j)*p.stride;
        float pred=fused_prediction(z,ids,gates,U,bias,plan,c,p.d);
        uint code=(row[16+c/4]>>(2*(c%4)))&3u;
        float scale=hread(row+16+p.d/4+2*(c/32));
        float q=float(code)*scale+hread(row+16+p.d/4+2*(p.d/32+c/32));
        float restored=q+pred;total+=restored;
        if(Debug){
            diagnostic[plan*p.d+c]=pred;
            diagnostic[(p.n+plan)*p.d+c]=restored;
        }
    }
    output[t*p.d+c]=bfr(total);
}

#define FUSED_ENC(NAME,HISTORY,DEBUG) kernel void NAME(device const ushort* y [[buffer(0)]],device const int4* route [[buffer(1)]],device uchar* wire [[buffer(2)]],device char* mem [[buffer(3)]],device half* scales [[buffer(4)]],device const float* z [[buffer(5)]],device const int* ids [[buffer(6)]],device const ushort* gates [[buffer(7)]],device const ushort* U [[buffer(8)]],device const ushort* bias [[buffer(9)]],device float* diagnostic [[buffer(10)]],constant P& p [[buffer(11)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){threadgroup float peaks[2];fused_fit<HISTORY,DEBUG>(y,route,wire,mem,scales,z,ids,gates,U,bias,diagnostic,p,g,i,peaks);}
#define FUSED_DEC(NAME,DEBUG) kernel void NAME(device const uchar* wire [[buffer(0)]],device const int* incoming [[buffer(1)]],device const int* planned [[buffer(2)]],device const ushort* local [[buffer(3)]],device ushort* output [[buffer(4)]],device const float* z [[buffer(5)]],device const int* ids [[buffer(6)]],device const ushort* gates [[buffer(7)]],device const ushort* U [[buffer(8)]],device const ushort* bias [[buffer(9)]],device float* diagnostic [[buffer(10)]],constant P& p [[buffer(11)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){fused_merge<DEBUG>(wire,incoming,planned,local,output,z,ids,gates,U,bias,diagnostic,p,g,i);}
FUSED_ENC(fused_pack_plain,false,false)
FUSED_ENC(fused_pack_single,true,false)
FUSED_ENC(fused_inspect_plain,false,true)
FUSED_ENC(fused_inspect_single,true,true)
FUSED_DEC(fused_combine,false)
FUSED_DEC(fused_inspect_combine,true)
