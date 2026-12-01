// Materialized stages for profiling only. Each entry has its own memory round-trip.
kernel void subtract_p(device const ushort* y [[buffer(0)]],device const float* pred [[buffer(1)]],device float* u [[buffer(2)]],constant P& p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint j=g.y*p.d+g.x*64+i;u[j]=bf(y[j])-pred[j];
}
kernel void add_p(device const float* y [[buffer(0)]],device const float* pred [[buffer(1)]],device float* out [[buffer(2)]],constant P& p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint j=g.y*p.d+g.x*64+i;out[j]=y[j]+pred[j];
}
kernel void apply_history(device const float* u [[buffer(0)]],device const int4* route [[buffer(1)]],device const char* old [[buffer(2)]],device const half* sc [[buffer(3)]],device float* out [[buffer(4)]],constant P& p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint col=g.x*64+i,j=g.y*p.d+col,k=route[g.y].z*p.d+col;out[j]=u[j]+.75f*float(old[k])*float(sc[k/64]);
}
kernel void fit_codes(device const float* u [[buffer(0)]],device uchar* codes [[buffer(1)]],device half* slopes [[buffer(2)]],device half* offsets [[buffer(3)]],constant P& p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint j=g.y*p.d+g.x*64+i;float y=u[j],lo=simd_min(y),span=(simd_max(y)-lo)/3.f;
    float k=clamp(rint((y-lo)/max(span,1.e-20f)),0.f,3.f),km=simd_sum(k)/32.f,center=simd_sum(y)/32.f,d=k-km;
    float s=float(half(max(0.f,simd_sum((y-center)*d)/max(1.f,simd_sum(d*d)))));float b=float(half(center-s*km));
    codes[j]=uchar(clamp(rint((y-b)/max(s,1.e-20f)),0.f,3.f));if(!(i&31)){slopes[j/32]=half(s);offsets[j/32]=half(b);}
}
kernel void pack_only(device const uchar* codes [[buffer(0)]],device uchar* packed [[buffer(1)]],constant P& p [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint j=g.y*p.d+g.x*64+i;uint c=codes[j];uint v=c|(simd_shuffle_xor(c,1)<<2)|(simd_shuffle_xor(c,2)<<4)|(simd_shuffle_xor(c,3)<<6);
    if(!(i&3))packed[j/4]=uchar(v);
}
kernel void restore_local(device const uchar* codes [[buffer(0)]],device const half* slopes [[buffer(1)]],device const half* offsets [[buffer(2)]],device float* q [[buffer(3)]],constant P& p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint j=g.y*p.d+g.x*64+i;q[j]=float(codes[j])*float(slopes[j/32])+float(offsets[j/32]);
}
kernel void store_history(device const float* u [[buffer(0)]],device const float* q [[buffer(1)]],device const int4* route [[buffer(2)]],device char* history [[buffer(3)]],device half* sc [[buffer(4)]],constant P& p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint c=g.x*64+i,j=g.y*p.d+c,k=route[g.y].z*p.d+c;
    float v=.3f*float(history[k])*float(sc[k/64])+.7f*(u[j]-q[j]);
    float hi=simd_max(abs(v));threadgroup float a[2];if(!(i&31))a[i/32]=hi;threadgroup_barrier(mem_flags::mem_threadgroup);
    float s=float(half(max(a[0],a[1])/127.f));history[k]=char(clamp(rint(v/(s==0?1.f:s)),-127.f,127.f));
    if(i==0)sc[k/64]=half(s);
}
