#include <metal_stdlib>
using namespace metal;

// The normalized signed magnitudes throughout fit INT32. No abs(INT_MIN) is reachable.
inline int ilog(uint x) { return x ? 31-int(clz(x)) : 0; }
inline int byte_shift(uint m) {
    if (!m) return 0;
    int shift=ilog(m)-6;
    return shift+int((ulong(m)<<max(-shift,0))>(ulong(127)<<max(shift,0)));
}
inline int rshift(int x, int s) {
    if (!x || s>=32) return 0;
    uint m=uint(abs(x)), v;
    if (s<=0) v=m<<min(-s,31);
    else {
        uint midpoint=1u<<(s-1), q=m>>s;
        uint rem=m & ((midpoint<<1u)-1u);
        v=q+uint(rem>midpoint || (rem==midpoint && (q&1u)));
    }
    return x<0 ? -int(v) : int(v);
}
inline int exponent(ushort x) {return max(int((x>>7)&255u),1)-134;}
inline int sig(ushort x) {
    int m=int(x&127u)+(((x>>7)&255u)?128:0);
    return (x&0x8000u)?-m:m;
}
inline uint floatbits(int x,int unit) {
    if (!x) return 0;
    uint a=uint(abs(x)); int top=ilog(a),e=top+unit;
    uint body;
    if (e>127) body=0x7f800000u;
    else if (e< -126) body=uint(rshift(int(a),-149-unit));
    else body=(uint(e+127)<<23) | ((a<<(23-top))&0x7fffffu);
    return body | (x<0 ? 0x80000000u : 0u);
}

// Eight SIMD groups cooperate on each projected token. The input is quantized on the GPU.
kernel void project7(device const ushort* h, device const char* V,
                     device char* lat, device int* units,
                     constant int* info, constant int& reverse,
                     uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],uint group [[simdgroup_index_in_threadgroup]]) {
    int d=info[0];
    threadgroup uint maxima[8];
    threadgroup char qx[2048];
    threadgroup int sums[256];
    uint m=0;
    for (int j=tid;j<d;j+=256) m=max(m,uint(h[row*d+j]&0x7fffu));
    m=simd_max(m);
    if (lane==0) maxima[group]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(lane<8?maxima[lane]:0u);
    int xe=m?exponent(ushort(m))+byte_shift(uint(sig(ushort(m)))):0;
    for (int j=tid;j<d;j+=256) {
        ushort v=h[row*d+j];qx[j]=char(rshift(sig(v),xe-exponent(v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int acc=0;
    for (int j=group;j<d;j+=8) {
        int idx=reverse ? d-1-j : j;
        acc+=int(qx[idx])*int(V[idx*32+lane]);
    }
    sums[tid]=acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group==0) {
        acc=0;
        for (int i=0;i<8;i++) acc+=sums[(reverse?7-i:i)*32+lane];
        uint peak=simd_max(uint(abs(acc)));int sh=byte_shift(peak);
        lat[row*32+lane]=char(rshift(acc,sh));
        if (lane==0) units[row]=peak ? xe+info[2]+sh : 0;
    }
}

// One SIMD group computes each expert's gated integer dot, exact until the group finishes.
kernel void mix7(device const char* lat,device const int* units,
                 device const int* rows,device const uchar* ids,device const ushort* gates,
                 device const char* C,device char* mix,device int* mixunit,
                 constant int* info,constant int& reverse,
                 uint msg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]],uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sums[256];
    int r=rows[msg],slot=reverse?7-int(group):int(group);
    int g=0;int acc=0;
    if (slot<info[1]) {
        ushort gate=gates[msg*info[1]+slot];g=rshift(sig(gate),-9-exponent(gate));
        if (g) {
            int e=ids[msg*info[1]+slot];
            for(int j=0;j<32;j++) {
                int idx=reverse?31-j:j;
                acc+=int(lat[r*32+idx])*int(C[e*1024+idx*32+lane]);
            }
        }
    }
    sums[tid]=acc*g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group==0) {
        acc=0;
        for(int j=0;j<8;j++) acc+=sums[j*32+lane];
        uint peak=simd_max(uint(abs(acc)));int sh=byte_shift(peak);
        mix[msg*32+lane]=char(rshift(acc,sh));
        if (lane==0) mixunit[msg]=peak?units[r]+info[3]-9+sh:0;
    }
}

kernel void expand7(device const char* mix,device const int* mixunit,
                    device const uchar* ids,device const ushort* gates,
                    device const char* U,device const char* bias,
                    device const int* ue,device const int* be,
                    device uint* out,constant int* info,constant int& reverse,
                    uint2 where [[thread_position_in_grid]]) {
    int j=where.x,i=where.y,d=info[0],k=info[1],dot=0,base=0;
    for (int t=0;t<32;t++) {
        int a=reverse?31-t:t;dot+=int(mix[i*32+a])*int(U[a*d+j]);
    }
    for(int t=0;t<k;t++) {
        int s=reverse?k-1-t:t;ushort gate=gates[i*k+s];int g=rshift(sig(gate),-9-exponent(gate));
        if (g) base+=int(bias[int(ids[i*k+s])*d+j])*g;
    }
    int du=mixunit[i]+ue[j],bu=be[j]-9,unit=max(du,bu);
    out[i*d+j]=floatbits(rshift(dot,unit-du)+rshift(base,unit-bu),unit);
}
