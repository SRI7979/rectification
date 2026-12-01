#include <metal_stdlib>
using namespace metal;
constant uint lower8=1u<<23;
kernel void rans_encode8(device const uchar* nibs,device const ushort* freq,device const ushort* start,
                         device uchar* scratch,device int* lengths,device int* stride,
                         constant uint& d,constant uint& parameters,uint r[[thread_position_in_grid]]){
    uint end=(r+1)*(2*d+4),p=end,x=lower8;
    for(int c=int(d)-1;c>=0;--c){
        uint s=(nibs[r*(d/2)+uint(c)/2]>>(4*(c&1)))&15;
        uint f=freq[s],threshold=((lower8>>10)<<8)*f;
        while(x>=threshold){scratch[--p]=uchar(x);x>>=8;}
        x=((x/f)<<10)+(x%f)+start[s];
    }
    p-=4;for(uint j=0;j<4;j++)scratch[p+j]=uchar(x>>(8*j));
    lengths[r]=int(end-p);stride[r]=(20+parameters+lengths[r]+3)&~3;
}
kernel void rans_pack8(device const uchar* scratch,device const int* lengths,device const int* ends,
                       device const uchar* meta,device uchar* packet,constant uint& d,constant uint& parameters,
                       uint2 g[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){
    uint r=g.y,begin=r?uint(ends[r-1]):0,stop=uint(ends[r]);
    uint n=uint(lengths[r]),source=(r+1)*(2*d+4)-n;
    for(uint c=i;c<stop-begin;c+=128){
        uint head=16+parameters;
        packet[begin+c]=c<head?meta[r*head+c]:c<head+4?uchar(n>>(8*(c-head))):c<head+4+n?scratch[source+c-head-4]:0;
    }
}
kernel void rans_decode8(device const uchar* packet,device const int* ends,device const ushort* freq,device const ushort* start,
                         device const uchar* sym,device uchar* out,device int* valid,constant uint& d,constant uint& parameters,
                         uint r[[thread_position_in_grid]]){
    uint p=(r?uint(ends[r-1]):0)+16+parameters;uint n=0;for(uint j=0;j<4;j++)n|=uint(packet[p++])<<(8*j);
    uint last=p+n,x=0;for(uint j=0;j<4;j++)x|=uint(packet[p++])<<(8*j);
    uchar even=0;
    for(uint c=0;c<d;c++){
        uint m=x&1023,s=sym[m];x=uint(freq[s])*(x>>10)+m-start[s];
        while(x<lower8){if(p>=last){valid[r]=0;return;}x=(x<<8)|packet[p++];}
        if(c&1)out[r*(d/2)+c/2]=even|uchar(s<<4);else even=uchar(s);
    }
    valid[r]=int(p==last&&x==lower8);
}
