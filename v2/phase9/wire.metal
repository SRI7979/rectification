#include <metal_stdlib>
using namespace metal;
kernel void encode9(device const uchar* raw,device const ushort* freq,device const ushort* cum,
 device uchar* scratch,device int* lengths,device int* pitches,constant uint& w,constant uint& side,
 constant uint& group,uint r[[thread_position_in_grid]]){
 uint stride=2*w+32,tail=(r+1)*stride,p=tail,x[4]={8388608,8388608,8388608,8388608};
 for(int i=int(w)-1;i>=0;i--){
  uint idx=256*(uint(i)/group)+raw[r*(side+w+w/64)+side+i],f=freq[idx],s=x[i%4];
  while(s>=524288u*f){scratch[--p]=uchar(s);s>>=8;}
  x[i%4]=((s/f)<<12)+(s%f)+cum[idx];
 }
 p-=16;for(uint k=0;k<16;k++) scratch[p+k]=uchar(x[k/4]>>(8*(k%4)));
 lengths[r]=int(tail-p);pitches[r]=int((side+4+tail-p+w/64+127)&~127u);
}
kernel void pack9(device const uchar* raw,device const uchar* scratch,device const int* len,
 device const int* ends,device uchar* packet,constant uint& w,constant uint& side,
 uint2 g[[threadgroup_position_in_grid]],uint t[[thread_index_in_threadgroup]]){
 uint r=g.y,start=r?ends[r-1]:0,n=len[r],stop=ends[r],stride=side+w+w/64;
 for(uint i=t;i<stop-start;i+=128){
  uchar v=0;
  if(i<side)v=raw[r*stride+i];
  else if(i<side+4)v=uchar(n>>(8*(i-side)));
  else if(i<side+4+n)v=scratch[(r+1)*(2*w+32)-n+i-side-4];
  else if(i<side+4+n+w/64)v=raw[r*stride+w+i-4-n];
  packet[start+i]=v;
 }
}
kernel void offsets9(device const uchar* packet,device int* starts,constant uint& n,constant uint& w,
 constant uint& side,uint t[[thread_position_in_grid]]){
 uint p=0;for(uint r=0;r<n;r++){
 starts[r]=int(p);uint size=0;for(uint j=0;j<4;j++)size|=uint(packet[p+side+j])<<(8*j);
 p+=(side+4+size+w/64+127)&~127u;
 }
}
kernel void decode9(device const uchar* packet,device const int* starts,device const ushort* freq,
 device const ushort* cum,device const uchar* lut,device uchar* raw,constant uint& w,constant uint& side,
 constant uint& group,uint r[[thread_position_in_grid]]){
 uint base=starts[r],p=base+side+4,x[4]={0,0,0,0},stride=side+w+w/64;
 for(uint j=0;j<side;j++)raw[r*stride+j]=packet[base+j];
 for(uint j=0;j<16;j++)x[j/4]|=uint(packet[p++])<<(8*(j%4));
 for(uint i=0;i<w;i++){uint s=x[i%4],slot=s&4095,g=i/group,b=lut[g*4096+slot],idx=g*256+b;
 raw[r*stride+side+i]=uchar(b);s=freq[idx]*(s>>12)+slot-cum[idx];
 while(s<8388608){s=(s<<8)|packet[p++];}x[i%4]=s;}
 for(uint j=0;j<w/64;j++)raw[r*stride+side+w+j]=packet[p+j];
}
