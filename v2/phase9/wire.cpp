// Four interleaved states share a single reverse byte stream.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" int codec(const uint8_t* wire,int n,int pitch,int width,int group,
 const uint16_t* f,const uint16_t* c,const uint8_t* lut,int* sizes,uint8_t* restored,uint8_t* encoded){
 const uint32_t low=1u<<23;
 int offset=pitch-width-width/64;
 std::vector<uint8_t> buf(2*width+256),packet(2*pitch+256);
 for(int r=0;r<n;r++,wire+=pitch){
  uint32_t x[4]={low,low,low,low};int j=buf.size();
  for(int i=width-1;i>=0;i--){
   int k=(i/group)*256+wire[offset+i];uint32_t freq=f[k];auto &s=x[i%4];
   while(s>=((low>>12)<<8)*freq){buf[--j]=uint8_t(s);s>>=8;}
   s=((s/freq)<<12)+(s%freq)+c[k];
  }
  uint32_t bytes=16+buf.size()-j;int p=offset;
  memcpy(packet.data(),wire,offset);memcpy(&packet[p],&bytes,4);p+=4;
  memcpy(&packet[p],x,16);p+=16;
  memcpy(&packet[p],buf.data()+j,bytes-16);p+=bytes-16;
  memcpy(&packet[p],wire+offset+width,width/64);p+=width/64;
  sizes[r]=(p+127)&~127;memset(&packet[p],0,sizes[r]-p);
  if(encoded){memcpy(encoded,packet.data(),sizes[r]);encoded+=sizes[r];}
  if(!restored)continue;
  auto out=restored+r*pitch;
  memcpy(out,packet.data(),offset);memcpy(&bytes,&packet[offset],4);memcpy(x,&packet[offset+4],16);
  p=offset+20;int end=offset+4+bytes;
  for(int i=0;i<width;i++){
   auto &s=x[i%4];uint32_t slot=s&4095;int g=i/group;
   int sym=lut[g*4096+slot],k=g*256+sym;out[offset+i]=sym;
   s=f[k]*(s>>12)+slot-c[k];
   while(s<low){if(p>=end)return 1;s=(s<<8)|packet[p++];}
  }
  if(p!=end || !std::all_of(x,x+4,[&](auto s){return s==low;}))return 2;
  memcpy(out+offset+width,&packet[end],width/64);
 }
 return 0;
}
