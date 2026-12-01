// The NVRTC and offline-Clang paths compile the same device source.
// One CTA owns 256 consecutive channels, with disjoint 64-channel state rows.
#ifndef RECT_HOST
#define DEVICE __device__ __forceinline__
#define GLOBAL extern "C" __global__
#define SHARED __shared__
#else
#include "host_ops.hpp"
#endif

using u8 = unsigned char;
using i8 = signed char;
using u16 = unsigned short;
using u32 = unsigned int;
using i32 = int;
constexpr int tile = 256;

#ifndef RECT_HOST
DEVICE int lane_x() { u32 v; asm("mov.u32 %0, %%tid.x;" : "=r"(v)); return v; }
DEVICE int tile_x() { u32 v; asm("mov.u32 %0, %%ctaid.x;" : "=r"(v)); return v; }
DEVICE int row_y() { u32 v; asm("mov.u32 %0, %%ctaid.y;" : "=r"(v)); return v; }
DEVICE void barrier() { asm volatile("bar.sync 0;" ::: "memory"); }
DEVICE float exchange(float x, int step) {
    float v; asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=f"(v) : "f"(x),"r"(step)); return v;
}
DEVICE u32 exchange_u(u32 x, int step) {
    u32 v; asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=r"(v) : "r"(x),"r"(step)); return v;
}
DEVICE float root(float x) { float v; asm("sqrt.rn.f32 %0,%1;" : "=f"(v) : "f"(x)); return v; }
DEVICE int round_int(float x) { int v; asm("cvt.rni.s32.f32 %0,%1;" : "=r"(v) : "f"(x)); return v; }
DEVICE u16 fp16(float x) { u16 v; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(v) : "f"(x)); return v; }
DEVICE float from16(u16 x) { float v; asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(x)); return v; }
DEVICE u16 bf16(float x) { u16 v; asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(v) : "f"(x)); return v; }
DEVICE float frombf(u16 x) { float v; u32 z=u32(x)<<16; asm("mov.b32 %0,%1;" : "=f"(v) : "r"(z)); return v; }
#endif

DEVICE float mx(float a,float b) {return a>b?a:b;}
DEVICE float mn(float a,float b) {return a<b?a:b;}
DEVICE float magnitude(float a) {return a>=0?a:-a;}
DEVICE int code(float a,int lo,int hi) {return round_int(mn(float(hi),mx(float(lo),a)));}
DEVICE void put16(u8* p,u16 v) {p[0]=u8(v);p[1]=u8(v>>8);}
DEVICE u16 get16(const u8* p) {return u16(p[0]) | u16(p[1])<<8;}
DEVICE void put32(u8* p,u32 v) {put16(p,u16(v));put16(p+2,u16(v>>16));}

constexpr int bits = RECT_FORMAT==0?0:(RECT_FORMAT==3?3:2);
constexpr int group = RECT_FORMAT==3?256:(RECT_FORMAT==2?16:32);
constexpr int rotation = RECT_FORMAT==3?128:(RECT_FORMAT==2?32:0);
DEVICE int payload(int width) {return bits?width*bits/8:width*2;}
DEVICE int record_bytes(int width) {return 16+payload(width)+(bits?(width/group)*(RECT_FORMAT==1?4:2):0);}

template<int lanes> DEVICE float sum_group(float x) {
    #pragma unroll
    for(int k=1;k<lanes;k*=2)x+=exchange(x,k);
    return x;
}
template<int lanes> DEVICE float max_group(float x) {
    #pragma unroll
    for(int k=1;k<lanes;k*=2)x=mx(x,exchange(x,k));
    return x;
}
template<int lanes> DEVICE float min_group(float x) {
    #pragma unroll
    for(int k=1;k<lanes;k*=2)x=mn(x,exchange(x,k));
    return x;
}

// Cross-warp exchanges on blocks of 128 are needed only by the wide codec.
DEVICE float fwht(float x,int lane,float* scratch) {
    #pragma unroll
    for(int k=1;k<32;k*=2) {
        float other=exchange(x,k);
        x=(lane&k)?other-x:x+other;
    }
    if(rotation==128) {
        #pragma unroll
        for(int k=32;k<128;k*=2) {
            scratch[lane]=x;barrier();
            float other=scratch[lane^k];barrier();
            x=(lane&k)?other-x:x+other;
        }
    }
    return x*(rotation==128?0.08838834764831845f:0.1767766952966369f);
}
DEVICE int nearest(float z,const float* book) {
    return int(z>(book[0]+book[1])*.5f)+int(z>(book[1]+book[2])*.5f)+int(z>(book[2]+book[3])*.5f);
}
DEVICE float quantize(float x,int channel,int width,u8* packet,const float* book,
                      const float* signs,float* scratch) {
    int t=lane_x();
    u8* metadata=packet+16+payload(width);
    float val=x;int id=0;
    if(RECT_FORMAT==1) {
        float low=min_group<32>(x);
        float step=(max_group<32>(x)-low)/3.f;
        float initial=float(code((x-low)/mx(step,1e-20f),0,3));
        float mean=sum_group<32>(initial)/32.f, center=sum_group<32>(x)/32.f;
        float delta=initial-mean;
        float cross=sum_group<32>((x-center)*delta);
        float denom=sum_group<32>(delta*delta);
        u16 sb=fp16(mx(cross/mx(denom,1.f),0.f));
        float s=from16(sb);
        u16 ab=fp16(center-s*mean); float a=from16(ab);
        id=code((x-a)/mx(s,1e-20f),0,3);
        val=float(id)*s+a;
        if(t%32==0) {
            put16(metadata+2*(channel/32),sb);
            put16(metadata+2*(width/32+channel/32),ab);
        }
    } else if(RECT_FORMAT==2) {
        float z=fwht(x,t,scratch);
        float s=root(sum_group<16>(z*z)/16.f);
        float init=book[nearest(z/mx(s,1e-20f),book)];
        float num=sum_group<16>(z*init);
        float den=sum_group<16>(init*init);
        u16 sb=fp16(mx(num/mx(den,1e-20f),0.f)); s=from16(sb);
        id=nearest(z/mx(s,1e-20f),book);
        val=book[id]*s;
        if(t%16==0)put16(metadata+2*(channel/16),sb);
    } else if(RECT_FORMAT==3) {
        float z=fwht(x*signs[channel],t,scratch);
        float warp_max=max_group<32>(magnitude(z));
        if(t%32==0)scratch[t/32]=warp_max;
        barrier();
        float peak=scratch[t%8];
        peak=max_group<8>(peak);barrier();
        u16 sb=fp16(peak/3.f);
        if(from16(sb)==0.f)sb=fp16(1.f);
        float s=from16(sb);
        id=code(z/s,-3,3)+3;
        val=float(id-3)*s;
        if(t==0)put16(metadata+2*(channel/256),sb);
    } else {
        u16 q=bf16(x);put16(packet+16+channel*2,q);return frombf(q);
    }
    // Each power-of-two lane subgroup emits one byte (2b) or three bytes (3b).
    constexpr int n=bits==3?8:4;
    u32 word=u32(id)<<((t&(n-1))*bits);
    #pragma unroll
    for(int k=1;k<n;k*=2)word|=exchange_u(word,k);
    if(t%n==0) {
        u8* p=packet+16+(channel*bits)/8;p[0]=u8(word);
        if(bits==3){p[1]=u8(word>>8);p[2]=u8(word>>16);}
    }
    return val;
}
DEVICE float inverse(float z,int channel,const float* signs,float* scratch) {
    if(rotation){z=fwht(z,lane_x(),scratch); if(rotation==128)z*=signs[channel];}
    return z;
}

DEVICE void write_history(float value,int ch,int width,int slot,i8* codes,u16* scales,float* scratch) {
    int t=lane_x();
    float w=max_group<32>(magnitude(value));
    if(t%32==0)scratch[t/32]=w;
    barrier();
    float peak=mx(scratch[(t/64)*2],scratch[(t/64)*2+1]);barrier();
    u16 scale=fp16(peak/127.f);float s=from16(scale);
    codes[(long long)slot*width+ch]=i8(code(value/(s==0.f?1.f:s),-127,127));
    if(t%64==0)scales[(long long)slot*(width/64)+ch/64]=scale;
}
DEVICE float read_history(const i8* codes,const u16* scales,int slot,int ch,int width) {
    return float(codes[(long long)slot*width+ch])*from16(scales[(long long)slot*(width/64)+ch/64]);
}
DEVICE float signed_prediction(const float* p,long long idx,u16 flags) {
    return !p || (flags&4)?0.f:((flags&8)?0.5f*p[idx]:p[idx]);
}

// Inputs are validated plan rows. A slot must be unique within a launch.
GLOBAL void encode_returns(const void* input,int input_bf,const float* pred,const i32* tokens,
                           const i32* senders,const i32* slots,const u8* choice,
                           i8* q1,u16* s1,i8* q2,u16* s2,int cap,int width,int world,
                           int layer,float gain,float beta,const float* book,const float* signs,
                           u8* wire,float* local_decoded) {
    SHARED float scratch[tile];
    int m=row_y(),t=lane_x(),ch=tile_x()*tile+t;
    long long i=(long long)m*width+ch;
    u16 flags=(rotation?1:0)|(choice?choice[m]:0);
    u8* p=wire+(long long)m*record_bytes(width);
    if(t==0 && tile_x()==0) {
        int token=tokens[m];put32(p,u32(token));put16(p+4,u16(senders[m]));put16(p+6,u16(token%world));
        p[8]=u8(layer);p[9]=bits;p[10]=group==256?8:(group==16?4:5);p[11]=bits?2:0;
        put16(p+12,u16(width));put16(p+14,flags);
    }
    float y=input_bf?frombf(static_cast<const u16*>(input)[i]):static_cast<const float*>(input)[i];
    float u=y-signed_prediction(pred,i,flags);
    int slot=RECT_BANKS?slots[m]:0;
    if(RECT_BANKS && (slot<0 || slot>=cap))return;
    float old1=0.f,old2=0.f;
    if(RECT_BANKS) {
        old1=read_history(q1,s1,slot,ch,width);
        if(RECT_BANKS==2)old2=read_history(q2,s2,slot,ch,width);
        u+=gain*(RECT_BANKS==2?(.35f*old1+.65f*old2):old1);
    }
    float z=quantize(u,ch,width,p,book,signs,scratch);
    if(RECT_BANKS || local_decoded) {
        z=inverse(z,ch,signs,scratch);
        if(local_decoded)local_decoded[i]=z;
        if(RECT_BANKS) {
            float r=u-z;
            write_history(RECT_BANKS==2?.7f*old1+.3f*r:(beta==0.f?r:beta*old1+(1.f-beta)*r),
                          ch,width,slot,q1,s1,scratch);
            if(RECT_BANKS==2)write_history(.3f*old2+.7f*r,ch,width,slot,q2,s2,scratch);
        }
    }
}
DEVICE float unpack(const u8* p,int ch,int width,const float* book,const float* signs,float* scratch) {
    if(!bits)return frombf(get16(p+16+2*ch));
    int bit=ch*bits,offset=bit/8,shift=bit%8;
    unsigned packed=p[16+offset];
    if(shift+bits>8)packed|=unsigned(p[17+offset])<<8;
    int id=(packed>>shift)&((1<<bits)-1);
    const u8* meta=p+16+payload(width);
    float s=from16(get16(meta+2*(ch/group)));
    float z;
    if(RECT_FORMAT==1)z=float(id)*s+from16(get16(meta+2*(width/group+ch/group)));
    else if(RECT_FORMAT==2)z=book[id]*s;
    else z=float(id-3)*s;
    return inverse(z,ch,signs,scratch);
}
GLOBAL void decode_returns(const u8* wire,const float* pred,int width,const float* book,
                           const float* signs,float* out) {
    SHARED float scratch[tile];
    int m=row_y(),ch=tile_x()*tile+lane_x();long long i=(long long)m*width+ch;
    const u8* p=wire+(long long)m*record_bytes(width);
    out[i]=unpack(p,ch,width,book,signs,scratch)+signed_prediction(pred,i,get16(p+14));
}
GLOBAL void combine_returns(const u8* wire,const i32* index,const u16* local,
                            const i32* homes,const float* pred,int messages,int width,int world,
                            const float* book,const float* signs,u16* out) {
    SHARED float scratch[tile];
    int row=row_y(),ch=tile_x()*tile+lane_x();
    int home=homes?homes[row]:row%world;long long i=(long long)row*width+ch;float acc=0.f;
    for(int rank=0;rank<world;++rank) {
        if(rank==home){acc+=frombf(local[i]); continue;}
        int m=index[(long long)row*world+rank];
        if(m<0 || m>=messages)continue;
        const u8* p=wire+(long long)m*record_bytes(width);
        float y=unpack(p,ch,width,book,signs,scratch);
        acc+=y+signed_prediction(pred,(long long)m*width+ch,get16(p+14));
    }
    out[i]=bf16(acc);
}
