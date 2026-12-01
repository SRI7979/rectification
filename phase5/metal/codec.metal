#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P {uint d,ranks,layer,n,t,stride,states,rank;};
float bf(ushort x){return as_type<float>(uint(x)<<16);}
ushort bfr(float x){uint u=as_type<uint>(x);return ushort((u+0x7fffu+((u>>16)&1u))>>16);}
float hread(device const uchar* p){return float(*((device const half*)p));}
void hwrite(device uchar* p,float x){*((device half*)p)=half(x);}
float fw32(float x,uint lane){
    for(uint s=1;s<32;s*=2){float y=simd_shuffle_xor(x,s);x=(lane&s)?y-x:x+y;}
    return x;
}
float fw128(float x,uint i,threadgroup float* tmp){
    x=fw32(x,i&31);
    for(uint s=32;s<128;s*=2){tmp[i]=x;threadgroup_barrier(mem_flags::mem_threadgroup);
        float y=tmp[i^s];x=(i&s)?y-x:x+y;threadgroup_barrier(mem_flags::mem_threadgroup);}
    return x*0.08838834764831845f;
}
float sum16(float v){for(uint s=1;s<16;s*=2)v+=simd_shuffle_xor(v,s);return v;}
uint nearest4(float z,device const float* b){
    return uint(z>(b[0]+b[1])*.5f)+uint(z>(b[1]+b[2])*.5f)+uint(z>(b[2]+b[3])*.5f);
}
template<uint format> float decode_one(device const uchar* row,uint c,uint i,constant P& p,
                                      device const float* book,device const float* signs,threadgroup float* tmp){
    if(format==0)return bf(((device const ushort*)(row+16))[c]);
    if(format==3){
        uint at=16+(c*3)/8;
        uint packed=row[at];if((c*3)%8>5)packed|=uint(row[at+1])<<8;
        int code=int((packed>>((c*3)%8))&7u)-3;
        float x=float(code)*hread(row+16+3*p.d/8+2*(c/256));
        return fw128(x,i,tmp)*signs[c];
    }
    uint code=(row[16+c/4]>>(2*(c%4)))&3u;
    if(format==2){
        float x=book[code]*hread(row+16+p.d/4+2*(c/16));
        return fw32(x,i&31)*0.1767766952966369f;
    }
    float s=hread(row+16+p.d/4+2*(c/32));
    return code*s+hread(row+16+p.d/4+2*(p.d/32+c/32));
}
template<uint F,uint B,bool Predict,uint Beta>
void enc(device const ushort* y,device const float* pred,device const int4* route,device uchar* wire,
         device char* mem,device half* scales,device const float* book,device const float* signs,
         constant P& p,uint2 g,uint i,threadgroup float* tmp){
    constexpr uint tile=F==3?256:64;
    uint j=g.y,c=g.x*tile+i,lane=i&31;int4 r=route[j];
    device uchar* row=wire+j*p.stride;
    if(c==0){
        *((device uint*)row)=uint(r.x);*((device ushort*)(row+4))=ushort(r.y);
        *((device ushort*)(row+6))=ushort(uint(r.x)%p.ranks);
        row[8]=uchar(p.layer);row[9]=F==0?0:(F==3?3:2);row[10]=F==2?4:(F==3?8:5);
        row[11]=F==0?0:2;*((device ushort*)(row+12))=ushort(p.d);
        *((device ushort*)(row+14))=ushort((F>=2?1:0)|r.w);
    }
    if(F==0){((device ushort*)(row+16))[c]=y[j*p.d+c];return;}
    float old[2]={0,0};
    for(uint b=0;b<B;b++){
        uint stateRow=b*p.states+uint(r.z);
        old[b]=float(mem[stateRow*p.d+c])*float(scales[stateRow*(p.d/64)+c/64]);
    }
    float u=bf(y[j*p.d+c]);
    if(Predict && !(r.w&4))u-=pred[j*p.d+c]*((r.w&8)?0.5f:1.f);
    if(B)u+=.75f*(B==1?old[0]:(.35f*old[0]+.65f*old[1]));
    uint code;float scale,offset=0,q;
    if(F==1){
        float lo=simd_min(u),span=(simd_max(u)-lo)/3.f;
        float k=clamp(rint((u-lo)/max(span,1.e-20f)),0.f,3.f);
        float km=simd_sum(k)/32.f,center=simd_sum(u)/32.f;
        float d=k-km;
        scale=float(half(max(0.f,simd_sum((u-center)*d)/max(1.f,simd_sum(d*d)))));
        offset=float(half(center-scale*km));
        code=uint(clamp(rint((u-offset)/max(scale,1.e-20f)),0.f,3.f));
        q=float(code)*scale+offset;
        if(lane==0){hwrite(row+16+p.d/4+2*(c/32),scale);hwrite(row+16+p.d/4+2*(p.d/32+c/32),offset);}
    }else if(F==2){
        float z=fw32(u,lane)*0.1767766952966369f;
        float s0=sqrt(sum16(z*z)/16.f);
        float a=book[nearest4(z/max(s0,1.e-20f),book)];
        scale=float(half(max(0.f,sum16(z*a)/max(sum16(a*a),1.e-20f))));
        code=nearest4(z/max(scale,1.e-20f),book);
        if((i&15)==0)hwrite(row+16+p.d/4+2*(c/16),scale);
        q=fw32(book[code]*scale,lane)*0.1767766952966369f;
    }else{
        float z=fw128(u*signs[c],i,tmp);
        float hi=simd_max(abs(z));if(lane==0)tmp[i/32]=hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float all=0;for(uint v=0;v<8;v++)all=max(all,tmp[v]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale=float(half(all/3.f));if(scale==0)scale=1;
        code=uint(clamp(rint(z/scale),-3.f,3.f)+3.f);
        if(i==0)hwrite(row+16+3*p.d/8+2*(c/256),scale);
        q=fw128((float(code)-3.f)*scale,i,tmp)*signs[c];
    }
    if(F==3){
        uint k=0;for(uint s=0;s<8;s++)k|=(simd_shuffle(code,ushort((lane&24)+s))<<(3*s));
        if(!(i&7)){uint at=16+3*(c/8);row[at]=uchar(k);row[at+1]=uchar(k>>8);row[at+2]=uchar(k>>16);}
    }else{
        uint k=code|(simd_shuffle_xor(code,1)<<2)|(simd_shuffle_xor(code,2)<<4)|(simd_shuffle_xor(code,3)<<6);
        if(!(i&3))row[16+c/4]=uchar(k);
    }
    for(uint b=0;b<B;b++){
        float beta=B==2?(b==0?.7f:.3f):float(Beta)*.1f;
        float innovation=u-q;
        float v=beta*old[b]+(1.f-beta)*innovation;
        float peak=simd_max(abs(v));if(lane==0)tmp[i/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s=float(half(max(tmp[(i/64)*2],tmp[(i/64)*2+1])/127.f));
        uint rr=b*p.states+uint(r.z);
        mem[rr*p.d+c]=char(clamp(rint(v/(s==0?1.f:s)),-127.f,127.f));
        if((i&63)==0)scales[rr*(p.d/64)+c/64]=half(s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template<uint F,bool Predict,bool Merge>
void dec(device const uchar* wire, device const float* pred, device const int* gather,device const ushort* local,
         device float* restored,device ushort* output,device const float* book,device const float* signs,
         constant P& p,uint2 g,uint i,threadgroup float* tmp){
    uint c=g.x*(F==3?256:64)+i;
    float total=0;
    for(uint s=0;s<(Merge?p.ranks:1u);s++){
        int j=Merge?gather[g.y*p.ranks+s]:int(g.y);
        if(j==-1)continue;
        if(j==-2){total+=bf(local[g.y*p.d+c]);continue;}
        device const uchar* row=wire+uint(j)*p.stride;
        float v;
        if(F==0)v=bf(((device const ushort*)(row+16))[c]);
        else v=decode_one<F>(row,c,i,p,book,signs,tmp);
        if(Predict){
            ushort flags=*((device const ushort*)(row+14));
            if(!(flags&4))v+=pred[uint(j)*p.d+c]*((flags&8)?0.5f:1.f);
        }
        if(Merge)total+=v;else restored[uint(j)*p.d+c]=v;
    }
    if(Merge)output[g.y*p.d+c]=bfr(total);
}
#define EK(NAME,F,B,PRED,BETA) kernel void encode_##NAME(device const ushort* y [[buffer(0)]], device const float* pred [[buffer(1)]], device const int4* route [[buffer(2)]],device uchar* wire [[buffer(3)]],device char* mem [[buffer(4)]],device half* scales [[buffer(5)]],device const float* book [[buffer(6)]],device const float* signs [[buffer(7)]],constant P& p [[buffer(8)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){threadgroup float tmp[256];enc<F,B,PRED,BETA>(y,pred,route,wire,mem,scales,book,signs,p,g,i,tmp);}
#define DK(K,NAME,F,PRED,M) kernel void K##_##NAME(device const uchar* wire [[buffer(0)]],device const float* pred [[buffer(1)]],device const int* gather [[buffer(2)]],device const ushort* local [[buffer(3)]],device float* restored [[buffer(4)]],device ushort* output [[buffer(5)]],device const float* book [[buffer(6)]],device const float* signs [[buffer(7)]],constant P& p [[buffer(8)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){threadgroup float tmp[256];dec<F,PRED,M>(wire,pred,gather,local,restored,output,book,signs,p,g,i,tmp);}
#define CODEC(N,F,B,P,BETA) EK(N,F,B,P,BETA) DK(decode,N,F,P,false) DK(combine,N,F,P,true)
CODEC(grouped_bf16,0,0,false,0)
CODEC(fitted2,1,0,false,0)
CODEC(rotated2,2,0,false,0)
CODEC(phase3_cr,1,1,false,0)
CODEC(rotated_dual,2,2,false,0)
CODEC(shared32_plain,1,0,true,0)
CODEC(shared32_single,1,1,true,3)
CODEC(shared32_cr,1,1,true,0)
CODEC(wide3_cr,3,1,false,0)
CODEC(wide3_plain,3,0,false,0)

// Project one local decoded dispatch input once, then reuse the latent on its endpoint.
kernel void project(device const ushort* h [[buffer(0)]],device const ushort* V [[buffer(1)]],
                    device float* x [[buffer(2)]],constant P& p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint r=i%32,w=i/32;float v=0;
    for(uint k=w;k<p.d;k+=8)v+=bf(h[row*p.d+k])*bf(V[k*32+r]);
    threadgroup float partial[256];partial[i]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(w==0){float out=partial[r];for(uint j=1;j<8;j++)out+=partial[32*j+r];x[row*32+r]=out;}
}
kernel void mix_latent(device const float* x [[buffer(0)]], device const int* which [[buffer(1)]],
              device const int* ids [[buffer(2)]],device const ushort* gates [[buffer(3)]],
              device const ushort* C [[buffer(4)]],device float* z [[buffer(5)]],constant P& p [[buffer(6)]],
              uint row [[threadgroup_position_in_grid]],uint r [[thread_index_in_threadgroup]]){
    float out=0;
    for(uint s=0;s<8;s++){
        int e=ids[row*8+s];if(e<0)continue;float v=0;
        for(uint i=0;i<32;i++)v+=x[which[row]*32+i]*bf(C[(e*32+i)*32+r]);
        out+=v*bf(gates[row*8+s]);
    }
    z[row*32+r]=out;
}
kernel void expand_pred(device const float* z [[buffer(0)]],device const int* ids [[buffer(1)]],
                    device const ushort* gates [[buffer(2)]],device const ushort* U [[buffer(3)]],
                    device const ushort* bias [[buffer(4)]],device float* pred [[buffer(5)]],
                    constant P& p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint c=g.x*64+i,row=g.y;float out=0,base=0;
    for(uint k=0;k<32;k++)out+=z[row*32+k]*bf(U[k*p.d+c]);
    for(uint s=0;s<8;s++){int e=ids[row*8+s];if(e>=0)base+=bf(gates[row*8+s])*bf(bias[e*p.d+c]);}
    pred[row*p.d+c]=base+out;
}
