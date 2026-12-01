// Appended to the sealed BF16 helpers and batched predictor kernels.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
struct Spec8 {uint d,kind,ret,layer;}; // kind: BF16=0, FP8=2, NV=3, MX=4, INT=5, fit=6, rot=7
inline void w16(device uchar* p,ushort x){p[0]=x;p[1]=x>>8;}
inline ushort r16(device const uchar* p){return ushort(p[0])|(ushort(p[1])<<8);}
inline void w32(device uchar* p,uint x){w16(p,x);w16(p+2,x>>16);}
inline uint r32(device const uchar* p){return uint(r16(p))|(uint(r16(p+2))<<16);}
inline uchar e48(float x){
    float mag=min(abs(x),448.f);
    int exp=mag>0.f?max(-6,ilogb(mag)):-6;
    uint m=uint(rint(ldexp(mag,3-exp)));
    uint code=uint((exp+6)*8)+m;
    return uchar(min(code,126u)|(as_type<uint>(x)>>24&128u));
}
inline float d48(uchar c){
    uint m=c&7,e=(c>>3)&15;
    float mag=ldexp(float(e?8+m:m),e?int(e)-10:-9);
    return c&128?-mag:mag;
}
inline uchar e21(float x){
    float a=abs(x);
    uint v=uint(a>.25f)+uint(a>=.75f)+uint(a>1.25f)+uint(a>=1.75f)+uint(a>2.5f)+uint(a>=3.5f)+uint(a>5.f);
    return uchar(v|(as_type<uint>(x)>>28&8u));
}
inline float d21(uchar c){
    constexpr float levels[8]={0,.5,1,1.5,2,3,4,6};
    return c&8?-levels[c&7]:levels[c&7];
}
kernel void header8(device const int4* route,device const int* ids,device const ushort* gates,
                    device uchar* wire,constant Spec8& p,uint r[[thread_position_in_grid]]){
    int4 m=route[r]; uint k=p.ret?0:uint(m.z);device uchar* w=wire+m.w;
    w32(w,m.x);w16(w+4,m.y);w16(w+6,m.x%8);w[8]=uchar(p.layer);w16(w+12,p.d);
    bool classic=p.ret&&(p.kind==0||p.kind>=6);
    if(classic){w[9]=p.kind==6?4:p.kind==7?3:0;w[10]=p.kind?6:5;w[11]=p.kind?2:0;w16(w+14,p.kind==7?1:0);}
    else{w[9]=p.kind;w[10]=k;w[11]=0;w16(w+14,p.ret);}
    for(uint j=0;j<k;j++){w[16+j]=ids[r*8+j];w16(w+16+k+2*j,gates[r*8+j]);}
}
kernel void read_fields8(device const int4* route,device const uchar* wire,device int* ids,device ushort* gates,
                         uint r[[thread_position_in_grid]]){
    device const uchar* w=wire+route[r].w;uint k=w[10];
    for(uint j=0;j<8;j++){ids[r*8+j]=j<k?w[16+j]:-1;gates[r*8+j]=j<k?r16(w+16+k+2*j):0;}
}
kernel void row8(device const float* x,device float* rows,constant Spec8& p,
                 uint r[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){
    float a=0;for(uint j=i;j<p.d;j+=32)a=max(a,abs(x[r*p.d+j]));
    a=simd_max(a);if(!i)rows[r]=a==0?1:a/2688.f;
}
inline float extrema8(float x,uint group,uint i,threadgroup float* tmp,bool ismax){
    for(uint s=1;s<min(group,32u);s*=2){float y=simd_shuffle_xor(x,s);x=ismax?max(x,y):min(x,y);}
    for(uint s=32;s<group;s*=2){
        tmp[i]=x;threadgroup_barrier(mem_flags::mem_threadgroup);
        float y=tmp[i^s];x=ismax?max(x,y):min(x,y);threadgroup_barrier(mem_flags::mem_threadgroup);}
    return x;
}
inline float ordered8(float x,uint i,threadgroup float* t){
    t[i]=x;threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start=i&~63u,q=i&3;float v[4]={0,0,0,0};
    for(uint blk=0;blk<64;blk+=16)for(uint j=0;j<4;j++)v[j]+=t[start+blk+4*j+q];
    float z=((v[0]+v[1])+v[2])+v[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if((i%64)<4)t[start+q]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    z=((t[start]+t[start+1])+t[start+2])+t[start+3];
    threadgroup_barrier(mem_flags::mem_threadgroup);return z;
}
inline float rot8(float x,uint i,threadgroup float* t){
    t[i]=x;threadgroup_barrier(mem_flags::mem_threadgroup);float acc=0;
    for(uint j=0;j<128;j++){float b=popcount(i&j)&1?-0.08838834764831845f:0.08838834764831845f;acc=fma(t[j],b,acc);}
    threadgroup_barrier(mem_flags::mem_threadgroup);return acc;
}
kernel void encode8(device const float* x,device const int4* route,device const float* row,device const float* signs,
                    device uchar* wire,constant Spec8& p,uint2 g[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){
    threadgroup float t[128];threadgroup uchar codes[128];
    uint d=p.d,k=p.kind,c=g.x*128+i,n=g.y;int4 m=route[n];device uchar* w=wire+m.w+16+(p.ret?0:3*m.z);
    float y=x[n*d+c];if(p.ret&&k<6)y=bf(bfr(y));if(k==0){w16(w+2*c,bfr(y));return;}
    uint group=k==2?128:k==3?16:k<=5?32:64;
    uint cb=k==2?d:k==7?3*d/8:d/2;device uchar* scales=w+cb;uint off=c/group;
    uchar code;
    if(k>=6){
        if(k==7)y=rot8(y*signs[c],i,t);
        float hi=extrema8(y,64,i,t,true),lo=extrema8(y,64,i,t,false),last=k==7?7:15;
        float init=clamp(rint((y-lo)/max((hi-lo)/last,1e-20f)),0.f,last);
        float mean=ordered8(init,i,t)/64.f,center=ordered8(y,i,t)/64.f,delta=init-mean;
        float num=ordered8((y-center)*delta,i,t),den=ordered8(delta*delta,i,t);
        half s=half(max(0.f,num/max(den,1.f))),b=half(center-float(s)*mean);
        if(!(i%64)){w16(scales+2*off,as_type<ushort>(s));w16(scales+2*(d/64+off),as_type<ushort>(b));}
        code=uchar(clamp(rint((y-float(b))/max(float(s),1e-20f)),0.f,last));
    }else{
        float peak=extrema8(abs(y),group,i,t,true),scale=0;uint sb=0;
        if(k==2){scale=float(half(peak==0?1.f:max(peak/448.f,0x1p-24f)));sb=as_type<ushort>(half(scale));code=e48(clamp(y/scale,-448.f,448.f));}
        else if(k==3){float r=row[n];sb=e48((peak/6.f)/r);scale=d48(uchar(sb))*r;code=scale>0?e21(y/scale):0;
            if(!c)w32(scales+d/group,as_type<uint>(r));}
        else if(k==4){int e=peak==0?0:clamp(ilogb(peak)-2,-127,127);sb=e+127;scale=ldexp(1.f,e);code=e21(y/scale);}
        else{half s=half(peak/7.f);scale=float(s);sb=as_type<ushort>(s);code=uchar(int(scale>0?clamp(rint(y/scale),-7.f,7.f):0.f)&15);}
        if(!(i%group)){if(k==2||k==5)w16(scales+2*off,sb);else scales[off]=uchar(sb);}
    }
    if(k==2){w[c]=code;return;}
    codes[i]=code;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(k==7){if(!(i%8)){uint bits=0;for(uint j=0;j<8;j++)bits|=uint(codes[i+j])<<(3*j);
        uint p0=3*c/8;w[p0]=bits;w[p0+1]=bits>>8;w[p0+2]=bits>>16;}}
    else if(!(i%2))w[c/2]=codes[i]|(codes[i+1]<<4);
}
kernel void decode8(device const uchar* wire,device const int4* route,device const float* signs,device float* out,
                    constant Spec8& p,uint2 g[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){
    threadgroup float t[128];uint d=p.d,k=p.kind,c=g.x*128+i,n=g.y;
    device const uchar* head=wire+route[n].w;device const uchar* w=head+16+(p.ret?0:3*head[10]);
    uint cb=k==2?d:k==7?3*d/8:d/2;device const uchar* s=w+cb;float v=0;
    if(k==0)v=bf(r16(w+2*c));
    else if(k==2)v=d48(w[c])*float(as_type<half>(r16(s+2*(c/128))));
    else {
        uchar u;
        if(k==7){uint a=(c/8)*3;uint word=uint(w[a])|(uint(w[a+1])<<8)|(uint(w[a+2])<<16);u=(word>>(3*(c%8)))&7;}
        else u=(w[c/2]>>(4*(c%2)))&15;
        if(k==3)v=d21(u)*(d48(s[c/16])*as_type<float>(r32(s+d/16)));
        if(k==4)v=d21(u)*ldexp(1.f,int(s[c/32])-127);
        if(k==5)v=float(u>=8?int(u)-16:int(u))*float(as_type<half>(r16(s+2*(c/32))));
        if(k>=6){v=float(u)*float(as_type<half>(r16(s+2*(c/64))))+float(as_type<half>(r16(s+2*(d/64+c/64))));
            if(k==7)v=rot8(v,i,t)*signs[c];}
    }
    out[n*d+c]=k>=6?v:bf(bfr(v));
}
kernel void combine8(device const int* incoming,device const ushort* local,device const float* q,device const float* ph,
                     device ushort* out,constant uint& d,constant uint& pred,uint2 pos[[thread_position_in_grid]]){
    uint c=pos.x,t=pos.y;float sum=0;for(uint s=0;s<8;s++){
        int i=incoming[t*8+s];if(i>=0)sum+=q[i*d+c]+(pred?ph[i*d+c]:0.f);
        else if(i==-2)sum+=bf(local[t*d+c]);}
    out[t*d+c]=bfr(sum);
}
kernel void operand8(device const ushort* x,device const int4* route,device float* y,constant uint& d,
                     uint2 j[[thread_position_in_grid]]){y[j.y*d+j.x]=bf(x[route[j.y].x*d+j.x]);}
kernel void innovation8(device const ushort* y,device const float* pred,device const char* hist,device const half* sc,
                        device const int4* route,device float* out,constant uint& d,constant uint& flags,
                        uint2 j[[thread_position_in_grid]]){
    uint r=j.y,c=j.x;int4 m=route[r];uint h=m.x*7+m.y-uint(m.y>(m.x%8));float u=bf(y[r*d+c]);
    if(flags&1)u-=pred[r*d+c];
    if(flags&2)u+=.75f*(float(hist[h*d+c])*float(sc[h*(d/64)+c/64]));
    out[r*d+c]=u;
}
kernel void state8(device const float* u,device const float* q,device const int4* route,device char* hist,device half* sc,
                   constant uint& d,uint2 g[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){
    threadgroup float tmp[128];uint c=g.x*128+i,r=g.y;int4 m=route[r];uint h=m.x*7+m.y-uint(m.y>(m.x%8));
    float e=u[r*d+c]-q[r*d+c];half s=half(extrema8(abs(e),64,i,tmp,true)/127.f);
    if(!(i%64))sc[h*(d/64)+c/64]=s;
    hist[h*d+c]=char(clamp(rint(e/(s==half(0)?1.f:float(s))),-127.f,127.f));
}
