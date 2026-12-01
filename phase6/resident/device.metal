// Compiled after the sealed codec.metal. A local sender has no return/state slot.
kernel void plan6(device const long* experts, device const ushort* gates, device int4* route,
                  device int* gather, device int* grouped_ids, device ushort* grouped_gates,
                  constant uint& E, uint j [[thread_position_in_grid]]) {
    uint t=j/8,s=j%8,home=t%8,q=t*7+s-uint(s>home);
    int count=0;
    for (uint k=0;k<8;k++) {
        int e=int(experts[t*8+k]);
        if (uint(e)/(E/8)==s) {
            if (s!=home) {grouped_ids[q*8+count]=e;grouped_gates[q*8+count]=gates[t*8+k];}
            count++;
        }
    }
    gather[j]=count ? (s==home ? -2:int(q)):-1;
    if (s!=home) {
        route[q]=int4(t,s,q,count ? 0:-1);
        for(int k=count;k<8;k++){grouped_ids[q*8+k]=-1;grouped_gates[q*8+k]=0;}
    }
}
kernel void group6(device const long* experts, device const int* inverse, device const ushort* sorted_y,
                   device ushort* remote,device ushort* local,constant P& p,constant uint& E,
                   uint2 ij [[thread_position_in_grid]]) {
    uint t=ij.y/8,s=ij.y%8,c=ij.x;float accum=0;
    for (uint k=0;k<8;k++) if(uint(experts[t*8+k])/(E/8)==s)
        accum+=bf(sorted_y[uint(inverse[t*8+k])*p.d+c]);
    if(s==t%8)local[t*p.d+c]=bfr(accum);
    else remote[(t*7+s-uint(s>t%8))*p.d+c]=bfr(accum);
}
kernel void inv6(device const long* order, device int* inverse,uint j [[thread_position_in_grid]]) {inverse[order[j]]=int(j);}
kernel void copy_dispatch6(device const ushort* hidden,device const int4* route,device ushort* hsent,
                           constant P& p,uint2 j [[thread_position_in_grid]]) {
    if(route[j.y].w>=0)hsent[j.y*p.d+j.x]=hidden[route[j.y].x*p.d+j.x];
}
kernel void gather_x6(device const int4* route,device int* which,uint j[[thread_position_in_grid]]){which[j]=route[j].x;}
#define ACTIVE6(NAME,F,B,PR,DECAY) kernel void send6_##NAME(device const ushort* y,device const float* pred,device const int4* route,device uchar* wire,device char* mem,device half* scales,device const float* book,device const float* sign,constant P& p,uint2 g[[threadgroup_position_in_grid]],uint i[[thread_index_in_threadgroup]]){threadgroup float tmp[256];if(route[g.y].w>=0)enc<F,B,PR,DECAY>(y,pred,route,wire,mem,scales,book,sign,p,g,i,tmp);}
ACTIVE6(grouped_bf16,0,0,false,0)
ACTIVE6(rotated2,2,0,false,0)
ACTIVE6(shared32_plain,1,0,true,0)
ACTIVE6(shared32_single,1,1,true,3)
// The owner gets the decision from each received header, including half and bypass.
inline float alpha6(device const uchar* packet){
    ushort flags=*((device const ushort*)(packet+14));
    return flags&4 ? 0.f : (flags&8 ? .5f : 1.f);
}
kernel void reduce_z6(device const float* z,device const int* incoming,device const int* planned,
                      device const uchar* wire,device float* sum_z,constant P& p,
                      uint2 i[[thread_position_in_grid]]) {
    uint t=i.y,k=i.x;float a=0;
    for(uint s=0;s<8;s++){
        int j=incoming[t*8+s];if(j<0)continue;
        a+=alpha6(wire+j*p.stride)*z[planned[t*8+s]*32+k];
    }
    sum_z[t*32+k]=a;
}
// The bias is expert-specific and remains weighted per message. Only U expansion commutes.
kernel void finish6(device const uchar* wire,device const int* incoming,device const int* planned,
                    device const ushort* local,device ushort* output,device const float* sum_z,
                    device const int* ids,device const ushort* gates,device const ushort* U,
                    device const ushort* bias,constant P& p,uint2 i[[thread_position_in_grid]]){
    uint c=i.x,t=i.y;float total=0,expansion=0;
    for(uint s=0;s<8;s++){
        int j=incoming[t*8+s];if(j==-1)continue;
        if(j==-2){total+=bf(local[t*p.d+c]);continue;}
        uint h=uint(planned[t*8+s]);device const uchar* row=wire+j*p.stride;
        uint code=(row[16+c/4]>>(2*(c%4)))&3u;
        float q=float(code)*hread(row+16+p.d/4+2*(c/32))+hread(row+16+p.d/4+2*(p.d/32+c/32));
        float w=alpha6(row),b=0;
        if(w!=0)for(uint slot=0;slot<8;slot++){int e=ids[h*8+slot];if(e>=0)b+=bf(gates[h*8+slot])*bf(bias[e*p.d+c]);}
        total+=q+w*b;
    }
    for(uint k=0;k<32;k++)expansion+=sum_z[t*32+k]*bf(U[k*p.d+c]);
    output[t*p.d+c]=bfr(total+expansion);
}
// Add the gated expert-specific intercept to the GEMM expansion in place.
kernel void bias6(device float* pred,device const int* ids,device const ushort* gates,
                  device const ushort* bias,constant P& p,uint2 i[[thread_position_in_grid]]){
    uint c=i.x,j=i.y;float b=0;
    for(uint s=0;s<8;s++){int e=ids[j*8+s];if(e>=0)b+=bf(gates[j*8+s])*bf(bias[e*p.d+c]);}
    pred[j*p.d+c]+=b;
}
