kernel void fixed_pack8(device const float* u,device uchar* nibs,constant float& step,uint i[[thread_position_in_grid]]){
    int a=int(clamp(rint(u[2*i]/step),-8.f,7.f))+8;
    int b=int(clamp(rint(u[2*i+1]/step),-8.f,7.f))+8;nibs[i]=uchar(a|(b<<4));
}
kernel void fixed_unpack8(device const uchar* nibs,device float* q,constant float& step,uint i[[thread_position_in_grid]]){
    int v=nibs[i];q[2*i]=float((v&15)-8)*step;q[2*i+1]=float((v>>4)-8)*step;
}
kernel void fixed_head8(device const int4* plan,device uchar* heads,constant uint& layer,constant uint& d,uint i[[thread_position_in_grid]]){
    int4 m=plan[i];device uchar* h=heads+i*16;
    for(uint j=0;j<4;j++)h[j]=uchar(m.x>>(8*j));
    h[4]=uchar(m.y);h[5]=0;h[6]=uchar(m.x%8);h[7]=0;h[8]=uchar(layer);h[9]=4;h[10]=0;h[11]=0;
    h[12]=uchar(d);h[13]=uchar(d>>8);h[14]=129;h[15]=0;
}
