// Fitted 3/4-bit linear codebook with a transmitted binary16 slope and intercept.
// The host builder supplies the sealed conversion, FWHT, state, and combine kernels.
template<int op> DEVICE float reduce_fit(float x,int lane,float* shared) {
    float warp=op==0?sum_group<32>(x):(op==1?min_group<32>(x):max_group<32>(x));
    if(group==32)return warp;
    if(lane%32==0)shared[lane/32]=warp;
    barrier();
    float other=shared[(lane/32)^1];
    barrier();
    return op==0?warp+other:(op==1?mn(warp,other):mx(warp,other));
}
DEVICE float quantize(float x,int ch,int width,u8* packet,const float*,const float* signs,float* shared) {
    int lane=lane_x();constexpr int last=(1<<bits)-1;
    if(rotation)x=fwht(x*signs[ch],lane,shared);
    float low=reduce_fit<1>(x,lane,shared), high=reduce_fit<2>(x,lane,shared);
    int first=code((x-low)/mx((high-low)/last,1e-20f),0,last);
    float center=reduce_fit<0>(x,lane,shared)/group,avg=reduce_fit<0>(float(first),lane,shared)/group;
    float delta=first-avg;
    float cross=reduce_fit<0>((x-center)*delta,lane,shared),denom=reduce_fit<0>(delta*delta,lane,shared);
    u16 slope=fp16(mx(cross/mx(denom,1.f),0.f));
    u16 offset=fp16(center-from16(slope)*avg);
    int id=code((x-from16(offset))/mx(from16(slope),1e-20f),0,last);
    if(lane%group==0) {
        u8* params=packet+16+payload(width);
        put16(params+2*(ch/group),slope);put16(params+2*(width/group+ch/group),offset);
    }
    constexpr int lanes=bits==3?8:2;
    u32 word=u32(id)<<((lane%lanes)*bits);
    for(int i=1;i<lanes;i*=2)word|=exchange_u(word,i);
    if(lane%lanes==0) {
        u8* dest=packet+16+(ch*bits)/8;dest[0]=u8(word);
        if(bits==3){dest[1]=u8(word>>8);dest[2]=u8(word>>16);}
    }
    return float(id)*from16(slope)+from16(offset);
}
