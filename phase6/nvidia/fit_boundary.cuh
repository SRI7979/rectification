// Compatibility path for fitted 3/4-bit packets. The decode and q8 ABI stay identical.
DEVICE float ordered_madd(float a, float b, float acc) {
#ifdef RECT_HOST
    return __builtin_fmaf(a,b,acc);
#else
    float result;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(result) : "f"(a),"f"(b),"f"(acc));
    return result;
#endif
}
DEVICE float ordered_rot128(float x, int lane, float* scratch) {
    scratch[lane]=x;
    barrier();
    const int base=lane-(lane%128);
    float acc=0.f;
    for(int j=0;j<128;++j) {
        int bits=(lane%128)&j;
        bits^=bits>>4; bits^=bits>>2; bits^=bits>>1;
        float basis=(bits&1)?-0.08838834764831845f:0.08838834764831845f;
        acc=ordered_madd(scratch[base+j],basis,acc);
    }
    barrier();
    return acc;
}
DEVICE float ordered_fit_sum(float x, int lane, float* scratch) {
    const int base=lane-lane%group, q=lane%8;
    scratch[lane]=x;
    barrier();
    float partial=0.f;
    for(int k=0;k<4;++k) {
        float v=scratch[base+8*k+q];
        if(group==64)v+=scratch[base+32+8*k+q];
        partial+=v;
    }
    barrier();
    if(lane%group<8)scratch[base+q]=partial;
    barrier();
    float sum=0.f;
    for(int k=0;k<8;++k)sum+=scratch[base+k];
    barrier();
    return sum;
}
