// Compatibility with the observed four-FP32-lane horizontal sum in the frozen M4 CPU oracle.
DEVICE float ordered_fit_sum(float x,int lane,float* scratch) {
    const int local=lane%group, start=lane-local, q=local%4;
    scratch[lane]=x;
    barrier();
    float v[4]={0.f,0.f,0.f,0.f};
    for(int block=0;block<group;block+=16)
        for(int j=0;j<4;++j)v[j]+=scratch[start+block+4*j+q];
    float partial=((v[0]+v[1])+v[2])+v[3];
    barrier();
    if(local<4)scratch[start+q]=partial;
    barrier();
    const float sum=((scratch[start]+scratch[start+1])+scratch[start+2])+scratch[start+3];
    barrier();
    return sum;
}
