kernel void expert_mean(device const int* ids [[buffer(0)]],device const ushort* gates [[buffer(1)]],device const ushort* bias [[buffer(2)]],device float* pred [[buffer(3)]],constant P& p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    uint row=g.y,c=g.x*64+i;float out=0;
    for(uint s=0;s<8;s++){int e=ids[row*8+s];if(e>=0)out+=bf(gates[row*8+s])*bf(bias[e*p.d+c]);}
    pred[row*p.d+c]=out;
}
