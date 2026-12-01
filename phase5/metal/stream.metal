kernel void stream_copy(device const uint4* input [[buffer(0)]],device uint4* output [[buffer(1)]],constant P& p [[buffer(2)]],uint i [[thread_position_in_grid]]){
    output[i]=input[i];
}
