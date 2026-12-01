// Online expert-ID ordering mirrors the frozen FP predictor's ascending-ID latent sum.
// One SIMD group handles the 32 rank coordinates of one return.
kernel void sorted_mix7(device const float* x, device const int* which,
                        device const int* ids, device const ushort* gates,
                        device const ushort* C, device float* z,
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int candidate = lane < 8 ? ids[row * 8 + lane] : -1;
    if (candidate < 0) candidate = 65535;
    float gate = lane < 8 ? bf(gates[row * 8 + lane]) : 0.0f;
    float total = 0;
    for (uint s = 0; s < 8; ++s) {
        int expert = simd_min(candidate);
        if (expert == 65535) break;
        // Top-k routing selects each expert at most once per token.
        uint slot = simd_min(candidate == expert ? lane : 32u);
        float weight = simd_shuffle(gate, slot);
        float acc = 0;
        for (uint r = 0; r < 32; ++r)
            acc += x[which[row] * 32 + r] * bf(C[(expert * 32 + r) * 32 + lane]);
        total += acc * weight;
        if (candidate == expert) candidate = 65535;
    }
    z[row * 32 + lane] = total;
}
