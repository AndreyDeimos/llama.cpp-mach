const uint TRELLIS_H12B[12] = uint[](
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45, 0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5);
const uint TRELLIS_H20B[20] = uint[](
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69);

// orthonormal Walsh-Hadamard transform of sh[0, d) in one block, WG threads; radix 1, 12 or 20 (d = radix * 2^k)
// butterfly pairs use the bit-insert mapping (one divmod-free index per pair); the radix stage is register-staged
// per column (one thread per k loads the whole column, so no shared-memory race); scale 1/sqrt(d) folded in.
// radix=1 leaves no barrier after the scale pass (callers read with the same thread mapping).
// orthonormal Walsh-Hadamard transform of sh[sbase, sbase+d) in one warp (lane 0..31)
void trellis_fwht_warp(const uint d, const uint lane, const uint sbase) {
    uint radix = 1u;
    if ((d & (d - 1u)) != 0u) {
        const uint m12 = d/12u;
        radix = (d % 12u == 0u && (m12 & (m12 - 1u)) == 0u) ? 12u : 20u;
    }
    const uint p2 = d/radix;
    const float sc = 1.0f/sqrt(float(d));
    for (uint h = 1u; h < p2; h <<= 1u) {
        for (uint i = lane; i < d/2u; i += 32u) {
            const uint j  = ((i & ~(h - 1u)) << 1u) | (i & (h - 1u));
            const float a0 = sh[sbase + j];
            const float a1 = sh[sbase + j + h];
            sh[sbase + j]     = a0 + a1;
            sh[sbase + j + h] = a0 - a1;
        }
        memoryBarrierShared();
        subgroupBarrier();
    }
    if (radix == 12u) {
        for (uint k = lane; k < p2; k += 32u) {
            float v[12];
            [[unroll]] for (uint c = 0u; c < 12u; ++c) {
                v[c] = sh[sbase + c*p2 + k];
            }
            [[unroll]] for (uint a = 0u; a < 12u; ++a) {
                const uint row = TRELLIS_H12B[a];
                float acc = 0.0f;
                [[unroll]] for (uint c = 0u; c < 12u; ++c) {
                    acc += ((row >> c) & 1u) != 0u ? v[c] : -v[c];
                }
                sh[sbase + a*p2 + k] = acc*sc;
            }
        }
    } else if (radix == 20u) {
        for (uint k = lane; k < p2; k += 32u) {
            float v[20];
            [[unroll]] for (uint c = 0u; c < 20u; ++c) {
                v[c] = sh[sbase + c*p2 + k];
            }
            [[unroll]] for (uint a = 0u; a < 20u; ++a) {
                const uint row = TRELLIS_H20B[a];
                float acc = 0.0f;
                [[unroll]] for (uint c = 0u; c < 20u; ++c) {
                    acc += ((row >> c) & 1u) != 0u ? v[c] : -v[c];
                }
                sh[sbase + a*p2 + k] = acc*sc;
            }
        }
    } else {
        for (uint i = lane; i < d; i += 32u) {
            sh[sbase + i] *= sc;
        }
    }
    memoryBarrierShared();
    subgroupBarrier();
}
