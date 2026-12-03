// src0_q, src0_d, src1 are transposed as a preprocessing step
// 4-bit weights are transposed in groups of 4 (unsigned short int)
// consider weights originally "next to each other", now "on top of each other"
// each fiber computes a 8x4 tile of output elements
// using unshuffled weights

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif

kernel void kernel_gemm_noshuffle_q4_0_f32(
        global const ushort * src0_q,       // quantized A
        global const half  * src0_d,        // A scales
        __read_only image1d_buffer_t src1,  // B (1d image)
        global float * dst,                 // C
        int m,                              // M
        int n,                              // N with padding
        int k,                              // K
        int n_no_padding                    // N without padding
) {

    int m_4 = m >> 2;
    int n_4 = n >> 2;

    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int gx_2 = gx << 2;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0; // 8x4 output elements
    half8 B; // registers for activations
    half4 dequantized_weights; // registers for dequantized weights
    __global const ushort* weight_ptr = src0_q + gx_2; // pointer for weights
    __global const half* scale_ptr = src0_d + gx_2; // pointer for scales

    for(int i=0; i<k; i+=4){ //loop through K dimension

        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);

        // keep (i/4) and (i/32) in parenthesis, rounds down
        // load 4 consecutive groups of 4 weights
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m)); // (i/4) because weights grouped in 4s

        // load 4 consecutive scales
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));// (i/32) because 1 scale per 32 elements

        // j=0
        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=1
        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; //vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=2
        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=3
        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    int idx = (gy<<3)*m + (gx<<2); // vectorized store 16 elements

    // conditional check if store is to a valid location. Required when N is not a multiple of 8
    // if statements allow registers to be reused for each store
    // provides a performance boost due to reduced register footprint, which increases number of concurrent waves
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx);
    }
}

// Identical to kernel_gemm_noshuffle_q4_0_f32 except the quantized weights are
// read through the texture path (image1d_buffer of uint texels, 2 ushorts each)
// instead of a plain global pointer -- isolates the memory-path difference vs
// the GEMV kernel, which already reads weights via image.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_img(
        __read_only image1d_buffer_t src0_q, // quantized A (uint texels = 2 ushorts)
        global const half  * src0_d,        // A scales
        __read_only image1d_buffer_t src1,  // B (1d image)
        global float * dst,                 // C
        int m,                              // M
        int n,                              // N with padding
        int k,                              // K
        int n_no_padding                    // N without padding
) {

    int m_4 = m >> 2;
    int n_4 = n >> 2;

    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int gx_2 = gx << 2;

    int m_2 = m >> 1;        // weight texel stride per (i/4): m ushorts = m/2 uints
    int gx_texel = gx << 1;  // gx_2 ushorts = gx*2 uints

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0; // 8x4 output elements
    half8 B; // registers for activations
    half4 dequantized_weights; // registers for dequantized weights
    __global const half* scale_ptr = src0_d + gx_2; // pointer for scales

    for(int i=0; i<k; i+=4){ //loop through K dimension

        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);

        // load 4 consecutive groups of 4 weights via texture path
        // texel index == (gx_2 + (i/4)*m) / 2
        int w_texel = (i >> 2) * m_2 + gx_texel;
        uint w0 = read_imageui(src0_q, w_texel).x;
        uint w1 = read_imageui(src0_q, w_texel + 1).x;
        ushort4 bits4 = (ushort4)((ushort)(w0 & 0xFFFFu), (ushort)(w0 >> 16),
                                  (ushort)(w1 & 0xFFFFu), (ushort)(w1 >> 16));

        // load 4 consecutive scales
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));// (i/32) because 1 scale per 32 elements

        // j=0
        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=1
        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; //vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=2
        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        // j=3
        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0; // dequantize a row of the 16 weights
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0; // vector-scalar multiplication to accumulate
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    int idx = (gy<<3)*m + (gx<<2); // vectorized store 16 elements

    // conditional check if store is to a valid location. Required when N is not a multiple of 8
    // if statements allow registers to be reused for each store
    // provides a performance boost due to reduced register footprint, which increases number of concurrent waves
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx);
        idx += m;
    }
    if(idx+3 < m*n_no_padding){
        vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx);
    }
}

// Isolation variant: identical memory reads (weights+scales) and identical MAC
// count, but the q4 dequant arithmetic (mask/shift/sub/scale-mul) is removed --
// the MACs use a constant weight instead. Loads are kept alive (and full-width)
// by summing every lane into `sink`, consumed only in a never-taken branch so
// the compiler cannot DCE the loads or narrow them. baseline - this variant ~=
// dequant ALU cost, holding memory traffic and MAC structure constant.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_nodq(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * dst,
        int m,
        int n,
        int k,
        int n_no_padding
) {
    int m_4 = m >> 2;
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int gx_2 = gx << 2;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    half8 B;
    __global const ushort* weight_ptr = src0_q + gx_2;
    __global const half* scale_ptr = src0_d + gx_2;

    half sink = 0;

    for(int i=0; i<k; i+=4){
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m));
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));
        // keep weight-byte loads alive (no DCE, full width); scales are used in
        // the MACs below as real (varying) fp16 weights so the MAC multiply stays
        // genuine -- only the q4 unpack (mask/shift/sub + nibble*scale) is removed.
        sink += (half)(bits4.s0 + bits4.s1 + bits4.s2 + bits4.s3);

        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);
        c0 += B * scale.s0; c1 += B * scale.s1; c2 += B * scale.s2; c3 += B * scale.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        c0 += B * scale.s0; c1 += B * scale.s1; c2 += B * scale.s2; c3 += B * scale.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        c0 += B * scale.s0; c1 += B * scale.s1; c2 += B * scale.s2; c3 += B * scale.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        c0 += B * scale.s0; c1 += B * scale.s1; c2 += B * scale.s2; c3 += B * scale.s3;
    }

    if (k < 0) { dst[0] = (float)sink; return; }

    int idx = (gy<<3)*m + (gx<<2);
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx); }
}

// split-K prototype: partition the K reduction across `nsplit` fibers so a
// small-m (few-fiber) matmul recovers occupancy. Each (gy,gx,sk) fiber sums
// only its K-slice into partial[sk]. A second kernel reduces the nsplit slices.
// Requires (k/nsplit) % 32 == 0. partial layout: [nsplit][n_no_padding][m].
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_2 = gx << 2;

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    half8 B;
    half4 dequantized_weights;
    __global const ushort* weight_ptr = src0_q + gx_2;
    __global const half* scale_ptr = src0_d + gx_2;

    for(int i=kstart; i<kend; i+=4){
        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m));
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));

        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0;
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<3)*m + (gx<<2);
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx); }
}

// split-K with the quantized weights read through the texture path. The two
// wins are independent -- K-splitting recovers occupancy, the image path fixes
// the weight read -- but the dispatcher used to return after split-K, so they
// were never actually combined. Weight indexing matches
// kernel_gemm_noshuffle_q4_0_f32_img (one uint texel = 2 ushorts); everything
// else is kernel_gemm_noshuffle_q4_0_f32_splitk unchanged.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_img(
        __read_only image1d_buffer_t src0_q, // quantized A (uint texels = 2 ushorts)
        global const half  * src0_d,        // A scales
        __read_only image1d_buffer_t src1,  // B (1d image)
        global float * partial,             // [nsplit][n_no_padding][m]
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_2 = gx << 2;

    int m_2 = m >> 1;        // weight texel stride per (i/4): m ushorts = m/2 uints
    int gx_texel = gx << 1;  // gx_2 ushorts = gx*2 uints

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    half8 B;
    half4 dequantized_weights;
    __global const half* scale_ptr = src0_d + gx_2;

    for(int i=kstart; i<kend; i+=4){
        B.s0123 = read_imageh(src1, gy*2 + (i)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i)*(n_4)+1);

        int w_texel = (i >> 2) * m_2 + gx_texel;
        uint w0 = read_imageui(src0_q, w_texel).x;
        uint w1 = read_imageui(src0_q, w_texel + 1).x;
        ushort4 bits4 = (ushort4)((ushort)(w0 & 0xFFFFu), (ushort)(w0 >> 16),
                                  (ushort)(w1 & 0xFFFFu), (ushort)(w1 >> 16));

        half4 scale = vload4(0, scale_ptr + (i/32)*(m));

        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0;
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+1)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+1)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+2)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+2)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B.s0123 = read_imageh(src1, gy*2 + (i+3)*(n_4));
        B.s4567 = read_imageh(src1, gy*2 + (i+3)*(n_4)+1);
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<3)*m + (gx<<2);
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, dst + idx); }
}

// split-K with a 4-wide N tile instead of 8. The 8-wide tile computes eight
// columns whatever ne1 is, so a speculative verify at batch 2 throws away 3/4 of
// the MACs and of the activation reads. Narrowing to 4 halves that, and it also
// doubles the number of work-groups along the n axis, which is the same
// occupancy lever split-K pulls on the m axis. One read_imageh per k instead of
// two, since a texel is 4 halfs. Requires (k/nsplit) % 32 == 0; the activation
// buffer is still padded to a multiple of 8, which is also a multiple of 4.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_n4(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_2 = gx << 2;

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    half4 B;
    half4 dequantized_weights;
    __global const ushort* weight_ptr = src0_q + gx_2;
    __global const half* scale_ptr = src0_d + gx_2;

    for(int i=kstart; i<kend; i+=4){
        B = read_imageh(src1, gy + (i)*(n_4));
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m));
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));

        dequantized_weights.s0 = ((bits4.s0 & (0x000F)) - 8) * scale.s0;
        dequantized_weights.s1 = ((bits4.s1 & (0x000F)) - 8) * scale.s1;
        dequantized_weights.s2 = ((bits4.s2 & (0x000F)) - 8) * scale.s2;
        dequantized_weights.s3 = ((bits4.s3 & (0x000F)) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B = read_imageh(src1, gy + (i+1)*(n_4));
        dequantized_weights.s0 = (((bits4.s0 & (0x00F0)) >> 4) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x00F0)) >> 4) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x00F0)) >> 4) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x00F0)) >> 4) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B = read_imageh(src1, gy + (i+2)*(n_4));
        dequantized_weights.s0 = (((bits4.s0 & (0x0F00)) >> 8) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0x0F00)) >> 8) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0x0F00)) >> 8) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0x0F00)) >> 8) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;

        B = read_imageh(src1, gy + (i+3)*(n_4));
        dequantized_weights.s0 = (((bits4.s0 & (0xF000)) >> 12) - 8) * scale.s0;
        dequantized_weights.s1 = (((bits4.s1 & (0xF000)) >> 12) - 8) * scale.s1;
        dequantized_weights.s2 = (((bits4.s2 & (0xF000)) >> 12) - 8) * scale.s2;
        dequantized_weights.s3 = (((bits4.s3 & (0xF000)) >> 12) - 8) * scale.s3;
        c0 += B * dequantized_weights.s0;
        c1 += B * dequantized_weights.s1;
        c2 += B * dequantized_weights.s2;
        c3 += B * dequantized_weights.s3;
    }

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<2)*m + (gx<<2);
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, dst + idx); idx += m; }
    if(idx+3 < m*n_no_padding){ vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, dst + idx); }
}

// split-K with 8 output rows per work-item instead of 4. Same weight traffic,
// but half the work-groups, so the per-group setup and the activation reads
// (every group re-reads the same B tile) are amortized over twice the output.
// The accumulators go from 4 to 8 half8 = 32 registers, which is the same
// footprint the 8-wide tile already carries for B.
#ifdef ADRENO_GPU
REQD_SUBGROUP_SIZE_128
#endif
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_m8(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_3 = gx << 3;   // 8 rows per work-item

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    half8 B;
    half8 dq;
    __global const ushort* weight_ptr = src0_q + gx_3;
    __global const half* scale_ptr = src0_d + gx_3;

#define Q40_M8_STEP(SHIFT, MASK, J)                                              \
    B.s0123 = read_imageh(src1, gy*2 + (i+J)*(n_4));                             \
    B.s4567 = read_imageh(src1, gy*2 + (i+J)*(n_4)+1);                           \
    dq.s0 = (((bits8.s0 & (MASK)) >> SHIFT) - 8) * scale.s0;                     \
    dq.s1 = (((bits8.s1 & (MASK)) >> SHIFT) - 8) * scale.s1;                     \
    dq.s2 = (((bits8.s2 & (MASK)) >> SHIFT) - 8) * scale.s2;                     \
    dq.s3 = (((bits8.s3 & (MASK)) >> SHIFT) - 8) * scale.s3;                     \
    dq.s4 = (((bits8.s4 & (MASK)) >> SHIFT) - 8) * scale.s4;                     \
    dq.s5 = (((bits8.s5 & (MASK)) >> SHIFT) - 8) * scale.s5;                     \
    dq.s6 = (((bits8.s6 & (MASK)) >> SHIFT) - 8) * scale.s6;                     \
    dq.s7 = (((bits8.s7 & (MASK)) >> SHIFT) - 8) * scale.s7;                     \
    c0 += B * dq.s0; c1 += B * dq.s1; c2 += B * dq.s2; c3 += B * dq.s3;          \
    c4 += B * dq.s4; c5 += B * dq.s5; c6 += B * dq.s6; c7 += B * dq.s7;

    for(int i=kstart; i<kend; i+=4){
        ushort8 bits8 = vload8(0, weight_ptr + (i/4)*(m));
        half8 scale = vload8(0, scale_ptr + (i/32)*(m));

        Q40_M8_STEP(0,  0x000F, 0)
        Q40_M8_STEP(4,  0x00F0, 1)
        Q40_M8_STEP(8,  0x0F00, 2)
        Q40_M8_STEP(12, 0xF000, 3)
    }
#undef Q40_M8_STEP

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<3)*m + (gx<<3);
#define Q40_M8_STORE(S)                                                          \
    if(idx+7 < m*n_no_padding){                                                  \
        vstore8((float8)(c0.S, c1.S, c2.S, c3.S, c4.S, c5.S, c6.S, c7.S), 0, dst + idx); \
        idx += m;                                                                \
    }
    Q40_M8_STORE(s0) Q40_M8_STORE(s1) Q40_M8_STORE(s2) Q40_M8_STORE(s3)
    Q40_M8_STORE(s4) Q40_M8_STORE(s5) Q40_M8_STORE(s6) Q40_M8_STORE(s7)
#undef Q40_M8_STORE
}

// 4-wide N tile with 8 or 16 output rows per work-item.
//
// The 16x4 experiment below shows the byte model is not what this kernel is
// short of -- what matters is activation *fetches per MAC*, since one
// read_imageh feeds every row in the tile:
//
//     tile      texels / k-step   MACs covered   fetches per MAC
//     8 x 8           2                64             1x
//     16 x 4          4                64             2x   (lost 26%)
//     4 x 4           1                16             2x   <- narrow batches
//     4 x 8           1                32             1x
//     4 x 16          1                64             0.5x
//
// The 4-wide tile that narrow batches use is at the same bad ratio as the
// failed 16x4, just for the opposite reason: too few rows. Adding rows costs
// only NTILE_N accumulators each (4 halves), so 8 rows is 32 halves and 16 rows
// is 64 -- the latter matching the 8x8 tile's budget while halving its fetches.
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_n4_m8(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_3 = gx << 3;   // 8 rows per work-item

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half4 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    half4 B;
    half8 dq;
    __global const ushort* weight_ptr = src0_q + gx_3;
    __global const half* scale_ptr = src0_d + gx_3;

#define Q40_N4M8_STEP(SHIFT, MASK, J)                                            \
    B = read_imageh(src1, gy + (i+J)*(n_4));                                     \
    dq.s0 = (((bits8.s0 & (MASK)) >> SHIFT) - 8) * scale.s0;                     \
    dq.s1 = (((bits8.s1 & (MASK)) >> SHIFT) - 8) * scale.s1;                     \
    dq.s2 = (((bits8.s2 & (MASK)) >> SHIFT) - 8) * scale.s2;                     \
    dq.s3 = (((bits8.s3 & (MASK)) >> SHIFT) - 8) * scale.s3;                     \
    dq.s4 = (((bits8.s4 & (MASK)) >> SHIFT) - 8) * scale.s4;                     \
    dq.s5 = (((bits8.s5 & (MASK)) >> SHIFT) - 8) * scale.s5;                     \
    dq.s6 = (((bits8.s6 & (MASK)) >> SHIFT) - 8) * scale.s6;                     \
    dq.s7 = (((bits8.s7 & (MASK)) >> SHIFT) - 8) * scale.s7;                     \
    c0 += B * dq.s0; c1 += B * dq.s1; c2 += B * dq.s2; c3 += B * dq.s3;          \
    c4 += B * dq.s4; c5 += B * dq.s5; c6 += B * dq.s6; c7 += B * dq.s7;

    for(int i=kstart; i<kend; i+=4){
        ushort8 bits8 = vload8(0, weight_ptr + (i/4)*(m));
        half8 scale = vload8(0, scale_ptr + (i/32)*(m));

        Q40_N4M8_STEP(0,  0x000F, 0)
        Q40_N4M8_STEP(4,  0x00F0, 1)
        Q40_N4M8_STEP(8,  0x0F00, 2)
        Q40_N4M8_STEP(12, 0xF000, 3)
    }
#undef Q40_N4M8_STEP

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<2)*m + (gx<<3);
#define Q40_N4M8_STORE(S)                                                        \
    if(idx+7 < m*n_no_padding){                                                  \
        vstore8((float8)(c0.S, c1.S, c2.S, c3.S, c4.S, c5.S, c6.S, c7.S), 0, dst + idx); \
        idx += m;                                                                \
    }
    Q40_N4M8_STORE(s0) Q40_N4M8_STORE(s1) Q40_N4M8_STORE(s2) Q40_N4M8_STORE(s3)
#undef Q40_N4M8_STORE
}

// Same, 16 rows: one activation fetch per 64 MACs, half the 8x8 tile's rate.
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_n4_m16(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_4 = gx << 4;   // 16 rows per work-item

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half4 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    half4 c8 = 0, c9 = 0, ca = 0, cb = 0, cc = 0, cd = 0, ce = 0, cf = 0;
    half4 B;
    half16 dq;
    __global const ushort* weight_ptr = src0_q + gx_4;
    __global const half* scale_ptr = src0_d + gx_4;

#define Q40_N4M16_STEP(SHIFT, MASK, J)                                           \
    B = read_imageh(src1, gy + (i+J)*(n_4));                                     \
    dq.s0 = (((b16.s0 & (MASK)) >> SHIFT) - 8) * scale.s0;                       \
    dq.s1 = (((b16.s1 & (MASK)) >> SHIFT) - 8) * scale.s1;                       \
    dq.s2 = (((b16.s2 & (MASK)) >> SHIFT) - 8) * scale.s2;                       \
    dq.s3 = (((b16.s3 & (MASK)) >> SHIFT) - 8) * scale.s3;                       \
    dq.s4 = (((b16.s4 & (MASK)) >> SHIFT) - 8) * scale.s4;                       \
    dq.s5 = (((b16.s5 & (MASK)) >> SHIFT) - 8) * scale.s5;                       \
    dq.s6 = (((b16.s6 & (MASK)) >> SHIFT) - 8) * scale.s6;                       \
    dq.s7 = (((b16.s7 & (MASK)) >> SHIFT) - 8) * scale.s7;                       \
    dq.s8 = (((b16.s8 & (MASK)) >> SHIFT) - 8) * scale.s8;                       \
    dq.s9 = (((b16.s9 & (MASK)) >> SHIFT) - 8) * scale.s9;                       \
    dq.sa = (((b16.sa & (MASK)) >> SHIFT) - 8) * scale.sa;                       \
    dq.sb = (((b16.sb & (MASK)) >> SHIFT) - 8) * scale.sb;                       \
    dq.sc = (((b16.sc & (MASK)) >> SHIFT) - 8) * scale.sc;                       \
    dq.sd = (((b16.sd & (MASK)) >> SHIFT) - 8) * scale.sd;                       \
    dq.se = (((b16.se & (MASK)) >> SHIFT) - 8) * scale.se;                       \
    dq.sf = (((b16.sf & (MASK)) >> SHIFT) - 8) * scale.sf;                       \
    c0 += B * dq.s0; c1 += B * dq.s1; c2 += B * dq.s2; c3 += B * dq.s3;          \
    c4 += B * dq.s4; c5 += B * dq.s5; c6 += B * dq.s6; c7 += B * dq.s7;          \
    c8 += B * dq.s8; c9 += B * dq.s9; ca += B * dq.sa; cb += B * dq.sb;          \
    cc += B * dq.sc; cd += B * dq.sd; ce += B * dq.se; cf += B * dq.sf;

    for(int i=kstart; i<kend; i+=4){
        ushort16 b16 = vload16(0, weight_ptr + (i/4)*(m));
        half16 scale = vload16(0, scale_ptr + (i/32)*(m));

        Q40_N4M16_STEP(0,  0x000F, 0)
        Q40_N4M16_STEP(4,  0x00F0, 1)
        Q40_N4M16_STEP(8,  0x0F00, 2)
        Q40_N4M16_STEP(12, 0xF000, 3)
    }
#undef Q40_N4M16_STEP

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<2)*m + (gx<<4);
#define Q40_N4M16_STORE(S)                                                       \
    if(idx+15 < m*n_no_padding){                                                 \
        vstore16((float16)(c0.S, c1.S, c2.S, c3.S, c4.S, c5.S, c6.S, c7.S,       \
                           c8.S, c9.S, ca.S, cb.S, cc.S, cd.S, ce.S, cf.S),      \
                 0, dst + idx);                                                  \
        idx += m;                                                                \
    }
    Q40_N4M16_STORE(s0) Q40_N4M16_STORE(s1) Q40_N4M16_STORE(s2) Q40_N4M16_STORE(s3)
#undef Q40_N4M16_STORE
}

// 16-wide N tile, 4 output rows per work-item.
//
// Same traffic argument as the q6_K multi-column GEMV. For this GEMM
//     W_total = ceil(n / NTILE_N) * W        A_total = n*m*k*4 / (128*MTILE)
// so the weights shrink with the tile width and the activations with the rows
// per work-item, and the accumulator count NTILE_N*MTILE pays for both. At
// batch 16 the 8-wide tile needs two passes over every weight -- 4.08GB against
// 2.04 -- while the activations are only 227MB, so the split is badly placed.
// Trading rows for columns at the same 64 accumulators (16x4 instead of 8x8)
// makes it one weight pass: 4.31GB -> 2.49GB of total traffic.
//
// Only for ne1 in 9..16. N is padded to a multiple of 8, so exactly that range
// pads to 16 and gives a single tile; wider n would have the last tile read
// past the activation image.
kernel void kernel_gemm_noshuffle_q4_0_f32_splitk_n16(
        global const ushort * src0_q,
        global const half  * src0_d,
        __read_only image1d_buffer_t src1,
        global float * partial,
        int m,
        int n,
        int k,
        int n_no_padding,
        int nsplit
) {
    int n_4 = n >> 2;
    int gy = get_global_id(0);
    int gx = get_global_id(1);
    int sk = get_global_id(2);
    int gx_2 = gx << 2;   // 4 rows per work-item

    int kper   = k / nsplit;
    int kstart = sk * kper;
    int kend   = kstart + kper;

    half16 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    half16 B;
    half4 dq;
    __global const ushort* weight_ptr = src0_q + gx_2;
    __global const half* scale_ptr = src0_d + gx_2;

#define Q40_N16_STEP(SHIFT, MASK, J)                                             \
    B.s0123 = read_imageh(src1, gy*4 + (i+J)*(n_4));                             \
    B.s4567 = read_imageh(src1, gy*4 + (i+J)*(n_4)+1);                           \
    B.s89ab = read_imageh(src1, gy*4 + (i+J)*(n_4)+2);                           \
    B.scdef = read_imageh(src1, gy*4 + (i+J)*(n_4)+3);                           \
    dq.s0 = (((bits4.s0 & (MASK)) >> SHIFT) - 8) * scale.s0;                     \
    dq.s1 = (((bits4.s1 & (MASK)) >> SHIFT) - 8) * scale.s1;                     \
    dq.s2 = (((bits4.s2 & (MASK)) >> SHIFT) - 8) * scale.s2;                     \
    dq.s3 = (((bits4.s3 & (MASK)) >> SHIFT) - 8) * scale.s3;                     \
    c0 += B * dq.s0; c1 += B * dq.s1; c2 += B * dq.s2; c3 += B * dq.s3;

    for(int i=kstart; i<kend; i+=4){
        ushort4 bits4 = vload4(0, weight_ptr + (i/4)*(m));
        half4 scale = vload4(0, scale_ptr + (i/32)*(m));

        Q40_N16_STEP(0,  0x000F, 0)
        Q40_N16_STEP(4,  0x00F0, 1)
        Q40_N16_STEP(8,  0x0F00, 2)
        Q40_N16_STEP(12, 0xF000, 3)
    }
#undef Q40_N16_STEP

    __global float * dst = partial + (long)sk * n_no_padding * m;
    int idx = (gy<<4)*m + (gx<<2);
#define Q40_N16_STORE(S)                                                         \
    if(idx+3 < m*n_no_padding){                                                  \
        vstore4((float4)(c0.S, c1.S, c2.S, c3.S), 0, dst + idx);                 \
        idx += m;                                                                \
    }
    Q40_N16_STORE(s0) Q40_N16_STORE(s1) Q40_N16_STORE(s2) Q40_N16_STORE(s3)
    Q40_N16_STORE(s4) Q40_N16_STORE(s5) Q40_N16_STORE(s6) Q40_N16_STORE(s7)
    Q40_N16_STORE(s8) Q40_N16_STORE(s9) Q40_N16_STORE(sa) Q40_N16_STORE(sb)
    Q40_N16_STORE(sc) Q40_N16_STORE(sd) Q40_N16_STORE(se) Q40_N16_STORE(sf)
#undef Q40_N16_STORE
}

// sum nsplit partial slices -> final output. one work-item per output element.
kernel void kernel_splitk_reduce(
        global const float * partial,
        global float * dst,
        int mn,
        int nsplit
) {
    int j = get_global_id(0);
    if (j >= mn) return;
    float acc = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        acc += partial[(long)s * mn + j];
    }
    dst[j] = acc;
}
