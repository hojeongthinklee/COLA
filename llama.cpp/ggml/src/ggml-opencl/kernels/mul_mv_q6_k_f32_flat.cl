#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

//------------------------------------------------------------------------------
// kernel_mul_mv_q6_K_f32_flat
//------------------------------------------------------------------------------
#define Q6_K_MASK1 0x03
#define Q6_K_MASK2 0x0C
#define Q6_K_MASK3 0x30
#define Q6_K_MASK4 0xC0

#define QK_K       256

inline float block_q_6_K_dot_y_flat(
    global uchar * blk_ql,
    global uchar * blk_qh,
    global char  * blk_scales,
    global half  * blk_d,
    int ib,
    int ip,
    int is,
    int l0,
    float4 y0,
    float4 y1,
    float4 y2,
    float4 y3
) {
    int q_offset_l =  64*ip + l0;
    int q_offset_h =  32*ip + l0;

    global uchar * q1 = blk_ql     + ib*128 + q_offset_l;
    global uchar * q2 = q1         + QK_K/8;
    global uchar * qh = blk_qh     + ib*64 + q_offset_h;
    global char  * sc = blk_scales + ib*16 + is;

    float dall = blk_d[ib];

    // Vectorized loads: 3 uchar4 weight loads instead of 12 scalar byte reads.
    // q_offset_l/h are 4-aligned, so these are aligned vector loads.
    uchar4 q1v = vload4(0, q1);
    uchar4 q2v = vload4(0, q2);
    uchar4 qhv = vload4(0, qh);

    int4 q1i = convert_int4(q1v);
    int4 q2i = convert_int4(q2v);
    int4 qhi = convert_int4(qhv);

    // Reconstruct the four 6-bit weight groups (low/high nibble of ql OR'd with the
    // matching 2-bit plane of qh), same arithmetic as the scalar version, then dot()
    // against the cached activation lanes.
    float4 w0 = convert_float4((q1i & 0xF) | ((qhi & Q6_K_MASK1) << 4)) - 32.f;
    float4 w1 = convert_float4((q2i & 0xF) | ((qhi & Q6_K_MASK2) << 2)) - 32.f;
    float4 w2 = convert_float4((q1i >> 4)  | ((qhi & Q6_K_MASK3)     )) - 32.f;
    float4 w3 = convert_float4((q2i >> 4)  | ((qhi & Q6_K_MASK4) >> 2)) - 32.f;

    return dall * (dot(y0, w0) * sc[0] + dot(y1, w1) * sc[2] +
                   dot(y2, w2) * sc[4] + dot(y3, w3) * sc[6]);
}

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#define N_DST 4
#define N_SIMDGROUP 2
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 16
#define N_SIMDGROUP 2
#define N_SIMDWIDTH 64
#endif

#define BLOCK_STRIDE (N_SIMDWIDTH/16) // number of blocks each subgroup processes

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q6_K_f32_flat(
        global uchar * src0_ql,
        global uchar * src0_qh,
        global char  * src0_s,
        global half  * src0_d,
        global float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne10,
        int ne12,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src1 = (global float*)((global char*)src1 + offset1);
    dst = (global float*)((global char*)dst + offsetd);

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);

    int i12 = im%ne12;
    int i13 = im/ne12;

    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * N_DST;

    ulong offset_src0    = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02);
    ulong offset_src0_ql = offset_src0 * 128;
    ulong offset_src0_qh = offset_src0 * 64;
    ulong offset_src0_s  = offset_src0 * 16;
    ulong offset_src0_d  = offset_src0;

    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0_ql;
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0_qh;
    global char  * blk_scales = (global char  *) src0_s  + offset_src0_s;
    global half  * blk_d      = (global half  *) src0_d  + offset_src0_d;
    global float * yy         = (global float *) src1    + r1*ne10 + im*ne00*ne1;

    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE); // within-super-block part, 0..15
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE); // super-block selector, 0..BLOCK_STRIDE-1
    int ip  = tid/8;   // first or second half of (super) block (0 or 1)
    int il  = tid%8;   // each half has 8 parts, one per scale
    int n   = 4;       // 4 scales at a time (and 4 sums)
    int l0  = n*il;    // offset into half-block, 0..28
    int is  = 8*ip + l0/16; // 0, 1, 8, 9

    float sumf[N_DST];
    for (int row = 0; row < N_DST; row++) {
        sumf[row] = 0.f;
    }

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        global float * y = yy + ib * QK_K + 128*ip + l0;
        float4 y0 = vload4(0, y +  0);
        float4 y1 = vload4(0, y + 32);
        float4 y2 = vload4(0, y + 64);
        float4 y3 = vload4(0, y + 96);

        for (int row = 0; row < N_DST; row++) {
            if (first_row + row < ne01) {
                sumf[row] += block_q_6_K_dot_y_flat(
                    blk_ql + row*nb*128, blk_qh + row*nb*64, blk_scales + row*nb*16, blk_d + row*nb,
                    ib, ip, is, l0, y0, y1, y2, y3);
            }
        }
    }

    for (int row = 0; row < N_DST; row++) {
        float tot = sub_group_reduce_add(sumf[row]);
        if (get_sub_group_local_id() == 0 && first_row + row < ne01) {
            dst[r1*ne0 + im*ne0*ne1 + first_row + row] = tot;
        }
    }
}

//------------------------------------------------------------------------------
// Scaling probes (step 15-9). q4_0 and q6_K run the same plain flat GEMV -- one
// column per work-group, launched n times -- yet q4_0 goes 3.88 -> 9.81ms from
// n=1 to n=16 (2.5x) while q6_K goes 10.15 -> 162.34 (16.0x). Register width,
// launch geometry, buffer count, weight size, dequant ALU and coalescing have
// all been measured and are all dead as explanations (15-1 .. 15-8).
//
// These strip the body in stages. Judge on the **n16/n1 ratio**, not absolute
// time -- the question is what stops q6_K picking up the reuse q4_0 gets free.
// Results are wrong by construction; only the timing means anything.
//
//   P1  every stream still read, dequant cut to one convert  -> ALU
//   P2  ql only; qh / scales / d never touched               -> stream count
//   P3  no weight loads at all                               -> launch floor
#define Q6K_FLAT_PROBE(NAME, NDST, BODY)                                             \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global float * src1, ulong offset1,                                    \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3) {                                                      \
    src1 = (global float*)((global char*)src1 + offset1);                      \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int r1 = get_group_id(1);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);           \
    ulong off0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02);  \
    global uchar * blk_ql = (global uchar *) src0_ql + off0 * 128;             \
    global uchar * blk_qh = (global uchar *) src0_qh + off0 * 64;              \
    global char  * blk_sc = (global char  *) src0_s  + off0 * 16;              \
    global half  * blk_d  = (global half  *) src0_d  + off0;                   \
    global float * yy     = (global float *) src1 + r1*ne10 + im*ne00*ne1;     \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int l0  = 4*(tid%8);                                                       \
    int is  = 8*ip + l0/16;                                                    \
    float sumf[(NDST)];                                                         \
    for (int row = 0; row < (NDST); row++) { sumf[row] = 0.f; }                 \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        global float * y = yy + ib * QK_K + 128*ip + l0;                       \
        float4 y0 = vload4(0, y +  0);                                         \
        float4 y1 = vload4(0, y + 32);                                         \
        float4 y2 = vload4(0, y + 64);                                         \
        float4 y3 = vload4(0, y + 96);                                         \
        for (int row = 0; row < (NDST); row++) {                                \
            if (first_row + row < ne01) {                                      \
                global uchar * q1 = blk_ql + row*nb*128 + ib*128 + 64*ip + l0; \
                global uchar * q2 = q1 + QK_K/8;                               \
                global uchar * qh = blk_qh + row*nb*64  + ib*64  + 32*ip + l0; \
                global char  * sc = blk_sc + row*nb*16  + ib*16  + is;         \
                global half  * dd = blk_d  + row*nb + ib;                      \
                BODY                                                           \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    for (int row = 0; row < (NDST); row++) {                                    \
        float tot = sub_group_reduce_add(sumf[row]);                           \
        if (get_sub_group_local_id() == 0 && first_row + row < ne01) {         \
            dst[r1*ne0 + im*ne0*ne1 + first_row + row] = tot;                  \
        }                                                                      \
    }                                                                          \
}

#define Q6K_PROBE_BODY_P1                                                      \
    float4 w0 = convert_float4(vload4(0, q1));                                 \
    float4 w1 = convert_float4(vload4(0, q2));                                 \
    float4 w2 = convert_float4(vload4(0, qh));                                 \
    sumf[row] += (float)(*dd) * (dot(y0,w0) + dot(y1,w1) + dot(y2,w2) + dot(y3,w0)) * sc[0];

#define Q6K_PROBE_BODY_P2                                                      \
    float4 w0 = convert_float4(vload4(0, q1));                                 \
    sumf[row] += dot(y0,w0) + dot(y1,w0) + dot(y2,w0) + dot(y3,w0);

#define Q6K_PROBE_BODY_P3                                                      \
    float4 w0 = (float4)(1.0f);                                                \
    sumf[row] += dot(y0,w0) + dot(y1,w0) + dot(y2,w0) + dot(y3,w0);

/* the real arithmetic, so the rows-per-work-item sweep changes only the shape.
   P4 at N_DST should reproduce the baseline -- that is the self-check. */
#define Q6K_PROBE_BODY_FULL                                                    \
    uchar4 q1v = vload4(0, q1);                                                \
    uchar4 q2v = vload4(0, q2);                                                \
    uchar4 qhv = vload4(0, qh);                                                \
    int4 q1i = convert_int4(q1v);                                              \
    int4 q2i = convert_int4(q2v);                                              \
    int4 qhi = convert_int4(qhv);                                              \
    float4 w0 = convert_float4((q1i & 0xF) | ((qhi & Q6_K_MASK1) << 4)) - 32.f;\
    float4 w1 = convert_float4((q2i & 0xF) | ((qhi & Q6_K_MASK2) << 2)) - 32.f;\
    float4 w2 = convert_float4((q1i >> 4)  | ((qhi & Q6_K_MASK3)     )) - 32.f;\
    float4 w3 = convert_float4((q2i >> 4)  | ((qhi & Q6_K_MASK4) >> 2)) - 32.f;\
    sumf[row] += (float)(*dd) * (dot(y0,w0)*sc[0] + dot(y1,w1)*sc[2] +         \
                                 dot(y2,w2)*sc[4] + dot(y3,w3)*sc[6]);

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p1, N_DST, Q6K_PROBE_BODY_P1)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p2, N_DST, Q6K_PROBE_BODY_P2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p3, N_DST, Q6K_PROBE_BODY_P3)

/* rows-per-work-item sweep, real arithmetic throughout. q4_0 8x_flat uses 8
   where this kernel uses 16, and that is the last structural difference left
   after 15-9. p4 = N_DST (self-check), p5 = 8, p6 = 4, p7 = 2. */
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p4, N_DST, Q6K_PROBE_BODY_FULL)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p5, 8, Q6K_PROBE_BODY_FULL)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p6, 4, Q6K_PROBE_BODY_FULL)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_FLAT_PROBE(kernel_mul_mv_q6_K_f32_flat_p7, 2, Q6K_PROBE_BODY_FULL)

//------------------------------------------------------------------------------
// kernel_mul_mv_q6_K_f32_flat_nc -- multi-column GEMV
//
// The plain flat GEMV puts each src1 column in its own work-group (global dim 1
// is ne11*nth1), so an n-column matmul streams the whole weight matrix n times.
// For lm_head (151936x2560 q6_K = 319MB) that is the dominant cost of a
// speculative verify: n=7 measured 58.3ms, i.e. 7 x the n=1 time.
//
// Here the columns live *inside* the kernel: weights for a given (row, block)
// are loaded and dequantized once, then dotted against all NCOL columns. Weight
// traffic drops to 1x; the activations re-read per column are tiny (K x n
// floats) and stay in cache. N_DST is lowered from 16 to 4 so the per-work-item
// accumulator array still fits in registers.
//------------------------------------------------------------------------------

// Dequantize one q6_K block-part and fold the scales in, so the result can be
// reused across columns: sum_c = dot(y_c, a0..a3).
inline void block_q_6_K_weights_flat(
    global uchar * blk_ql,
    global uchar * blk_qh,
    global char  * blk_scales,
    global half  * blk_d,
    int ib,
    int ip,
    int is,
    int l0,
    float4 * a0,
    float4 * a1,
    float4 * a2,
    float4 * a3
) {
    int q_offset_l =  64*ip + l0;
    int q_offset_h =  32*ip + l0;

    global uchar * q1 = blk_ql     + ib*128 + q_offset_l;
    global uchar * q2 = q1         + QK_K/8;
    global uchar * qh = blk_qh     + ib*64 + q_offset_h;
    global char  * sc = blk_scales + ib*16 + is;

    float dall = blk_d[ib];

    uchar4 q1v = vload4(0, q1);
    uchar4 q2v = vload4(0, q2);
    uchar4 qhv = vload4(0, qh);

    int4 q1i = convert_int4(q1v);
    int4 q2i = convert_int4(q2v);
    int4 qhi = convert_int4(qhv);

    float4 w0 = convert_float4((q1i & 0xF) | ((qhi & Q6_K_MASK1) << 4)) - 32.f;
    float4 w1 = convert_float4((q2i & 0xF) | ((qhi & Q6_K_MASK2) << 2)) - 32.f;
    float4 w2 = convert_float4((q1i >> 4)  | ((qhi & Q6_K_MASK3)     )) - 32.f;
    float4 w3 = convert_float4((q2i >> 4)  | ((qhi & Q6_K_MASK4) >> 2)) - 32.f;

    *a0 = w0 * (dall * (float)sc[0]);
    *a1 = w1 * (dall * (float)sc[2]);
    *a2 = w2 * (dall * (float)sc[4]);
    *a3 = w3 * (dall * (float)sc[6]);
}

// The column loop has to have a compile-time trip count to keep the accumulator
// in registers, so a single NCOL=8 kernel costs the same at n=2 as at n=8 (measured
// 43.0/43.2/43.3/43.5ms at n=2/4/6/7 -- flat). That loses to the plain GEMV
// (7.8ms x n) below n~5.5. So specialize: NDST x NCOLS is held at 32 in every
// variant, which keeps the register footprint identical and just shifts the split
// between rows and columns. sumf is flat[32] so that with NCOLS/NDST constant-folded
// every index is a compile-time constant.
// The body is a macro, not an inline function taking NCOLS/NDST as const int
// arguments. That version was measurably slower than running the plain GEMV
// twice (22.5 vs 19.8ms at n=2) despite halving the weight traffic: with the
// tile sizes arriving as parameters the compiler kept the row/column loops
// rolled, which makes sumf[row*NCOLS + c] a dynamic index into a private array
// and pushes the accumulators out to scratch memory. As macro arguments they
// are literals, the loops unroll, and every index is a compile-time constant.
#define Q6K_NC_KERNEL(NAME, NCOLS, NDST)                                       \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global float * src1, ulong offset1,                                    \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global float*)((global char*)src1 + offset1);                      \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global float * yy         = (global float *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    float4 yv0[(NCOLS)], yv1[(NCOLS)], yv2[(NCOLS)], yv3[(NCOLS)];             \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        /* the activations do not depend on the row, so load them once per     \
           block instead of once per (row, column) -- NDST times fewer loads */ \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            int cc = col0 + (c < ncol_c ? c : ncol_c - 1);                     \
            global float * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;         \
            yv0[c] = vload4(0, y +  0);                                        \
            yv1[c] = vload4(0, y + 32);                                        \
            yv2[c] = vload4(0, y + 64);                                        \
            yv3[c] = vload4(0, y + 96);                                        \
        }                                                                      \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                continue;                                                      \
            }                                                                  \
            float4 a0, a1, a2, a3;                                             \
            block_q_6_K_weights_flat(                                          \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0, &a0, &a1, &a2, &a3);                           \
            for (int c = 0; c < (NCOLS); c++) {                                \
                sumf[row*(NCOLS) + c] += dot(yv0[c], a0) + dot(yv1[c], a1)     \
                                       + dot(yv2[c], a2) + dot(yv3[c], a3);    \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
// NDST is 8, not 16, at NCOLS=2. Holding NDST*NCOLS at 32 matches the plain
// GEMV's accumulator count but not its register footprint: the dequantized
// weights a0..a3 stay live across the column loop, so 32 accumulators here cost
// what 48 do there and occupancy drops. NDST=8 keeps the footprint at the GEMV's
// level while still reading each weight once for both columns.
Q6K_NC_KERNEL(kernel_mul_mv_q6_K_f32_flat_nc2, 2, 8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL(kernel_mul_mv_q6_K_f32_flat_nc4, 4, 8)

// Same body but with the activations re-read inside the row loop. Hoisting them
// costs NCOLS*16 registers, which is fine at 2 and 4 columns (n=2 went 22.4 ->
// 14.0ms) but at 8 the accumulators spill to scratch and the kernel collapses
// (10.5 SECONDS). So the widest variant keeps the loads where they were.
#define Q6K_NC_KERNEL_NOHOIST(NAME, NCOLS, NDST)                               \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global float * src1, ulong offset1,                                    \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol) {                                            \
    src1 = (global float*)((global char*)src1 + offset1);                      \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global float * yy         = (global float *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
    int ncol_c = ncol < 1 ? 1 : (ncol > (NCOLS) ? (NCOLS) : ncol);             \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                continue;                                                      \
            }                                                                  \
            float4 a0, a1, a2, a3;                                             \
            block_q_6_K_weights_flat(                                          \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0, &a0, &a1, &a2, &a3);                           \
            for (int c = 0; c < (NCOLS); c++) {                                \
                int cc = c < ncol_c ? c : ncol_c - 1;                          \
                global float * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;     \
                sumf[row*(NCOLS) + c] += dot(vload4(0, y +  0), a0)            \
                                       + dot(vload4(0, y + 32), a1)            \
                                       + dot(vload4(0, y + 64), a2)            \
                                       + dot(vload4(0, y + 96), a3);           \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[c*ne0 + im*ne0*ne1 + first_row + row] = tot;               \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

// Wide variant. Hoisting the activations (above) costs NCOLS*16 registers, which
// is why it stops at 4 columns. Hoist the *weights* instead and put the column
// loop outside the row loop: NDST*16 registers for the dequantized weights plus
// 16 for one column's activations, independent of NCOLS. At NDST=2 that is 32+16
// plus NDST*NCOLS accumulators, so even 16 columns fits. Each weight is still
// dequantized once per block and each activation read once per (block, column).
#define Q6K_NC_KERNEL_WHOIST(NAME, NCOLS, NDST)                                \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global float * src1, ulong offset1,                                    \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global float*)((global char*)src1 + offset1);                      \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global float * yy         = (global float *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
    /* col0 lets a wide n be covered by several launches of a narrow kernel,   \
       which keeps sumf (and so the register footprint) small at the cost of   \
       re-reading the weights once per launch */                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    float4 av[(NDST)*4];                                                       \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                av[row*4+0] = 0.f; av[row*4+1] = 0.f;                          \
                av[row*4+2] = 0.f; av[row*4+3] = 0.f;                          \
                continue;                                                      \
            }                                                                  \
            block_q_6_K_weights_flat(                                          \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0,                                                \
                &av[row*4+0], &av[row*4+1], &av[row*4+2], &av[row*4+3]);       \
        }                                                                      \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            int cc = col0 + (c < ncol_c ? c : ncol_c - 1);                     \
            global float * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;         \
            float4 y0 = vload4(0, y +  0);                                     \
            float4 y1 = vload4(0, y + 32);                                     \
            float4 y2 = vload4(0, y + 64);                                     \
            float4 y3 = vload4(0, y + 96);                                     \
            for (int row = 0; row < (NDST); row++) {                           \
                sumf[row*(NCOLS) + c] += dot(y0, av[row*4+0])                  \
                                       + dot(y1, av[row*4+1])                  \
                                       + dot(y2, av[row*4+2])                  \
                                       + dot(y3, av[row*4+3]);                 \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_WHOIST(kernel_mul_mv_q6_K_f32_flat_nc8, 8, 2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_WHOIST(kernel_mul_mv_q6_K_f32_flat_nc16, 16, 2)

//------------------------------------------------------------------------------
// Half-precision multi-column GEMV.
//
// The f32 variants are bound by neither bandwidth nor ALU. The plain GEMV moves
// the 319MB lm_head in ~8.3ms = 38 GB/s, but nc2 -- doing the same single pass
// over the same bytes -- takes 13.95ms = 22.9 GB/s. Same traffic, same useful
// MACs, 1.7x the time. What separates them is the register file: hoisting the
// activations costs NCOLS*16 registers on top of NDST*NCOLS accumulators, so
// occupancy falls as NCOLS grows and there are too few waves in flight to hide
// memory latency. That is the real reason chunking won -- a narrow kernel run
// four times beat one wide launch despite reading the weights four times.
//
// Keeping the weights and activations in half halves that footprint. At
// NCOLS=8/NDST=4 the working set is 32 accumulators + 32 registers of
// activations + 8 of weights, against the f32 NCOLS=4 kernel's 32 + 64 + 16 --
// smaller, yet covering twice the columns per weight pass. The half4 products
// also issue at twice the rate of float4 on Adreno.
//
// Accumulation stays in float. Only the 16-term inner product for one
// (row, column, block-part) runs in half; that partial is converted and added to
// a float running sum, so the error is bounded per block and does not compound
// over K. The reduction across the subgroup is float throughout.
//------------------------------------------------------------------------------
inline void block_q_6_K_weights_flat_h(
    global uchar * blk_ql,
    global uchar * blk_qh,
    global char  * blk_scales,
    global half  * blk_d,
    int ib,
    int ip,
    int is,
    int l0,
    half4 * a0,
    half4 * a1,
    half4 * a2,
    half4 * a3
) {
    int q_offset_l =  64*ip + l0;
    int q_offset_h =  32*ip + l0;

    global uchar * q1 = blk_ql     + ib*128 + q_offset_l;
    global uchar * q2 = q1         + QK_K/8;
    global uchar * qh = blk_qh     + ib*64 + q_offset_h;
    global char  * sc = blk_scales + ib*16 + is;

    float dall = blk_d[ib];

    uchar4 q1v = vload4(0, q1);
    uchar4 q2v = vload4(0, q2);
    uchar4 qhv = vload4(0, qh);

    int4 q1i = convert_int4(q1v);
    int4 q2i = convert_int4(q2v);
    int4 qhi = convert_int4(qhv);

    /* the 6-bit reconstruction stays integer -- only the scaled result is half */
    half4 w0 = convert_half4((q1i & 0xF) | ((qhi & Q6_K_MASK1) << 4)) - (half)32.f;
    half4 w1 = convert_half4((q2i & 0xF) | ((qhi & Q6_K_MASK2) << 2)) - (half)32.f;
    half4 w2 = convert_half4((q1i >> 4)  | ((qhi & Q6_K_MASK3)     )) - (half)32.f;
    half4 w3 = convert_half4((q2i >> 4)  | ((qhi & Q6_K_MASK4) >> 2)) - (half)32.f;

    *a0 = w0 * (half)(dall * (float)sc[0]);
    *a1 = w1 * (half)(dall * (float)sc[2]);
    *a2 = w2 * (half)(dall * (float)sc[4]);
    *a3 = w3 * (half)(dall * (float)sc[6]);
}

#define Q6K_NC_KERNEL_H(NAME, NCOLS, NDST)                                     \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global float * src1, ulong offset1,                                    \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global float*)((global char*)src1 + offset1);                      \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global float * yy         = (global float *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    half4 yv0[(NCOLS)], yv1[(NCOLS)], yv2[(NCOLS)], yv3[(NCOLS)];              \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            int cc = col0 + (c < ncol_c ? c : ncol_c - 1);                     \
            global float * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;         \
            yv0[c] = convert_half4(vload4(0, y +  0));                         \
            yv1[c] = convert_half4(vload4(0, y + 32));                         \
            yv2[c] = convert_half4(vload4(0, y + 64));                         \
            yv3[c] = convert_half4(vload4(0, y + 96));                         \
        }                                                                      \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                continue;                                                      \
            }                                                                  \
            half4 a0, a1, a2, a3;                                              \
            block_q_6_K_weights_flat_h(                                        \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0, &a0, &a1, &a2, &a3);                           \
            for (int c = 0; c < (NCOLS); c++) {                                \
                /* one half4 partial per (row, column, block-part), then out to \
                   float -- half never accumulates across blocks */            \
                half4 p = yv0[c]*a0 + yv1[c]*a1 + yv2[c]*a2 + yv3[c]*a3;       \
                sumf[row*(NCOLS) + c] += (float)(p.s0 + p.s1) +                \
                                         (float)(p.s2 + p.s3);                 \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_H(kernel_mul_mv_q6_K_f32_flat_nc2h, 2, 8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_H(kernel_mul_mv_q6_K_f32_flat_nc4h, 4, 8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_H(kernel_mul_mv_q6_K_f32_flat_nc8h, 8, 4)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_H(kernel_mul_mv_q6_K_f32_flat_nc16h, 16, 2)

//------------------------------------------------------------------------------
// Half *activations* -- the variants above only narrow the registers, which
// turned out not to be what this kernel is short of.
//
// Counting the traffic explains every measurement. Each subgroup re-reads the
// whole activation block, so
//     A = (ne01/NDST) * NCOLS * ne00 * sizeof(elem)
// and a launch moves W + A with W = 319MB of q6_K weights. For lm_head:
//
//   GEMV  NDST=16 NCOLS=1 : 319 +   97 =  416MB / 10.07ms = 41 GB/s
//   nc2   NDST=8  NCOLS=2 : 319 +  389 =  708MB / 13.98ms = 51 GB/s
//   nc4   NDST=8  NCOLS=4 : 319 +  778 = 1097MB / 20.50ms = 53 GB/s
//   n=16 as nc4 x4        :          x4 = 4388MB / 82.14ms = 53 GB/s
//
// 51-53 GB/s against a ~60 GB/s device roof: the kernel is already at the
// memory wall, and at n=16 the activations (3113MB) outweigh the weights
// (1276MB). So the lever is not registers or ALU, it is the size of an
// activation element. Reading them as half halves A -- predicted 2832MB and
// ~53ms for n=16, against 82.
//
// src1 arrives as f32, so a tiny pre-pass converts the ne11 x ne00 block once
// per call (40K elements at n=16, immeasurable next to 319MB of weights).
//------------------------------------------------------------------------------
kernel void kernel_cvt_f32_f16_flat(
        global float * src, ulong offs,
        global half  * dst, int n) {
    src = (global float*)((global char*)src + offs);
    int i = get_global_id(0);
    if (i < n) {
        dst[i] = (half)src[i];
    }
}

//------------------------------------------------------------------------------
// Cheaper dequant, same structure.
//
// At n=1 -- one column, no reuse, no scheduling to argue about -- this shape
// runs at 32 GB/s where q4_0 and q8_0 both sit at 56-60. The pass model says
// the same thing from the other side: per pass = 8.4ms + 1.95ms*NCOLS, and the
// 8.4 is dequant. So dequant is what to cut.
//
// q4_0's tricks do not port. It fuses dequant into the dot, which is free only
// because it has exactly one column; we hoist dequant out of a 4-column loop.
// Costed against that structure: folding the -32 into sumy trades 4 vector
// subtracts per row for a 4-term correction per (row, column) -- sc is per row
// and sumy is per column, so the correction does not factor. Pre-scaling the
// activations to skip the shifts splits each dot in two, quadrupling what NCOLS
// was bought to amortise. Moving the scale multiply into the consumer is a
// wash. All three are losses here.
//
// What is left is the dequant itself. Two things in it are pure waste:
//   - every reconstructed value is 0..63, so it fits in uchar; the three
//     convert_int4 calls widen to int for no reason
//   - (w - 32) * s is a subtract and a multiply where mad does one
//------------------------------------------------------------------------------
inline void block_q_6_K_weights_flat_h2(
    global uchar * blk_ql,
    global uchar * blk_qh,
    global char  * blk_scales,
    global half  * blk_d,
    int ib,
    int ip,
    int is,
    int l0,
    half4 * a0,
    half4 * a1,
    half4 * a2,
    half4 * a3
) {
    int q_offset_l = 64*ip + l0;
    int q_offset_h = 32*ip + l0;

    global uchar * q1 = blk_ql     + ib*128 + q_offset_l;
    global uchar * q2 = q1         + QK_K/8;
    global uchar * qh = blk_qh     + ib*64 + q_offset_h;
    global char  * sc = blk_scales + ib*16 + is;

    float dall = blk_d[ib];

    uchar4 q1v = vload4(0, q1);
    uchar4 q2v = vload4(0, q2);
    uchar4 qhv = vload4(0, qh);

    /* Reconstruction is identical to the original. Keeping it in uchar4 (every
       value is 0..63, so the three convert_int4 look redundant) was tried and
       produced wrong results at m=151936 while passing at m=2560/4096 -- a
       size-dependent failure that was not chased down. Reverted. */
    int4 q1i = convert_int4(q1v);
    int4 q2i = convert_int4(q2v);
    int4 qhi = convert_int4(qhv);

    half4 w0 = convert_half4((q1i & 0xF) | ((qhi & Q6_K_MASK1) << 4));
    half4 w1 = convert_half4((q2i & 0xF) | ((qhi & Q6_K_MASK2) << 2));
    half4 w2 = convert_half4((q1i >> 4)  | ((qhi & Q6_K_MASK3)     ));
    half4 w3 = convert_half4((q2i >> 4)  | ((qhi & Q6_K_MASK4) >> 2));

    half s0 = (half)(dall * (float)sc[0]);
    half s1 = (half)(dall * (float)sc[2]);
    half s2 = (half)(dall * (float)sc[4]);
    half s3 = (half)(dall * (float)sc[6]);

    /* the only change: (w - 32)*s == w*s + (-32*s), one mad instead of a
       vector subtract and a vector multiply, with the offset a scalar per row */
    *a0 = mad(w0, (half4)s0, (half4)(s0*(half)(-32.f)));
    *a1 = mad(w1, (half4)s1, (half4)(s1*(half)(-32.f)));
    *a2 = mad(w2, (half4)s2, (half4)(s2*(half)(-32.f)));
    *a3 = mad(w3, (half4)s3, (half4)(s3*(half)(-32.f)));
}

#define Q6K_NC_KERNEL_YH(NAME, NCOLS, NDST)                                    \
        Q6K_NC_KERNEL_YH_D(NAME, NCOLS, NDST, block_q_6_K_weights_flat_h)

#define Q6K_NC_KERNEL_YH_D(NAME, NCOLS, NDST, DEQ)                             \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global half * src1, ulong offset1,                                     \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global half*)((global char*)src1 + offset1);                       \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    /* the column chunk may be carried by the grid (dim 1) instead of by       \
       repeated launches; dim 1 is one group wide in the launch-per-chunk      \
       mode, so this is the identity there */                                  \
    col0 += get_group_id(1) * (NCOLS);                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global half  * yy         = (global half  *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    half4 yv0[(NCOLS)], yv1[(NCOLS)], yv2[(NCOLS)], yv3[(NCOLS)];              \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            int cc = col0 + (c < ncol_c ? c : ncol_c - 1);                     \
            global half * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;          \
            yv0[c] = vload4(0, y +  0);                                        \
            yv1[c] = vload4(0, y + 32);                                        \
            yv2[c] = vload4(0, y + 64);                                        \
            yv3[c] = vload4(0, y + 96);                                        \
        }                                                                      \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                continue;                                                      \
            }                                                                  \
            half4 a0, a1, a2, a3;                                              \
            DEQ(                                                               \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0, &a0, &a1, &a2, &a3);                           \
            for (int c = 0; c < (NCOLS); c++) {                                \
                half4 p = yv0[c]*a0 + yv1[c]*a1 + yv2[c]*a2 + yv3[c]*a3;       \
                sumf[row*(NCOLS) + c] += (float)(p.s0 + p.s1) +                \
                                         (float)(p.s2 + p.s3);                 \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

// same tile as the default nc4yh2, cheaper dequant -- the A/B for that change
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH_D(kernel_mul_mv_q6_K_f32_flat_nc4yh2b, 4, 2, block_q_6_K_weights_flat_h2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH_D(kernel_mul_mv_q6_K_f32_flat_nc2yh8b, 2, 8, block_q_6_K_weights_flat_h2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc2yh, 2, 8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc4yh, 4, 8)

// 8 columns at NDST=2: halves the weight passes at n=16 (4 -> 2). The f32
// activation-hoisting kernel spilled at 8 columns (128 registers for yv alone),
// but half activations make yv 64, and NDST=2 keeps the accumulators at 16, so
// the footprint lands near 88 -- under the ~104 that collapsed before.
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc8yh2, 8, 2)

// NDST=16 doubles the rows per subgroup, which halves the number of subgroups
// and so halves A again -- the model puts n=16 at 39ms. It needs 64
// accumulators though, so this one is on the edge of spilling; measure before
// trusting it (nc8h at 104 registers collapsed to 5.2 SECONDS).
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc4yh16, 4, 16)

// NDST=4 and 2: the traffic model says these are worse (A goes as 1/NDST), but
// the LDS experiment showed the activations are already served from cache, so
// what NDST really buys is fewer accumulators -- 16 and 8 floats against 32.
// If this kernel is occupancy-bound rather than traffic-bound, less is more.
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc4yh4, 4, 4)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YH(kernel_mul_mv_q6_K_f32_flat_nc4yh2, 4, 2)

//------------------------------------------------------------------------------
// Weight-hoisted, half throughout: one weight pass over all NCOLS columns.
//
// The NDST sweep settled what is real. NDST=2 quadruples A over NDST=8 and is
// still 4-5% *faster* (n=8 33.80 -> 32.52, n=16 68.17 -> 64.97ms), so the
// activation term is served from cache and does not belong in the cost. What is
// left is the weights, and those cannot be cached -- 319MB per pass -- yet the
// chunked kernel reads them ceil(n/4) times: four passes at n=16.
//
// So spend the freed budget on columns instead of rows. Hoisting the weights
// (NDST=2) keeps only one column's activations live, 16 registers regardless of
// NCOLS, so NCOLS=16 costs sumf 32 + av 16 + y 8 = 56 -- less than the chunked
// kernel's 72 -- while cutting the weight passes from four to one.
//
// The f32 version of this shape lost (106.5ms against the chunked 81.8 at
// n=16), which is what motivated chunking in the first place. Half changes the
// arithmetic: av drops from 32 registers to 16 and y from 16 to 8.
//------------------------------------------------------------------------------
#define Q6K_NC_KERNEL_WHOIST_H(NAME, NCOLS, NDST)                              \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global half * src1, ulong offset1,                                     \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global half*)((global char*)src1 + offset1);                       \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global half  * yy         = (global half  *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    half4 av[(NDST)*4];                                                        \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                av[row*4+0] = (half4)0.f; av[row*4+1] = (half4)0.f;            \
                av[row*4+2] = (half4)0.f; av[row*4+3] = (half4)0.f;            \
                continue;                                                      \
            }                                                                  \
            block_q_6_K_weights_flat_h(                                        \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0,                                                \
                &av[row*4+0], &av[row*4+1], &av[row*4+2], &av[row*4+3]);       \
        }                                                                      \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            int cc = col0 + (c < ncol_c ? c : ncol_c - 1);                     \
            global half * y = yy + cc*ne10 + ib * QK_K + 128*ip + l0;          \
            half4 y0 = vload4(0, y +  0);                                      \
            half4 y1 = vload4(0, y + 32);                                      \
            half4 y2 = vload4(0, y + 64);                                      \
            half4 y3 = vload4(0, y + 96);                                      \
            for (int row = 0; row < (NDST); row++) {                           \
                half4 p = y0*av[row*4+0] + y1*av[row*4+1]                      \
                        + y2*av[row*4+2] + y3*av[row*4+3];                     \
                sumf[row*(NCOLS) + c] += (float)(p.s0 + p.s1) +                \
                                         (float)(p.s2 + p.s3);                 \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_WHOIST_H(kernel_mul_mv_q6_K_f32_flat_nc8wh, 8, 2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_WHOIST_H(kernel_mul_mv_q6_K_f32_flat_nc16wh, 16, 2)

//------------------------------------------------------------------------------
// Same, but the activation block is staged in local memory and shared by every
// subgroup in the work-group.
//
// Writing the totals out shows why this is the only lever left:
//
//     A_total = (n/NCOLS) * (ne01/NDST) * NCOLS * ne00 * s = n*ne01*ne00*s / NDST
//     W_total = (n/NCOLS) * W
//
// The activations depend only on NDST and the weights only on NCOLS, while the
// accumulators NDST*NCOLS are one shared budget. Minimising the sum at 32
// accumulators (n=16, s=2, W=319MB) gives x* = sqrt(12440/159.5) = 8.8, i.e.
// NDST 8 with NCOLS 4 -- exactly what already runs. Inside that budget there is
// nothing left; step 9 took the one free win by halving s.
//
// So raise the *effective* NDST instead. Every subgroup in a work-group reads
// the same activations, and there are N_SIMDGROUP of them, so staging the block
// once in local memory divides A by N_SIMDGROUP at no accumulator cost. (Merely
// raising N_SIMDGROUP does nothing, and the earlier 2->4 experiment measuring
// flat is exactly what the model predicts: the subgroup count ne01/NDST, and so
// A, does not change. The sharing has to be explicit.)
//
// Staging is per BLOCK_STRIDE group rather than the whole column, which keeps
// local memory at NCOLS*BLOCK_STRIDE*QK_K halves (8KB at NCOLS=4) instead of
// scaling with ne00. The cooperative load is also better shaped than the
// per-lane reads it replaces: consecutive work-items take consecutive elements.
//------------------------------------------------------------------------------
#define Q6K_NC_KERNEL_YHL(NAME, NCOLS, NDST)                                   \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global half * src1, ulong offset1,                                     \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global half*)((global char*)src1 + offset1);                       \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    local half ylds[(NCOLS)*BLOCK_STRIDE*QK_K];                                \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global half  * yy         = (global half  *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    int lid = get_local_id(1)*get_local_size(0) + get_local_id(0);             \
    int lsz = get_local_size(0)*get_local_size(1);                             \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    half4 yv0[(NCOLS)], yv1[(NCOLS)], yv2[(NCOLS)], yv3[(NCOLS)];              \
                                                                               \
    for (int ib0 = 0; ib0 < nb; ib0 += BLOCK_STRIDE) {                         \
        /* wait for every subgroup to finish reading the previous group */     \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
        for (int t = lid; t < (NCOLS)*BLOCK_STRIDE*QK_K; t += lsz) {           \
            int j   = t % QK_K;                                                \
            int r2_ = t / QK_K;                                                \
            int blk = r2_ % BLOCK_STRIDE;                                      \
            int c   = r2_ / BLOCK_STRIDE;                                      \
            int cc  = col0 + (c < ncol_c ? c : ncol_c - 1);                    \
            int ibx = ib0 + blk;                                               \
            ylds[t] = (ibx < nb) ? yy[cc*ne10 + ibx*QK_K + j] : (half)0.f;     \
        }                                                                      \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
                                                                               \
        int ib = ib0 + ix;                                                     \
        if (ib < nb) {                                                         \
            for (int c = 0; c < (NCOLS); c++) {                                \
                local half * y = ylds + ((c*BLOCK_STRIDE)+ix)*QK_K + 128*ip + l0; \
                yv0[c] = vload4(0, y +  0);                                    \
                yv1[c] = vload4(0, y + 32);                                    \
                yv2[c] = vload4(0, y + 64);                                    \
                yv3[c] = vload4(0, y + 96);                                    \
            }                                                                  \
            for (int row = 0; row < (NDST); row++) {                           \
                if (first_row + row >= ne01) {                                 \
                    continue;                                                  \
                }                                                              \
                half4 a0, a1, a2, a3;                                          \
                block_q_6_K_weights_flat_h(                                    \
                    blk_ql + row*nb*128, blk_qh + row*nb*64,                   \
                    blk_scales + row*nb*16, blk_d + row*nb,                    \
                    ib, ip, is, l0, &a0, &a1, &a2, &a3);                       \
                for (int c = 0; c < (NCOLS); c++) {                            \
                    half4 p = yv0[c]*a0 + yv1[c]*a1 + yv2[c]*a2 + yv3[c]*a3;   \
                    sumf[row*(NCOLS) + c] += (float)(p.s0 + p.s1) +            \
                                             (float)(p.s2 + p.s3);             \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YHL(kernel_mul_mv_q6_K_f32_flat_nc4yhl, 4, 8)

//------------------------------------------------------------------------------
// Sliced column hoisting -- the one structural variant the three failed
// column-widening attempts never tried.
//
// Every one of them died the same way. Fitting the measured times of the
// working kernels (one weight pass, NDST=8) to F + NCOLS*c gives
//
//     n=2 11.86ms, n=4 17.04ms  ->  c = 2.59 ms/column, F = 6.68 ms/pass
//
// so at n=16 the four nc4 passes cost 4*F + 16*c = 26.7 + 41.4 = 68ms. Folding
// the passes into one should leave 6.7 + 41.4 = 48ms, a quarter off. It never
// did: measured per column, nc4 5.08, nc8 5.94, nc16 6.66 ms/col -- c *grows*
// with NCOLS and eats the whole saving. The cause is the hoist itself. YH holds
// yv0..yv3[NCOLS], the four 32-element quarters of a block for every column, so
// the activation hoist alone is 4*NCOLS half4 = 128 registers at NCOLS=16.
//
// But those four quarters are never live at the same time: a0 only ever meets
// yv0. So hoist one quarter at a time and the hoist costs NCOLS half4, not
// 4*NCOLS -- 32 registers at NCOLS=16 instead of 128. The weights move the
// other way, hoisted across the quarter loop (NDST*4 half4 = 16 at NDST=2), so
// each block is still dequantised once for all NCOLS columns and the weight
// pass count stays at 1. Footprint at NCOLS=16, NDST=2: sumf 32 + yv 32 +
// aw 16 = 80, under the ~104 where this chip falls off the cliff.
//
// The activation loads are unchanged in number -- 4*NCOLS per block per
// subgroup either way, the same total as four narrower passes -- so if c really
// is set by register pressure and not by the loads, this is where it shows.
//------------------------------------------------------------------------------
#define Q6K_NC_KERNEL_YHS(NAME, NCOLS, NDST)                                   \
kernel void NAME(                                                              \
        global uchar * src0_ql, global uchar * src0_qh,                        \
        global char * src0_s, global half * src0_d,                            \
        global half * src1, ulong offset1,                                     \
        global float * dst, ulong offsetd,                                     \
        int ne00, int ne01, int ne02, int ne10, int ne12, int ne0, int ne1,    \
        int r2, int r3, int ncol, int col0) {                                  \
    src1 = (global half*)((global char*)src1 + offset1);                       \
    dst  = (global float*)((global char*)dst  + offsetd);                      \
                                                                               \
    int nb = ne00/QK_K;                                                        \
    int r0 = get_group_id(0);                                                  \
    int im = get_group_id(2);                                                  \
    int i12 = im%ne12;                                                         \
    int i13 = im/ne12;                                                         \
                                                                               \
    int first_row = (N_SIMDGROUP * r0 + get_sub_group_id()) * (NDST);          \
    ulong offset_src0 = first_row*nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02); \
                                                                               \
    global uchar * blk_ql     = (global uchar *) src0_ql + offset_src0 * 128;  \
    global uchar * blk_qh     = (global uchar *) src0_qh + offset_src0 * 64;   \
    global char  * blk_scales = (global char  *) src0_s  + offset_src0 * 16;   \
    global half  * blk_d      = (global half  *) src0_d  + offset_src0;        \
    global half  * yy         = (global half  *) src1    + im*ne00*ne1;        \
                                                                               \
    int tid = get_sub_group_local_id()%(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ix  = get_sub_group_local_id()/(N_SIMDWIDTH/BLOCK_STRIDE);             \
    int ip  = tid/8;                                                           \
    int il  = tid%8;                                                           \
    int l0  = 4*il;                                                            \
    int is  = 8*ip + l0/16;                                                    \
                                                                               \
    float sumf[(NDST)*(NCOLS)];                                                \
    for (int i = 0; i < (NDST)*(NCOLS); i++) {                                 \
        sumf[i] = 0.f;                                                         \
    }                                                                          \
                                                                               \
    int rem    = ncol - col0;                                                  \
    int ncol_c = rem < 1 ? 1 : (rem > (NCOLS) ? (NCOLS) : rem);                \
                                                                               \
    /* the whole point: one quarter of a block, all NCOLS columns */           \
    half4 yv[(NCOLS)];                                                         \
    half4 aw[(NDST)*4];                                                        \
                                                                               \
    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {                           \
        for (int row = 0; row < (NDST); row++) {                               \
            if (first_row + row >= ne01) {                                     \
                continue;                                                      \
            }                                                                  \
            block_q_6_K_weights_flat_h(                                        \
                blk_ql + row*nb*128, blk_qh + row*nb*64,                       \
                blk_scales + row*nb*16, blk_d + row*nb,                        \
                ib, ip, is, l0,                                                \
                &aw[row*4+0], &aw[row*4+1], &aw[row*4+2], &aw[row*4+3]);       \
        }                                                                      \
        global half * yb = yy + col0*ne10 + ib*QK_K + 128*ip + l0;             \
        for (int q = 0; q < 4; q++) {                                          \
            for (int c = 0; c < (NCOLS); c++) {                                \
                int cc = c < ncol_c ? c : ncol_c - 1;                          \
                yv[c] = vload4(0, yb + cc*ne10 + 32*q);                        \
            }                                                                  \
            for (int row = 0; row < (NDST); row++) {                           \
                half4 a = aw[row*4+q];                                         \
                for (int c = 0; c < (NCOLS); c++) {                            \
                    half4 p = yv[c]*a;                                         \
                    sumf[row*(NCOLS) + c] += (float)(p.s0 + p.s1) +            \
                                             (float)(p.s2 + p.s3);             \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    for (int row = 0; row < (NDST); row++) {                                   \
        for (int c = 0; c < (NCOLS); c++) {                                    \
            float tot = sub_group_reduce_add(sumf[row*(NCOLS) + c]);           \
            if (get_sub_group_local_id() == 0 && first_row + row < ne01 && c < ncol_c) { \
                dst[(col0 + c)*ne0 + im*ne0*ne1 + first_row + row] = tot;      \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YHS(kernel_mul_mv_q6_K_f32_flat_nc8yhs, 8, 2)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
Q6K_NC_KERNEL_YHS(kernel_mul_mv_q6_K_f32_flat_nc16yhs, 16, 2)
