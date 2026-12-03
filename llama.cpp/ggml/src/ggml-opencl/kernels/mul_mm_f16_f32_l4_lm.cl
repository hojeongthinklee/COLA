#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define LOAD_VEC_A 4
#define LOAD_VEC_B 4

// BM is overridable for the same reason as BN, but on the other axis. kqv is
// [128, n, 32heads]: at BM=64 that is 2 row-tiles, and even times 32 heads only
// 64 work-groups -- far too few to fill the GPU. Halving BM doubles them.
#ifndef BM
#define BM 64
#endif
// BN/TN are overridable so the same source can be compiled a second time as a
// narrow-N variant (-DBN=16 -DTN=2). Keep (BM*BN)/(TM*TN) == 128: that product
// is the workgroup width, and dropping it to 32 (which is what shrinking BN
// alone does) leaves 3/4 of every 128-wide Adreno wave idle -- the reason the
// q6_K BN=16 kernel lost to running the GEMV N times.
#ifndef BN
#define BN 64
#endif
// BK is deliberately left at 16. Widening it to 64 makes each thread group read
// a full 128-byte line instead of 32 bytes, but local memory goes 3KB -> 12KB
// per workgroup and the occupancy loss more than pays it back (measured 6.93 ->
// 9.64ms on the fc-encoder shape at n=2).
#define BK 16
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 8
#endif

// Split-K variant, for the attention shapes.
//
// kqv is [128, n, 32heads]: two row-tiles, 64 work-groups after the heads, which
// does not fill the GPU. Every other way of making more work-groups here costs
// duplicated activation reads -- B traffic goes as 1/BM, so halving the row tile
// doubles it and loses (measured -2.7%). Splitting K is the exception: each
// split covers a distinct slice of the reduction, so A and B are each still read
// exactly once in total, and the only new traffic is the partial-sum buffer.
//
// Partials are laid out [split][batch][n][m], which is [split][mn] flat with
// mn = nbatch*batch_stride_d, so the existing kernel_splitk_reduce sums them.
// The split boundaries are BK-aligned and clamped to ne00, so a split that lands
// entirely past the end simply contributes zeros.
kernel void kernel_mul_mm_f16_f32_l4_lm_splitk(
    global half4 * src0,
    ulong offset0,
    global float4 * src1,
    ulong offset1,
    global float * partial,

    int ne00,
    int ne01,
    int ne02,
    int ne11,
    int ne12,

    int stride_a,
    int stride_b,
    int stride_d,

    int batch_stride_a,
    int batch_stride_b,
    int batch_stride_d,

    int r2,
    int r3,
    int nsplit
) {
    src0 = (global half4*)((global char*)src0 + offset0);
    src1 = (global float4*)((global char*)src1 + offset1);

    local half  buf_a[BM * BK];
    local float buf_b[BN * BK];

    const int nbatch    = get_global_size(2) / nsplit;
    const int gid2      = get_global_id(2);
    const int batch_idx = gid2 % nbatch;
    const int sk        = gid2 / nbatch;

#ifdef GQA_FOLD
    // see the plain kernel below
    const int i13 = batch_idx / ne02;
    const int i02 = batch_idx % ne02;
    const int i03 = i13 / r3;
    const int batch_idx_a = i03 * ne02 + i02;
    const int ncols = ne11 * r2;
    const int bbase = i13 * ne12 + i02 * r2;
#else
    const int i13 = batch_idx / ne12;
    const int i12 = batch_idx % ne12;
    const int i03 = i13 / r3;
    const int i02 = i12 / r2;
    const int batch_idx_a = i03 * ne02 + i02;
    const int ncols = ne11;
#endif

    const int ir = get_group_id(0);
    const int ic = get_group_id(1);

    const int tid = get_local_id(0);
    const int th_r  = tid % (BM / TM);
    const int th_c  = tid / (BM / TM);

    const int loadr_a = get_local_id(0) % (BK / LOAD_VEC_A);
    const int loadc_a = get_local_id(0) / (BK / LOAD_VEC_A);
    const int loadr_b = get_local_id(0) % (BK / LOAD_VEC_B);
    const int loadc_b = get_local_id(0) / (BK / LOAD_VEC_B);

    const int loadstride_a = get_local_size(0) * LOAD_VEC_A / BK;
    const int loadstride_b = get_local_size(0) * LOAD_VEC_B / BK;

    const int nblk    = (ne00 + BK - 1) / BK;
    const int blk_per = (nblk + nsplit - 1) / nsplit;
    const int kstart  = sk * blk_per * BK;
    const int kend    = min(kstart + blk_per * BK, ne00);

    int pos_a = (batch_idx_a * batch_stride_a + ir * BM * stride_a) / LOAD_VEC_A + kstart / LOAD_VEC_A;
#ifdef GQA_FOLD
    int pos_b = kstart / LOAD_VEC_B;   // batch/column part is per column, see the B load
#else
    int pos_b = (batch_idx   * batch_stride_b + ic * BN * stride_b) / LOAD_VEC_B + kstart / LOAD_VEC_B;
#endif

    float sums[TM * TN];
    half  cache_a[TM];
    float cache_b[TN];

    for (int i = 0; i < TM * TN; i++) {
        sums[i] = 0.0f;
    }

    for (int block = kstart; block < kend; block += BK) {
        for (int l = 0; l < BM; l += loadstride_a) {
            if (ir*BM + loadc_a + l < ne01) {
                const int idx = pos_a + (loadc_a + l) * stride_a / LOAD_VEC_A + loadr_a;
                buf_a[(loadr_a * LOAD_VEC_A + 0) * BM + loadc_a + l] = src0[idx].s0;
                buf_a[(loadr_a * LOAD_VEC_A + 1) * BM + loadc_a + l] = src0[idx].s1;
                buf_a[(loadr_a * LOAD_VEC_A + 2) * BM + loadc_a + l] = src0[idx].s2;
                buf_a[(loadr_a * LOAD_VEC_A + 3) * BM + loadc_a + l] = src0[idx].s3;
            } else {
                buf_a[(loadr_a * LOAD_VEC_A + 0) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 1) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 2) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 3) * BM + loadc_a + l] = 0.0h;
            }
        }

        for (int l = 0; l < BN; l += loadstride_b) {
            if (loadc_b + l >= BN) {
                continue;
            }
#ifdef GQA_FOLD
            const int col = ic*BN + loadc_b + l;
            if (col < ncols) {
                const int h = col / ne11;
                const int t = col - h * ne11;
                const int idx = pos_b + ((bbase + h) * batch_stride_b + t * stride_b) / LOAD_VEC_B + loadr_b;
#else
            if (ic*BN + loadc_b + l < ncols) {
                const int idx = pos_b + (loadc_b + l) * stride_b / LOAD_VEC_B + loadr_b;
#endif
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = src1[idx].s0;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = src1[idx].s1;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = src1[idx].s2;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = src1[idx].s3;
            } else {
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = 0.0h;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        pos_a += BK / LOAD_VEC_A;
        pos_b += BK / LOAD_VEC_B;

        for (int i = 0; i < BK; i++) {
            for (int j = 0; j < TM; j++) {
                cache_a[j] = buf_a[(i) * BM + th_r * TM + j];
            }
            for (int j = 0; j < TN; j++) {
                cache_b[j] = buf_b[(i) * BN + th_c * TN + j];
            }
            for (int cc = 0; cc < TN; cc++) {
                for (int cr = 0; cr < TM; cr++) {
                    const int sums_idx = cc*TM + cr;
                    sums[sums_idx] = mad(convert_float(cache_a[cr]), cache_b[cc], sums[sums_idx]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int dr = ir * BM + th_r * TM;
    const int dc = ic * BN + th_c * TN;

#ifdef GQA_FOLD
    const int nbatch_q = ne12 * (nbatch / ne02);   // partial layout is per Q head, as the reduce expects
    for (int cc = 0; cc < TN; cc++) {
        const int col = dc + cc;
        if (col >= ncols) {
            break;
        }
        const int h = col / ne11;
        const int t = col - h * ne11;
        const long offsets = (long)(sk * nbatch_q + bbase + h) * batch_stride_d + (long)t * stride_d;
        for (int cr = 0; cr < TM; cr++) {
            if (dr + cr < ne01) {
                partial[offsets + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
#else
    const long offsets = (long)(sk * nbatch + batch_idx) * batch_stride_d;

    for (int cc = 0; cc < TN; cc++) {
        for (int cr = 0; cr < TM; cr++) {
            if (dr + cr < ne01 && dc + cc < ne11) {
                partial[offsets + (dc + cc) * stride_d + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
#endif
}

// Sums the split partials into dst. Separate from the q4_0 kernel_splitk_reduce
// only because dst here needs a byte offset, and that one has no offset
// argument (the q4_0 path builds a sub-buffer instead, which would need the
// offset to satisfy the device's base-address alignment).
kernel void kernel_splitk_reduce_offd(
        global const float * partial,
        global float * dst,
        ulong offsetd,
        int mn,
        int nsplit
) {
    dst = (global float*)((global char*)dst + offsetd);
    int j = get_global_id(0);
    if (j >= mn) {
        return;
    }
    float acc = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        acc += partial[(long)s * mn + j];
    }
    dst[j] = acc;
}

kernel void kernel_mul_mm_f16_f32_l4_lm(
    global half4 * src0,
    ulong offset0,
    global float4 * src1,
    ulong offset1,
    global float * dst,
    ulong offsetd,

    int ne00,
    int ne01,
    int ne02,
    int ne11,
    int ne12,

    int stride_a,
    int stride_b,
    int stride_d,

    int batch_stride_a,
    int batch_stride_b,
    int batch_stride_d,

    int r2,
    int r3
) {
    src0 = (global half4*)((global char*)src0 + offset0);
    src1 = (global float4*)((global char*)src1 + offset1);
    dst = (global float*)((global char*)dst + offsetd);

    local half  buf_a[BM * BK];
    local float buf_b[BN * BK];

    const int batch_idx = get_global_id(2);

#ifdef GQA_FOLD
    // Batch z is the KV head; its r2 Q heads sit side by side along N,
    // column c -> (Q head c / ne11, token c % ne11). A (K or V^T) is read
    // once per KV head instead of once per Q head, and 16 tokens x 4 heads
    // fill the 64-wide N tile (16 alone leaves 3/4 of it idle).
    const int i13 = batch_idx / ne02;
    const int i02 = batch_idx % ne02;
    const int i03 = i13 / r3;

    const int batch_idx_a = i03 * ne02 + i02;
    const int ncols = ne11 * r2;
    const int bbase = i13 * ne12 + i02 * r2;   // first Q head (B / dst batch) of this KV head
#else
    const int i13 = batch_idx / ne12;
    const int i12 = batch_idx % ne12;

    const int i03 = i13 / r3;
    const int i02 = i12 / r2;

    const int batch_idx_a = i03 * ne02 + i02;
    const int ncols = ne11;
#endif

    const int ir = get_group_id(0);
    const int ic = get_group_id(1);

    const int tid = get_local_id(0);
    const int th_r  = tid % (BM / TM);
    const int th_c  = tid / (BM / TM);

    const int loadr_a = get_local_id(0) % (BK / LOAD_VEC_A);
    const int loadc_a = get_local_id(0) / (BK / LOAD_VEC_A);
    const int loadr_b = get_local_id(0) % (BK / LOAD_VEC_B);
    const int loadc_b = get_local_id(0) / (BK / LOAD_VEC_B);

    const int loadstride_a = get_local_size(0) * LOAD_VEC_A / BK;
    const int loadstride_b = get_local_size(0) * LOAD_VEC_B / BK;

    int pos_a = (batch_idx_a * batch_stride_a + ir * BM * stride_a) / LOAD_VEC_A;
#ifdef GQA_FOLD
    int pos_b = 0;   // batch/column part is per column, see the B load
#else
    int pos_b = (batch_idx   * batch_stride_b + ic * BN * stride_b) / LOAD_VEC_B;
#endif

    float sums[TM * TN];
    half  cache_a[TM];
    float cache_b[TN];

    for (int i = 0; i < TM * TN; i++) {
        sums[i] = 0.0f;
    }

    for (int block = 0; block < ne00; block += BK) {
        for (int l = 0; l < BM; l += loadstride_a) {
            if (ir*BM + loadc_a + l < ne01) {
                const int idx = pos_a + (loadc_a + l) * stride_a / LOAD_VEC_A + loadr_a;
                buf_a[(loadr_a * LOAD_VEC_A + 0) * BM + loadc_a + l] = src0[idx].s0;
                buf_a[(loadr_a * LOAD_VEC_A + 1) * BM + loadc_a + l] = src0[idx].s1;
                buf_a[(loadr_a * LOAD_VEC_A + 2) * BM + loadc_a + l] = src0[idx].s2;
                buf_a[(loadr_a * LOAD_VEC_A + 3) * BM + loadc_a + l] = src0[idx].s3;
            } else {
                buf_a[(loadr_a * LOAD_VEC_A + 0) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 1) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 2) * BM + loadc_a + l] = 0.0h;
                buf_a[(loadr_a * LOAD_VEC_A + 3) * BM + loadc_a + l] = 0.0h;
            }
        }

        for (int l = 0; l < BN; l += loadstride_b) {
            // loadc_b spans get_local_size(0)/(BK/LOAD_VEC_B) rows, which is 32
            // here; that fits BN=64 but overruns buf_b once BN is narrowed.
            if (loadc_b + l >= BN) {
                continue;
            }
#ifdef GQA_FOLD
            const int col = ic*BN + loadc_b + l;
            if (col < ncols) {
                const int h = col / ne11;
                const int t = col - h * ne11;
                const int idx = pos_b + ((bbase + h) * batch_stride_b + t * stride_b) / LOAD_VEC_B + loadr_b;
#else
            if (ic*BN + loadc_b + l < ncols) {
                const int idx = pos_b + (loadc_b + l) * stride_b / LOAD_VEC_B + loadr_b;
#endif
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = src1[idx].s0;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = src1[idx].s1;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = src1[idx].s2;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = src1[idx].s3;
            } else {
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = 0.0h;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = 0.0h;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        pos_a += BK / LOAD_VEC_A;
        pos_b += BK / LOAD_VEC_B;

        for (int i = 0; i < BK; i++) {
            for (int j = 0; j < TM; j++) {
                cache_a[j] = buf_a[(i) * BM + th_r * TM + j];
            }
            for (int j = 0; j < TN; j++) {
                cache_b[j] = buf_b[(i) * BN + th_c * TN + j];
            }

            for (int cc = 0; cc < TN; cc++) {
                for (int cr = 0; cr < TM; cr++) {
                    const int sums_idx = cc*TM + cr;
                    sums[sums_idx] = mad(convert_float(cache_a[cr]), cache_b[cc], sums[sums_idx]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int dr = ir * BM + th_r * TM;
    const int dc = ic * BN + th_c * TN;

#ifdef GQA_FOLD
    for (int cc = 0; cc < TN; cc++) {
        const int col = dc + cc;
        if (col >= ncols) {
            break;
        }
        const int h = col / ne11;
        const int t = col - h * ne11;
        const long offsets = (long)(bbase + h) * batch_stride_d + (long)t * stride_d;
        for (int cr = 0; cr < TM; cr++) {
            if (dr + cr < ne01) {
                dst[offsets + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
#else
    const int offsets = batch_idx * batch_stride_d;

    for (int cc = 0; cc < TN; cc++) {
        for (int cr = 0; cr < TM; cr++) {
            if (dr + cr < ne01 && dc + cc < ne11) {
                dst[offsets + (dc + cc) * stride_d + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
#endif
}

// Skinny-N GEMM: few columns (ne11 <= SK_NC), long K, one batch -- the Llama-3.1-8B DFlash fc encoder
// (m=4096, k=20480, n = 1 + accepted tokens). Built only as its own program with -DSKINNY, so the
// kernels above compile exactly as before.
//
// The tiled kernel above reads A as BM rows x BK=16 halves (32 bytes per row per step). On that shape
// it ran at 3.8 GB/s (n=4, 44 ms) while the n=1 GEMV (y8: each subgroup walks rows contiguously,
// 512 bytes per row per step) reaches 54 GB/s on the same weight; the tiled rate also swings 3.4x
// between shapes of identical size (4096x20480 44 ms vs 5120x16384 12.9 ms). So this keeps the GEMV
// read pattern and multiplies every A element by all n columns at once: A is still read once.
// B is staged per K-chunk (64 float4 per column) in local memory, shared by the SK_SG subgroups.
#ifdef SKINNY
#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define SK_SUBGROUP_64 __attribute__((qcom_reqd_sub_group_size("half")))
#else
#define SK_SUBGROUP_64
#endif
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// Lane accumulators are SK_R*SK_NC; past 16 they spill (R=4,NC=8: 9.0 ms; R=2,NC=16: 16.3 ms at n=10), and each
// column costs one local read per A element, so R=4, NC=4 is the best per-column rate (n=4: 3.42 ms vs 45 ms tiled).
#ifndef SK_R
#define SK_R 4      // A rows per subgroup
#endif
#ifndef SK_NC
#define SK_NC 4     // columns per block
#endif
#ifndef SK_SG
#define SK_SG 4     // subgroups per work-group
#endif
#define SK_LANES 64 // subgroup width = float4s of K per chunk

SK_SUBGROUP_64
kernel void kernel_mul_mm_f16_f32_skinny(
    global half4 * src0,
    ulong offset0,
    global float4 * src1,
    ulong offset1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01,
    int ne11,
    int stride_a,   // halves between A rows
    int stride_b,   // floats between B columns
    int stride_d    // floats between dst columns
) {
    // columns are processed SK_NC at a time, one block per get_group_id(1); A is re-read per block
    const int cb = get_group_id(1);
    src0 = (global half4 *)((global char *)src0 + offset0);
    src1 = (global float4 *)((global char *)src1 + offset1) + (size_t)cb * SK_NC * (stride_b / 4);
    dst  = (global float *)((global char *)dst + offsetd) + (size_t)cb * SK_NC * stride_d;
    ne11 -= cb * SK_NC;

    local float4 bl[SK_NC * SK_LANES];

    const int lane = get_sub_group_local_id();
    const int sg   = get_sub_group_id();
    const int tid  = get_local_id(0);
    const int row0 = (get_group_id(0) * SK_SG + sg) * SK_R;

    const int k4   = ne00 / 4;
    const int sa4  = stride_a / 4;
    const int sb4  = stride_b / 4;

    float acc[SK_R][SK_NC];
    #pragma unroll
    for (int j = 0; j < SK_R; ++j) {
        #pragma unroll
        for (int c = 0; c < SK_NC; ++c) {
            acc[j][c] = 0.0f;
        }
    }

    for (int kc = 0; kc < k4; kc += SK_LANES) {
        // stage B[kc .. kc+63] for every column
        for (int e = tid; e < SK_NC * SK_LANES; e += SK_SG * SK_LANES) {
            const int c = e / SK_LANES;
            const int i = kc + e % SK_LANES;
            bl[e] = (c < ne11 && i < k4) ? src1[c * sb4 + i] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int i = kc + lane;
        if (i < k4) {
            float4 a[SK_R];
            #pragma unroll
            for (int j = 0; j < SK_R; ++j) {
                const int r = row0 + j;
                a[j] = r < ne01 ? convert_float4(src0[r * sa4 + i]) : (float4)(0.0f);
            }
            // no ne11 test here: columns past ne11 were staged as zeros, and a runtime test inside this
            // loop kept acc[][] out of registers (spilled, ~61 ms per column on the 8B shape)
            #pragma unroll
            for (int c = 0; c < SK_NC; ++c) {
                const float4 b = bl[c * SK_LANES + lane];
                #pragma unroll
                for (int j = 0; j < SK_R; ++j) {
                    acc[j][c] += dot(a[j], b);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int c = 0; c < SK_NC; ++c) {
        #pragma unroll
        for (int j = 0; j < SK_R; ++j) {
            const float s = sub_group_reduce_add(acc[j][c]);
            const int   r = row0 + j;
            if (lane == 0 && r < ne01 && c < ne11) {
                dst[c * stride_d + r] = s;
            }
        }
    }
}
#endif // SKINNY
