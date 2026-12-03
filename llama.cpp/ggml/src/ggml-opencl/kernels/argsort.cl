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

#define SWAP(x, y, T) { T tmp = (x); (x) = (y); (y) = tmp; }

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

kernel void kernel_argsort_f32_i32(
    global float * src0,
    ulong          offset0,
    global int   * dst,
    ulong          offsetd,
    const int      ne00,
    const int      ne00_pad,
    const int      order,
    local int    * dst_row
) {
    // bitonic sort
    int col = get_local_id(0);
    int row = get_group_id(1);

    if (col >= ne00_pad) {
        return;
    }

    src0 = (global char  *)((global char *)src0 + offset0);
    dst  = (global float *)((global char *)dst  + offsetd);

    global float * x_row = src0 + row * ne00;

    // initialize indices
    dst_row[col] = col;

    barrier(CLK_LOCAL_MEM_FENCE);

    for (int k = 2; k <= ne00_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (dst_row[col] >= ne00 ||
                        (dst_row[ixj] < ne00 && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] < x_row[dst_row[ixj]]))
                    ) {
                        SWAP(dst_row[col], dst_row[ixj], int);
                    }
                } else {
                    if (dst_row[ixj] >= ne00 ||
                        (dst_row[col] < ne00 && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] > x_row[dst_row[ixj]]))
                    ) {
                        SWAP(dst_row[col], dst_row[ixj], int);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // copy the result to dst without the padding
    if (col < ne00) {
        dst[row * ne00 + col] = dst_row[col];
    }
}

//------------------------------------------------------------------------------
// top-k, without sorting the row.
//
// The bitonic argsort above needs the whole (power-of-two padded) row inside one
// work-group, so it caps out at max_workgroup_size and cannot touch a vocab-wide
// row: 151936 pads to 262144. ggml_top_k only asks for the k largest, in no
// particular order, so it does not need a sort at all -- k passes of a plain
// max-reduction work at any row length.
//
// Each pass takes the largest element that is strictly smaller than the previous
// winner, ordering by (value, index) lexicographically so ties are broken
// deterministically and no masking buffer is needed.
#define TOPK_WG 64

kernel void kernel_top_k_f32_i32(
        global const float * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int k
) {
    src0 = (global const float *)((global const char *)src0 + offset0);
    dst  = (global int *)((global char *)dst + offsetd);

    const int row = get_group_id(0);
    const int lid = get_local_id(0);

    global const float * x   = src0 + (long)row * ne00;
    global int         * out = dst  + (long)row * k;

    local float lv[TOPK_WG];
    local int   li[TOPK_WG];

    float prev_v = INFINITY;
    int   prev_i = -1;

    for (int j = 0; j < k; ++j) {
        float best_v = -INFINITY;
        int   best_i = INT_MAX;

        for (int i = lid; i < ne00; i += TOPK_WG) {
            const float v = x[i];
            // skip anything at or before the previous winner in (v, i) order
            if (v > prev_v || (v == prev_v && i <= prev_i)) {
                continue;
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }

        lv[lid] = best_v;
        li[lid] = best_i;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int s = TOPK_WG / 2; s > 0; s >>= 1) {
            if (lid < s) {
                const float ov = lv[lid + s];
                const int   oi = li[lid + s];
                if (ov > lv[lid] || (ov == lv[lid] && oi < li[lid])) {
                    lv[lid] = ov;
                    li[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        prev_v = lv[0];
        prev_i = li[0];

        if (lid == 0) {
            out[j] = prev_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

//------------------------------------------------------------------------------
// Two-stage top-k.
//
// The single-stage kernel above is correct at any row length but launches only
// one work-group per row -- 16 rows is 1024 work-items, and it measured 0.94
// GB/s on a vocab-wide row, 1.6% of roof. Splitting the row as well puts
// nrows*nblocks work-groups in flight.
//
// Stage 1 takes the top-k of each block into scratch. A block is small enough to
// stay in cache, so its k passes cost one DRAM read of the row, not k. Stage 2
// merges the nblocks*k candidates per row. The union of per-block top-k always
// contains the global top-k: an element in the global top-k has at most k-1
// elements above it anywhere, so at most k-1 above it inside its own block.
kernel void kernel_top_k_stage1(
        global const float * src0,
        ulong offset0,
        global float * scratch_v,
        global int   * scratch_i,
        int ioff,
        int ne00,
        int k,
        int nblocks
) {
    src0 = (global const float *)((global const char *)src0 + offset0);
    scratch_i += ioff;

    const int grp = get_group_id(0);
    const int row = grp / nblocks;
    const int blk = grp % nblocks;
    const int lid = get_local_id(0);

    const int chunk = (ne00 + nblocks - 1) / nblocks;
    const int begin = blk * chunk;
    const int end   = min(begin + chunk, ne00);

    global const float * x = src0 + (long)row * ne00;

    local float lv[TOPK_WG];
    local int   li[TOPK_WG];

    float prev_v = INFINITY;
    int   prev_i = -1;

    for (int j = 0; j < k; ++j) {
        float best_v = -INFINITY;
        int   best_i = INT_MAX;

        for (int i = begin + lid; i < end; i += TOPK_WG) {
            const float v = x[i];
            if (v > prev_v || (v == prev_v && i <= prev_i)) {
                continue;
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }

        lv[lid] = best_v;
        li[lid] = best_i;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = TOPK_WG / 2; s > 0; s >>= 1) {
            if (lid < s) {
                const float ov = lv[lid + s];
                const int   oi = li[lid + s];
                if (ov > lv[lid] || (ov == lv[lid] && oi < li[lid])) {
                    lv[lid] = ov;
                    li[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        prev_v = lv[0];
        prev_i = li[0];
        if (lid == 0) {
            // a block shorter than k pads with -INF so it can never win later
            scratch_v[(long)grp * k + j] = (prev_i == INT_MAX) ? -INFINITY : prev_v;
            scratch_i[(long)grp * k + j] = prev_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

kernel void kernel_top_k_stage2(
        global const float * scratch_v,
        global const int   * scratch_i,
        int ioff,
        global int * dst,
        ulong offsetd,
        int ncand,
        int k
) {
    scratch_i += ioff;
    dst = (global int *)((global char *)dst + offsetd);

    const int row = get_group_id(0);
    const int lid = get_local_id(0);

    global const float * cv = scratch_v + (long)row * ncand;
    global const int   * ci = scratch_i + (long)row * ncand;
    global int         * out = dst + (long)row * k;

    local float lv[TOPK_WG];
    local int   li[TOPK_WG];

    float prev_v = INFINITY;
    int   prev_i = -1;

    for (int j = 0; j < k; ++j) {
        float best_v = -INFINITY;
        int   best_i = INT_MAX;

        for (int c = lid; c < ncand; c += TOPK_WG) {
            const float v = cv[c];
            const int   i = ci[c];
            if (i == INT_MAX) {
                continue;
            }
            if (v > prev_v || (v == prev_v && i <= prev_i)) {
                continue;
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }

        lv[lid] = best_v;
        li[lid] = best_i;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = TOPK_WG / 2; s > 0; s >>= 1) {
            if (lid < s) {
                const float ov = lv[lid + s];
                const int   oi = li[lid + s];
                if (ov > lv[lid] || (ov == lv[lid] && oi < li[lid])) {
                    lv[lid] = ov;
                    li[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        prev_v = lv[0];
        prev_i = li[0];
        if (lid == 0) {
            out[j] = prev_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
