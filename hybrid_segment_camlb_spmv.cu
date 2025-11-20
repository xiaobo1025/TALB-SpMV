// hybrid_segment_camlb_spmv.cu
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

// ====== CUDA error check 宏 ======
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// ====== 基础数据结构 ======
struct CsrMatrix {
    int rows;
    int cols;
    int nnz;
    int   *d_rowptr;   // device
    int   *d_colind;   // device
    double *d_vals;    // device
};

struct ReorderedTiles {
    int num_tiles;                      // tile 数量
    std::vector<int>    tile_ptr;       // 大小 = num_tiles + 1
    std::vector<int>    row_idx;        // 大小 = nnz_heavy
    std::vector<int>    col_idx;        // 大小 = nnz_heavy
    std::vector<double> vals;           // 大小 = nnz_heavy
};

// ====== 把 host 侧 CSR 拷到 device ======
void createCsrOnDevice(
    const std::vector<int>    &h_rowptr,
    const std::vector<int>    &h_colind,
    const std::vector<double> &h_vals,
    int rows, int cols,
    CsrMatrix &A)
{
    assert((int)h_rowptr.size() == rows + 1);
    assert((int)h_colind.size() == (int)h_vals.size());
    int nnz = (int)h_vals.size();

    A.rows = rows;
    A.cols = cols;
    A.nnz  = nnz;

    CUDA_CHECK(cudaMalloc(&A.d_rowptr, (rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&A.d_colind, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&A.d_vals,   nnz * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(A.d_rowptr, h_rowptr.data(),
                          (rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(A.d_colind, h_colind.data(),
                          nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(A.d_vals,   h_vals.data(),
                          nnz * sizeof(double), cudaMemcpyHostToDevice));
}

// ====== baseline: 每线程一行（只用于 sanity check） ======
__global__ void csr_spmv_thread_per_row_kernel(
    int num_rows,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    int row_start = rowptr[row];
    int row_end   = rowptr[row + 1];

    double sum = 0.0;
    for (int j = row_start; j < row_end; ++j) {
        int col = colind[j];
        sum += vals[j] * x[col];
    }
    y[row] = sum;
}

void csr_spmv_thread_per_row(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y)
{
    int rows = A.rows;
    int block_dim = 256;
    int grid_dim  = (rows + block_dim - 1) / block_dim;

    csr_spmv_thread_per_row_kernel<<<grid_dim, block_dim>>>(
        rows,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y);

    CUDA_CHECK(cudaGetLastError());
}

// ====== baseline: 每 warp 一行（支持 Hybrid，允许跳过 heavy 行） ======
__global__ void csr_spmv_warp_per_row_kernel(
    int num_rows,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y,
    const unsigned char * __restrict__ is_heavy)   // 为 nullptr 时不跳过
{
    const int warp_size        = 32;
    const int warp_id_in_block = threadIdx.x / warp_size;
    const int lane             = threadIdx.x & (warp_size - 1);
    const int warps_per_block  = blockDim.x / warp_size;

    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    const int row            = global_warp_id;  // 一 warp 一行
    if (row >= num_rows) return;

    // 若 row 是 heavy 行，则交给 Segment-CAMLB 处理，这里直接跳过
    if (is_heavy && is_heavy[row]) return;

    const int row_start = rowptr[row];
    const int row_end   = rowptr[row + 1];

    double sum = 0.0;
    for (int j = row_start + lane; j < row_end; j += warp_size) {
        int col = colind[j];
        sum += vals[j] * x[col];
    }

    unsigned mask = 0xffffffff;
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(mask, sum, offset);
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

void csr_spmv_warp_per_row(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y,
    const unsigned char *d_is_heavy)   // 纯 baseline 时传 nullptr
{
    int rows = A.rows;
    const int warp_size       = 32;
    const int warps_per_block = 4;
    const int block_dim       = warp_size * warps_per_block;

    int num_warps = rows;
    int grid_dim  = (num_warps + warps_per_block - 1) / warps_per_block;

    csr_spmv_warp_per_row_kernel<<<grid_dim, block_dim>>>(
        rows,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y,
        d_is_heavy);

    CUDA_CHECK(cudaGetLastError());
}

// ====== heavy 行分类：按每行 nnz 数判断 ======
void classify_rows_by_nnz(
    const std::vector<int> &rowptr,
    double heavy_factor,                 // 比如 4.0 => 大于 4×平均 nnz 的行算 heavy
    std::vector<int> &heavy_rows,
    std::vector<unsigned char> &is_heavy)
{
    int rows = (int)rowptr.size() - 1;
    is_heavy.assign(rows, 0);
    heavy_rows.clear();

    // 先求每行 nnz 和平均 nnz
    std::vector<int> nnz_per_row(rows);
    long long total_nnz = 0;
    for (int i = 0; i < rows; ++i) {
        int nnz = rowptr[i + 1] - rowptr[i];
        nnz_per_row[i] = nnz;
        total_nnz += nnz;
    }
    double avg_nnz = (rows > 0) ? (double)total_nnz / rows : 0.0;
    double threshold = avg_nnz * heavy_factor;

    for (int i = 0; i < rows; ++i) {
        if ((double)nnz_per_row[i] >= threshold) {
            is_heavy[i] = 1;
            heavy_rows.push_back(i);
        }
    }

    // 保底：如果一个 heavy 行都没有，把 nnz 最大的那一行当 heavy
    if (heavy_rows.empty() && rows > 0) {
        int best = 0;
        for (int i = 1; i < rows; ++i) {
            if (nnz_per_row[i] > nnz_per_row[best]) best = i;
        }
        is_heavy[best] = 1;
        heavy_rows.push_back(best);
    }
}

// ====== 只针对 heavy 行做 segment-aware 重排 + 均匀 tile 划分 ======
ReorderedTiles build_segment_tiles_for_heavy(
    const std::vector<int>    &h_rowptr,
    const std::vector<int>    &h_colind,
    const std::vector<double> &h_vals,
    const std::vector<int>    &heavy_rows,  // 只处理这些行
    int rows,
    int cols,
    int seg_elems,      // 例如 16 => 128B for double
    int num_tiles_hint) // 希望的 tile 数
{
    ReorderedTiles rt;
    if (heavy_rows.empty()) {
        rt.num_tiles = 0;
        return rt;
    }

    // 统计 heavy 行总 nnz
    int nnz = 0;
    for (int r : heavy_rows) {
        nnz += (h_rowptr[r + 1] - h_rowptr[r]);
    }
    if (nnz == 0) {
        rt.num_tiles = 0;
        return rt;
    }

    int num_tiles = num_tiles_hint;
    if (num_tiles > nnz) num_tiles = nnz;
    if (num_tiles <= 0)  num_tiles = 1;

    rt.num_tiles = num_tiles;

    std::vector<int> nnz_row(nnz);
    std::vector<int> nnz_col(nnz);
    std::vector<double> nnz_val(nnz);
    std::vector<int> nnz_seg(nnz);

    int cursor = 0;
    for (int r : heavy_rows) {
        int start = h_rowptr[r];
        int end   = h_rowptr[r + 1];
        for (int j = start; j < end; ++j) {
            nnz_row[cursor] = r;
            int col         = h_colind[j];
            nnz_col[cursor] = col;
            nnz_val[cursor] = h_vals[j];
            nnz_seg[cursor] = col / seg_elems;  // segment id
            ++cursor;
        }
    }
    assert(cursor == nnz);

    std::vector<int> order(nnz);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) {
                  if (nnz_seg[a] != nnz_seg[b])
                      return nnz_seg[a] < nnz_seg[b];
                  // 同一 segment 内再按 row 排序，方便 atomic 聚合
                  return nnz_row[a] < nnz_row[b];
              });

    rt.row_idx.resize(nnz);
    rt.col_idx.resize(nnz);
    rt.vals.resize(nnz);
    for (int k = 0; k < nnz; ++k) {
        int j = order[k];
        rt.row_idx[k] = nnz_row[j];
        rt.col_idx[k] = nnz_col[j];
        rt.vals[k]    = nnz_val[j];
    }

    // 均匀 nnz 划分成 num_tiles 个 tile
    rt.tile_ptr.resize(num_tiles + 1);
    rt.tile_ptr[0] = 0;
    int base = nnz / num_tiles;
    int rem  = nnz % num_tiles;
    for (int t = 0; t < num_tiles; ++t) {
        int len = base + (t < rem ? 1 : 0);
        rt.tile_ptr[t + 1] = rt.tile_ptr[t] + len;
    }
    return rt;
}

// ====== Segment-CAMLB kernel：一 warp 一 tile，atomicAdd 到 y[row] ======
__global__ void segcamlb_spmv_warp_per_tile_kernel(
    int num_tiles,
    const int * __restrict__ tile_ptr,
    const int * __restrict__ row_idx,
    const int * __restrict__ col_idx,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    const int warp_size        = 32;
    const int warp_id_in_block = threadIdx.x / warp_size;
    const int lane             = threadIdx.x & (warp_size - 1);
    const int warps_per_block  = blockDim.x / warp_size;

    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    const int tile_id        = global_warp_id;
    if (tile_id >= num_tiles) return;

    int s = tile_ptr[tile_id];
    int e = tile_ptr[tile_id + 1];
    if (s >= e) return;

    for (int j = s + lane; j < e; j += warp_size) {
        int row = row_idx[j];
        int col = col_idx[j];
        double v = vals[j];
        double contrib = v * x[col];
        atomicAdd(&y[row], contrib);
    }
}

void segcamlb_spmv_warp_per_tile(
    const ReorderedTiles &rt,
    const int *d_tile_ptr,
    const int *d_row_idx,
    const int *d_col_idx,
    const double *d_vals,
    const double *d_x,
    double *d_y)
{
    int num_tiles = rt.num_tiles;
    if (num_tiles <= 0) return;

    const int warp_size       = 32;
    const int warps_per_block = 4;
    const int block_dim       = warp_size * warps_per_block;
    const int grid_dim        = (num_tiles + warps_per_block - 1) / warps_per_block;

    segcamlb_spmv_warp_per_tile_kernel<<<grid_dim, block_dim>>>(
        num_tiles,
        d_tile_ptr,
        d_row_idx,
        d_col_idx,
        d_vals,
        d_x,
        d_y);

    CUDA_CHECK(cudaGetLastError());
}

// ====== 通用计时工具 ======
template <typename KernelFunc>
float benchmark_kernel(KernelFunc func,
                       int warmup_iters = 10,
                       int iters = 100)
{
    for (int i = 0; i < warmup_iters; ++i) {
        func();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        func();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms / iters;
}

// ====== 构造 heavy-tailed 稀疏矩阵 ======
void build_skewed_csr_matrix(
    int rows, int cols,
    double heavy_frac,
    int heavy_nnz_per_row,
    int light_nnz_per_row,
    std::vector<int> &h_rowptr,
    std::vector<int> &h_colind,
    std::vector<double> &h_vals)
{
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> col_dist(0, cols - 1);

    int heavy_rows = static_cast<int>(rows * heavy_frac);
    if (heavy_rows <= 0) heavy_rows = 1;

    h_rowptr.resize(rows + 1);
    h_rowptr[0] = 0;

    std::vector<int> nnz_per_row(rows);
    for (int i = 0; i < rows; ++i) {
        if (i < heavy_rows) {
            nnz_per_row[i] = heavy_nnz_per_row;
        } else {
            nnz_per_row[i] = light_nnz_per_row;
        }
    }

    for (int i = 0; i < rows; ++i) {
        h_rowptr[i + 1] = h_rowptr[i] + nnz_per_row[i];
    }

    int nnz = h_rowptr[rows];
    h_colind.resize(nnz);
    h_vals.resize(nnz);

    int idx = 0;
    for (int i = 0; i < rows; ++i) {
        int count = nnz_per_row[i];

        std::unordered_set<int> cols_set;
        while ((int)cols_set.size() < count) {
            int c = col_dist(rng);
            cols_set.insert(c);
        }

        std::vector<int> cols_vec(cols_set.begin(), cols_set.end());
        std::sort(cols_vec.begin(), cols_vec.end());

        for (int k = 0; k < count; ++k) {
            h_colind[idx] = cols_vec[k];
            h_vals[idx]   = 1.0;  // 简化：全部设置为 1.0
            ++idx;
        }
    }
}

// ====== main：先跑 4x4 sanity，再跑 heavy-tailed benchmark ======
int main()
{
    // ------------ 1. 小 4x4 矩阵 sanity check ------------
    // [10  0  0  0]
    // [ 0 20  0  0]
    // [ 0  0 30 40]
    // [ 0  0  0 50]
    {
        std::vector<int>    h_rowptr = {0, 1, 2, 4, 5};
        std::vector<int>    h_colind = {0, 1, 2, 3, 3};
        std::vector<double> h_vals   = {10.0, 20.0, 30.0, 40.0, 50.0};
        int rows = 4, cols = 4;

        CsrMatrix A;
        createCsrOnDevice(h_rowptr, h_colind, h_vals, rows, cols, A);

        std::vector<double> h_x = {1.0, 2.0, 3.0, 4.0};
        double *d_x, *d_y_thread, *d_y_warp, *d_y_hybrid;
        CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_y_thread, rows * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_y_warp,   rows * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_y_hybrid, rows * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(double),
                              cudaMemcpyHostToDevice));

        // thread-per-row baseline
        csr_spmv_thread_per_row(A, d_x, d_y_thread);
        std::vector<double> h_y_thread(rows);
        CUDA_CHECK(cudaMemcpy(h_y_thread.data(), d_y_thread,
                              rows * sizeof(double), cudaMemcpyDeviceToHost));

        // warp-per-row baseline（不区分 heavy）：
        csr_spmv_warp_per_row(A, d_x, d_y_warp, /*d_is_heavy=*/nullptr);
        std::vector<double> h_y_warp(rows);
        CUDA_CHECK(cudaMemcpy(h_y_warp.data(), d_y_warp,
                              rows * sizeof(double), cudaMemcpyDeviceToHost));

        printf("Thread-per-row y = [ ");
        for (int i = 0; i < rows; ++i) printf("%g ", h_y_thread[i]);
        printf("]\n");

        printf("Warp-per-row   y = [ ");
        for (int i = 0; i < rows; ++i) printf("%g ", h_y_warp[i]);
        printf("]\n");

        bool ok = true;
        for (int i = 0; i < rows; ++i) {
            double diff = std::abs(h_y_thread[i] - h_y_warp[i]);
            if (diff > 1e-9) {
                ok = false;
                printf("Mismatch at row %d: thread=%g, warp=%g\n",
                       i, h_y_thread[i], h_y_warp[i]);
            }
        }
        if (ok) {
            printf("Results match between thread-per-row and warp-per-row ✅\n");
        }

        // 做一个 mini hybrid：按 nnz 分类 heavy 行 + Segment-CAMLB
        std::vector<int> heavy_rows;
        std::vector<unsigned char> is_heavy;
        classify_rows_by_nnz(h_rowptr, /*heavy_factor=*/4.0,
                             heavy_rows, is_heavy);

        printf("Mini example heavy rows: ");
        for (int r : heavy_rows) printf("%d ", r);
        printf("\n");

        // 上传 is_heavy
        unsigned char *d_is_heavy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_is_heavy, rows * sizeof(unsigned char)));
        CUDA_CHECK(cudaMemcpy(d_is_heavy, is_heavy.data(),
                              rows * sizeof(unsigned char),
                              cudaMemcpyHostToDevice));

        // host 构建 heavy 行的 segment tiles
        ReorderedTiles rt_heavy = build_segment_tiles_for_heavy(
            h_rowptr, h_colind, h_vals,
            heavy_rows,
            rows, cols,
            /*seg_elems=*/16,
            /*num_tiles_hint=*/2);

        int num_tiles_small = rt_heavy.num_tiles;
        int nnz_heavy_small = (int)rt_heavy.row_idx.size();

        int *d_tile_ptr_small = nullptr;
        int *d_row_idx_small  = nullptr;
        int *d_col_idx_small  = nullptr;
        double *d_vals_small  = nullptr;

        if (num_tiles_small > 0) {
            CUDA_CHECK(cudaMalloc(&d_tile_ptr_small,
                                  (num_tiles_small + 1) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_row_idx_small,
                                  nnz_heavy_small * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_col_idx_small,
                                  nnz_heavy_small * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_vals_small,
                                  nnz_heavy_small * sizeof(double)));

            CUDA_CHECK(cudaMemcpy(d_tile_ptr_small, rt_heavy.tile_ptr.data(),
                                  (num_tiles_small + 1) * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_row_idx_small, rt_heavy.row_idx.data(),
                                  nnz_heavy_small * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_col_idx_small, rt_heavy.col_idx.data(),
                                  nnz_heavy_small * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vals_small, rt_heavy.vals.data(),
                                  nnz_heavy_small * sizeof(double),
                                  cudaMemcpyHostToDevice));
        }

        // Hybrid：light 行由 warp-per-row 计算；heavy 行由 Segment-CAMLB 计算
        CUDA_CHECK(cudaMemset(d_y_hybrid, 0, rows * sizeof(double)));

        // 先算 light 行
        csr_spmv_warp_per_row(A, d_x, d_y_hybrid, d_is_heavy);

        // 再算 heavy 行
        if (num_tiles_small > 0) {
            segcamlb_spmv_warp_per_tile(
                rt_heavy,
                d_tile_ptr_small,
                d_row_idx_small,
                d_col_idx_small,
                d_vals_small,
                d_x,
                d_y_hybrid);
        }

        std::vector<double> h_y_hybrid(rows);
        CUDA_CHECK(cudaMemcpy(h_y_hybrid.data(), d_y_hybrid,
                              rows * sizeof(double), cudaMemcpyDeviceToHost));

        printf("Hybrid (mini) y = [ ");
        for (int i = 0; i < rows; ++i) printf("%g ", h_y_hybrid[i]);
        printf("]\n");

        bool ok_h = true;
        for (int i = 0; i < rows; ++i) {
            double diff = std::abs(h_y_hybrid[i] - h_y_thread[i]);
            if (diff > 1e-9) {
                ok_h = false;
                printf("Hybrid mismatch at row %d: hybrid=%g, thread=%g\n",
                       i, h_y_hybrid[i], h_y_thread[i]);
            }
        }
        if (ok_h) {
            printf("Hybrid matches thread-per-row baseline ✅\n");
        }

        if (d_tile_ptr_small) CUDA_CHECK(cudaFree(d_tile_ptr_small));
        if (d_row_idx_small)  CUDA_CHECK(cudaFree(d_row_idx_small));
        if (d_col_idx_small)  CUDA_CHECK(cudaFree(d_col_idx_small));
        if (d_vals_small)     CUDA_CHECK(cudaFree(d_vals_small));
        CUDA_CHECK(cudaFree(d_is_heavy));

        CUDA_CHECK(cudaFree(A.d_rowptr));
        CUDA_CHECK(cudaFree(A.d_colind));
        CUDA_CHECK(cudaFree(A.d_vals));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y_thread));
        CUDA_CHECK(cudaFree(d_y_warp));
        CUDA_CHECK(cudaFree(d_y_hybrid));
    }

    // ------------ 2. heavy-tailed 大矩阵 benchmark（Hybrid vs baseline） ------------
    printf("\n==== Skewed matrix benchmark (Hybrid Seg-CAMLB) ====\n");

    int big_rows = 1 << 17;   // 131072 行（heavy-tailed 更明显）
    int big_cols = 1 << 15;   // 32768 列

    double heavy_frac         = 0.05;   // 前 5% 行是 heavy
    int heavy_nnz_per_row     = 512;
    int light_nnz_per_row     = 8;

    std::vector<int>    H_rowptr;
    std::vector<int>    H_colind;
    std::vector<double> H_vals;

    build_skewed_csr_matrix(
        big_rows, big_cols,
        heavy_frac,
        heavy_nnz_per_row,
        light_nnz_per_row,
        H_rowptr, H_colind, H_vals);

    int big_nnz = (int)H_colind.size();
    printf("Matrix: rows=%d, cols=%d, nnz=%d\n", big_rows, big_cols, big_nnz);

    CsrMatrix A_big;
    createCsrOnDevice(H_rowptr, H_colind, H_vals, big_rows, big_cols, A_big);

    std::vector<double> H_x(big_cols, 1.0);
    double *d_x_big, *d_y_big;
    CUDA_CHECK(cudaMalloc(&d_x_big, big_cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_big, big_rows * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x_big, H_x.data(),
                          big_cols * sizeof(double), cudaMemcpyHostToDevice));

    // 2.1 纯 warp-per-row baseline
    float t_warp_ms = benchmark_kernel([&]() {
        csr_spmv_warp_per_row(A_big, d_x_big, d_y_big, /*d_is_heavy=*/nullptr);
    });
    printf("warp-per-row   time = %.3f ms\n", t_warp_ms);

    // 2.2 heavy 行分类
    std::vector<int> heavy_rows_big;
    std::vector<unsigned char> is_heavy_big;
    classify_rows_by_nnz(H_rowptr, /*heavy_factor=*/4.0,
                         heavy_rows_big, is_heavy_big);
    printf("heavy rows = %zu (factor=4.0)\n", heavy_rows_big.size());

    unsigned char *d_is_heavy_big = nullptr;
    CUDA_CHECK(cudaMalloc(&d_is_heavy_big, big_rows * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemcpy(d_is_heavy_big, is_heavy_big.data(),
                          big_rows * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    // 2.3 heavy 行的 segment tiles
    ReorderedTiles rt_heavy_big = build_segment_tiles_for_heavy(
        H_rowptr, H_colind, H_vals,
        heavy_rows_big,
        big_rows, big_cols,
        /*seg_elems=*/16,
        /*num_tiles_hint=*/4096);

    int num_tiles_big = rt_heavy_big.num_tiles;
    int nnz_heavy_big = (int)rt_heavy_big.row_idx.size();

    int *d_tile_ptr_big = nullptr;
    int *d_row_idx_big  = nullptr;
    int *d_col_idx_big  = nullptr;
    double *d_vals_big  = nullptr;

    if (num_tiles_big > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_big,
                              (num_tiles_big + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_big,
                              nnz_heavy_big * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_big,
                              nnz_heavy_big * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_big,
                              nnz_heavy_big * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_big, rt_heavy_big.tile_ptr.data(),
                              (num_tiles_big + 1) * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_big, rt_heavy_big.row_idx.data(),
                              nnz_heavy_big * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_big, rt_heavy_big.col_idx.data(),
                              nnz_heavy_big * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_big, rt_heavy_big.vals.data(),
                              nnz_heavy_big * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    // 2.4 Hybrid benchmark：light 行 warp-per-row + heavy 行 Segment-CAMLB
    float t_hybrid_ms = benchmark_kernel([&]() {
        CUDA_CHECK(cudaMemset(d_y_big, 0, big_rows * sizeof(double)));

        // 先算 light 行
        csr_spmv_warp_per_row(A_big, d_x_big, d_y_big, d_is_heavy_big);

        // 再算 heavy 行
        if (num_tiles_big > 0) {
            segcamlb_spmv_warp_per_tile(
                rt_heavy_big,
                d_tile_ptr_big,
                d_row_idx_big,
                d_col_idx_big,
                d_vals_big,
                d_x_big,
                d_y_big);
        }
    });
    printf("Hybrid (warp-per-row light + Seg-CAMLB heavy) time = %.3f ms\n",
           t_hybrid_ms);
    printf("Speedup (Hybrid / pure warp-per-row) = %.3fx\n",
           t_warp_ms / t_hybrid_ms);

    if (d_tile_ptr_big) CUDA_CHECK(cudaFree(d_tile_ptr_big));
    if (d_row_idx_big)  CUDA_CHECK(cudaFree(d_row_idx_big));
    if (d_col_idx_big)  CUDA_CHECK(cudaFree(d_col_idx_big));
    if (d_vals_big)     CUDA_CHECK(cudaFree(d_vals_big));
    CUDA_CHECK(cudaFree(d_is_heavy_big));

    CUDA_CHECK(cudaFree(A_big.d_rowptr));
    CUDA_CHECK(cudaFree(A_big.d_colind));
    CUDA_CHECK(cudaFree(A_big.d_vals));
    CUDA_CHECK(cudaFree(d_x_big));
    CUDA_CHECK(cudaFree(d_y_big));

    return 0;
}

