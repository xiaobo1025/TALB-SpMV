// talb_spmv_baseline.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cassert>
#include <deque>
#include <unordered_set>
#include <algorithm>
#include <cmath>

struct CsrMatrix {
    int rows;
    int cols;
    int nnz;
    int   *d_rowptr;  // device
    int   *d_colind;  // device
    double *d_vals;   // device
};

struct TalbPartition {
    std::vector<long long> workload;        // nnz 级别的前缀和（用于调试）
    std::vector<int> warp_nnz_bound;        // 大小 = num_warps + 1
    std::vector<int> warp_row_bound;        // 大小 = num_warps + 1
};

struct NnzTilePartition {
    std::vector<long long> workload;      // nnz 级别的前缀和
    std::vector<int>       tile_nnz_bound; // 大小 = num_tiles + 1
};


// 简单的 CUDA error check 宏
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err));           \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

// 每个线程负责一行的 CSR SpMV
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
        double a_ij = vals[j];
        sum += a_ij * x[col];
    }
    y[row] = sum;
}

// 把 host 侧 CSR 拷到 device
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

// 计算 GPU 版 TALB 分区（非常简化的 cost 模型：只看 x 的访存 segment）
//
// 参数：
//   h_rowptr: CSR 的 Ap，长度 = rows+1
//   h_colind: CSR 的 Aj，长度 = nnz
//   rows:     行数
//   num_warps: 打算用多少 warp 来执行 SpMV（后面 TALB kernel 会用）
//   seg_elems: 一个全局内存事务覆盖多少个 x 元素（默认 128B/8B=16）
//   window_size: swindow 的大小，近似 L2 可容纳的 segment 数 / warp 数
//
TalbPartition compute_talb_partition(
    const std::vector<int> &h_rowptr,
    const std::vector<int> &h_colind,
    int rows,
    int num_warps,
    int seg_elems   = 16,   // 128B / 8B (double) = 16
    int window_size = 32)   // swindow 大小，后面可以再调
{
    TalbPartition part;
    const int nnz = static_cast<int>(h_colind.size());

    // 1) 先按 x 的 segment 粒度做 workload 前缀和（几乎和你之前的一样）
    part.workload.assign(nnz + 1, 0);

    std::deque<int> window;
    std::unordered_set<int> in_window;
    long long cost_sum = 0;

    for (int j = 0; j < nnz; ++j) {
        int col = h_colind[j];
        int seg = col / seg_elems;  // segment id

        if (in_window.find(seg) == in_window.end()) {
            // 认为是新的 global mem transaction
            cost_sum += 1;
            window.push_back(seg);
            in_window.insert(seg);

            if ((int)window.size() > window_size) {
                int old = window.front();
                window.pop_front();
                in_window.erase(old);
            }
        }

        part.workload[j + 1] = cost_sum;
    }

    part.warp_nnz_bound.assign(num_warps + 1, 0);
    part.warp_row_bound.assign(num_warps + 1, 0);

    long long total = part.workload[nnz];

    // 极端情况：cost=0（比如全 0 矩阵），直接按行均分
    if (total == 0) {
        for (int w = 0; w <= num_warps; ++w) {
            int row_bound = (long long)w * rows / num_warps;
            part.warp_row_bound[w] = row_bound;
            part.warp_nnz_bound[w] = h_rowptr[row_bound];  // Ap[row_bound]
        }
        return part;
    }

    long long cost_per_warp = (total + num_warps - 1) / num_warps; // ceil

    auto find_row_bound = [&](int nnz_bound) -> int {
        // 找到第一个 Ap[i] >= nnz_bound 的 i，作为新 warp 的起始行
        auto it = std::lower_bound(h_rowptr.begin(), h_rowptr.end(), nnz_bound);
        int row_bound = static_cast<int>(it - h_rowptr.begin());
        if (row_bound < 0) row_bound = 0;
        if (row_bound > rows) row_bound = rows;
        return row_bound;
    };

    part.warp_nnz_bound[0] = 0;
    part.warp_row_bound[0] = 0;
    int last_row_bound = 0;

    // 前 num_warps-1 个 warp 用 workload 閾值切，然后 snap 到行起点
    for (int w = 0; w < num_warps - 1; ++w) {
        long long target = cost_per_warp * (w + 1);

        auto it = std::lower_bound(part.workload.begin(), part.workload.end(), target);
        int nnz_bound = static_cast<int>(it - part.workload.begin());
        if (nnz_bound > nnz) nnz_bound = nnz;

        int row_bound = find_row_bound(nnz_bound);

        // 确保 row_bound 单调不减
        if (row_bound < last_row_bound) row_bound = last_row_bound;
        if (row_bound > rows) row_bound = rows;

        part.warp_row_bound[w + 1] = row_bound;
        part.warp_nnz_bound[w + 1] = h_rowptr[row_bound]; // snap 到行起点

        last_row_bound = row_bound;
    }

    // 最后一个 warp 吃掉剩余所有行/nnz
    part.warp_row_bound[num_warps] = rows;
    part.warp_nnz_bound[num_warps] = h_rowptr[rows]; // = nnz

    return part;
}

NnzTilePartition compute_camlb_nnz_partition(
    const std::vector<int> &h_rowptr,
    const std::vector<int> &h_colind,
    int rows,
    int num_tiles,
    int seg_elems   = 16,   // 128B / 8B (double) = 16
    int window_size = 32)   // swindow 大小
{
    NnzTilePartition part;
    const int nnz = static_cast<int>(h_colind.size());

    // 1) 计算 nnz 级别的 workload 前缀和
    part.workload.assign(nnz + 1, 0);

    std::deque<int> window;
    std::unordered_set<int> in_window;
    long long cost_sum = 0;

    for (int j = 0; j < nnz; ++j) {
        int col = h_colind[j];
        int seg = col / seg_elems;  // x 的 segment id

        if (in_window.find(seg) == in_window.end()) {
            // 新的 segment，认为是一笔 global mem cost
            cost_sum += 1;
            window.push_back(seg);
            in_window.insert(seg);

            if ((int)window.size() > window_size) {
                int old = window.front();
                window.pop_front();
                in_window.erase(old);
            }
        }

        part.workload[j + 1] = cost_sum;
    }

    part.tile_nnz_bound.assign(num_tiles + 1, 0);

    long long total = part.workload[nnz];
    if (total == 0) {
        // 极端情况：完全没有 cost（基本不会发生），退化成均匀 nnz 切分
        for (int t = 0; t <= num_tiles; ++t) {
            long long b = 1LL * t * nnz / num_tiles;
            if (b < 0) b = 0;
            if (b > nnz) b = nnz;
            part.tile_nnz_bound[t] = static_cast<int>(b);
        }
        return part;
    }

    long long cost_per_tile = (total + num_tiles - 1) / num_tiles; // ceil

    part.tile_nnz_bound[0] = 0;
    for (int t = 0; t < num_tiles - 1; ++t) {
        long long target = cost_per_tile * (t + 1);
        auto it = std::lower_bound(part.workload.begin(),
                                   part.workload.end(),
                                   target);
        int nnz_bound = static_cast<int>(it - part.workload.begin());
        if (nnz_bound > nnz) nnz_bound = nnz;
        part.tile_nnz_bound[t + 1] = nnz_bound;
    }
    part.tile_nnz_bound[num_tiles] = nnz; // 最后一个 tile 到结尾

    return part;
}

__global__ void camlb_spmv_nnz_tiles_kernel(
    int num_tiles,
    const int * __restrict__ tile_nnz_bound,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y,
    int num_rows)
{
    int tile_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile_id >= num_tiles) return;

    int s = tile_nnz_bound[tile_id];
    int e = tile_nnz_bound[tile_id + 1];
    if (s >= e) return;

    // ===== 1) 找到 s 对应的起始行 row =====
    int lo = 0, hi = num_rows; // rowptr 长度 = num_rows+1
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        // 我们想找最大 row，使得 rowptr[row] <= s
        if (rowptr[mid] <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int row = lo - 1;
    if (row < 0) row = 0;
    if (row >= num_rows) return;

    int row_next = rowptr[row + 1];

    double acc = 0.0;

    // ===== 2) 在 [s, e) 区间内扫描所有 nnz =====
    for (int j = s; j < e; ++j) {
        // 如果 j 到了下一行的起点，需要先写回上一行的部分和
        while (j >= row_next) {
            if (acc != 0.0) {
                atomicAdd(&y[row], acc);
            }
            acc = 0.0;
            ++row;
            if (row >= num_rows) break;
            row_next = rowptr[row + 1];
        }
        if (row >= num_rows) break;

        int col = colind[j];
        double a = vals[j];
        acc += a * x[col];
    }

    // ===== 3) 处理最后一行的剩余部分 =====
    if (row < num_rows && acc != 0.0) {
        atomicAdd(&y[row], acc);
    }
}

void camlb_spmv_nnz_tiles_device(
    const CsrMatrix &A,
    const int *d_tile_nnz_bound,
    int num_tiles,
    const double *d_x,
    double *d_y)
{
    // 这里先简单点：每线程一个 tile
    int block_dim = 128;  // 可再调
    int grid_dim  = (num_tiles + block_dim - 1) / block_dim;

    camlb_spmv_nnz_tiles_kernel<<<grid_dim, block_dim>>>(
        num_tiles,
        d_tile_nnz_bound,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y,
        A.rows);

    CUDA_CHECK(cudaGetLastError());
}

__global__ void camlb_spmv_nnz_tiles_warp_kernel(
    int num_tiles,
    const int * __restrict__ tile_nnz_bound,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y,
    int num_rows)
{
    const int warp_size       = 32;
    const int warp_id_in_block = threadIdx.x / warp_size;
    const int lane             = threadIdx.x & (warp_size - 1);
    const int warps_per_block  = blockDim.x / warp_size;

    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    const int tile_id        = global_warp_id;
    if (tile_id >= num_tiles) return;

    int s = tile_nnz_bound[tile_id];
    int e = tile_nnz_bound[tile_id + 1];
    if (s >= e) return;

    // ===== 1) 找到 s 对应的起始行 row =====
    // 所有 lane 的 s 一样，这里直接让整个 warp 一起跑二分（分支一致，不会 divergence）
    int lo = 0, hi = num_rows;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (rowptr[mid] <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int row = lo - 1;
    if (row < 0) row = 0;
    if (row >= num_rows) return;

    int j_cur = s;

    const unsigned full_mask = 0xffffffff;

    // ===== 2) 在 [s, e) 区间内，按“行片段”逐段处理 =====
    while (j_cur < e && row < num_rows) {
        // 当前 row 的有效 nnz 范围：可能从中间开始，可能在 tile 中间结束
        int row_start = rowptr[row];
        int row_end   = rowptr[row + 1];

        int seg_start = max(row_start, j_cur);
        int seg_end   = min(row_end,   e);

        if (seg_start >= seg_end) {
            // 当前 row 在本 tile 里没有实际 nnz，跳到下一行
            ++row;
            continue;
        }

        // warp 内分工处理 [seg_start, seg_end)
        double local_sum = 0.0;
        for (int j = seg_start + lane; j < seg_end; j += warp_size) {
            int col = colind[j];
            double a = vals[j];
            local_sum += a * x[col];
        }

        // warp 内归约到 lane 0
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            local_sum += __shfl_down_sync(full_mask, local_sum, offset);
        }

        if (lane == 0 && local_sum != 0.0) {
            atomicAdd(&y[row], local_sum);
        }

        // 移动到下一个行 / 行片段
        j_cur = seg_end;
        ++row;
    }
}

void camlb_spmv_nnz_tiles_warp_device(
    const CsrMatrix &A,
    const int *d_tile_nnz_bound,
    int num_tiles,
    const double *d_x,
    double *d_y)
{
    const int warp_size       = 32;
    const int warps_per_block = 4;   // 先用 4 个 warp / block，可以之后调参
    const int block_dim       = warp_size * warps_per_block;
    const int grid_dim        = (num_tiles + warps_per_block - 1) / warps_per_block;

    camlb_spmv_nnz_tiles_warp_kernel<<<grid_dim, block_dim>>>(
        num_tiles,
        d_tile_nnz_bound,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y,
        A.rows);

    CUDA_CHECK(cudaGetLastError());
}

// baseline SpMV 的封装：y = A x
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

// 每个 warp 负责一行的 CSR SpMV（CSR-vector 风格）
__global__ void csr_spmv_warp_per_row_kernel(
    int num_rows,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    // 每个 block 里有若干 warp
    const int warp_id_in_block = threadIdx.x / warpSize;
    const int lane             = threadIdx.x & (warpSize - 1); // threadIdx.x % 32
    const int warps_per_block  = blockDim.x / warpSize;

    // 全局 warp id
    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    const int row = global_warp_id;  // 每个 warp 一行

    if (row >= num_rows) return;

    const int row_start = rowptr[row];
    const int row_end   = rowptr[row + 1];

    double sum = 0.0;

    // lane 间隔访问该行的非零元
    for (int j = row_start + lane; j < row_end; j += warpSize) {
        const int col   = colind[j];
        const double a  = vals[j];
        sum += a * x[col];
    }

    // warp 内归约，把 32 个 sum 聚合到 lane 0
    unsigned int mask = 0xffffffff;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(mask, sum, offset);
    }

    if (lane == 0) {
        y[row] = sum;
    }
}

// TALB: 使用 TALB 划分的 warp_row_bound，每个 warp 负责一段行区间 [s_row, e_row)
__global__ void talb_spmv_warp_kernel(
    int num_warps,
    const int * __restrict__ warp_row_bound,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    const int warp_id_in_block = threadIdx.x / warpSize;
    const int lane             = threadIdx.x & (warpSize - 1);
    const int warps_per_block  = blockDim.x / warpSize;

    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    if (global_warp_id >= num_warps) return;

    const int s_row = warp_row_bound[global_warp_id];
    const int e_row = warp_row_bound[global_warp_id + 1];

    // 可能有些 warp 分不到行（s_row == e_row），直接返回
    if (s_row >= e_row) return;

    for (int row = s_row; row < e_row; ++row) {
        const int row_start = rowptr[row];
        const int row_end   = rowptr[row + 1];

        double sum = 0.0;

        // warp 内分工扫这一行的所有 nnz
        for (int j = row_start + lane; j < row_end; j += warpSize) {
            const int col  = colind[j];
            const double a = vals[j];
            sum += a * x[col];
        }

        // warp 内归约，把 32 个 sum 聚到 lane 0
        unsigned mask = 0xffffffff;
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(mask, sum, offset);
        }

        if (lane == 0) {
            y[row] = sum;
        }
    }
}

// 只负责 launch TALB kernel，不做 malloc/free，用于 benchmark
void talb_spmv_warp_per_row_device(
    const CsrMatrix &A,
    const int *d_warp_row_bound,
    int num_warps,
    const double *d_x,
    double *d_y)
{
    const int warp_size       = 32;
    const int warps_per_block = 4;  // 可调
    const int block_dim       = warp_size * warps_per_block;
    const int grid_dim        = (num_warps + warps_per_block - 1) / warps_per_block;

    talb_spmv_warp_kernel<<<grid_dim, block_dim>>>(
        num_warps,
        d_warp_row_bound,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y);

    CUDA_CHECK(cudaGetLastError());
}


// 使用 TALB 分区的 warp-per-row SpMV
void talb_spmv_warp_per_row(
    const CsrMatrix &A,
    const TalbPartition &part,
    const double *d_x,
    double *d_y)
{
    const int num_warps = static_cast<int>(part.warp_row_bound.size()) - 1;
    if (num_warps <= 0) return;

    // 把 warp_row_bound 拷到 device
    int *d_warp_row_bound = nullptr;
    CUDA_CHECK(cudaMalloc(&d_warp_row_bound, (num_warps + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_warp_row_bound,
                          part.warp_row_bound.data(),
                          (num_warps + 1) * sizeof(int),
                          cudaMemcpyHostToDevice));

    const int warp_size       = 32;
    const int warps_per_block = 4;                     // 可以后面调参
    const int block_dim       = warp_size * warps_per_block;
    const int grid_dim        = (num_warps + warps_per_block - 1) / warps_per_block;

    talb_spmv_warp_kernel<<<grid_dim, block_dim>>>(
        num_warps,
        d_warp_row_bound,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(d_warp_row_bound));
}

// warp-per-row 版本封装
void csr_spmv_warp_per_row(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y)
{
    int rows = A.rows;
    const int warp_size = 32;
    const int warps_per_block = 4;     // 4 个 warp 一个 block（你可以之后调参）
    const int block_dim = warps_per_block * warp_size;

    // 需要的 warp 数量 = 行数（每行一个 warp）
    int num_warps = rows;
    int grid_dim  = (num_warps + warps_per_block - 1) / warps_per_block;

    csr_spmv_warp_per_row_kernel<<<grid_dim, block_dim>>>(
        rows,
        A.d_rowptr,
        A.d_colind,
        A.d_vals,
        d_x,
        d_y);

    CUDA_CHECK(cudaGetLastError());
}

// 用 cudaEvent 计时 kernel，返回毫秒
template <typename KernelFunc>
float benchmark_kernel(KernelFunc func,
                       int warmup_iters = 10,
                       int iters = 100)
{
    // 先做 warmup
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

    // 返回平均每次的时间
    return ms / iters;
}

// 构造一个简单的 "heavy-tailed" 稀疏矩阵：
// - rows 行, cols 列
// - heavy_frac 行数是 heavy 行，每行 heavy_nnz 个非零
// - 其余行是 light 行，每行 light_nnz 个非零
// - 列索引随机（不保证特别好的结构，只是用来制造不均匀性）
#include <random>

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

    // 先决定每行的 nnz 数
    std::vector<int> nnz_per_row(rows);
    for (int i = 0; i < rows; ++i) {
        if (i < heavy_rows) {
            nnz_per_row[i] = heavy_nnz_per_row;
        } else {
            nnz_per_row[i] = light_nnz_per_row;
        }
    }

    // 前缀和得到 rowptr
    for (int i = 0; i < rows; ++i) {
        h_rowptr[i + 1] = h_rowptr[i] + nnz_per_row[i];
    }

    int nnz = h_rowptr[rows];
    h_colind.resize(nnz);
    h_vals.resize(nnz);

    // 填充 colind / vals
    int idx = 0;
    for (int i = 0; i < rows; ++i) {
        int count = nnz_per_row[i];

        // 简单做法：随机列，再排序去重（有冲突就重试几次）
        std::unordered_set<int> cols_set;
        while ((int)cols_set.size() < count) {
            int c = col_dist(rng);
            cols_set.insert(c);
        }

        std::vector<int> cols_vec(cols_set.begin(), cols_set.end());
        std::sort(cols_vec.begin(), cols_vec.end());

        for (int k = 0; k < count; ++k) {
            h_colind[idx] = cols_vec[k];
            h_vals[idx]   = 1.0;       // 先全部设为 1.0，方便 sanity check
            ++idx;
        }
    }
}

void run_skewed_benchmark() {
    printf("\n==== Skewed matrix benchmark ====\n");

    int rows = 1 << 15;   // 32768 行
    int cols = 1 << 15;   // 32768 列

    double heavy_frac         = 0.05;   // 5% heavy 行
    int heavy_nnz_per_row     = 512;    // heavy 行每行 512 个非零
    int light_nnz_per_row     = 8;      // light 行每行 8 个非零

    std::vector<int>    h_rowptr;
    std::vector<int>    h_colind;
    std::vector<double> h_vals;

    build_skewed_csr_matrix(rows, cols,
                            heavy_frac,
                            heavy_nnz_per_row,
                            light_nnz_per_row,
                            h_rowptr, h_colind, h_vals);

    int nnz = (int)h_colind.size();
    printf("Matrix: rows=%d, cols=%d, nnz=%d\n", rows, cols, nnz);

    // 创建设备上的 CSR
    CsrMatrix A;
    createCsrOnDevice(h_rowptr, h_colind, h_vals, rows, cols, A);

    // 随便构造一个 x
    std::vector<double> h_x(cols, 1.0);
    double *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(double),
                          cudaMemcpyHostToDevice));

    // 1) warp-per-row baseline（行数均分）
    float t_warp_ms = benchmark_kernel([&]() {
        csr_spmv_warp_per_row(A, d_x, d_y);
    });
    printf("warp-per-row   time = %.3f ms\n", t_warp_ms);

    // 2) TALB-warp-per-row（按 memory cost 均衡）
    // int num_warps = rows;  // 先用 rows 个 warp，之后可以再调
    int num_warps = std::min(rows, 8192); // 限制最多 1024 个 warp
    TalbPartition talb = compute_talb_partition(
        h_rowptr, h_colind, rows,
        num_warps,
        /*seg_elems=*/16,
        /*window_size=*/64);

    // --- 关键：只在这里 malloc + memcpy 一次 ---
    int *d_warp_row_bound = nullptr;
    CUDA_CHECK(cudaMalloc(&d_warp_row_bound, (num_warps + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_warp_row_bound,
                          talb.warp_row_bound.data(),
                          (num_warps + 1) * sizeof(int),
                          cudaMemcpyHostToDevice));

    float t_talb_ms = benchmark_kernel([&]() {
        talb_spmv_warp_per_row_device(A, d_warp_row_bound, num_warps, d_x, d_y);
    });
    printf("TALB-warp-per-row time = %.3f ms\n", t_talb_ms);

    printf("Speedup (TALB / warp-per-row) = %.3fx\n",
           t_warp_ms / t_talb_ms);

    CUDA_CHECK(cudaFree(d_warp_row_bound));

    // 3) CAMLB-nnz-tiles v2-B: 每 tile 一 warp
    int num_tiles = 4096;  // 或者 2048 / 8192，后面可以 sweep
    NnzTilePartition camlb_part = compute_camlb_nnz_partition(
    h_rowptr, h_colind, rows,
    num_tiles,
    /*seg_elems=*/16,
    /*window_size=*/64);
    int *d_tile_nnz_bound = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tile_nnz_bound, (num_tiles + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_tile_nnz_bound,
                      camlb_part.tile_nnz_bound.data(),
                      (num_tiles + 1) * sizeof(int),
                      cudaMemcpyHostToDevice));
                      
    float t_camlb_warp_ms = benchmark_kernel([&]() {
    CUDA_CHECK(cudaMemset(d_y, 0, rows * sizeof(double)));
    camlb_spmv_nnz_tiles_warp_device(A, d_tile_nnz_bound, num_tiles, d_x, d_y);
});
printf("CAMLB-nnz-tiles (warp-per-tile) time = %.3f ms\n", t_camlb_warp_ms);
printf("Speedup (CAMLB-warp / warp-per-row) = %.3fx\n",
       t_warp_ms / t_camlb_warp_ms);

CUDA_CHECK(cudaFree(d_tile_nnz_bound));
CUDA_CHECK(cudaFree(A.d_rowptr));
CUDA_CHECK(cudaFree(A.d_colind));
CUDA_CHECK(cudaFree(A.d_vals));
CUDA_CHECK(cudaFree(d_x));
CUDA_CHECK(cudaFree(d_y));

}

int main() {
    // 例子： 4x4 矩阵
    // [ 10  0  0  0 ]
    // [  0 20  0  0 ]
    // [  0  0 30 40 ]
    // [  0  0  0 50 ]
    std::vector<int>    h_rowptr = {0, 1, 2, 4, 5};
    std::vector<int>    h_colind = {0, 1, 2, 3, 3};
    std::vector<double> h_vals   = {10.0, 20.0, 30.0, 40.0, 50.0};

    int rows = 4, cols = 4;
    CsrMatrix A;
    createCsrOnDevice(h_rowptr, h_colind, h_vals, rows, cols, A);

    // ===== TALB 预处理 & 分区（示例） =====
    int num_warps_demo = 2;  // 先随便设 2 个 warp 看看
    TalbPartition talb = compute_talb_partition(h_rowptr, h_colind, rows,
                                               num_warps_demo,
                                               /*seg_elems=*/16,
                                               /*window_size=*/4); // 小点便于看

    printf("\n[TALB partition demo with %d warps]\n", num_warps_demo);

    printf("workload (prefix sum over nnz):\n");
    for (int j = 0; j <= (int)h_colind.size(); ++j) {
        printf("  j=%2d -> %lld\n", j, talb.workload[j]);
    }

    printf("warp_nnz_bound:\n");
    for (int w = 0; w <= num_warps_demo; ++w) {
        printf("  warp %d nnz_bound = %d\n", w, talb.warp_nnz_bound[w]);
    }

    printf("warp_row_bound:\n");
    for (int w = 0; w <= num_warps_demo; ++w) {
        printf("  warp %d row_bound = %d\n", w, talb.warp_row_bound[w]);
    }

    // x = [1, 2, 3, 4]^T
    std::vector<double> h_x = {1.0, 2.0, 3.0, 4.0};
    double *d_x, *d_y_thread, *d_y_warp;
    CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_thread, rows * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_warp,   rows * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(double),
                          cudaMemcpyHostToDevice));

    // 1) thread-per-row baseline
    csr_spmv_thread_per_row(A, d_x, d_y_thread);

    std::vector<double> h_y_thread(rows);
    CUDA_CHECK(cudaMemcpy(h_y_thread.data(), d_y_thread, rows * sizeof(double),
                          cudaMemcpyDeviceToHost));

    // 2) warp-per-row baseline
    csr_spmv_warp_per_row(A, d_x, d_y_warp);

    std::vector<double> h_y_warp(rows);
    CUDA_CHECK(cudaMemcpy(h_y_warp.data(), d_y_warp, rows * sizeof(double),
                          cudaMemcpyDeviceToHost));

    // 打印两个结果
    printf("Thread-per-row y = [ ");
    for (int i = 0; i < rows; ++i) printf("%g ", h_y_thread[i]);
    printf("]\n");

    printf("Warp-per-row   y = [ ");
    for (int i = 0; i < rows; ++i) printf("%g ", h_y_warp[i]);
    printf("]\n");

    // 简单检查两者是否一致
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
    } else {
        printf("Results do NOT match ❌\n");
    }

    // ===== TALB SpMV（warp-per-row with TALB partition） =====
    double *d_y_talb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y_talb, rows * sizeof(double)));

    // 这里用上面算好的 talb 分区
    talb_spmv_warp_per_row(A, talb, d_x, d_y_talb);

    std::vector<double> h_y_talb(rows);
    CUDA_CHECK(cudaMemcpy(h_y_talb.data(), d_y_talb, rows * sizeof(double),
                          cudaMemcpyDeviceToHost));

    printf("TALB-warp-per-row y = [ ");
    for (int i = 0; i < rows; ++i) {
        printf("%g ", h_y_talb[i]);
    }
    printf("]\n");

    // 和 thread-per-row baseline 对比一下正确性
    bool ok_talb = true;
    for (int i = 0; i < rows; ++i) {
        double diff = std::abs(h_y_talb[i] - h_y_thread[i]);
        if (diff > 1e-9) {
            ok_talb = false;
            printf("TALB mismatch at row %d: talb=%g, thread=%g\n",
                   i, h_y_talb[i], h_y_thread[i]);
        }
    }
    if (ok_talb) {
        printf("TALB SpMV matches thread-per-row baseline ✅\n");
    } else {
        printf("TALB SpMV does NOT match baseline ❌\n");
    }

    CUDA_CHECK(cudaFree(d_y_talb));
    // 清理
    CUDA_CHECK(cudaFree(A.d_rowptr));
    CUDA_CHECK(cudaFree(A.d_colind));
    CUDA_CHECK(cudaFree(A.d_vals));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y_thread));
    CUDA_CHECK(cudaFree(d_y_warp));
     
    run_skewed_benchmark();

    return 0;
}
