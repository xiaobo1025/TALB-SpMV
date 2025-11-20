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

    return 0;
}
