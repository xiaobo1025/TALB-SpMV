// segment_camlb_spmv_hybrid_cusparse.cu

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

// ====== 简单的 CUDA error check 宏 ======
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// ====== cuSPARSE 相关全局句柄 ======
cusparseHandle_t  g_cusparse_handle = nullptr;
cusparseMatDescr_t g_cusparse_descr = nullptr;

void init_cusparse() {
    if (!g_cusparse_handle) {
        cusparseStatus_t st;
        st = cusparseCreate(&g_cusparse_handle);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseCreate failed\n");
            std::exit(EXIT_FAILURE);
        }
        st = cusparseCreateMatDescr(&g_cusparse_descr);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseCreateMatDescr failed\n");
            std::exit(EXIT_FAILURE);
        }
        cusparseSetMatType(g_cusparse_descr, CUSPARSE_MATRIX_TYPE_GENERAL);
        cusparseSetMatIndexBase(g_cusparse_descr, CUSPARSE_INDEX_BASE_ZERO);
    }
}

void destroy_cusparse() {
    if (g_cusparse_descr) {
        cusparseDestroyMatDescr(g_cusparse_descr);
        g_cusparse_descr = nullptr;
    }
    if (g_cusparse_handle) {
        cusparseDestroy(g_cusparse_handle);
        g_cusparse_handle = nullptr;
    }
}

// ====== 基础数据结构 ======
struct CsrMatrix {
    int rows;
    int cols;
    int nnz;
    int    *d_rowptr;   // device
    int    *d_colind;   // device
    double *d_vals;     // device
};

struct ReorderedTiles {
    int num_tiles;                      // tile 数量
    std::vector<int>    tile_ptr;       // 大小 = num_tiles + 1
    std::vector<int>    row_idx;        // 大小 = total_tile_nnz
    std::vector<int>    col_idx;        // 大小 = total_tile_nnz
    std::vector<double> vals;           // 大小 = total_tile_nnz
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

// ====== baseline: 每线程一行 ======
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

// ====== baseline: 每 warp 一行（支持可选的 skip_rows mask） ======
__global__ void csr_spmv_warp_per_row_kernel(
    int num_rows,
    const int * __restrict__ rowptr,
    const int * __restrict__ colind,
    const double * __restrict__ vals,
    const double * __restrict__ x,
    double * __restrict__ y,
    const unsigned char * __restrict__ skip_rows) // 可为 nullptr
{
    const int warp_size        = 32;
    const int warp_id_in_block = threadIdx.x / warp_size;
    const int lane             = threadIdx.x & (warp_size - 1);
    const int warps_per_block  = blockDim.x / warp_size;

    const int global_warp_id = blockIdx.x * warps_per_block + warp_id_in_block;
    const int row            = global_warp_id;  // 一 warp 一行
    if (row >= num_rows) return;

    // 如果这行标记为要让别的算法算（例如 small 行交给 Segment-CAMLB），这里直接跳过
    if (skip_rows && skip_rows[row]) return;

    const int row_start = rowptr[row];
    const int row_end   = rowptr[row + 1];

    double sum = 0.0;
    for (int j = row_start + lane; j < row_end; j += warp_size) {
        int col = colind[j];
        sum += vals[j] * x[col];
    }

    unsigned mask = 0xffffffffu;
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(mask, sum, offset);
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

// 不带 mask 的 warp-per-row baseline
void csr_spmv_warp_per_row(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y)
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
        nullptr);

    CUDA_CHECK(cudaGetLastError());
}

// 带 skip_rows mask 的 warp-per-row（用于 Hybrid）
void csr_spmv_warp_per_row_skip(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y,
    const unsigned char *d_skip_rows)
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
        d_skip_rows);

    CUDA_CHECK(cudaGetLastError());
}

// ====== cuSPARSE CSR SpMV baseline ======
void cusparse_csr_spmv(
    const CsrMatrix &A,
    const double *d_x,
    double *d_y)
{
    // 使用 static 缓存 descriptor 和 buffer，避免在 benchmark 循环里频繁创建/销毁
    static cusparseSpMatDescr_t matA = nullptr;
    static cusparseDnVecDescr_t vecX = nullptr;
    static cusparseDnVecDescr_t vecY = nullptr;
    static void* dBuffer = nullptr;
    static size_t bufferSize = 0;
    static int cached_rows = 0, cached_cols = 0, cached_nnz = 0;

    // 如果矩阵形状或 nnz 发生变化（比如从 synthetic 换到 real matrix），重新创建 descriptor
    if (!matA || cached_rows != A.rows || cached_cols != A.cols || cached_nnz != A.nnz) {
        // 先清理旧的
        if (matA) {
            cusparseDestroySpMat(matA);
            matA = nullptr;
        }
        if (vecX) {
            cusparseDestroyDnVec(vecX);
            vecX = nullptr;
        }
        if (vecY) {
            cusparseDestroyDnVec(vecY);
            vecY = nullptr;
        }
        if (dBuffer) {
            CUDA_CHECK(cudaFree(dBuffer));
            dBuffer = nullptr;
        }

        cached_rows = A.rows;
        cached_cols = A.cols;
        cached_nnz  = A.nnz;

        // 创建稀疏矩阵描述符 (CSR, 32-bit index, double)
        cusparseStatus_t st;
        st = cusparseCreateCsr(
            &matA,
            A.rows, A.cols, A.nnz,
            (void*)A.d_rowptr,  // row offsets
            (void*)A.d_colind,  // col indices
            (void*)A.d_vals,    // values
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO,
            CUDA_R_64F);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseCreateCsr failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }

        // 创建稠密向量描述符
        st = cusparseCreateDnVec(&vecX, A.cols, (void*)d_x, CUDA_R_64F);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseCreateDnVec (x) failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }
        st = cusparseCreateDnVec(&vecY, A.rows, (void*)d_y, CUDA_R_64F);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseCreateDnVec (y) failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }

        // 查询 SpMV 所需的临时 buffer 大小
        double alpha = 1.0;
        double beta  = 0.0;
        bufferSize = 0;
        st = cusparseSpMV_bufferSize(
            g_cusparse_handle,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha,
            matA,
            vecX,
            &beta,
            vecY,
            CUDA_R_64F,
            CUSPARSE_MV_ALG_DEFAULT,
            &bufferSize);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseSpMV_bufferSize failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }

        if (bufferSize > 0) {
            CUDA_CHECK(cudaMalloc(&dBuffer, bufferSize));
        }
    } else {
        // 矩阵形状没变，但 x/y 指针可能变了，更新一下向量的 values
        cusparseStatus_t st;
        st = cusparseDnVecSetValues(vecX, (void*)d_x);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseDnVecSetValues (x) failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }
        st = cusparseDnVecSetValues(vecY, (void*)d_y);
        if (st != CUSPARSE_STATUS_SUCCESS) {
            fprintf(stderr, "cusparseDnVecSetValues (y) failed: %d\n", (int)st);
            std::exit(EXIT_FAILURE);
        }
    }

    // 真实执行一次 SpMV： y = A * x
    double alpha = 1.0;
    double beta  = 0.0;
    cusparseStatus_t st = cusparseSpMV(
        g_cusparse_handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha,
        matA,
        vecX,
        &beta,
        vecY,
        CUDA_R_64F,
        CUSPARSE_MV_ALG_DEFAULT,
        dBuffer);
    if (st != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "cusparseSpMV failed: %d\n", (int)st);
        std::exit(EXIT_FAILURE);
    }
}

// ====== 行分类：把「小行」分出来交给 Segment-CAMLB ======
void classify_small_rows_by_nnz(
    const std::vector<int> &rowptr,
    int nnz_threshold,                     // e.g. 32 or 64
    std::vector<int> &small_rows,
    std::vector<unsigned char> &is_small)
{
    int rows = (int)rowptr.size() - 1;
    is_small.assign(rows, 0);
    small_rows.clear();

    for (int i = 0; i < rows; ++i) {
        int nnz = rowptr[i + 1] - rowptr[i];
        if (nnz <= nnz_threshold && nnz > 0) {
            is_small[i] = 1;        // 这行交给 Segment-CAMLB
            small_rows.push_back(i);
        }
    }
}

// ====== Segment-CAMLB: 在 host 上构建 “按 segment 重排 + 均匀 nnz tile 划分” ======
// rows_to_reorder: 哪些行交给 Segment-CAMLB（这里我们用 small_rows）
ReorderedTiles build_segment_tiles_for_rows(
    const std::vector<int>    &h_rowptr,
    const std::vector<int>    &h_colind,
    const std::vector<double> &h_vals,
    const std::vector<int>    &rows_to_reorder,
    int rows,
    int cols,
    int seg_elems,    // 一个 segment 覆盖多少个 x 元素，比如 double: 16 => 128B
    int num_tiles_hint)
{
    ReorderedTiles rt;
    if (rows_to_reorder.empty()) {
        rt.num_tiles = 0;
        return rt;
    }

    // 先统计 rows_to_reorder 中一共多少个 nnz
    int total_nnz = 0;
    for (int r : rows_to_reorder) {
        total_nnz += (h_rowptr[r + 1] - h_rowptr[r]);
    }
    if (total_nnz == 0) {
        rt.num_tiles = 0;
        return rt;
    }

    // 实际 tile 数不能超过 nnz
    int num_tiles = num_tiles_hint;
    if (num_tiles > total_nnz) num_tiles = total_nnz;
    if (num_tiles <= 0)        num_tiles = 1;
    rt.num_tiles = num_tiles;

    // 收集这些行的 (row, col, val, seg_id)
    std::vector<int>    nnz_row(total_nnz);
    std::vector<int>    nnz_col(total_nnz);
    std::vector<double> nnz_val(total_nnz);
    std::vector<int>    nnz_seg(total_nnz);

    int idx = 0;
    for (int r : rows_to_reorder) {
        int start = h_rowptr[r];
        int end   = h_rowptr[r + 1];
        for (int j = start; j < end; ++j) {
            int col        = h_colind[j];
            nnz_row[idx]   = r;
            nnz_col[idx]   = col;
            nnz_val[idx]   = h_vals[j];
            nnz_seg[idx]   = col / seg_elems;
            ++idx;
        }
    }
    // sanity
    assert(idx == total_nnz);

    // 根据 (seg_id, row) 对 nnz 索引排序，用于聚簇相同 segment 的访问
    std::vector<int> order(total_nnz);
    std::iota(order.begin(), order.end(), 0);

    std::sort(order.begin(), order.end(),
              [&](int a, int b) {
                  if (nnz_seg[a] != nnz_seg[b]) {
                      return nnz_seg[a] < nnz_seg[b];
                  }
                  return nnz_row[a] < nnz_row[b];
              });

    rt.row_idx.resize(total_nnz);
    rt.col_idx.resize(total_nnz);
    rt.vals.resize(total_nnz);

    for (int k = 0; k < total_nnz; ++k) {
        int j = order[k];
        rt.row_idx[k] = nnz_row[j];
        rt.col_idx[k] = nnz_col[j];
        rt.vals[k]    = nnz_val[j];
    }

    // 按 nnz 数量均匀切成 num_tiles 个 tile
    rt.tile_ptr.resize(num_tiles + 1);
    rt.tile_ptr[0] = 0;
    int base = total_nnz / num_tiles;
    int rem  = total_nnz % num_tiles;
    for (int t = 0; t < num_tiles; ++t) {
        int len = base + (t < rem ? 1 : 0);
        rt.tile_ptr[t + 1] = rt.tile_ptr[t] + len;
    }
    // 理论上 rt.tile_ptr[num_tiles] == total_nnz

    return rt;
}

// ====== Segment-CAMLB GPU kernel：一 warp 一 tile ======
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

    // 简单版本：每个 lane 直接 atomicAdd 到 y[row]
    for (int j = s + lane; j < e; j += warp_size) {
        int    row     = row_idx[j];
        int    col     = col_idx[j];
        double v       = vals[j];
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

// ====== 通用计时工具：用 cudaEvent 量 kernel 平均时间 ======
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

// ====== 构造 heavy-tailed 稀疏矩阵：前 heavy_frac 行很密集，后面很稀疏 ======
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
            h_vals[idx]   = 1.0;  // 简化起见都设 1.0
            ++idx;
        }
    }
}

// ====== 从自定义 CSR 文本读取矩阵 ======
bool load_csr_txt(
    const char *filename,
    std::vector<int>    &h_rowptr,
    std::vector<int>    &h_colind,
    std::vector<double> &h_vals,
    int &rows, int &cols)
{
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", filename);
        return false;
    }
    int nnz;
    if (fscanf(fp, "%d %d %d", &rows, &cols, &nnz) != 3) {
        fprintf(stderr, "Failed to read header in %s\n", filename);
        fclose(fp);
        return false;
    }

    h_rowptr.resize(rows + 1);
    h_colind.resize(nnz);
    h_vals.resize(nnz);

    for (int i = 0; i < rows + 1; ++i) {
        if (fscanf(fp, "%d", &h_rowptr[i]) != 1) {
            fprintf(stderr, "Failed to read rowptr in %s\n", filename);
            fclose(fp);
            return false;
        }
    }
    for (int i = 0; i < nnz; ++i) {
        if (fscanf(fp, "%d", &h_colind[i]) != 1) {
            fprintf(stderr, "Failed to read colind in %s\n", filename);
            fclose(fp);
            return false;
        }
    }
    for (int i = 0; i < nnz; ++i) {
        if (fscanf(fp, "%lf", &h_vals[i]) != 1) {
            fprintf(stderr, "Failed to read vals in %s\n", filename);
            fclose(fp);
            return false;
        }
    }
    fclose(fp);
    return true;
}

// ====== 1. 小矩阵 sanity check: 4x4 + Segment-CAMLB 正确性 ======
void run_small_sanity_test() {
    // [10  0  0  0]
    // [ 0 20  0  0]
    // [ 0  0 30 40]
    // [ 0  0  0 50]
    std::vector<int>    h_rowptr = {0, 1, 2, 4, 5};
    std::vector<int>    h_colind = {0, 1, 2, 3, 3};
    std::vector<double> h_vals   = {10.0, 20.0, 30.0, 40.0, 50.0};
    int rows = 4, cols = 4;

    CsrMatrix A;
    createCsrOnDevice(h_rowptr, h_colind, h_vals, rows, cols, A);

    std::vector<double> h_x = {1.0, 2.0, 3.0, 4.0};
    double *d_x, *d_y_thread, *d_y_warp, *d_y_seg;
    CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_thread, rows * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_warp,   rows * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_seg,    rows * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(double),
                          cudaMemcpyHostToDevice));

    // thread-per-row baseline
    csr_spmv_thread_per_row(A, d_x, d_y_thread);
    std::vector<double> h_y_thread(rows);
    CUDA_CHECK(cudaMemcpy(h_y_thread.data(), d_y_thread,
                          rows * sizeof(double), cudaMemcpyDeviceToHost));

    // warp-per-row baseline
    csr_spmv_warp_per_row(A, d_x, d_y_warp);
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

    // 再做一次：用 Segment-CAMLB 对“所有行”做重排，验证 correctness
    std::vector<int> all_rows(rows);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    ReorderedTiles rt_small = build_segment_tiles_for_rows(
        h_rowptr, h_colind, h_vals,
        all_rows,
        rows, cols,
        /*seg_elems=*/16,
        /*num_tiles_hint=*/2);

    int num_tiles_small = rt_small.num_tiles;
    int nnz_small       = (int)rt_small.row_idx.size();

    int *d_tile_ptr_small = nullptr;
    int *d_row_idx_small  = nullptr;
    int *d_col_idx_small  = nullptr;
    double *d_vals_small  = nullptr;

    if (num_tiles_small > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_small, (num_tiles_small + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_small,     nnz_small * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_small, rt_small.tile_ptr.data(),
                              (num_tiles_small + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_small, rt_small.row_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_small, rt_small.col_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_small, rt_small.vals.data(),
                              nnz_small * sizeof(double), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_y_seg, 0, rows * sizeof(double)));
        segcamlb_spmv_warp_per_tile(
            rt_small,
            d_tile_ptr_small,
            d_row_idx_small,
            d_col_idx_small,
            d_vals_small,
            d_x,
            d_y_seg);

        std::vector<double> h_y_seg(rows);
        CUDA_CHECK(cudaMemcpy(h_y_seg.data(), d_y_seg,
                              rows * sizeof(double), cudaMemcpyDeviceToHost));

        printf("Segment-CAMLB y = [ ");
        for (int i = 0; i < rows; ++i) printf("%g ", h_y_seg[i]);
        printf("]\n");

        bool ok_seg = true;
        for (int i = 0; i < rows; ++i) {
            double diff = std::abs(h_y_seg[i] - h_y_thread[i]);
            if (diff > 1e-9) {
                ok_seg = false;
                printf("Seg-CAMLB mismatch at row %d: seg=%g, thread=%g\n",
                       i, h_y_seg[i], h_y_thread[i]);
            }
        }
        if (ok_seg) {
            printf("Segment-CAMLB matches thread-per-row baseline ✅\n");
        }

        CUDA_CHECK(cudaFree(d_tile_ptr_small));
        CUDA_CHECK(cudaFree(d_row_idx_small));
        CUDA_CHECK(cudaFree(d_col_idx_small));
        CUDA_CHECK(cudaFree(d_vals_small));
    }

    CUDA_CHECK(cudaFree(A.d_rowptr));
    CUDA_CHECK(cudaFree(A.d_colind));
    CUDA_CHECK(cudaFree(A.d_vals));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y_thread));
    CUDA_CHECK(cudaFree(d_y_warp));
    CUDA_CHECK(cudaFree(d_y_seg));
}

// ====== 2. synthetic 大矩阵 benchmark：warp vs Seg-CAMLB vs Hybrid vs cuSPARSE ======
void run_skewed_benchmark_hybrid() {
    printf("\n==== Skewed matrix benchmark (Hybrid Seg-CAMLB) ====\n");

    // heavy-tailed
    int big_rows = 1 << 17;   // 131072
    int big_cols = 1 << 15;   // 32768

    double heavy_frac         = 0.05;   // 5% heavy 行
    int heavy_nnz_per_row     = 512;    // heavy 行每行 512 个非零
    int light_nnz_per_row     = 8;      // light 行每行 8 个非零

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

    // init cuSPARSE
    init_cusparse();

    // x 向量全 1
    std::vector<double> H_x(big_cols, 1.0);
    double *d_x_big, *d_y_big;
    CUDA_CHECK(cudaMalloc(&d_x_big, big_cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_big, big_rows * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x_big, H_x.data(),
                          big_cols * sizeof(double), cudaMemcpyHostToDevice));

    // 0) cuSPARSE CSR SpMV baseline
    float t_cusparse_ms = benchmark_kernel([&]() {
        cusparse_csr_spmv(A_big, d_x_big, d_y_big);
    });
    printf("cuSPARSE Dcsrmv time = %.3f ms\n", t_cusparse_ms);

    // 1) 纯 warp-per-row baseline
    float t_warp_ms = benchmark_kernel([&]() {
        csr_spmv_warp_per_row(A_big, d_x_big, d_y_big);
    });
    printf("warp-per-row   time = %.3f ms\n", t_warp_ms);
    printf("Speedup (warp-per-row / cuSPARSE) = %.3fx\n",
           t_warp_ms / t_cusparse_ms);

    // 2) 纯全局 Segment-CAMLB（所有行都交给 Seg-CAMLB）
    std::vector<int> all_rows(big_rows);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    int target_nnz_per_tile = 4096;
    int num_tiles_hint = std::max(1, big_nnz / target_nnz_per_tile);

    ReorderedTiles rt_all = build_segment_tiles_for_rows(
        H_rowptr, H_colind, H_vals,
        all_rows,
        big_rows, big_cols,
        /*seg_elems=*/16,
        num_tiles_hint);

    int num_tiles_all = rt_all.num_tiles;
    int nnz_all       = (int)rt_all.row_idx.size();

    int *d_tile_ptr_all = nullptr;
    int *d_row_idx_all  = nullptr;
    int *d_col_idx_all  = nullptr;
    double *d_vals_all  = nullptr;

    if (num_tiles_all > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_all, (num_tiles_all + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_all,  nnz_all * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_all,  nnz_all * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_all,     nnz_all * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_all, rt_all.tile_ptr.data(),
                              (num_tiles_all + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_all, rt_all.row_idx.data(),
                              nnz_all * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_all, rt_all.col_idx.data(),
                              nnz_all * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_all, rt_all.vals.data(),
                              nnz_all * sizeof(double), cudaMemcpyHostToDevice));

        float t_seg_all_ms = benchmark_kernel([&]() {
            CUDA_CHECK(cudaMemset(d_y_big, 0, big_rows * sizeof(double)));
            segcamlb_spmv_warp_per_tile(
                rt_all,
                d_tile_ptr_all,
                d_row_idx_all,
                d_col_idx_all,
                d_vals_all,
                d_x_big,
                d_y_big);
        });
        printf("Pure Seg-CAMLB (all rows) time = %.3f ms\n", t_seg_all_ms);
        printf("Speedup (Seg-CAMLB-all / warp-per-row) = %.3fx\n",
               t_warp_ms / t_seg_all_ms);
        printf("Speedup (Seg-CAMLB-all / cuSPARSE) = %.3fx\n",
               t_cusparse_ms / t_seg_all_ms);
    }

    // 3) Hybrid：小行 → Seg-CAMLB，大行 → warp-per-row
    int nnz_threshold = 64;
    std::vector<int> small_rows;
    std::vector<unsigned char> is_small;
    classify_small_rows_by_nnz(H_rowptr, nnz_threshold, small_rows, is_small);
    printf("small rows = %zu (nnz <= %d)\n",
           small_rows.size(), nnz_threshold);

    unsigned char *d_is_small_big = nullptr;
    CUDA_CHECK(cudaMalloc(&d_is_small_big, big_rows * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemcpy(d_is_small_big, is_small.data(),
                          big_rows * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    ReorderedTiles rt_small = build_segment_tiles_for_rows(
        H_rowptr, H_colind, H_vals,
        small_rows,
        big_rows, big_cols,
        /*seg_elems=*/16,
        /*num_tiles_hint=*/num_tiles_hint * 2);

    int num_tiles_small = rt_small.num_tiles;
    int nnz_small       = (int)rt_small.row_idx.size();

    int *d_tile_ptr_small = nullptr;
    int *d_row_idx_small  = nullptr;
    int *d_col_idx_small  = nullptr;
    double *d_vals_small  = nullptr;

    if (num_tiles_small > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_small, (num_tiles_small + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_small,     nnz_small * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_small, rt_small.tile_ptr.data(),
                              (num_tiles_small + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_small, rt_small.row_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_small, rt_small.col_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_small, rt_small.vals.data(),
                              nnz_small * sizeof(double), cudaMemcpyHostToDevice));
    }

    float t_hybrid_ms = benchmark_kernel([&]() {
        CUDA_CHECK(cudaMemset(d_y_big, 0, big_rows * sizeof(double)));

        // 大行：warp-per-row（跳过小行）
        csr_spmv_warp_per_row_skip(A_big, d_x_big, d_y_big, d_is_small_big);

        // 小行：Seg-CAMLB
        if (num_tiles_small > 0) {
            segcamlb_spmv_warp_per_tile(
                rt_small,
                d_tile_ptr_small,
                d_row_idx_small,
                d_col_idx_small,
                d_vals_small,
                d_x_big,
                d_y_big);
        }
    });

    printf("Hybrid (warp-per-row big + Seg-CAMLB small) time = %.3f ms\n",
           t_hybrid_ms);
    printf("Speedup (Hybrid / warp-per-row) = %.3fx\n",
           t_warp_ms / t_hybrid_ms);
    printf("Speedup (Hybrid / cuSPARSE) = %.3fx\n",
           t_cusparse_ms / t_hybrid_ms);

    // 释放显存
    if (d_tile_ptr_all) {
        CUDA_CHECK(cudaFree(d_tile_ptr_all));
        CUDA_CHECK(cudaFree(d_row_idx_all));
        CUDA_CHECK(cudaFree(d_col_idx_all));
        CUDA_CHECK(cudaFree(d_vals_all));
    }

    if (num_tiles_small > 0) {
        CUDA_CHECK(cudaFree(d_tile_ptr_small));
        CUDA_CHECK(cudaFree(d_row_idx_small));
        CUDA_CHECK(cudaFree(d_col_idx_small));
        CUDA_CHECK(cudaFree(d_vals_small));
    }

    CUDA_CHECK(cudaFree(d_is_small_big));
    CUDA_CHECK(cudaFree(A_big.d_rowptr));
    CUDA_CHECK(cudaFree(A_big.d_colind));
    CUDA_CHECK(cudaFree(A_big.d_vals));
    CUDA_CHECK(cudaFree(d_x_big));
    CUDA_CHECK(cudaFree(d_y_big));
}

// ====== 3. Real matrix benchmark：warp vs Seg-CAMLB vs Hybrid vs cuSPARSE ======
void run_real_matrix_benchmark(const char *csr_file) {
    printf("\n==== Real matrix benchmark (Hybrid Seg-CAMLB) ====\n");
    printf("Loading CSR from %s ...\n", csr_file);

    std::vector<int>    H_rowptr;
    std::vector<int>    H_colind;
    std::vector<double> H_vals;
    int rows, cols;

    if (!load_csr_txt(csr_file, H_rowptr, H_colind, H_vals, rows, cols)) {
        fprintf(stderr, "Failed to load CSR matrix\n");
        return;
    }

    int nnz = (int)H_colind.size();
    printf("Matrix: rows=%d, cols=%d, nnz=%d\n", rows, cols, nnz);

    CsrMatrix A_big;
    createCsrOnDevice(H_rowptr, H_colind, H_vals, rows, cols, A_big);

    // init cuSPARSE
    init_cusparse();

    // x 向量全 1
    std::vector<double> H_x(cols, 1.0);
    double *d_x_big, *d_y_big;
    CUDA_CHECK(cudaMalloc(&d_x_big, cols * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_big, rows * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x_big, H_x.data(),
                          cols * sizeof(double), cudaMemcpyHostToDevice));

    // 0) cuSPARSE baseline
    float t_cusparse_ms = benchmark_kernel([&]() {
        cusparse_csr_spmv(A_big, d_x_big, d_y_big);
    });
    printf("cuSPARSE Dcsrmv time = %.3f ms\n", t_cusparse_ms);

    // 1) 纯 warp-per-row baseline
    float t_warp_ms = benchmark_kernel([&]() {
        csr_spmv_warp_per_row(A_big, d_x_big, d_y_big);
    });
    printf("warp-per-row   time = %.3f ms\n", t_warp_ms);
    printf("Speedup (warp-per-row / cuSPARSE) = %.3fx\n",
           t_warp_ms / t_cusparse_ms);

    // 2) 纯全局 Segment-CAMLB（所有行都交给 Seg-CAMLB）
    std::vector<int> all_rows(rows);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    int target_nnz_per_tile = 4096;
    int num_tiles_hint = std::max(1, nnz / target_nnz_per_tile);

    ReorderedTiles rt_all = build_segment_tiles_for_rows(
        H_rowptr, H_colind, H_vals,
        all_rows,
        rows, cols,
        /*seg_elems=*/16,
        num_tiles_hint);

    int num_tiles_all = rt_all.num_tiles;
    int nnz_all       = (int)rt_all.row_idx.size();

    int *d_tile_ptr_all = nullptr;
    int *d_row_idx_all  = nullptr;
    int *d_col_idx_all  = nullptr;
    double *d_vals_all  = nullptr;

    if (num_tiles_all > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_all, (num_tiles_all + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_all,  nnz_all * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_all,  nnz_all * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_all,     nnz_all * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_all, rt_all.tile_ptr.data(),
                              (num_tiles_all + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_all, rt_all.row_idx.data(),
                              nnz_all * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_all, rt_all.col_idx.data(),
                              nnz_all * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_all, rt_all.vals.data(),
                              nnz_all * sizeof(double), cudaMemcpyHostToDevice));

        float t_seg_all_ms = benchmark_kernel([&]() {
            CUDA_CHECK(cudaMemset(d_y_big, 0, rows * sizeof(double)));
            segcamlb_spmv_warp_per_tile(
                rt_all,
                d_tile_ptr_all,
                d_row_idx_all,
                d_col_idx_all,
                d_vals_all,
                d_x_big,
                d_y_big);
        });
        printf("Pure Seg-CAMLB (all rows) time = %.3f ms\n", t_seg_all_ms);
        printf("Speedup (Seg-CAMLB-all / warp-per-row) = %.3fx\n",
               t_warp_ms / t_seg_all_ms);
        printf("Speedup (Seg-CAMLB-all / cuSPARSE) = %.3fx\n",
               t_cusparse_ms / t_seg_all_ms);
    }

    // 3) Hybrid：小行 → Seg-CAMLB，大行 → warp-per-row
    int nnz_threshold = 64;  // 先用固定阈值，后面可以再调
    std::vector<int> small_rows;
    std::vector<unsigned char> is_small;
    classify_small_rows_by_nnz(H_rowptr, nnz_threshold, small_rows, is_small);
    printf("small rows = %zu (nnz <= %d)\n",
           small_rows.size(), nnz_threshold);

    unsigned char *d_is_small_big = nullptr;
    CUDA_CHECK(cudaMalloc(&d_is_small_big, rows * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemcpy(d_is_small_big, is_small.data(),
                          rows * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    ReorderedTiles rt_small = build_segment_tiles_for_rows(
        H_rowptr, H_colind, H_vals,
        small_rows,
        rows, cols,
        /*seg_elems=*/16,
        /*num_tiles_hint=*/num_tiles_hint * 2);

    int num_tiles_small = rt_small.num_tiles;
    int nnz_small       = (int)rt_small.row_idx.size();

    int *d_tile_ptr_small = nullptr;
    int *d_row_idx_small  = nullptr;
    int *d_col_idx_small  = nullptr;
    double *d_vals_small  = nullptr;

    if (num_tiles_small > 0) {
        CUDA_CHECK(cudaMalloc(&d_tile_ptr_small, (num_tiles_small + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_row_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_idx_small,  nnz_small * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_vals_small,     nnz_small * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_tile_ptr_small, rt_small.tile_ptr.data(),
                              (num_tiles_small + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_idx_small, rt_small.row_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx_small, rt_small.col_idx.data(),
                              nnz_small * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals_small, rt_small.vals.data(),
                              nnz_small * sizeof(double), cudaMemcpyHostToDevice));
    }

    float t_hybrid_ms = benchmark_kernel([&]() {
        CUDA_CHECK(cudaMemset(d_y_big, 0, rows * sizeof(double)));

        // 大行：warp-per-row（跳过小行）
        csr_spmv_warp_per_row_skip(A_big, d_x_big, d_y_big, d_is_small_big);

        // 小行：Seg-CAMLB
        if (num_tiles_small > 0) {
            segcamlb_spmv_warp_per_tile(
                rt_small,
                d_tile_ptr_small,
                d_row_idx_small,
                d_col_idx_small,
                d_vals_small,
                d_x_big,
                d_y_big);
        }
    });

    printf("Hybrid (warp-per-row big + Seg-CAMLB small) time = %.3f ms\n",
           t_hybrid_ms);
    printf("Speedup (Hybrid / warp-per-row) = %.3fx\n",
           t_warp_ms / t_hybrid_ms);
    printf("Speedup (Hybrid / cuSPARSE) = %.3fx\n",
           t_cusparse_ms / t_hybrid_ms);

    // 释放显存
    if (d_tile_ptr_all) {
        CUDA_CHECK(cudaFree(d_tile_ptr_all));
        CUDA_CHECK(cudaFree(d_row_idx_all));
        CUDA_CHECK(cudaFree(d_col_idx_all));
        CUDA_CHECK(cudaFree(d_vals_all));
    }
    if (num_tiles_small > 0) {
        CUDA_CHECK(cudaFree(d_tile_ptr_small));
        CUDA_CHECK(cudaFree(d_row_idx_small));
        CUDA_CHECK(cudaFree(d_col_idx_small));
        CUDA_CHECK(cudaFree(d_vals_small));
    }
    CUDA_CHECK(cudaFree(d_is_small_big));

    CUDA_CHECK(cudaFree(A_big.d_rowptr));
    CUDA_CHECK(cudaFree(A_big.d_colind));
    CUDA_CHECK(cudaFree(A_big.d_vals));
    CUDA_CHECK(cudaFree(d_x_big));
    CUDA_CHECK(cudaFree(d_y_big));
}

int main() {
    // 1. 小矩阵 sanity check
    run_small_sanity_test();

    // 2. synthetic heavy-tailed benchmark
    run_skewed_benchmark_hybrid();

    // 3. Real matrix benchmark（改成你自己的 csr.txt 路径）
    run_real_matrix_benchmark("bcsstk32.csr.txt");

    destroy_cusparse();
    return 0;
}
