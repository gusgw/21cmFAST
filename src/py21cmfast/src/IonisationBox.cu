// The conditional ionising-photon number of the excursion-set ionisation on the GPU: the
// per-cell part of calculate_conditional_nion (IonisationBox.c) for Eulerian source grids with
// interpolation tables, for both populations (ACG and MCG) and with the term from the previous
// redshift. The filtered real-space grids are read from the device copies the radius loop has
// just made (device_filtered_output in filtering.cu); only the N_ion grids come back to the host.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "cexcept.h"
#include "exceptions.h"
#include "logger.h"

#include "Constants.h"
#include "InputParameters.h"
#include "interp_tables.h"
#include "interpolation_types.h"

#include "IonisationBox_gpu.h"

#define NION_THREADS 256

// One interpolation table as the kernel sees it (RGTable1D_f / RGTable2D_f, rows flattened).
struct DeviceTable1D {
    double x_min, x_width;
    int n_bin;
    const float *y;
};

struct DeviceTable2D {
    double x_min, x_width, y_min, y_width;
    int nx, ny;
    const float *z;  // z[i * ny + j] = z_arr[i][j]
};

struct NionTables {
    struct DeviceTable1D acg_1d;
    struct DeviceTable2D acg_2d, mcg_2d, acg_2d_prev, mcg_2d_prev;
};

// These two follow the single-precision table functions of interpolation.c
// (EvaluateRGTable1D_f, EvaluateRGTable2D_f) that the ionisation uses, on a flat device copy of
// the float tables, and clamp a bin outside the table and count it. interpolation.cu has the
// double-precision RGTable1D/RGTable2D versions, which neither clamp nor read float tables, so
// they cannot be shared.
// EvaluateRGTable1D_f (interpolation.c), which clamps the bin to the table.
__device__ inline double eval_table_1d(double x, const struct DeviceTable1D &t,
                                       unsigned int *oob) {
    int idx = (int)floor((x - t.x_min) / t.x_width);
    if (idx < 0) {
        idx = 0;
        *oob = 1;
    } else if (idx > t.n_bin - 2) {
        idx = t.n_bin - 2;
        *oob = 1;
    }
    double table_val = t.x_min + t.x_width * (float)idx;
    double interp_point = (x - table_val) / t.x_width;
    return t.y[idx] * (1 - interp_point) + t.y[idx + 1] * (interp_point);
}

// EvaluateRGTable2D_f (interpolation.c). The CPU function does not check the bins; here a bin
// outside the table is clamped, so that the kernel cannot read outside the table, and counted.
__device__ inline double eval_table_2d(double x, double y, const struct DeviceTable2D &t,
                                       unsigned int *oob) {
    int x_idx = (int)floor((x - t.x_min) / t.x_width);
    int y_idx = (int)floor((y - t.y_min) / t.y_width);
    if (x_idx < 0 || x_idx > t.nx - 2 || y_idx < 0 || y_idx > t.ny - 2) {
        *oob = 1;
        x_idx = min(max(x_idx, 0), t.nx - 2);
        y_idx = min(max(y_idx, 0), t.ny - 2);
    }
    double x_table = t.x_min + t.x_width * (double)x_idx;
    double y_table = t.y_min + t.y_width * (double)y_idx;
    double interp_point_x = (x - x_table) / t.x_width;
    double interp_point_y = (y - y_table) / t.y_width;
    const float *row0 = t.z + (size_t)x_idx * t.ny;
    const float *row1 = row0 + t.ny;
    double left_edge = row0[y_idx] * (1 - interp_point_y) + row0[y_idx + 1] * (interp_point_y);
    double right_edge = row1[y_idx] * (1 - interp_point_y) + row1[y_idx + 1] * (interp_point_y);
    return left_edge * (1 - interp_point_x) + right_edge * (interp_point_x);
}

// evaluate_nion_conditional_acg with interpolation tables. With a 1-D ACG table the current and
// previous evaluations both read the one 1-D table, as they do on the CPU.
__device__ inline double eval_nion_acg(double delta, double log10_mturn_acg, bool prev,
                                       const struct NionSpecGPU &s, const struct NionTables &t,
                                       unsigned int *oob) {
    if (s.acg_table_2d)
        return exp(eval_table_2d(delta, log10_mturn_acg, prev ? t.acg_2d_prev : t.acg_2d, oob));
    return exp(eval_table_1d(delta, t.acg_1d, oob));
}

// evaluate_nion_conditional_mcg with interpolation tables.
__device__ inline double eval_nion_mcg(double delta, double log10_mturn_acg,
                                       double log10_mturn_mcg, bool prev,
                                       const struct NionSpecGPU &s, const struct NionTables &t,
                                       unsigned int *oob) {
    if (pow(10., log10_mturn_acg) > s.mcg_acg_mturn_limit) return 0.;
    return exp(eval_table_2d(delta, log10_mturn_mcg, prev ? t.mcg_2d_prev : t.mcg_2d, oob));
}

// One thread per cell, in the order of grid_index_general. Each block sums its cells' N_ion in
// double by a fixed tree, so the totals do not depend on scheduling.
__global__ void conditional_nion_kernel(struct NionSpecGPU s, struct NionTables t, int dim_x,
                                        int dim_y, int dim_z, const float *deltax,
                                        const float *prev_deltax,
                                        const float *log10_mturn_acg_grid,
                                        const float *log10_mturn_mcg_grid,
                                        const float *prev_nion_acg, const float *prev_nion_mcg,
                                        float *nion_acg_out, float *nion_mcg_out,
                                        double *block_sums, unsigned int *oob_cells) {
    __shared__ double sum_acg[NION_THREADS];
    __shared__ double sum_mcg[NION_THREADS];

    unsigned long long n_cells = (unsigned long long)dim_x * dim_y * dim_z;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    double my_acg = 0., my_mcg = 0.;

    if (idx < n_cells) {
        unsigned int oob = 0;
        unsigned long long z = idx % dim_z;
        unsigned long long xy = idx / dim_z;  // y + dim_y * x
        unsigned long long idx_f = z + 2ULL * (dim_z / 2 + 1) * xy;  // grid_index_fftw_r

        // clip_and_get_extrema's [-1, 1e6], then calculate_conditional_nion's lower limit
        float dens_f = fmaxf(fmin(deltax[idx_f], 1e6), -1.);
        dens_f = fmaxf(dens_f, -1. + FRACT_FLOAT_ERR);
        double curr_dens = dens_f;

        double log10_mturn_acg = s.log10_mturn_acg_homogeneous;
        if (s.mturn_acg_from_grid)
            log10_mturn_acg = fmaxf(fmin(log10_mturn_acg_grid[idx_f], s.log10_mturn_max), 0.);

        double nion_acg, nion_mcg = 0.;
        double prev_acg = 0., prev_mcg = 0.;
        if (s.mcgs) {
            double log10_mturn_mcg =
                fmaxf(fmin(log10_mturn_mcg_grid[idx_f], s.log10_mturn_max), 0.);
            nion_mcg =
                eval_nion_mcg(curr_dens, log10_mturn_acg, log10_mturn_mcg, false, s, t, &oob);
            if (s.prev_term) {
                double prev_dens = fmaxf(fmin(prev_deltax[idx_f], 1e6), -1.);
                prev_acg = eval_nion_acg(prev_dens, log10_mturn_acg, true, s, t, &oob);
                prev_mcg =
                    eval_nion_mcg(prev_dens, log10_mturn_acg, log10_mturn_mcg, true, s, t, &oob);
            }
        }
        nion_acg = eval_nion_acg(curr_dens, log10_mturn_acg, false, s, t, &oob);

        if (s.mcgs) {
            // the clipping and the previous-redshift term of calculate_conditional_nion
            if (nion_acg > s.nion_prefactor_acg) nion_acg = s.nion_prefactor_acg;
            if (nion_acg < 0.) nion_acg = 1e-40;
            if (prev_acg > s.nion_prefactor_acg) prev_acg = s.nion_prefactor_acg;
            if (prev_acg < 0.) prev_acg = 1e-40;
            float out_acg = prev_nion_acg[idx] + nion_acg - prev_acg;
            if (out_acg > s.nion_prefactor_acg) out_acg = s.nion_prefactor_acg;
            nion_acg_out[idx] = out_acg;
            my_acg = out_acg;

            if (nion_mcg > s.nion_prefactor_mcg) nion_mcg = s.nion_prefactor_mcg;
            if (nion_mcg < 0.) nion_mcg = 1e-40;
            if (prev_mcg > s.nion_prefactor_mcg) prev_mcg = s.nion_prefactor_mcg;
            if (prev_mcg < 0.) prev_mcg = 1e-40;
            float out_mcg = prev_nion_mcg[idx] + nion_mcg - prev_mcg;
            if (out_mcg > s.nion_prefactor_mcg) out_mcg = s.nion_prefactor_mcg;
            nion_mcg_out[idx] = out_mcg;
            my_mcg = out_mcg;
        } else {
            nion_acg_out[idx] = nion_acg;
            my_acg = nion_acg;
        }
        if (oob) atomicAdd(oob_cells, 1u);
    }

    sum_acg[threadIdx.x] = my_acg;
    sum_mcg[threadIdx.x] = my_mcg;
    __syncthreads();
    for (unsigned int stride = NION_THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sum_acg[threadIdx.x] += sum_acg[threadIdx.x + stride];
            sum_mcg[threadIdx.x] += sum_mcg[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_sums[2 * blockIdx.x] = sum_acg[0];
        block_sums[2 * blockIdx.x + 1] = sum_mcg[0];
    }
}

// Device buffers, allocated at the first radius of a ComputeIonizedBox call and freed at its end
// (free_conditional_nion_gpu).
static struct {
    size_t n_cells, n_blocks;
    float *nion_acg, *nion_mcg, *prev_nion_acg, *prev_nion_mcg;
    double *block_sums;
    double *h_block_sums;
    unsigned int *oob_cells;
    float *tables;  // all the tables the kernel reads, one after another
    float *h_tables;
    size_t table_floats;
} nion_dev;

void free_conditional_nion_gpu(void) {
    cudaFree(nion_dev.nion_acg);
    cudaFree(nion_dev.nion_mcg);
    cudaFree(nion_dev.prev_nion_acg);
    cudaFree(nion_dev.prev_nion_mcg);
    cudaFree(nion_dev.block_sums);
    cudaFree(nion_dev.oob_cells);
    cudaFree(nion_dev.tables);
    free(nion_dev.h_block_sums);
    free(nion_dev.h_tables);
    memset(&nion_dev, 0, sizeof(nion_dev));
}

static void ensure_nion_buffers(size_t n_cells, size_t n_blocks, size_t table_floats) {
    if (n_cells != nion_dev.n_cells || table_floats > nion_dev.table_floats) {
        free_conditional_nion_gpu();
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.nion_acg, n_cells * sizeof(float)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.nion_mcg, n_cells * sizeof(float)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.prev_nion_acg, n_cells * sizeof(float)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.prev_nion_mcg, n_cells * sizeof(float)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.block_sums, 2 * n_blocks * sizeof(double)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.oob_cells, sizeof(unsigned int)));
        CATCH_CUDA_ERROR(cudaMalloc(&nion_dev.tables, table_floats * sizeof(float)));
        nion_dev.h_block_sums = (double *)malloc(2 * n_blocks * sizeof(double));
        nion_dev.h_tables = (float *)malloc(table_floats * sizeof(float));
        if (!nion_dev.h_block_sums || !nion_dev.h_tables) Throw(MemoryAllocError);
        nion_dev.n_cells = n_cells;
        nion_dev.n_blocks = n_blocks;
        nion_dev.table_floats = table_floats;
    }
}

static size_t table_2d_floats(const RGTable2D_f *t) { return (size_t)t->nx_bin * t->ny_bin; }

static void require_table(bool allocated, const char *name) {
    if (!allocated) {
        LOG_ERROR("GPU conditional N_ion: the %s table has not been initialised.", name);
        Throw(TableEvaluationError);
    }
}

// Copy a 2-D table's rows into the staging buffer at *offset and describe its device copy.
static struct DeviceTable2D stage_table_2d(const RGTable2D_f *t, size_t *offset) {
    struct DeviceTable2D d;
    d.x_min = t->x_min;
    d.x_width = t->x_width;
    d.y_min = t->y_min;
    d.y_width = t->y_width;
    d.nx = t->nx_bin;
    d.ny = t->ny_bin;
    for (int i = 0; i < t->nx_bin; i++)
        memcpy(nion_dev.h_tables + *offset + (size_t)i * t->ny_bin, t->z_arr[i],
               t->ny_bin * sizeof(float));
    d.z = nion_dev.tables + *offset;
    *offset += table_2d_floats(t);
    return d;
}

void calculate_conditional_nion_gpu(const struct NionSpecGPU *spec, const int box_dim[3],
                                    const float *d_deltax, const float *d_prev_deltax,
                                    const float *d_log10_mturn_acg,
                                    const float *d_log10_mturn_mcg, const float *h_prev_nion_acg,
                                    const float *h_prev_nion_mcg, float *h_nion_acg,
                                    float *h_nion_mcg, double *total_acg, double *total_mcg) {
    size_t n_cells = (size_t)box_dim[0] * box_dim[1] * box_dim[2];
    size_t n_blocks = (n_cells + NION_THREADS - 1) / NION_THREADS;

    RGTable1D_f *acg_1d;
    RGTable2D_f *acg_2d, *mcg_2d, *acg_2d_prev, *mcg_2d_prev;
    get_nion_conditional_tables(&acg_1d, &acg_2d, &mcg_2d, &acg_2d_prev, &mcg_2d_prev);

    // The tables the kernel reads
    bool need_acg_1d = !spec->acg_table_2d;
    bool need_acg_2d = spec->acg_table_2d;
    bool need_acg_2d_prev = spec->acg_table_2d && spec->mcgs && spec->prev_term;
    bool need_mcg_2d = spec->mcgs;
    bool need_mcg_2d_prev = spec->mcgs && spec->prev_term;
    size_t table_floats = 0;
    if (need_acg_1d) {
        require_table(acg_1d->allocated, "1-D ACG");
        table_floats += acg_1d->n_bin;
    }
    if (need_acg_2d) {
        require_table(acg_2d->allocated, "2-D ACG");
        table_floats += table_2d_floats(acg_2d);
    }
    if (need_acg_2d_prev) {
        require_table(acg_2d_prev->allocated, "previous 2-D ACG");
        table_floats += table_2d_floats(acg_2d_prev);
    }
    if (need_mcg_2d) {
        require_table(mcg_2d->allocated, "2-D MCG");
        table_floats += table_2d_floats(mcg_2d);
    }
    if (need_mcg_2d_prev) {
        require_table(mcg_2d_prev->allocated, "previous 2-D MCG");
        table_floats += table_2d_floats(mcg_2d_prev);
    }

    ensure_nion_buffers(n_cells, n_blocks, table_floats);

    struct NionTables t;
    memset(&t, 0, sizeof(t));
    size_t offset = 0;
    if (need_acg_1d) {
        t.acg_1d.x_min = acg_1d->x_min;
        t.acg_1d.x_width = acg_1d->x_width;
        t.acg_1d.n_bin = acg_1d->n_bin;
        memcpy(nion_dev.h_tables + offset, acg_1d->y_arr, acg_1d->n_bin * sizeof(float));
        t.acg_1d.y = nion_dev.tables + offset;
        offset += acg_1d->n_bin;
    }
    if (need_acg_2d) t.acg_2d = stage_table_2d(acg_2d, &offset);
    if (need_acg_2d_prev) t.acg_2d_prev = stage_table_2d(acg_2d_prev, &offset);
    if (need_mcg_2d) t.mcg_2d = stage_table_2d(mcg_2d, &offset);
    if (need_mcg_2d_prev) t.mcg_2d_prev = stage_table_2d(mcg_2d_prev, &offset);
    CATCH_CUDA_ERROR(cudaMemcpy(nion_dev.tables, nion_dev.h_tables, offset * sizeof(float),
                                cudaMemcpyHostToDevice));

    if (spec->mcgs) {
        CATCH_CUDA_ERROR(cudaMemcpy(nion_dev.prev_nion_acg, h_prev_nion_acg,
                                    n_cells * sizeof(float), cudaMemcpyHostToDevice));
        CATCH_CUDA_ERROR(cudaMemcpy(nion_dev.prev_nion_mcg, h_prev_nion_mcg,
                                    n_cells * sizeof(float), cudaMemcpyHostToDevice));
    }
    CATCH_CUDA_ERROR(cudaMemset(nion_dev.oob_cells, 0, sizeof(unsigned int)));

    conditional_nion_kernel<<<n_blocks, NION_THREADS>>>(
        *spec, t, box_dim[0], box_dim[1], box_dim[2], d_deltax, d_prev_deltax, d_log10_mturn_acg,
        d_log10_mturn_mcg, nion_dev.prev_nion_acg, nion_dev.prev_nion_mcg, nion_dev.nion_acg,
        nion_dev.nion_mcg, nion_dev.block_sums, nion_dev.oob_cells);
    CATCH_CUDA_ERROR(cudaGetLastError());

    CATCH_CUDA_ERROR(cudaMemcpy(h_nion_acg, nion_dev.nion_acg, n_cells * sizeof(float),
                                cudaMemcpyDeviceToHost));
    if (spec->mcgs) {
        CATCH_CUDA_ERROR(cudaMemcpy(h_nion_mcg, nion_dev.nion_mcg, n_cells * sizeof(float),
                                    cudaMemcpyDeviceToHost));
    }
    CATCH_CUDA_ERROR(cudaMemcpy(nion_dev.h_block_sums, nion_dev.block_sums,
                                2 * n_blocks * sizeof(double), cudaMemcpyDeviceToHost));
    unsigned int oob_cells;
    CATCH_CUDA_ERROR(
        cudaMemcpy(&oob_cells, nion_dev.oob_cells, sizeof(unsigned int), cudaMemcpyDeviceToHost));

    // The block sums are added in block order, so the totals are the same on every run.
    double acg = 0., mcg = 0.;
    for (size_t b = 0; b < n_blocks; b++) {
        acg += nion_dev.h_block_sums[2 * b];
        mcg += nion_dev.h_block_sums[2 * b + 1];
    }
    *total_acg = acg;
    *total_mcg = mcg;

    if (oob_cells > 0) {
        LOG_WARNING(
            "GPU conditional N_ion: %u cells fell outside an interpolation table and were "
            "clamped to its edge.",
            oob_cells);
    }
}
