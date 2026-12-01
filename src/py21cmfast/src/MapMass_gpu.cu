// Re-write of perturb_field.c for being accessible within the MCMC

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <complex.h>
#include <omp.h>
#include <fftw3.h>

// GPU
#include <cuda.h>
#include <cuda_runtime.h>

#include "cexcept.h"
#include "exceptions.h"
#include "logger.h"
#include "Constants.h"
#include "indexing.h"
#include "indexing.cuh"
#include "InputParameters.h"
#include "OutputStructs.h"
#include "cosmology.h"
#include "dft.h"
#include "debugging.h"
#include "filtering.h"

#include "PerturbedField.h"

// R_INDEX and HII_R_INDEX for the kernel, through the shared grid_index_general_d (indexing.cuh).
__device__ inline unsigned long long compute_R_INDEX(int i, int j, int k, int dim, long long d_para) {
    int d[3] = {dim, dim, (int)d_para};
    return grid_index_general_d(i, j, k, d);
}

__device__ inline unsigned long long compute_HII_R_INDEX(int i, int j, int k, int hii_d, long long hii_d_para) {
    int d[3] = {hii_d, hii_d, (int)hii_d_para};
    return grid_index_general_d(i, j, k, d);
}

// Is const needed as well as __restrict__?
__global__ void perturb_density_field_kernel(
    double *resampled_box,
    // const float* __restrict__ hires_density,
    // const float* __restrict__ hires_vx,
    // const float* __restrict__ hires_vy,
    // const float* __restrict__ hires_vz,
    // const float* __restrict__ lowres_vx,
    // const float* __restrict__ lowres_vy,
    // const float* __restrict__ lowres_vz,
    // const float* __restrict__ hires_vx_2LPT,
    // const float* __restrict__ hires_vy_2LPT,
    // const float* __restrict__ hires_vz_2LPT,
    // const float* __restrict__ lowres_vx_2LPT,
    // const float* __restrict__ lowres_vy_2LPT,
    // const float* __restrict__ lowres_vz_2LPT,
    float* hires_density,
    float* hires_vx,
    float* hires_vy,
    float* hires_vz,
    float* lowres_vx,
    float* lowres_vy,
    float* lowres_vz,
    float* hires_vx_2LPT,
    float* hires_vy_2LPT,
    float* hires_vz_2LPT,
    float* lowres_vx_2LPT,
    float* lowres_vy_2LPT,
    float* lowres_vz_2LPT,
    int dimension, int DIM,
    long long d_para, long long hii_d, long long hii_d_para,
    int out_dim_z,            // the output grid's line-of-sight size: D_PARA or HII_D_PARA
    double f_pixel_factor, double init_growth_factor,
    double velocity_scale, double velocity_scale_z,
    bool perturb_on_high_res, bool use_2lpt,
    double vdf_2LPT_xy, double vdf_2LPT_z
    ) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < DIM * DIM * d_para) {

        // Get index of density cell
        int i = idx / (d_para * DIM);
        int j = (idx / d_para) % DIM;
        int k = idx % d_para;

        unsigned long long r_index = compute_R_INDEX(i, j, k, DIM, d_para);

        // ============================================================
        // CPU-MATCHING ALGORITHM: Start with integer position, apply
        // velocity displacement in dens_dim units, then scale to out_dim
        // ============================================================

        // Position initialization: integer cell index (matches CPU)
        double pos_x = (double)i;
        double pos_y = (double)j;
        double pos_z = (double)k;

        // Dimension ratios (matches CPU)
        double dim_ratio_vel = 1.0 / (double)f_pixel_factor;  // vel_dim / dens_dim
        double dim_ratio_out = (double)dimension / (double)DIM;  // out_dim / dens_dim

        // Velocity displacement factor in dens_dim units (matches CPU vdf)
        // CPU: vdf = velocity_scale * BOX_LEN / box_size * dens_dim
        // Since velocity_scale = (growth - init_growth) / BOX_LEN,
        // and box_size = BOX_LEN (cubic), we have:
        // vdf = velocity_scale * DIM
        double vdf_xy = (double)velocity_scale * (double)DIM;
        double vdf_z = (double)velocity_scale_z * (double)d_para;

        // Update locations
        unsigned long long HII_index = 0;
        int HII_i = 0, HII_j = 0, HII_k = 0;
        float vel_x = 0, vel_y = 0, vel_z = 0;

        if (perturb_on_high_res) {
            // Apply velocity displacement in dens_dim units (matches CPU)
            vel_x = hires_vx[r_index];
            vel_y = hires_vy[r_index];
            vel_z = hires_vz[r_index];
            pos_x += (double)vel_x * vdf_xy;
            pos_y += (double)vel_y * vdf_xy;
            pos_z += (double)vel_z * vdf_z;
        }
        else {
            // Match CPU resample_index exactly: idx_out = (int)(idx_in * dim_ratio + 0.5)
            HII_i = (int)(i * dim_ratio_vel + 0.5);
            HII_j = (int)(j * dim_ratio_vel + 0.5);
            HII_k = (int)(k * dim_ratio_vel + 0.5);
            // Match CPU wrap_coord: wrap into [0, hii_d)
            {
                int c[3] = {HII_i, HII_j, HII_k};
                int n[3] = {(int)hii_d, (int)hii_d, (int)hii_d_para};
                wrap_coord_d(c, n);
                HII_i = c[0]; HII_j = c[1]; HII_k = c[2];
            }
            HII_index = compute_HII_R_INDEX(HII_i, HII_j, HII_k, hii_d, hii_d_para);
            // Apply velocity displacement in dens_dim units (matches CPU)
            vel_x = lowres_vx[HII_index];
            vel_y = lowres_vy[HII_index];
            vel_z = lowres_vz[HII_index];
            pos_x += (double)vel_x * vdf_xy;
            pos_y += (double)vel_y * vdf_xy;
            pos_z += (double)vel_z * vdf_z;
        }

        // 2LPT (add second order corrections)
        // Matches CPU map_mass.c:169-171: pos -= vel_2LPT * vdf_2LPT
        if (use_2lpt) {
            if (perturb_on_high_res) {
                pos_x -= (double)hires_vx_2LPT[r_index] * vdf_2LPT_xy;
                pos_y -= (double)hires_vy_2LPT[r_index] * vdf_2LPT_xy;
                pos_z -= (double)hires_vz_2LPT[r_index] * vdf_2LPT_z;
            }
            else {
                pos_x -= (double)lowres_vx_2LPT[HII_index] * vdf_2LPT_xy;
                pos_y -= (double)lowres_vy_2LPT[HII_index] * vdf_2LPT_xy;
                pos_z -= (double)lowres_vz_2LPT[HII_index] * vdf_2LPT_z;
            }
        }

        // Scale position to output grid dimensions (matches CPU: pos *= dim_ratio_out)
        pos_x *= dim_ratio_out;
        pos_y *= dim_ratio_out;
        pos_z *= dim_ratio_out;

        // Output dimensions for wrapping
        int out_dim_xy = dimension;

        // ============================================================
        // CPU-MATCHING CIC: floor-based corner algorithm
        // ============================================================

        // Get base cell index using floor (matches CPU)
        int xi = (int)floor(pos_x);
        int yi = (int)floor(pos_y);
        int zi = (int)floor(pos_z);

        // Get +1 neighbor indices
        int xp1 = xi + 1;
        int yp1 = yi + 1;
        int zp1 = zi + 1;

        // Fractional distance from base cell (matches CPU: dist = pos - floor(pos))
        double d_x = pos_x - (double)xi;
        double d_y = pos_y - (double)yi;
        double d_z = pos_z - (double)zi;

        // Wrap the base and +1 indices into [0, out_dim) (as the CPU's wrap_coord)
        {
            int n[3] = {out_dim_xy, out_dim_xy, out_dim_z};
            int c[3] = {xi, yi, zi};
            int cp[3] = {xp1, yp1, zp1};
            wrap_coord_d(c, n);
            wrap_coord_d(cp, n);
            xi = c[0]; yi = c[1]; zi = c[2];
            xp1 = cp[0]; yp1 = cp[1]; zp1 = cp[2];
        }

        // CIC weights (matches CPU: t = 1 - d)
        double t_x = 1.0 - d_x;
        double t_y = 1.0 - d_y;
        double t_z = 1.0 - d_z;

        // double scaled_density = 1 + init_growth_factor * __ldg(&hires_density[r_index]);
        double scaled_density = 1.0 + init_growth_factor * hires_density[r_index];

        if (perturb_on_high_res) {
            // Redistribute the mass over the 8 neighbouring cells according to cloud in cell
            // Cell mass = (1 + init_growth_factor * orig_density) * (proportion of mass to distribute)
            atomicAdd(&resampled_box[compute_R_INDEX(xi, yi, zi, DIM, d_para)], scaled_density * t_x * t_y * t_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xp1, yi, zi, DIM, d_para)], scaled_density * d_x * t_y * t_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xi, yp1, zi, DIM, d_para)], scaled_density * t_x * d_y * t_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xp1, yp1, zi, DIM, d_para)], scaled_density * d_x * d_y * t_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xi, yi, zp1, DIM, d_para)], scaled_density * t_x * t_y * d_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xp1, yi, zp1, DIM, d_para)], scaled_density * d_x * t_y * d_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xi, yp1, zp1, DIM, d_para)], scaled_density * t_x * d_y * d_z);
            atomicAdd(&resampled_box[compute_R_INDEX(xp1, yp1, zp1, DIM, d_para)], scaled_density * d_x * d_y * d_z);
        }
        else {
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xi, yi, zi, hii_d, hii_d_para)], scaled_density * t_x * t_y * t_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xp1, yi, zi, hii_d, hii_d_para)], scaled_density * d_x * t_y * t_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xi, yp1, zi, hii_d, hii_d_para)], scaled_density * t_x * d_y * t_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xp1, yp1, zi, hii_d, hii_d_para)], scaled_density * d_x * d_y * t_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xi, yi, zp1, hii_d, hii_d_para)], scaled_density * t_x * t_y * d_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xp1, yi, zp1, hii_d, hii_d_para)], scaled_density * d_x * t_y * d_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xi, yp1, zp1, hii_d, hii_d_para)], scaled_density * t_x * d_y * d_z);
            atomicAdd(&resampled_box[compute_HII_R_INDEX(xp1, yp1, zp1, hii_d, hii_d_para)], scaled_density * d_x * d_y * d_z);
        }
    }
}

// ---------------------------------------------------------------------------
// Device copies of the initial conditions, kept between calls.
//
// MapMass_gpu reads the same initial-conditions arrays at every redshift of a
// simulation, so they are copied to the device once and kept. They are copied
// again whenever the arrays given differ from the ones on the device: the key
// is a 64-bit hash of the arrays' full contents, their sizes and the options
// that choose them. A key on the host address alone is not safe, because a
// second set of initial conditions in the same process (another seed, or the
// next test) can be given memory at the address the first set had. Hashing
// reads the arrays once on the host, which costs well under half of copying
// them to the device.
// ---------------------------------------------------------------------------

#define N_IC_ARRAYS 7  // density, three velocities, three 2LPT velocities

static float *ic_dev[N_IC_ARRAYS];
static size_t ic_dev_bytes[N_IC_ARRAYS];
static uint64_t ic_dev_key;
static bool ic_dev_valid = false;

// FNV-1a over 64-bit words, in eight independent lanes so that it vectorises
static uint64_t hash_bytes(uint64_t seed, const void *data, size_t n) {
    const uint64_t prime = 0x100000001b3ULL;
    uint64_t lanes[8];
    for (int l = 0; l < 8; l++) lanes[l] = seed + 0x9e3779b97f4a7c15ULL * (l + 1);
    const unsigned char *bytes = (const unsigned char *)data;
    size_t n_words = n / 8, i = 0;
    for (; i + 8 <= n_words; i += 8) {
        for (int l = 0; l < 8; l++) {
            uint64_t w;
            memcpy(&w, bytes + 8 * (i + l), 8);
            lanes[l] = (lanes[l] ^ w) * prime;
        }
    }
    uint64_t h = seed ^ (uint64_t)n;
    for (int l = 0; l < 8; l++) h = (h ^ lanes[l]) * prime;
    for (; i < n_words; i++) {
        uint64_t w;
        memcpy(&w, bytes + 8 * i, 8);
        h = (h ^ w) * prime;
    }
    for (size_t j = 8 * n_words; j < n; j++) h = (h ^ bytes[j]) * prime;
    return h;
}

// Return in d_out the device copies of the arrays MapMass_gpu reads: hires
// density, then the three velocities and the three 2LPT velocities on the
// perturbation grid (NULL when 2LPT is off), copying them first if needed.
static void ic_device_arrays(InitialConditions *boxes, size_t vel_bytes, bool use_2lpt,
                             float *d_out[N_IC_ARRAYS]) {
    bool high_res = matter_options_global->PERTURB_ON_HIGH_RES;
    const float *host[N_IC_ARRAYS] = {NULL};
    size_t bytes[N_IC_ARRAYS] = {0};
    host[0] = boxes->hires_density;
    bytes[0] = TOT_NUM_PIXELS * sizeof(float);
    host[1] = high_res ? boxes->hires_vx : boxes->lowres_vx;
    host[2] = high_res ? boxes->hires_vy : boxes->lowres_vy;
    host[3] = high_res ? boxes->hires_vz : boxes->lowres_vz;
    if (use_2lpt) {
        host[4] = high_res ? boxes->hires_vx_2LPT : boxes->lowres_vx_2LPT;
        host[5] = high_res ? boxes->hires_vy_2LPT : boxes->lowres_vy_2LPT;
        host[6] = high_res ? boxes->hires_vz_2LPT : boxes->lowres_vz_2LPT;
    }
    for (int i = 1; i < N_IC_ARRAYS; i++) bytes[i] = host[i] ? vel_bytes : 0;

    uint64_t key = 0xcbf29ce484222325ULL;
    key = hash_bytes(key, bytes, sizeof(bytes));
    for (int i = 0; i < N_IC_ARRAYS; i++) {
        if (host[i]) key = hash_bytes(key, host[i], bytes[i]);
    }

    if (!ic_dev_valid || key != ic_dev_key) {
        ic_dev_valid = false;
        for (int i = 0; i < N_IC_ARRAYS; i++) {
            if (ic_dev[i] && ic_dev_bytes[i] != bytes[i]) {
                cudaFree(ic_dev[i]);
                ic_dev[i] = NULL;
                ic_dev_bytes[i] = 0;
            }
            if (!host[i]) continue;
            if (!ic_dev[i]) {
                CATCH_CUDA_ERROR(cudaMalloc(&ic_dev[i], bytes[i]));
                ic_dev_bytes[i] = bytes[i];
            }
            CATCH_CUDA_ERROR(cudaMemcpy(ic_dev[i], host[i], bytes[i], cudaMemcpyHostToDevice));
        }
        ic_dev_key = key;
        ic_dev_valid = true;
        LOG_DEBUG("MapMass_gpu: copied the initial conditions to the device (key %016llx)",
                  (unsigned long long)key);
    }
    for (int i = 0; i < N_IC_ARRAYS; i++) d_out[i] = host[i] ? ic_dev[i] : NULL;
}

extern "C" double* MapMass_gpu(
    InitialConditions *boxes, double *resampled_box,
    int dimension, double f_pixel_factor, double init_growth_factor,
    double velocity_scale, double velocity_scale_z,
    double velocity_scale_2LPT, double velocity_scale_2LPT_z
) {
    // Box shapes from outputs.py and convenience macros
    size_t size_double, size_float;
    if(matter_options_global->PERTURB_ON_HIGH_RES) {
        size_double = TOT_NUM_PIXELS * sizeof(double);
        size_float = TOT_NUM_PIXELS * sizeof(float);
    }
    else {
        size_double = HII_TOT_NUM_PIXELS * sizeof(double);
        size_float = HII_TOT_NUM_PIXELS * sizeof(float);
    }

    // Allocate device memory for output box and set to 0.
    double* d_resampled_box;
    cudaMalloc((void**)&d_resampled_box, size_double);
    cudaMemset(d_resampled_box, 0, size_double); // fills size_double bytes with byte=0

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Device copies of the initial-conditions arrays the kernel reads, kept from one call to the
    // next (they are the same at every redshift of a simulation).
    bool use_2lpt = (matter_options_global->PERTURB_ALGORITHM == 2);
    float *ic[N_IC_ARRAYS];
    ic_device_arrays(boxes, size_float, use_2lpt, ic);
    float *hires_density = ic[0];
    float *hires_vx = NULL, *hires_vy = NULL, *hires_vz = NULL;
    float *lowres_vx = NULL, *lowres_vy = NULL, *lowres_vz = NULL;
    float *hires_vx_2LPT = NULL, *hires_vy_2LPT = NULL, *hires_vz_2LPT = NULL;
    float *lowres_vx_2LPT = NULL, *lowres_vy_2LPT = NULL, *lowres_vz_2LPT = NULL;
    if (matter_options_global->PERTURB_ON_HIGH_RES) {
        hires_vx = ic[1]; hires_vy = ic[2]; hires_vz = ic[3];
        hires_vx_2LPT = ic[4]; hires_vy_2LPT = ic[5]; hires_vz_2LPT = ic[6];
    } else {
        lowres_vx = ic[1]; lowres_vy = ic[2]; lowres_vz = ic[3];
        lowres_vx_2LPT = ic[4]; lowres_vy_2LPT = ic[5]; lowres_vz_2LPT = ic[6];
    }

    // Can't pass macro straight to kernel
    long long d_para = D_PARA;
    long long hii_d = simulation_options_global->HII_DIM;
    long long hii_d_para = HII_D_PARA;

    // Compute 2LPT velocity displacement factors (matches CPU map_mass.c)
    double vdf_2LPT_xy = velocity_scale_2LPT * (double)simulation_options_global->DIM;
    double vdf_2LPT_z = velocity_scale_2LPT_z * (double)d_para;

    // Invoke kernel
    int threadsPerBlock = 256;
    int numBlocks = (TOT_NUM_PIXELS + threadsPerBlock - 1) / threadsPerBlock;
    perturb_density_field_kernel<<<numBlocks, threadsPerBlock>>>(
        d_resampled_box, hires_density, hires_vx, hires_vy, hires_vz, lowres_vx, lowres_vy, lowres_vz,
        hires_vx_2LPT, hires_vy_2LPT, hires_vz_2LPT, lowres_vx_2LPT, lowres_vy_2LPT, lowres_vz_2LPT,
        dimension, simulation_options_global->DIM, d_para, hii_d, hii_d_para,
        (int)(simulation_options_global->NON_CUBIC_FACTOR * dimension),
        f_pixel_factor, init_growth_factor, velocity_scale, velocity_scale_z,
        matter_options_global->PERTURB_ON_HIGH_RES, use_2lpt, vdf_2LPT_xy, vdf_2LPT_z);

    // Synchronize to ensure kernel completion before copying results
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA sync error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        LOG_ERROR("Kernel launch error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Copy results from device to host
    err = cudaMemcpy(resampled_box, d_resampled_box, size_double, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Free the output buffer; the initial conditions stay on the device for the next call
    cudaFree(d_resampled_box);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    return resampled_box;
}

// The GPU counterpart of move_grid_masses (map_mass.c): the growth and velocity factors in double
// precision, as the CPU code computes them, then MapMass_gpu on the output grid out_dim.
extern "C" void move_grid_masses_gpu(double redshift, InitialConditions *boxes,
                                     double *resampled_box, int out_dim[3]) {
    double growth_factor = dicke(redshift);
    double f_pixel_factor =
        (double)simulation_options_global->DIM / (double)simulation_options_global->HII_DIM;
    double init_growth_factor = dicke(simulation_options_global->INITIAL_REDSHIFT);
    double velocity_scale =
        (growth_factor - init_growth_factor) / simulation_options_global->BOX_LEN;
    double velocity_scale_z =
        (growth_factor - init_growth_factor) /
        (simulation_options_global->BOX_LEN * simulation_options_global->NON_CUBIC_FACTOR);
    // 2LPT: D2 = -(3/7) * D1^2
    double displacement_factor_2LPT = -(3.0 / 7.0) * growth_factor * growth_factor;
    double init_displacement_factor_2LPT = -(3.0 / 7.0) * init_growth_factor * init_growth_factor;
    double velocity_scale_2LPT =
        (displacement_factor_2LPT - init_displacement_factor_2LPT) / simulation_options_global->BOX_LEN;
    double velocity_scale_2LPT_z = velocity_scale_2LPT / simulation_options_global->NON_CUBIC_FACTOR;
    MapMass_gpu(boxes, resampled_box, out_dim[0], f_pixel_factor, init_growth_factor,
                velocity_scale, velocity_scale_z, velocity_scale_2LPT, velocity_scale_2LPT_z);
}
