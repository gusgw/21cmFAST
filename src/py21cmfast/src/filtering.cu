#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
#include <complex.h>
#include <fftw3.h>

// GPU
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cufft.h>

#include "cexcept.h"
#include "exceptions.h"
#include "logger.h"

#include "Constants.h"
#include "InputParameters.h"
#include "indexing.h"
#include "indexing.cuh"
#include "dft.h"
#include "filtering.h"

__device__ inline double real_tophat_filter(double kR) {
    // Second order taylor expansion around kR==0
    if (kR < 1e-4)
        return 1 - kR*kR/10;
    return 3.0*pow(kR, -3) * (sin(kR) - cos(kR)*kR);
}

__device__ inline double sharp_k_filter(double kR) {
    if (kR * 0.413566994 > 1)
       return 0.;
    return 1;
}

__device__ inline double gaussian_filter(double kR_squared) {
    return exp(-0.643 * 0.643 * kR_squared / 2.);
}

__device__ inline double exp_mfp_filter(double k, double R, double mfp, double exp_term) {
    double f;
    double kR = k * R;
    double ratio = mfp / R;

    // Second order taylor expansion around kR==0
    if (kR < 1e-4) {
        double ts_0 = 6 * pow(ratio, 3) - exp_term * (6 * pow(ratio, 3) + 6 * pow(ratio, 2) + 3 * ratio);
        return ts_0 + (exp_term * (2 * pow(ratio, 2) + 0.5 * ratio) - 2 * ts_0 * pow(ratio, 2)) * kR * kR;
    }
    // Davies & Furlanetto MFP-eps(r) window function
    f = (kR * kR * pow(ratio, 2) + 2 * ratio + 1) * ratio * cos(kR);
    f += (kR * kR * (pow(ratio, 2) - pow(ratio, 3)) + ratio + 1) * sin(kR) / kR;
    f *= exp_term;
    f -= 2 * pow(ratio, 2);
    f *= -3 * ratio/pow(pow(kR * ratio, 2) + 1, 2);
    return f;
}

// The arguments are in the order of the CPU function (filtering.c) and of every caller, which
// pass (k, R, R_param) = (k, R_inner, R_outer). The window itself is symmetric in the two radii,
// but the choice of the Taylor branch is not: it must test k * R_outer, as the CPU code does.
__device__ inline double spherical_shell_filter(double k, double R_inner, double R_outer) {
    double kR_inner = k * R_inner;
    double kR_outer = k * R_outer;

    // Second order taylor expansion around kR_outer==0
    if (kR_outer < 1e-4)
        return 1. - kR_outer*kR_outer / 10 * \
                (pow(R_inner / R_outer, 5) - 1) / \
                (pow(R_inner / R_outer, 3) - 1);

    return 3.0 / (pow(kR_outer, 3) - pow(kR_inner, 3)) \
        * (sin(kR_outer) - cos(kR_outer) * kR_outer \
        -  sin(kR_inner) + cos(kR_inner) * kR_inner);
}

__global__ void filter_box_kernel(cuFloatComplex *box, unsigned long long num_pixels, int dimension, int midpoint, int midpoint_para, double delta_k, double delta_k_para, float R, float R_param, double R_const, int filter_type) {
    // Get index of box (flattened k-box); widen before multiplying so that
    // boxes of more than 2^32 k-space cells index correctly
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;

    // Bound check (in case number of threads != multiple of block size)
    if (idx >= num_pixels) {
        return;
    }
    // Compute the 3D indices (n_x, n_y, n_z) for the k-box from the flattened index (idx)
    // Based on convenience macros in indexing.h
    int n_z = idx % (midpoint_para + 1);
    unsigned long long remaining = idx / (midpoint_para + 1);
    int n_y = remaining % dimension;
    int n_x = remaining / dimension;

    // Compute wave vector components
    float k_x = (n_x - dimension * (n_x > midpoint)) * delta_k; // Wrap around midpoint
    float k_y = (n_y - dimension * (n_y > midpoint)) * delta_k;
    float k_z = n_z * delta_k_para;  // the line-of-sight spacing, 2 pi / (BOX_LEN * NON_CUBIC_FACTOR), as on the CPU

    // TODO: Try alternative vectorised coords & wave vector components?
    // int *cell_coords = (int[]) {idx % (midpoint_para + 1), (idx / (midpoint_para + 1)) % dimension, (idx / (midpoint_para + 1)) / dimension)};    // (as above and * delta_k to vector at end)
    // int *wave_vector = (float[]) { ... }

    // Compute squared magnitude of wave vector
    float k_mag_sq = k_x*k_x + k_y*k_y + k_z*k_z;

    float kR;
    if (filter_type == 0) { // real space top-hat
        kR = sqrt(k_mag_sq) * R;
        // box[idx] *= real_tophat_filter(kR);
        box[idx] = cuCmulf(box[idx], make_cuFloatComplex((float)real_tophat_filter(kR), 0.f));
    }
    else if (filter_type == 1) { // k-space top hat
        kR = sqrt(k_mag_sq) * R;
        // box[idx] *= sharp_k_filter(kR);
        box[idx] = cuCmulf(box[idx], make_cuFloatComplex((float)sharp_k_filter(kR), 0.f));
    }
    else if (filter_type == 2) { // gaussian
        kR = k_mag_sq * R * R;
        // box[idx] *= gaussian_filter(kR);
        box[idx] = cuCmulf(box[idx], make_cuFloatComplex((float)gaussian_filter(kR), 0.f));
    }
    else if (filter_type == 3) { // exponentially decaying tophat
        // box[idx] *= exp_mfp_filter(sqrt(k_mag_sq), R, R_param, R_const);
        box[idx] = cuCmulf(box[idx], make_cuFloatComplex((float)exp_mfp_filter(sqrt(k_mag_sq), R, R_param, R_const), 0.f));
    }
    else if (filter_type == 4) { //spherical shell
        // box[idx] *= spherical_shell_filter(sqrt(k_mag_sq), R, R_param);
        box[idx] = cuCmulf(box[idx], make_cuFloatComplex((float)spherical_shell_filter(sqrt(k_mag_sq), R, R_param), 0.f));
    }
}

// The constant exp(-R/R_param) of the exponential mean-free-path filter (type 3),
// computed exactly as filter_box_cpu computes it: the quotient in float (R and
// R_param are float), the exponential in double. In C++, exp() of a float
// argument resolves to the float overload, which would lose about 1e-4 of the
// filter's k -> 0 weight after the cancellation in exp_mfp_filter.
static double exp_mfp_constant(int filter_type, float R, float R_param) {
    if (filter_type != 3) return 0.0;
    float ratio = -R / R_param;
    return exp((double)ratio);
}

void filter_box_gpu(fftwf_complex *box, int box_dim[3], int filter_type, float R, float R_param,
                    float R_star) {

    // Upstream release-v4.2 introduced filter_type==5 (multiple-scattering window function)
    // with a new R_star parameter. The multi-scattering implementation uses GSL special
    // functions (gsl_sf_gammainv) and a hypergeometric-2F3 evaluator that are not yet
    // available on the GPU. When filter_type==5 is requested on the GPU dispatch path we
    // transparently delegate to the CPU implementation (filter_box_cpu). This is
    // documented in UPSTREAM.md / PLAN.md 11.10; it keeps the upstream physics correct
    // without requiring us to port multi-scattering to CUDA for this merge. R_star is
    // otherwise unused on the GPU path.
    if (filter_type == 5) {
        static bool cpu_fallback_logged = false;
        if (!cpu_fallback_logged) {
            LOG_WARNING("GPU build: the multiple-scattering filter (filter type 5) runs on the "
                        "CPU; it has no GPU kernel.");
            cpu_fallback_logged = true;
        }
        filter_box_cpu(box, box_dim, filter_type, R, R_param, R_star);
        return;
    }

    // Check for valid filter type
    if (filter_type < 0 || filter_type > 4) {
        LOG_WARNING("Filter type %i is undefined. Box is unfiltered.", filter_type);
        return;
    }

    // Derive required values from box_dim
    int dimension = box_dim[0];  // Assumes cubic in x,y
    int midpoint = dimension / 2;
    int midpoint_para = box_dim[2] / 2;
    unsigned long long num_pixels = (unsigned long long)box_dim[0] * box_dim[1] * (box_dim[2] / 2 + 1);
    double delta_k = 2.0 * M_PI / simulation_options_global->BOX_LEN;
    double delta_k_para =
        2.0 * M_PI / (simulation_options_global->BOX_LEN * simulation_options_global->NON_CUBIC_FACTOR);
    double R_const = exp_mfp_constant(filter_type, R, R_param);

    // Get size of flattened array
    size_t size = num_pixels * sizeof(fftwf_complex);

    cudaError_t err;

    // Allocate device memory
    fftwf_complex* d_box;
    err = cudaMalloc(&d_box, size);
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Copy array from host to device
    err = cudaMemcpy(d_box, box, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Invoke kernel
    int threadsPerBlock = 256;
    int numBlocks = (num_pixels + threadsPerBlock - 1) / threadsPerBlock;
    // d_box must be cast to cuFloatComplex (from fftwf_complex) for CUDA
    filter_box_kernel<<<numBlocks, threadsPerBlock>>>(reinterpret_cast<cuFloatComplex *>(d_box), num_pixels, dimension, midpoint, midpoint_para, delta_k, delta_k_para, R, R_param, R_const, filter_type);

    // Synchronise so any asynchronous kernel-launch failure is reported
    // here rather than at a later, unrelated CUDA call.
    err = cudaDeviceSynchronize();
    CATCH_CUDA_ERROR(err);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        LOG_ERROR("Kernel launch error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Copy results from device to host
    err = cudaMemcpy(box, d_box, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }

    // Deallocate device memory
    err = cudaFree(d_box);
    if (err != cudaSuccess) {
        LOG_ERROR("CUDA error: %s", cudaGetErrorString(err));
        Throw(CUDAError);
    }
}

// ---------------------------------------------------------------------------
// Filtering with the inverse FFT on the device (cuFFT).
//
// The CPU code filters a k-space box and then transforms it back to real space
// with FFTW (filter_box followed by dft_c2r_cube). On the GPU both steps run on
// the device, so the box crosses the bus once each way. cuFFT's in-place
// complex-to-real transform reads and writes the same padded layout as FFTW's
// (real rows padded to 2 * (n_z / 2 + 1) floats) and, like FFTW, does not
// normalise, so the result is laid out and scaled as dft_c2r_cube's is.
// ---------------------------------------------------------------------------

// Number of k-space cells of a box of real-space dimensions box_dim
static unsigned long long kspace_cells(const int box_dim[3]) {
    return (unsigned long long)box_dim[0] * box_dim[1] * (box_dim[2] / 2 + 1);
}

// cuFFT complex-to-real plans, created once per box shape and kept for the
// life of the process (a plan depends only on the shape). A run uses at most
// two shapes (DIM and HII_DIM boxes).
#define N_CACHED_C2R_PLANS 4
static struct {
    int dim[3];
    cufftHandle plan;
    bool used;
} c2r_plans[N_CACHED_C2R_PLANS];

static cufftHandle c2r_plan_for(const int box_dim[3]) {
    int i;
    for (i = 0; i < N_CACHED_C2R_PLANS; i++) {
        if (c2r_plans[i].used && c2r_plans[i].dim[0] == box_dim[0] &&
            c2r_plans[i].dim[1] == box_dim[1] && c2r_plans[i].dim[2] == box_dim[2])
            return c2r_plans[i].plan;
    }
    // Not cached: take a free slot, or replace the first one
    for (i = 0; i < N_CACHED_C2R_PLANS; i++) {
        if (!c2r_plans[i].used) break;
    }
    if (i == N_CACHED_C2R_PLANS) {
        i = 0;
        cufftDestroy(c2r_plans[0].plan);
        c2r_plans[0].used = false;
    }
    cufftHandle plan;
    cufftResult cr = cufftPlan3d(&plan, box_dim[0], box_dim[1], box_dim[2], CUFFT_C2R);
    if (cr != CUFFT_SUCCESS) {
        LOG_ERROR("cufftPlan3d (C2R, %d x %d x %d) failed: %d", box_dim[0], box_dim[1],
                  box_dim[2], cr);
        Throw(CUDAError);
    }
    c2r_plans[i].dim[0] = box_dim[0];
    c2r_plans[i].dim[1] = box_dim[1];
    c2r_plans[i].dim[2] = box_dim[2];
    c2r_plans[i].plan = plan;
    c2r_plans[i].used = true;
    return plan;
}

// In-place complex-to-real transform of a k-space box already on the device
static void c2r_on_device(void *d_box, const int box_dim[3]) {
    cufftResult cr = cufftExecC2R(c2r_plan_for(box_dim), (cufftComplex *)d_box, (cufftReal *)d_box);
    if (cr != CUFFT_SUCCESS) {
        LOG_ERROR("cufftExecC2R failed: %d", cr);
        Throw(CUDAError);
    }
    CATCH_CUDA_ERROR(cudaDeviceSynchronize());
}

// Filter a k-space box that is already on the device, in place. Filter types 0
// to 4 only: the multiple-scattering filter (type 5) has no GPU kernel, and
// callers that may meet it go through filter_and_transform_gpu, which hands it
// to the CPU.
void filter_box_gpu_inplace(void *d_box, int box_dim[3], int filter_type, float R,
                            float R_param) {
    if (filter_type == 5) {
        LOG_ERROR("filter_box_gpu_inplace: the multiple-scattering filter has no GPU kernel.");
        Throw(ValueError);
    }
    if (filter_type < 0 || filter_type > 5) {
        // as filter_box_cpu
        LOG_WARNING("Filter type %i is undefined. Box is unfiltered.", filter_type);
        return;
    }

    int dimension = box_dim[0];  // Assumes cubic in x,y
    int midpoint = dimension / 2;
    int midpoint_para = box_dim[2] / 2;
    unsigned long long num_pixels = kspace_cells(box_dim);
    double delta_k = 2.0 * M_PI / simulation_options_global->BOX_LEN;
    double delta_k_para =
        2.0 * M_PI / (simulation_options_global->BOX_LEN * simulation_options_global->NON_CUBIC_FACTOR);
    double R_const = exp_mfp_constant(filter_type, R, R_param);

    int threadsPerBlock = 256;
    unsigned long long numBlocks = (num_pixels + threadsPerBlock - 1) / threadsPerBlock;
    filter_box_kernel<<<numBlocks, threadsPerBlock>>>((cuFloatComplex *)d_box, num_pixels,
                                                      dimension, midpoint, midpoint_para, delta_k, delta_k_para,
                                                      R, R_param, R_const, filter_type);
    CATCH_CUDA_ERROR(cudaGetLastError());
    CATCH_CUDA_ERROR(cudaDeviceSynchronize());
}

// A device scratch buffer for filter_and_transform_gpu, kept and grown as needed
static void *fat_scratch = NULL;
static size_t fat_scratch_size = 0;

// Filter a host k-space box and transform it back to real space: the GPU
// counterpart of filter_box() followed by dft_c2r_cube(), with the same input
// and output layout. The multiple-scattering filter (type 5) runs as on the CPU
// (filter_box_cpu and FFTW).
void filter_and_transform_gpu(fftwf_complex *box, int box_dim[3], int filter_type, float R,
                              float R_param, float R_star) {
    if (filter_type == 5) {
        // filter_box_gpu logs the fall-back once and runs filter_box_cpu
        filter_box_gpu(box, box_dim, filter_type, R, R_param, R_star);
        int stat = dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, box_dim[0], box_dim[2],
                                simulation_options_global->N_THREADS, box);
        if (stat > 0) Throw(stat);
        return;
    }

    size_t bytes = kspace_cells(box_dim) * sizeof(cuFloatComplex);
    if (fat_scratch_size < bytes) {
        if (fat_scratch) cudaFree(fat_scratch);
        fat_scratch = NULL;
        fat_scratch_size = 0;
        CATCH_CUDA_ERROR(cudaMalloc(&fat_scratch, bytes));
        fat_scratch_size = bytes;
    }

    CATCH_CUDA_ERROR(cudaMemcpy(fat_scratch, box, bytes, cudaMemcpyHostToDevice));
    filter_box_gpu_inplace(fat_scratch, box_dim, filter_type, R, R_param);
    c2r_on_device(fat_scratch, box_dim);
    // The padded real-space box has exactly the size of the k-space box
    CATCH_CUDA_ERROR(cudaMemcpy(box, fat_scratch, bytes, cudaMemcpyDeviceToHost));
}

// Device copies of several unfiltered k-space boxes of one shape, uploaded
// once and then filtered at many radii (the ionisation box's radius loop).
// bufs must start zeroed (a static struct is); it is reusable afterwards.
void init_device_filter_buffers(struct DeviceFilterBuffers *bufs, int box_dim[3],
                                fftwf_complex **h_unfiltered, int n_fields) {
    free_device_filter_buffers(bufs);  // in case an earlier call was interrupted
    if (n_fields > MAX_DEVICE_FILTER_FIELDS) {
        LOG_ERROR("init_device_filter_buffers: %d fields, at most %d.", n_fields,
                  MAX_DEVICE_FILTER_FIELDS);
        Throw(ValueError);
    }
    size_t bytes = kspace_cells(box_dim) * sizeof(cuFloatComplex);
    for (int i = 0; i < 3; i++) bufs->box_dim[i] = box_dim[i];
    bufs->bytes = bytes;

    for (int i = 0; i < n_fields; i++) {
        bufs->n_fields = i + 1;  // so that free_device_filter_buffers sees partial allocations
        CATCH_CUDA_ERROR(cudaMalloc(&bufs->d_fields[i], bytes));
        CATCH_CUDA_ERROR(cudaMalloc(&bufs->d_outputs[i], bytes));
        bufs->h_fields[i] = h_unfiltered[i];
        CATCH_CUDA_ERROR(
            cudaMemcpy(bufs->d_fields[i], h_unfiltered[i], bytes, cudaMemcpyHostToDevice));
    }
}

void free_device_filter_buffers(struct DeviceFilterBuffers *bufs) {
    for (int i = 0; i < bufs->n_fields; i++) {
        if (bufs->d_fields[i]) cudaFree(bufs->d_fields[i]);
        if (bufs->d_outputs[i]) cudaFree(bufs->d_outputs[i]);
        bufs->d_fields[i] = NULL;
        bufs->d_outputs[i] = NULL;
        bufs->h_fields[i] = NULL;
    }
    bufs->n_fields = 0;
}

static int device_field_index(const struct DeviceFilterBuffers *bufs,
                              const fftwf_complex *h_unfiltered) {
    for (int i = 0; i < bufs->n_fields; i++) {
        if (bufs->h_fields[i] == h_unfiltered) return i;
    }
    LOG_ERROR("Device filter buffers: box %p was not uploaded.", (const void *)h_unfiltered);
    Throw(ValueError);
    return -1;
}

// Filter the device copy of h_unfiltered (one of the boxes given to
// init_device_filter_buffers) and transform it back to real space into the host
// box h_output: memcpy, filter_box and dft_c2r_cube of the CPU code in one. The
// real-space result also stays on the device (device_filtered_output) until the
// next call for the same field.
void filter_and_transform_device(struct DeviceFilterBuffers *bufs,
                                 const fftwf_complex *h_unfiltered, fftwf_complex *h_output,
                                 bool apply_filter, int filter_type, float R, float R_param) {
    int i = device_field_index(bufs, h_unfiltered);
    void *d_out = bufs->d_outputs[i];
    CATCH_CUDA_ERROR(
        cudaMemcpy(d_out, bufs->d_fields[i], bufs->bytes, cudaMemcpyDeviceToDevice));
    if (apply_filter) {
        filter_box_gpu_inplace(d_out, bufs->box_dim, filter_type, R, R_param);
    }
    c2r_on_device(d_out, bufs->box_dim);
    CATCH_CUDA_ERROR(cudaMemcpy(h_output, d_out, bufs->bytes, cudaMemcpyDeviceToHost));
}

// The device copy of the last real-space result filter_and_transform_device
// gave for h_unfiltered, in the padded FFTW real layout.
const float *device_filtered_output(const struct DeviceFilterBuffers *bufs,
                                    const fftwf_complex *h_unfiltered) {
    return (const float *)bufs->d_outputs[device_field_index(bufs, h_unfiltered)];
}

// ---------------------------------------------------------------------------
// A whole shell filter on the device: one_shell_filter's (RadiationFields.c)
// copy into the padded layout, forward FFT, normalisation, filter, inverse FFT
// and clipping, with the box crossing the bus once each way.
// ---------------------------------------------------------------------------

// cuFFT real-to-complex plans, kept per box shape as the c2r plans are
static struct {
    int dim[3];
    cufftHandle plan;
    bool used;
} r2c_plans[N_CACHED_C2R_PLANS];

static cufftHandle r2c_plan_for(const int box_dim[3]) {
    int i;
    for (i = 0; i < N_CACHED_C2R_PLANS; i++) {
        if (r2c_plans[i].used && r2c_plans[i].dim[0] == box_dim[0] &&
            r2c_plans[i].dim[1] == box_dim[1] && r2c_plans[i].dim[2] == box_dim[2])
            return r2c_plans[i].plan;
    }
    for (i = 0; i < N_CACHED_C2R_PLANS; i++) {
        if (!r2c_plans[i].used) break;
    }
    if (i == N_CACHED_C2R_PLANS) {
        i = 0;
        cufftDestroy(r2c_plans[0].plan);
        r2c_plans[0].used = false;
    }
    cufftHandle plan;
    cufftResult cr = cufftPlan3d(&plan, box_dim[0], box_dim[1], box_dim[2], CUFFT_R2C);
    if (cr != CUFFT_SUCCESS) {
        LOG_ERROR("cufftPlan3d (R2C, %d x %d x %d) failed: %d", box_dim[0], box_dim[1],
                  box_dim[2], cr);
        Throw(CUDAError);
    }
    r2c_plans[i].dim[0] = box_dim[0];
    r2c_plans[i].dim[1] = box_dim[1];
    r2c_plans[i].dim[2] = box_dim[2];
    r2c_plans[i].plan = plan;
    r2c_plans[i].used = true;
    return plan;
}

// Copy an unpadded real box into the padded FFTW layout. The padding at the end of each row is
// set to zero: the result does not depend on it, but cuFFT's R2C kernel loads it, and
// compute-sanitizer's initcheck reports the load if the scratch buffer holds nothing there yet.
__global__ void pad_real_box_kernel(const float *in, float *padded, int d0, int d1, int d2) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long n = (unsigned long long)d0 * d1 * d2;
    if (idx >= n) return;
    int dim[3] = {d0, d1, d2};
    int k = idx % d2;
    unsigned long long rest = idx / d2;
    int j = rest % d1;
    int i = rest / d1;
    unsigned long long out = grid_index_fftw_r_d(i, j, k, dim);
    padded[out] = in[idx];
    if (k == d2 - 1) {
        for (int p = d2; p < 2 * (d2 / 2 + 1); p++) padded[out + (p - k)] = 0.f;
    }
}

// Divide every k-space cell by the number of real-space cells, as one_shell_filter does
// (a complex float divided by a float)
__global__ void normalise_kspace_kernel(cuFloatComplex *box, unsigned long long n_k, float n_real) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_k) return;
    box[idx].x /= n_real;
    box[idx].y /= n_real;
}

// Copy the padded real box back to the unpadded layout, setting negative values (aliasing) to
// zero as one_shell_filter does
__global__ void unpad_clip_kernel(const float *padded, float *out, int d0, int d1, int d2) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long n = (unsigned long long)d0 * d1 * d2;
    if (idx >= n) return;
    int dim[3] = {d0, d1, d2};
    int k = idx % d2;
    unsigned long long rest = idx / d2;
    int j = rest % d1;
    int i = rest / d1;
    float curr_val = padded[grid_index_fftw_r_d(i, j, k, dim)];
    if (curr_val < 0.) curr_val = 0.;
    out[idx] = curr_val;
}

// Device buffer for the unpadded real box of shell_filter_gpu, kept and grown as needed
static float *shell_real = NULL;
static size_t shell_real_size = 0;

// Filter the real-space box input_box (unpadded, box_dim) with filter_type between R and
// R_param and write the clipped real-space result to output_box: the part of
// one_shell_filter between its two copy loops, on the device. Filter types 0 to 4 only; the
// caller keeps the multiple-scattering filter (type 5) on its CPU path.
void shell_filter_gpu(const float *input_box, float *output_box, int box_dim[3], int filter_type,
                      float R, float R_param) {
    unsigned long long n_real = (unsigned long long)box_dim[0] * box_dim[1] * box_dim[2];
    unsigned long long n_k = kspace_cells(box_dim);
    size_t real_bytes = n_real * sizeof(float);
    size_t k_bytes = n_k * sizeof(cuFloatComplex);

    if (fat_scratch_size < k_bytes) {
        if (fat_scratch) cudaFree(fat_scratch);
        fat_scratch = NULL;
        fat_scratch_size = 0;
        CATCH_CUDA_ERROR(cudaMalloc(&fat_scratch, k_bytes));
        fat_scratch_size = k_bytes;
    }
    if (shell_real_size < real_bytes) {
        if (shell_real) cudaFree(shell_real);
        shell_real = NULL;
        shell_real_size = 0;
        CATCH_CUDA_ERROR(cudaMalloc((void **)&shell_real, real_bytes));
        shell_real_size = real_bytes;
    }

    const int threads = 256;
    unsigned long long blocks_real = (n_real + threads - 1) / threads;
    unsigned long long blocks_k = (n_k + threads - 1) / threads;

    CATCH_CUDA_ERROR(cudaMemcpy(shell_real, input_box, real_bytes, cudaMemcpyHostToDevice));
    pad_real_box_kernel<<<blocks_real, threads>>>(shell_real, (float *)fat_scratch, box_dim[0],
                                                  box_dim[1], box_dim[2]);
    CATCH_CUDA_ERROR(cudaGetLastError());

    cufftResult cr = cufftExecR2C(r2c_plan_for(box_dim), (cufftReal *)fat_scratch,
                                  (cufftComplex *)fat_scratch);
    if (cr != CUFFT_SUCCESS) {
        LOG_ERROR("cufftExecR2C failed: %d", cr);
        Throw(CUDAError);
    }
    normalise_kspace_kernel<<<blocks_k, threads>>>((cuFloatComplex *)fat_scratch, n_k,
                                                   (float)n_real);
    CATCH_CUDA_ERROR(cudaGetLastError());

    filter_box_gpu_inplace(fat_scratch, box_dim, filter_type, R, R_param);
    c2r_on_device(fat_scratch, box_dim);

    unpad_clip_kernel<<<blocks_real, threads>>>((const float *)fat_scratch, shell_real,
                                                box_dim[0], box_dim[1], box_dim[2]);
    CATCH_CUDA_ERROR(cudaGetLastError());
    CATCH_CUDA_ERROR(cudaMemcpy(output_box, shell_real, real_bytes, cudaMemcpyDeviceToHost));
}

// Test function to filter a box without computing a whole output box
//TODO: set device constants here
int test_filter_gpu(float *input_box, double R, double R_param, double R_star, int filter_flag,
                    double *result) {
    int i,j,k,status;
    unsigned long long int ii, jj;
    int box_dim[3] = {
        simulation_options_global->HII_DIM,
        simulation_options_global->HII_DIM,
        (int)(simulation_options_global->NON_CUBIC_FACTOR * simulation_options_global->HII_DIM)};

    //setup the box
    fftwf_complex *box_unfiltered = (fftwf_complex *) fftwf_malloc(sizeof(fftwf_complex)*HII_KSPACE_NUM_PIXELS);
    fftwf_complex *box_filtered = (fftwf_complex *) fftwf_malloc(sizeof(fftwf_complex)*HII_KSPACE_NUM_PIXELS);

    // The FFTs throw errors (e.g. missing FFTW wisdom since upstream v4.3.1), as in
    // test_filter_cpu, so catch them here rather than unwinding into Python
    Try {
        for (i=0; i<box_dim[0]; i++)
            for (j=0; j<box_dim[1]; j++)
                for (k=0; k<box_dim[2]; k++) {
                    ii = grid_index_general_d(i, j, k, box_dim);
                    jj = grid_index_fftw_r_d(i, j, k, box_dim);
                    *((float *)box_unfiltered + jj) = input_box[ii];
                }

        dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM, HII_D_PARA, simulation_options_global->N_THREADS, box_unfiltered);

        // Convert to CUDA complex type
        cuFloatComplex* box_unfiltered_cu = reinterpret_cast<cuFloatComplex*>(box_unfiltered);

        for(ii=0;ii<HII_KSPACE_NUM_PIXELS;ii++){
            // box_unfiltered[ii] /= (double)HII_TOT_NUM_PIXELS;
            box_unfiltered_cu[ii] = cuCdivf(box_unfiltered_cu[ii], make_cuFloatComplex((float)HII_TOT_NUM_PIXELS, 0.f));
        }

        memcpy(box_filtered, box_unfiltered, sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

        // Filter and transform back as the simulation does on the GPU (cuFFT)
        filter_and_transform_gpu(box_filtered, box_dim, filter_flag, R, R_param, R_star);

        for (i=0; i<box_dim[0]; i++)
            for (j=0; j<box_dim[1]; j++)
                for (k=0; k<box_dim[2]; k++) {
                    ii = grid_index_general_d(i, j, k, box_dim);
                    jj = grid_index_fftw_r_d(i, j, k, box_dim);
                    result[ii] = *((float *)box_filtered + jj);
                }
    }
    Catch(status) {
        fftwf_free(box_unfiltered);
        fftwf_free(box_filtered);
        return (status);
    }

    fftwf_free(box_unfiltered);
    fftwf_free(box_filtered);

    return 0;
}
