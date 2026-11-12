#ifndef _FILTERING_H
#define _FILTERING_H

#include <complex.h>
#include <fftw3.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

void filter_box(fftwf_complex *box, int box_dim[3], int filter_type, float R, float R_param,
                float R_star);
void filter_box_cpu(fftwf_complex *box, int box_dim[3], int filter_type, float R, float R_param,
                    float R_star);
void filter_box_gpu(fftwf_complex *box, int box_dim[3], int filter_type, float R, float R_param,
                    float R_star);
#if USE_CUDA
// Filtering followed by the inverse FFT on the device (filtering.cu)
void filter_box_gpu_inplace(void *d_box, int box_dim[3], int filter_type, float R, float R_param);
void filter_and_transform_gpu(fftwf_complex *box, int box_dim[3], int filter_type, float R,
                              float R_param, float R_star);
// one_shell_filter's forward FFT, filter, inverse FFT and clipping on the device (types 0-4)
void shell_filter_gpu(const float *input_box, float *output_box, int box_dim[3], int filter_type,
                      float R, float R_param);

#define MAX_DEVICE_FILTER_FIELDS 8
struct DeviceFilterBuffers {
    int n_fields;
    const fftwf_complex *h_fields[MAX_DEVICE_FILTER_FIELDS];  // the host boxes uploaded
    void *d_fields[MAX_DEVICE_FILTER_FIELDS];                 // their device copies
    // the last real-space result of filter_and_transform_device for each field (padded FFTW
    // layout), kept on the device for kernels that read the filtered grids
    void *d_outputs[MAX_DEVICE_FILTER_FIELDS];
    unsigned long long bytes;  // size of one k-space box
    int box_dim[3];
};
void init_device_filter_buffers(struct DeviceFilterBuffers *bufs, int box_dim[3],
                                fftwf_complex **h_unfiltered, int n_fields);
void free_device_filter_buffers(struct DeviceFilterBuffers *bufs);
void filter_and_transform_device(struct DeviceFilterBuffers *bufs,
                                 const fftwf_complex *h_unfiltered, fftwf_complex *h_output,
                                 bool apply_filter, int filter_type, float R, float R_param);
const float *device_filtered_output(const struct DeviceFilterBuffers *bufs,
                                    const fftwf_complex *h_unfiltered);
#endif
int test_filter(float *input_box, double R, double R_param, double R_star, int filter_flag,
                double *result);
int test_filter_cpu(float *input_box, double R, double R_param, double R_star, int filter_flag,
                    double *result);
int test_filter_gpu(float *input_box, double R, double R_param, double R_star, int filter_flag,
                    double *result);
double filter_function(double k, int filter_type);
double dwdm_filter(double k, double R, int filter_type);

#ifdef __cplusplus
}
#endif
#endif
