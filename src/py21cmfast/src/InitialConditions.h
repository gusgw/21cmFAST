
#ifndef _INITCONDITIONS_H
#define _INITCONDITIONS_H

#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_rng.h>

#ifdef __cplusplus
extern "C" {
#endif
#include "OutputStructs.h"
#include "indexing.h"

int ComputeInitialConditions(random_huge random_seed, InitialConditions *boxes);

void seed_rng_threads(gsl_rng *rng_arr[], unsigned long long int seed);
void free_rng_threads(gsl_rng *rng_arr[]);
// Enforce the complex-conjugate symmetry of a real field in k space (also called by the GPU
// initial conditions, InitialConditions_gpu.cu).
void adj_complex_conj(fftwf_complex *HIRES_box);

#ifdef __cplusplus
}
#endif
#endif
