#ifndef _HMF_CU_IMPL
#define _HMF_CU_IMPL

#include <cuda_runtime.h>
#include <math.h>

#include "Constants.h"
#include "DeviceConstants.cuh"
#include "hmf.cuh"

__device__ double sheth_delc_fixed(double del, double sig)
{
    return sqrt(JENKINS_a) * del * (1. + JENKINS_b * pow(sig * sig / (JENKINS_a * del * del), JENKINS_c));
}

// Get the relevant excursion set barrier density given the user-specified HMF
__device__ double get_delta_crit(int HMF, double sigma, double growthf)
{
    // TODO: missing other HMFs — only HMF_DELOS (4) and HMF_ST (1) have
    // device implementations; HMF_PS, HMF_WATSON and HMF_WATSON_Z fall
    // through to the spherical-collapse value below.
    if (HMF == 4)
        return d_delta_c_delos;
    if (HMF == 1)
        return sheth_delc_fixed(d_delta_c_sph / growthf, sigma) * growthf;

    return d_delta_c_sph;
}

#endif // _HMF_CU_IMPL
