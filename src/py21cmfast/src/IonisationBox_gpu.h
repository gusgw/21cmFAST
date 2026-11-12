#ifndef _IONBOX_GPU_H
#define _IONBOX_GPU_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// What the GPU conditional N_ion evaluation needs from IonisationBox.c (IonBoxConstants and the
// global options), so that it follows calculate_conditional_nion and
// evaluate_nion_conditional_acg/_mcg with interpolation tables.
struct NionSpecGPU {
    bool acg_table_2d;         // the ACG table is (delta, log10 Mturn ACG), else 1-D in delta
    bool mturn_acg_from_grid;  // log10 Mturn ACG from the filtered grid (photoheating feedback)
    bool mcgs;                 // need_mcgs_nion: MCGs, previous-redshift term and clipping
    bool prev_term;            // the previous box has N_ion > 1e-4: evaluate the previous tables
    double log10_mturn_acg_homogeneous;  // log10 Mturn ACG without the grid
    double mcg_acg_mturn_limit;          // no MCGs when Mturn ACG exceeds this
    double nion_prefactor_acg, nion_prefactor_mcg;
    double log10_mturn_max;  // upper clip of the filtered turnover grids
};

// Evaluate the conditional N_ion of every cell from the device's filtered real-space grids
// (padded FFTW layout) and copy the grids of N_ion to h_nion_acg (and h_nion_mcg with MCGs).
// h_prev_nion_* are the previous box's grids at the same radius (read only with MCGs). The
// totals are summed in double in a fixed order.
void calculate_conditional_nion_gpu(const struct NionSpecGPU *spec, const int box_dim[3],
                                    const float *d_deltax, const float *d_prev_deltax,
                                    const float *d_log10_mturn_acg,
                                    const float *d_log10_mturn_mcg, const float *h_prev_nion_acg,
                                    const float *h_prev_nion_mcg, float *h_nion_acg,
                                    float *h_nion_mcg, double *total_acg, double *total_mcg);
void free_conditional_nion_gpu(void);

#ifdef __cplusplus
}
#endif
#endif
