#ifndef _SPINTEMP_H
#define _SPINTEMP_H

// #include <cuda_runtime.h>

#include "InputParameters.h"
#include "OutputStructs.h"
#include "interpolation.h"
#include "scaling_relations.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Maximum allowed value for the kinetic temperature. Useful to set to avoid some spurious behaviour
 when the code is run with redshift poor resolution and very high X-ray heating efficiency */
#define MAX_TK (float)5e4

// These are factors which only need to be calculated once per redshift
struct spintemp_from_sfr_prefactors {
    double Trad;                 // CMB temperature
    double Trad_inv;             // inverse for acceleration (/ slower than * sometimes)
    double Ts_prefactor;         // some volume factors
    double xa_tilde_prefactor;   // lyman alpha prefactor
    double xc_inverse;           // collisional prefactor
    double dcomp_dzp_prefactor;  // compton prefactor
    double Nb_zp;                // physical critical density (baryons)
    double N_zp;                 // physical critical density
    double hubble_zp;            // H(z)
    double growth_zp;
    double dgrowth_dzp;
    double dt_dzp;
};

int ComputeTsBox(float redshift, float prev_redshift, PerturbedField *perturbed_field,
                 RadiationFields *radiation_fields, TsBox *previous_spin_temp,
                 InitialConditions *ini_boxes, TsBox *this_spin_temp);

// The per-cell part of ComputeTsBox below Z_HEAT_MAX (get_Ts_fast for every cell) on the GPU
// (SpinTemperatureBox.cu); it fills this_spin_temp from the same inputs.
void compute_ts_cells_gpu(float zp, float dzp, const struct spintemp_from_sfr_prefactors *consts,
                          const PerturbedField *perturbed_field,
                          const RadiationFields *radiation_fields,
                          const TsBox *previous_spin_temp, TsBox *this_spin_temp);

#ifdef __cplusplus
}
#endif
#endif
