#ifndef _HEATHELPER_H
#define _HEATHELPER_H

#ifdef __cplusplus
extern "C" {
#endif
#include "scaling_relations.h"

// * initialization routine * //
int init_heat();

/* destruction/deallocation routine */
void destruct_heat();

// * returns the spectral emissity * //
double spectral_emissivity(double nu_norm, int flag, int Population);

// * Ionization fraction from RECFAST. * //
double xion_RECFAST(float z, int flag);

// * IGM temperature from RECFAST; includes Compton heating and adiabatic expansion only. * //
double T_RECFAST(float z, int flag);

// approximation for the adiabatic index at z=6-50 from 2302.08506
float cT_approx(float z);

// * returns the spin temperature * //
float get_Ts(float z, float delta, float TK, float xe, float Jalpha, float *curr_xalpha);

//* Returns recycling fraction (=fraction of photons converted into Lyalpha for Ly-n resonance * //
double frecycle(int n);

// * Returns frequency of Lyman-n, in units of Lyman-alpha * //
double nu_n(int n);

// TODO: these are only called once in spintemp and could probably be moved internally
double kappa_10_pH(double T, int flag);
double kappa_10_elec(double T, int flag);
double kappa_10(double TK, int flag);
double taugp(double z, double delta, double xe);
//---------------

// * Returns the maximum redshift at which a Lyn transition contributes to Lya flux at z * //
float zmax(float z, int n);

// Lyman-Alpha heating functions
double Energy_Lya_heating(double Tk, double Ts, double tau_gp, int flag);

// The tables behind kappa_10, kappa_10_pH, kappa_10_elec and Energy_Lya_heating, for the GPU
// spin-temperature kernel. The pointers are NULL until init_heat has filled the tables (the Lyman
// alpha heating table only when USE_LYA_HEATING is set).
typedef struct KappaSplineTables {
    const double *T_10, *kappa_10;      // kappa_10: log(T_K) knots and log(kappa) values
    const double *T_pH, *kappa_pH;      // kappa_10_pH
    const double *T_elec, *kappa_elec;  // kappa_10_elec
    int n_points;                       // knots in each table
    double BinWidth_10, inv_BinWidth_10, BinWidth_pH, inv_BinWidth_pH, BinWidth_elec,
        inv_BinWidth_elec;
} KappaSplineTables;

typedef struct LyaHeatingTable {
    const double *dEC, *dEI;  // continuum and injected, [nT][nT][ngp] (T_K, T_S, tau_GP)
    int n_T, n_taugp;  // points along each temperature axis and along tau_GP
    double log10_Tk_min, log10_Tk_max, log10_Ts_min, log10_Ts_max, log10_taugp_min,
        log10_taugp_max;
} LyaHeatingTable;

KappaSplineTables get_kappa_spline_tables(void);
LyaHeatingTable get_lya_heating_table(void);

// rootfind to get the distance at which X-ray optical depth tau==1
double nu_tau_one_mcg(double zp, double zpp, double x_e, double log10_Mturn_acg,
                      double log10_Mturn_mcg, ScalingConstants *sc);
double nu_tau_one_acg(double zp, double zpp, double x_e, double log10_Mturn_acg,
                      ScalingConstants *sc);

// xray heating integrals over frequency
double integrate_over_nu(double zp, double local_x_e, double lower_int_limit, int FLAG);

#ifdef __cplusplus
}
#endif
#endif
