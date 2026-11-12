// The per-cell part of the spin-temperature box on the GPU: get_Ts_fast (SpinTemperatureBox.c)
// for every cell, with every term the CPU code has (X-ray, Compton, adiabatic, species-change,
// CMB and Lyman-alpha heating; the small-tau21 expansion of xCMB; the Wouthuysen-Field
// iteration), and with the CPU code's own tables for kappa_10, kappa_10_pH, kappa_10_elec and
// the Lyman-alpha heating efficiencies (get_kappa_spline_tables, get_lya_heating_table). Each
// device function below mirrors one CPU function line by line; where the CPU code evaluates a
// factor that does not depend on the cell, the host evaluates the same expression once.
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
#include "OutputStructs.h"
#include "cosmology.h"
#include "heating_helper_progs.h"
#include "indexing.h"

#include "SpinTemperatureBox.h"

#define TS_THREADS 256
#define KAPPA_MAX_POINTS 32

// kappa spline tables (heating_helper_progs.c), copied once per call
struct KappaDevice {
    double T_10[KAPPA_MAX_POINTS], k_10[KAPPA_MAX_POINTS];
    double T_pH[KAPPA_MAX_POINTS], k_pH[KAPPA_MAX_POINTS];
    double T_el[KAPPA_MAX_POINTS], k_el[KAPPA_MAX_POINTS];
    int n;
    double bw_10, inv_bw_10, bw_pH, inv_bw_pH, bw_el, inv_bw_el;
};

// Everything that does not depend on the cell
struct TsCellConstants {
    float zp, dzp;
    struct spintemp_from_sfr_prefactors c;
    double tau21_prefactor;  // 3 h A10 c lambda_21^2 / (32 pi k_B)
    double clumping, H_frac, He_frac, No_val, N_b0_val;
    double T_21, A10, k_B, c_cms;
    double cmb_prefactor;    // (3/4) (Trad/T_21) A10 H_FRAC (h^2 / lambda_21^2 / m_p)
    double taugp_prefactor;  // 1.342881e-7 / H(zp) No (1+zp)^3, as taugp() has it
    double lya_ndot_prefactor;  // 4 pi nu_Ly_alpha
    bool x_ray_heating, cmb_heating, lya_heating, mcgs;
    // Lyman-alpha heating table (heating_helper_progs.c)
    const double *dEC, *dEI;
    int nT, ngp;
    double Tk_min, Tk_max, Ts_min, Ts_max, taugp_min, taugp_max;
};

// The cell's inputs and outputs (device pointers; NULL where the CPU code reads nothing)
struct TsCellArrays {
    const float *density;
    const double *xray_heating_rate, *xray_ionization_rate, *xray_lya_flux;
    const double *lya_flux_continuum_injected, *lya_flux_continuum, *lya_flux_injected;
    const double *lyw_flux;
    const float *prev_Ts, *prev_Tk, *prev_xe;
    float *Ts, *Tk, *xe, *J_21_LW;
};

// alpha_A (thermochem.c)
__device__ inline double alpha_A_d(double T) {
    double logT, ans;
    logT = log(T / (double)1.1604505e4);
    ans = exp(-28.6130338 - 0.72411256 * logT - 2.02604473e-2 * pow(logT, 2) -
              2.38086188e-3 * pow(logT, 3) - 3.21260521e-4 * pow(logT, 4) -
              1.42150291e-5 * pow(logT, 5) + 4.98910892e-6 * pow(logT, 6) +
              5.75561414e-7 * pow(logT, 7) - 1.85676704e-8 * pow(logT, 8) -
              3.07113524e-9 * pow(logT, 9));
    return ans;
}

// Bin of a spline lookup, as the CPU code computes it. The CPU code leaves the table only when
// log(T) equals the last knot exactly or T is not a number (it then reads outside the array);
// here such a bin is clamped to the table, and a non-finite temperature still ends in the
// host's non-finite check after the kernel.
__device__ inline int kappa_bin(double x, double x0, double inv_bw, int n) {
    double b = floor((x - x0) * inv_bw);
    if (!(b >= 0.)) return 0;
    if (b > n - 2) return n - 2;
    return (int)b;
}

// kappa_10 (heating_helper_progs.c), with its power-law extrapolation above the last knot
__device__ inline double kappa_10_d(double TK, const struct KappaDevice &K) {
    double ans;
    int i;
    const int n = K.n;
    TK = log(TK);
    if (TK < K.T_10[0]) {
        ans = K.k_10[0];
    } else if (TK > K.T_10[n - 1]) {
        ans = log(exp(K.k_10[n - 1]) * pow(exp(TK) / exp(K.T_10[n - 1]), 0.381));
    } else {
        i = kappa_bin(TK, K.T_10[0], K.inv_bw_10, n);
        ans = K.k_10[i] + (TK - (K.T_10[0] + K.bw_10 * (float)i)) * (K.k_10[i + 1] - K.k_10[i]) *
                              K.inv_bw_10;
    }
    return exp(ans);
}

// kappa_10_pH (heating_helper_progs.c)
__device__ inline double kappa_10_pH_d(double T, const struct KappaDevice &K) {
    double ans;
    int i;
    const int n = K.n;
    T = log(T);
    if (T < K.T_pH[0]) {
        ans = K.k_pH[0];
    } else if (T > K.T_pH[n - 1]) {
        ans = K.k_pH[n - 1] + ((K.k_pH[n - 1] - K.k_pH[n - 2]) / (K.T_pH[n - 1] - K.T_pH[n - 2]) *
                               (T - K.T_pH[n - 1]));
    } else {
        i = kappa_bin(T, K.T_pH[0], K.inv_bw_pH, n);
        ans = K.k_pH[i] + (T - (K.T_pH[0] + K.bw_pH * (double)i)) * (K.k_pH[i + 1] - K.k_pH[i]) *
                              K.inv_bw_pH;
    }
    ans = exp(ans);
    return ans;
}

// kappa_10_elec (heating_helper_progs.c)
__device__ inline double kappa_10_elec_d(double T, const struct KappaDevice &K) {
    double ans;
    int i;
    const int n = K.n;
    T = log(T);
    if (T < K.T_el[0]) {
        ans = K.k_el[0];
    } else if (T > K.T_el[n - 1]) {
        ans = K.k_el[n - 1] + ((K.k_el[n - 1] - K.k_el[n - 2]) / (K.T_el[n - 1] - K.T_el[n - 2]) *
                               (T - K.T_el[n - 1]));
    } else {
        i = kappa_bin(T, K.T_el[0], K.inv_bw_el, n);
        ans = K.k_el[i] + (T - (K.T_el[0] + K.bw_el * (float)i)) * (K.k_el[i + 1] - K.k_el[i]) *
                              K.inv_bw_el;
    }
    return exp(ans);
}

// find_nearest_point (heating_helper_progs.c)
__device__ inline int find_nearest_point_d(double min, double max, int n, double value) {
    int pos = 0;
    double dn = (max - min) / (n - 1);
    if (value <= (min + dn))
        pos = 0;
    else if (value >= max)
        pos = n - 2;
    else if (value > min)
        pos = (int)floor((value - min) / dn);
    // else: value is not a number, where the CPU code reads outside the table; pos stays 0
    return pos;
}

// interpolate_heating_efficiencies (heating_helper_progs.c)
__device__ double interpolate_heating_efficiencies_d(double tk, double ts, double taugp,
                                                     const double *arrE,
                                                     const struct TsCellConstants &k) {
    const int nT = k.nT, ngp = k.ngp;
    tk = log10(tk);
    if (tk < k.Tk_min) tk = k.Tk_min;
    if (tk > k.Tk_max) tk = k.Tk_max;
    ts = log10(ts);
    if (ts < k.Ts_min) ts = k.Ts_min;
    if (ts > k.Ts_max) ts = k.Ts_max;
    taugp = log10(taugp);
    if (taugp < k.taugp_min) taugp = k.taugp_min;
    if (taugp > k.taugp_max) taugp = k.taugp_max;

    int itk = find_nearest_point_d(k.Tk_min, k.Tk_max, nT, tk);
    int its = find_nearest_point_d(k.Ts_min, k.Ts_max, nT, ts);
    int itaugp = find_nearest_point_d(k.taugp_min, k.taugp_max, ngp, taugp);

    double x0 = k.Tk_min + itk * (k.Tk_max - k.Tk_min) / (nT - 1);
    double x1 = k.Tk_min + (itk + 1) * (k.Tk_max - k.Tk_min) / (nT - 1);
    double y0 = k.Ts_min + its * (k.Ts_max - k.Ts_min) / (nT - 1);
    double y1 = k.Ts_min + (its + 1) * (k.Ts_max - k.Ts_min) / (nT - 1);
    double z0 = k.taugp_min + itaugp * (k.taugp_max - k.taugp_min) / (ngp - 1);
    double z1 = k.taugp_min + (itaugp + 1) * (k.taugp_max - k.taugp_min) / (ngp - 1);

    double xd = (tk - x0) / (x1 - x0);
    double yd = (ts - y0) / (y1 - y0);
    double zd = (taugp - z0) / (z1 - z0);

#define XYZ(a, b, c) ((a) * nT * ngp + (b) * ngp + (c))
    double c000 = arrE[XYZ(itk, its, itaugp)];
    double c100 = arrE[XYZ(itk + 1, its, itaugp)];
    double c001 = arrE[XYZ(itk, its, itaugp + 1)];
    double c101 = arrE[XYZ(itk + 1, its, itaugp + 1)];
    double c010 = arrE[XYZ(itk, its + 1, itaugp)];
    double c110 = arrE[XYZ(itk + 1, its + 1, itaugp)];
    double c011 = arrE[XYZ(itk, its + 1, itaugp + 1)];
    double c111 = arrE[XYZ(itk + 1, its + 1, itaugp + 1)];
#undef XYZ

    double c00 = c000 * (1. - xd) + c100 * xd;
    double c01 = c001 * (1. - xd) + c101 * xd;
    double c10 = c010 * (1. - xd) + c110 * xd;
    double c11 = c011 * (1. - xd) + c111 * xd;
    double c0 = c00 * (1. - yd) + c10 * yd;
    double c1 = c01 * (1. - yd) + c11 * yd;
    return c0 * (1. - zd) + c1 * zd;
}

// One cell of ComputeTsBox: the loop body there and get_Ts_fast
__global__ void ts_cells_kernel(struct TsCellConstants k, struct KappaDevice K,
                                struct TsCellArrays a, unsigned long long n_cells) {
    unsigned long long box_ct = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (box_ct >= n_cells) return;
    const struct spintemp_from_sfr_prefactors *consts = &k.c;
    const float zp = k.zp;
    const float dzp = k.dzp;

    // --- ComputeTsBox: the cell's inputs ---
    double delta = a.density[box_ct];
    if (delta <= -1) {
        delta = -1 + FRACT_FLOAT_ERR;
    }
    double xray_heating_rate = 0., lyw_flux = 0.;
    double lya_flux_continuum = 0., lya_flux_injected = 0., lya_flux_continuum_injected = 0.;
    if (k.x_ray_heating) xray_heating_rate = a.xray_heating_rate[box_ct];
    double xray_ionization_rate = a.xray_ionization_rate[box_ct];
    double xray_lya_flux = a.xray_lya_flux[box_ct];
    if (k.mcgs) lyw_flux = a.lyw_flux[box_ct];
    if (k.lya_heating) {
        lya_flux_continuum = a.lya_flux_continuum[box_ct];
        lya_flux_injected = a.lya_flux_injected[box_ct];
    } else {
        lya_flux_continuum_injected = a.lya_flux_continuum_injected[box_ct];
    }
    double prev_Ts = a.prev_Ts[box_ct];
    double prev_Tk = a.prev_Tk[box_ct];
    double prev_xe = a.prev_xe[box_ct];

    // --- get_Ts_fast ---
    double tau21, xCMB, dxion_sink_dt, dxe_dzp, dadia_dzp, dspec_dzp, dcomp_dzp, dxheat_dzp;
    double dCMBheat_dzp, eps_CMB, eps_Lya_cont, eps_Lya_inj, E_continuum, E_injected,
        Ndot_alpha_cont, Ndot_alpha_inj;

    tau21 = k.tau21_prefactor * ((1 - prev_xe) * consts->N_zp) / prev_Ts / consts->hubble_zp;
    if (tau21 > 1e-8) {
        xCMB = (1. - exp(-tau21)) / tau21;
    } else {
        xCMB = 1. - tau21 / 2 * (1 - tau21 / 3 * (1 - tau21 / 4));
    }

    dxion_sink_dt = alpha_A_d(prev_Tk) * k.clumping * prev_xe * prev_xe * k.H_frac *
                    consts->Nb_zp * (1. + delta);
    dxe_dzp = consts->dt_dzp * (xray_ionization_rate - dxion_sink_dt);

    dadia_dzp = 3 / (1.0 + zp);
    if (fabs(delta) > FRACT_FLOAT_ERR)
        dadia_dzp += consts->dgrowth_dzp / (consts->growth_zp * (1.0 / delta + 1.0));
    dadia_dzp *= (2.0 / 3.0) * prev_Tk;

    dspec_dzp = -dxe_dzp * prev_Tk / (1 + prev_xe);

    dcomp_dzp = consts->dcomp_dzp_prefactor * (prev_xe / (1.0 + prev_xe + k.He_frac)) *
                (consts->Trad - prev_Tk);

    dxheat_dzp = 0.;
    if (k.x_ray_heating) {
        dxheat_dzp = xray_heating_rate * consts->dt_dzp;
    }

    dCMBheat_dzp = 0.;
    if (k.cmb_heating) {
        eps_CMB = k.cmb_prefactor * (1. + 2. * prev_Tk / k.T_21);
        dCMBheat_dzp =
            -eps_CMB * (2. / 3. / k.k_B / (1. + prev_xe)) / consts->hubble_zp / (1. + zp);
    }

    eps_Lya_cont = 0.;
    eps_Lya_inj = 0.;
    if (k.lya_heating) {
        double tau_gp = k.taugp_prefactor * (1.0 + delta) * (1.0 - prev_xe);
        E_continuum = interpolate_heating_efficiencies_d(prev_Tk, prev_Ts, tau_gp, k.dEC, k);
        E_injected = interpolate_heating_efficiencies_d(prev_Tk, prev_Ts, tau_gp, k.dEI, k);
        if (isnan(E_continuum) || isinf(E_continuum)) {
            E_continuum = 0.;
        }
        if (isnan(E_injected) || isinf(E_injected)) {
            E_injected = 0.;
        }
        Ndot_alpha_cont = k.lya_ndot_prefactor / (consts->Nb_zp * (1. + delta)) / (1. + zp) /
                          k.c_cms * lya_flux_continuum;
        Ndot_alpha_inj = k.lya_ndot_prefactor / (consts->Nb_zp * (1. + delta)) / (1. + zp) /
                         k.c_cms * lya_flux_injected;
        eps_Lya_cont = -Ndot_alpha_cont * E_continuum * (2. / 3. / k.k_B / (1. + prev_xe));
        eps_Lya_inj = -Ndot_alpha_inj * E_injected * (2. / 3. / k.k_B / (1. + prev_xe));
    }

    double x_e, Tk, J_alpha_tot;
    x_e = prev_xe + (dxe_dzp * dzp);
    if (x_e > 1)
        x_e = 1 - FRACT_FLOAT_ERR;
    else if (x_e < 0)
        x_e = 0;
    Tk = prev_Tk;
    if (Tk < MAX_TK) {
        Tk += (dxheat_dzp + dcomp_dzp + dspec_dzp + dadia_dzp + dCMBheat_dzp + eps_Lya_cont +
               eps_Lya_inj) *
              dzp;
    }
    if (Tk < 0) Tk = consts->Trad;

    if (k.lya_heating) {
        J_alpha_tot = lya_flux_continuum + lya_flux_injected + xray_lya_flux;
    } else {
        J_alpha_tot = lya_flux_continuum_injected + xray_lya_flux;
    }

    double T_inv, T_inv_sq;
    double xc_fast, xi_power, xa_tilde_fast_arg, xa_tilde_fast = 0.;
    double TS_fast, TSold_fast;
    T_inv = 1 / Tk;
    T_inv_sq = T_inv * T_inv;

    xc_fast = (1.0 + delta) * consts->xc_inverse *
              ((1.0 - x_e) * k.No_val * kappa_10_d(Tk, K) +
               x_e * k.N_b0_val * kappa_10_elec_d(Tk, K) + x_e * k.No_val * kappa_10_pH_d(Tk, K));

    xi_power = consts->Ts_prefactor * cbrt((1.0 + delta) * (1.0 - x_e) * T_inv_sq);

    xa_tilde_fast_arg = consts->xa_tilde_prefactor * J_alpha_tot *
                        pow(1.0 + 2.98394 * xi_power + 1.53583 * xi_power * xi_power +
                                3.85289 * xi_power * xi_power * xi_power,
                            -1.);

    if (J_alpha_tot > 1.0e-20) {
        TS_fast = consts->Trad;
        TSold_fast = 0.0;
        while (fabs(TS_fast - TSold_fast) / TS_fast > 1.0e-3) {
            TSold_fast = TS_fast;
            xa_tilde_fast =
                (1.0 - 0.0631789 * T_inv + 0.115995 * T_inv_sq -
                 0.401403 * T_inv * pow(TS_fast, -1.) + 0.336463 * T_inv_sq * pow(TS_fast, -1.)) *
                xa_tilde_fast_arg;
            TS_fast = (xCMB + xa_tilde_fast + xc_fast) *
                      pow(xCMB * consts->Trad_inv +
                              xa_tilde_fast * (T_inv + 0.405535 * T_inv * pow(TS_fast, -1.) -
                                               0.405535 * T_inv_sq) +
                              xc_fast * T_inv,
                          -1.);
        }
    } else {
        TS_fast = (xCMB + xc_fast) / (xCMB * consts->Trad_inv + xc_fast * T_inv);
    }
    TS_fast = fabs(TS_fast);

    // --- ComputeTsBox: the outputs ---
    a.Ts[box_ct] = TS_fast;
    a.Tk[box_ct] = Tk;
    a.xe[box_ct] = x_e;
    if (k.mcgs) a.J_21_LW[box_ct] = lyw_flux;
}

// Device copies of the inputs and outputs of one call, in one allocation
static void *ts_alloc(size_t bytes, char **next) {
    void *p = *next;
    *next += (bytes + 255) / 256 * 256;
    return p;
}

void compute_ts_cells_gpu(float zp, float dzp, const struct spintemp_from_sfr_prefactors *consts,
                          const PerturbedField *perturbed_field,
                          const RadiationFields *radiation_fields,
                          const TsBox *previous_spin_temp, TsBox *this_spin_temp) {
    const unsigned long long n_cells = HII_TOT_NUM_PIXELS;
    const size_t fbytes = n_cells * sizeof(float);
    const size_t dbytes = n_cells * sizeof(double);

    // --- constants, evaluated as get_Ts_fast and the functions it calls evaluate them ---
    struct TsCellConstants k;
    memset(&k, 0, sizeof(k));
    k.zp = zp;
    k.dzp = dzp;
    k.c = *consts;
    k.tau21_prefactor = (3 * physconst.h_p * physconst.A10 * physconst.c_cms *
                         physconst.lambda_21 * physconst.lambda_21 / 32. / M_PI / physconst.k_B);
    k.clumping = astro_params_global->CLUMPING_FACTOR;
    k.H_frac = H_FRAC;
    k.He_frac = HE_FRAC;
    k.No_val = No;
    k.N_b0_val = N_b0;
    k.T_21 = physconst.T_21;
    k.A10 = physconst.A10;
    k.k_B = physconst.k_B;
    k.c_cms = physconst.c_cms;
    k.cmb_prefactor = (3. / 4.) * (consts->Trad / physconst.T_21) * physconst.A10 * H_FRAC *
                      (physconst.h_p * physconst.h_p / physconst.lambda_21 /
                       physconst.lambda_21 / physconst.m_p);
    {
        double z = zp;  // taugp() takes the redshift as a double
        k.taugp_prefactor = 1.342881e-7 / hubble(z) * No * pow(1 + z, 3);
    }
    k.lya_ndot_prefactor = (4. * M_PI * physconst.nu_Ly_alpha);
    k.x_ray_heating = astro_options_global->USE_X_RAY_HEATING;
    k.cmb_heating = astro_options_global->USE_CMB_HEATING;
    k.lya_heating = astro_options_global->USE_LYA_HEATING;
    k.mcgs = astro_options_global->USE_MCGS;

    KappaSplineTables kt = get_kappa_spline_tables();
    if (!kt.T_10 || !kt.T_pH || !kt.T_elec || kt.n_points > KAPPA_MAX_POINTS ||
        kt.n_points < 2) {
        LOG_ERROR("compute_ts_cells_gpu: the kappa tables are not initialised (init_heat).");
        Throw(ValueError);
    }
    struct KappaDevice K;
    K.n = kt.n_points;
    for (int i = 0; i < kt.n_points; i++) {
        K.T_10[i] = kt.T_10[i];
        K.k_10[i] = kt.kappa_10[i];
        K.T_pH[i] = kt.T_pH[i];
        K.k_pH[i] = kt.kappa_pH[i];
        K.T_el[i] = kt.T_elec[i];
        K.k_el[i] = kt.kappa_elec[i];
    }
    K.bw_10 = kt.BinWidth_10;
    K.inv_bw_10 = kt.inv_BinWidth_10;
    K.bw_pH = kt.BinWidth_pH;
    K.inv_bw_pH = kt.inv_BinWidth_pH;
    K.bw_el = kt.BinWidth_elec;
    K.inv_bw_el = kt.inv_BinWidth_elec;

    LyaHeatingTable lt = get_lya_heating_table();
    size_t lya_bytes = 0;
    if (k.lya_heating) {
        if (!lt.dEC || !lt.dEI) {
            LOG_ERROR("compute_ts_cells_gpu: the Lyman-alpha heating table is not loaded.");
            Throw(ValueError);
        }
        k.nT = lt.n_T;
        k.ngp = lt.n_taugp;
        k.Tk_min = lt.log10_Tk_min;
        k.Tk_max = lt.log10_Tk_max;
        k.Ts_min = lt.log10_Ts_min;
        k.Ts_max = lt.log10_Ts_max;
        k.taugp_min = lt.log10_taugp_min;
        k.taugp_max = lt.log10_taugp_max;
        lya_bytes = (size_t)lt.n_T * lt.n_T * lt.n_taugp * sizeof(double);
    }

    // --- device memory: one block for this call ---
    size_t total = 0;
    total += 4 * ((fbytes + 255) / 256 * 256) * 2;  // density, 3 previous, 4 outputs
    total += 7 * ((dbytes + 255) / 256 * 256);     // at most 7 radiation fields
    total += 2 * ((lya_bytes + 255) / 256 * 256);
    char *block = NULL;
    CATCH_CUDA_ERROR(cudaMalloc((void **)&block, total));
    char *next = block;

    struct TsCellArrays a;
    memset(&a, 0, sizeof(a));
    float *d_density = (float *)ts_alloc(fbytes, &next);
    float *d_prev_Ts = (float *)ts_alloc(fbytes, &next);
    float *d_prev_Tk = (float *)ts_alloc(fbytes, &next);
    float *d_prev_xe = (float *)ts_alloc(fbytes, &next);
    a.Ts = (float *)ts_alloc(fbytes, &next);
    a.Tk = (float *)ts_alloc(fbytes, &next);
    a.xe = (float *)ts_alloc(fbytes, &next);
    if (k.mcgs) a.J_21_LW = (float *)ts_alloc(fbytes, &next);

    cudaError_t err = cudaSuccess;
#define UPLOAD(dst, src, bytes)                                                    \
    do {                                                                           \
        if (err == cudaSuccess) err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); \
    } while (0)

    UPLOAD(d_density, perturbed_field->density, fbytes);
    UPLOAD(d_prev_Ts, previous_spin_temp->spin_temperature, fbytes);
    UPLOAD(d_prev_Tk, previous_spin_temp->kinetic_temp_neutral, fbytes);
    UPLOAD(d_prev_xe, previous_spin_temp->xray_ionised_fraction, fbytes);
    a.density = d_density;
    a.prev_Ts = d_prev_Ts;
    a.prev_Tk = d_prev_Tk;
    a.prev_xe = d_prev_xe;

    double *d;
    if (k.x_ray_heating) {
        d = (double *)ts_alloc(dbytes, &next);
        UPLOAD(d, radiation_fields->xray_heating_rate, dbytes);
        a.xray_heating_rate = d;
    }
    d = (double *)ts_alloc(dbytes, &next);
    UPLOAD(d, radiation_fields->xray_ionization_rate, dbytes);
    a.xray_ionization_rate = d;
    d = (double *)ts_alloc(dbytes, &next);
    UPLOAD(d, radiation_fields->xray_lya_flux, dbytes);
    a.xray_lya_flux = d;
    if (k.mcgs) {
        d = (double *)ts_alloc(dbytes, &next);
        UPLOAD(d, radiation_fields->lyw_flux, dbytes);
        a.lyw_flux = d;
    }
    if (k.lya_heating) {
        d = (double *)ts_alloc(dbytes, &next);
        UPLOAD(d, radiation_fields->lya_flux_continuum, dbytes);
        a.lya_flux_continuum = d;
        d = (double *)ts_alloc(dbytes, &next);
        UPLOAD(d, radiation_fields->lya_flux_injected, dbytes);
        a.lya_flux_injected = d;
        double *dEC = (double *)ts_alloc(lya_bytes, &next);
        double *dEI = (double *)ts_alloc(lya_bytes, &next);
        UPLOAD(dEC, lt.dEC, lya_bytes);
        UPLOAD(dEI, lt.dEI, lya_bytes);
        k.dEC = dEC;
        k.dEI = dEI;
    } else {
        d = (double *)ts_alloc(dbytes, &next);
        UPLOAD(d, radiation_fields->lya_flux_continuum_injected, dbytes);
        a.lya_flux_continuum_injected = d;
    }
#undef UPLOAD

    if (err == cudaSuccess) {
        unsigned long long blocks = (n_cells + TS_THREADS - 1) / TS_THREADS;
        ts_cells_kernel<<<blocks, TS_THREADS>>>(k, K, a, n_cells);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess)
        err = cudaMemcpy(this_spin_temp->spin_temperature, a.Ts, fbytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess)
        err = cudaMemcpy(this_spin_temp->kinetic_temp_neutral, a.Tk, fbytes,
                         cudaMemcpyDeviceToHost);
    if (err == cudaSuccess)
        err = cudaMemcpy(this_spin_temp->xray_ionised_fraction, a.xe, fbytes,
                         cudaMemcpyDeviceToHost);
    if (err == cudaSuccess && k.mcgs)
        err = cudaMemcpy(this_spin_temp->J_21_LW, a.J_21_LW, fbytes, cudaMemcpyDeviceToHost);

    cudaFree(block);
    CATCH_CUDA_ERROR(err);
}
