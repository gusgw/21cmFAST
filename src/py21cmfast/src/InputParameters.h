#ifndef _PARAMSTRUCTURES_H
#define _PARAMSTRUCTURES_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// MatterOptions enums
typedef int hmf_model_t;
typedef int source_model_t;
typedef int v_cb_model_t;
typedef int filter_t;
typedef int sample_method_t;
typedef int perturb_algorithm_t;
typedef int power_spectrum_t;
typedef int use_interpolation_tables_t;
// AstroOptions enums
typedef int photon_cons_type_t;
typedef int recombination_model_t;
typedef int integration_method_t;

typedef struct CosmoParams {
    // NOTE: power spectrum normalization (A_s or sigma_8) is given by ps_norm in cosmo_tables
    float hlittle;
    float OMm;
    float OMl;
    float OMb;
    float POWER_INDEX;

    float OMn;
    float OMk;
    float OMr;
    float OMtot;
    float Y_He;
    float wl;

} CosmoParams;

typedef struct SimulationOptions {
    // Parameters taken from INIT_PARAMS.H
    int HII_DIM;
    int DIM;
    float BOX_LEN;
    float NON_CUBIC_FACTOR;
    int N_THREADS;
    double Z_HEAT_MAX;
    double ZPRIME_STEP_FACTOR;

    // Halo Sampler Options
    float SAMPLER_MIN_MASS;
    double SAMPLER_BUFFER_FACTOR;
    int N_COND_INTERP;
    int N_PROB_INTERP;
    double MIN_LOGPROB;
    double HALOMASS_CORRECTION;
    double PARKINSON_G0;
    double PARKINSON_y1;
    double PARKINSON_y2;

    float INITIAL_REDSHIFT;
    double DELTA_R_FACTOR;
    double DENSITY_SMOOTH_RADIUS;

    double DEXM_OPTIMIZE_MINMASS;
    double DEXM_R_OVERLAP;

    double CORR_STAR;
    double CORR_SFR;
    double CORR_LX;
    double MIN_XE_FOR_NION_IN_TAUX;
} SimulationOptions;

typedef struct MatterOptions {
    bool USE_FFTW_WISDOM;
    bool PERTURB_ON_HIGH_RES;
    bool MINIMIZE_MEMORY;
    bool KEEP_3D_VELOCITIES;
    bool DEXM_OPTIMIZE;
    bool SMOOTH_EVOLVED_DENSITY_FIELD;
    hmf_model_t HMF;
    v_cb_model_t V_CB_MODEL;
    power_spectrum_t POWER_SPECTRUM;
    use_interpolation_tables_t USE_INTERPOLATION_TABLES;
    perturb_algorithm_t PERTURB_ALGORITHM;
    filter_t FILTER;
    filter_t HALO_FILTER;
    source_model_t SOURCE_MODEL;
    sample_method_t SAMPLE_METHOD;
} MatterOptions;

typedef struct AstroParams {
    float HII_EFF_FACTOR;

    // SHMR
    float F_STAR10_ACG;
    float ALPHA_STAR_ACG;
    float ALPHA_STAR_MCG;
    float SIGMA_STAR;
    double UPPER_STELLAR_TURNOVER_MASS;
    double UPPER_STELLAR_TURNOVER_INDEX;
    float F_STAR7_MCG;

    // SFMS
    float t_STAR;
    double SIGMA_SFR_INDEX;
    double SIGMA_SFR_LIM;

    // L_X/SFR
    double LX_OVER_SFR_ACG;
    double LX_OVER_SFR_MCG;
    double SIGMA_LX;

    // Escape Fraction
    float F_ESC10_ACG;
    float ALPHA_ESC;
    float F_ESC7_MCG;

    float T_RE;

    float M_TURN_STELLAR_FEEDBACK;
    float R_BUBBLE_MAX;
    float ION_Tvir_MIN;
    double F_H2_SHIELD;
    float NU_X_THRESH;
    float X_RAY_SPEC_INDEX;
    float X_RAY_Tvir_MIN;

    double A_LW;
    double BETA_LW;
    double A_VCB;
    double BETA_VCB;

    double V_CB_AVG_DEBUG;
    double POP2_ION;
    double POP3_ION;

    double PHOTONCONS_CALIBRATION_END;
    double CLUMPING_FACTOR;
    double ALPHA_UVB;

    float R_MAX_TS;
    int N_STEP_TS;
    double DELTA_R_HII_FACTOR;
    float R_BUBBLE_MIN;
    double MAX_DVDR;
    double NU_X_MAX;
    double NU_X_BAND_MAX;
} AstroParams;

typedef struct AstroOptions {
    bool USE_MCGS;
    bool USE_X_RAY_HEATING;
    bool USE_CMB_HEATING;  // CMB Heating Flag
    bool USE_LYA_HEATING;  // Lya Heating Flag
    bool USE_TS_FLUCT;
    bool M_MIN_in_Mass;
    bool USE_EXP_FILTER;
    bool CELL_RECOMB;
    bool LYA_MULTIPLE_SCATTERING;
    bool USE_ADIABATIC_FLUCTUATIONS;
    bool USE_UPPER_STELLAR_TURNOVER;
    bool USE_METALLICITY;
    bool HALO_SCALING_RELATIONS_MEDIAN;
    bool IONISE_ENTIRE_SPHERE;
    bool USE_REIONIZATION_PHOTOHEATING_FEEDBACK;
    photon_cons_type_t PHOTON_CONS_TYPE;
    filter_t HII_FILTER;
    filter_t HEAT_FILTER;
    recombination_model_t RECOMB_MODEL;
    integration_method_t INTEGRATION_METHOD_ACGS;
    integration_method_t INTEGRATION_METHOD_MCGS;
} AstroOptions;

typedef struct Table1D {
    int size;
    double *x_values;
    double *y_values;
} Table1D;

typedef struct CosmoTables {
    Table1D *transfer_density;
    Table1D *transfer_vcb;
    double ps_norm;
    bool USE_SIGMA_8;
    double V_CB_AVG;
} CosmoTables;

typedef struct ConfigSettings {
    double HALO_CATALOG_MEM_FACTOR;
    bool EXTRA_EMISSIVITY_FIELDS;

    // Fixed-size buffers (not char *) so the nanobind setters can copy into them.
    char external_table_path[200];
    char wisdoms_path[200];
} ConfigSettings;

/* Enum-style option values from src/py21cmfast/wrapper/inputs.py */
#define HMF_PS 0
#define HMF_ST 1
#define HMF_WATSON 2
#define HMF_WATSON_Z 3
#define HMF_DELOS 4

#define POWER_SPECTRUM_EH 0
#define POWER_SPECTRUM_BBKS 1
#define POWER_SPECTRUM_EFSTATHIOU 2
#define POWER_SPECTRUM_PEEBLES 3
#define POWER_SPECTRUM_WHITE 4
#define POWER_SPECTRUM_CLASS 5

#define INTERPOLATION_NO 0
#define INTERPOLATION_SIGMA 1
#define INTERPOLATION_HMF 2

#define SAMPLE_MASS_LIMITED 0
#define SAMPLE_NUMBER_LIMITED 1
#define SAMPLE_PARTITION 2
#define SAMPLE_BINARY_SPLIT 3

#define FILTER_TOPHAT 0
#define FILTER_SHARP_K 1
#define FILTER_GAUSSIAN 2
#define FILTER_EXP_MFP 3
#define FILTER_SPHERICAL_SHELL_STRAIGHT_LINE 4
#define FILTER_SPHERICAL_SHELL_MULTIPLE_SCATTERING 5

#define PERTURB_ALGORITHM_LINEAR 0
#define PERTURB_ALGORITHM_ZELDOVICH 1
#define PERTURB_ALGORITHM_2LPT 2

#define SOURCE_MODEL_CONST_ION_EFF 0
#define SOURCE_MODEL_E_INTEGRAL 1
#define SOURCE_MODEL_L_INTEGRAL 2
#define SOURCE_MODEL_DEXM_ESF 3
#define SOURCE_MODEL_CHMF_SAMPLER 4

#define PHOTON_CONS_NONE 0
#define PHOTON_CONS_Z 1
#define PHOTON_CONS_ALPHA 2
#define PHOTON_CONS_F 3

#define INTEGRATION_METHOD_GSL_QAG 0
#define INTEGRATION_METHOD_GAUSS_LEGENDRE 1
#define INTEGRATION_METHOD_GAMMA_APPROX 2

#define RECOMB_MODEL_NO 0
#define RECOMB_MODEL_HOMOGENEOUS 1
#define RECOMB_MODEL_INHOMOGENEOUS 2

#define V_CB_MODEL_NO 0
#define V_CB_MODEL_AVG_AUTO 1
#define V_CB_MODEL_FLUCTS 2
#define V_CB_MODEL_AVG_DEBUG 3

static inline bool source_model_is_mass_dependent(int source_model) {
    return source_model != SOURCE_MODEL_CONST_ION_EFF;
}

static inline bool source_model_uses_eulerian_grids(int source_model) {
    return (source_model == SOURCE_MODEL_E_INTEGRAL || source_model == SOURCE_MODEL_CONST_ION_EFF);
}

static inline bool source_model_uses_lagrangian_grids(int source_model) {
    return !source_model_uses_eulerian_grids(source_model);
}

static inline bool source_model_uses_sampled_halos(int source_model) {
    return (source_model_uses_lagrangian_grids(source_model) &&
            source_model != SOURCE_MODEL_L_INTEGRAL);
}

static inline bool uses_interpolation_tables(int interpolation_mode) {
    return interpolation_mode != INTERPOLATION_NO;
}

static inline bool uses_hmf_interpolation(int interpolation_mode) {
    return interpolation_mode == INTERPOLATION_HMF;
}

static inline bool uses_v_cb(int v_cb_model) { return v_cb_model != V_CB_MODEL_NO; }

static inline bool uses_recombination(int recomb_model) { return recomb_model != RECOMB_MODEL_NO; }

void Broadcast_struct_global_all(SimulationOptions *simulation_options,
                                 MatterOptions *matter_options, CosmoParams *cosmo_params,
                                 AstroParams *astro_params, AstroOptions *astro_options,
                                 CosmoTables *cosmo_tables);
void Broadcast_struct_global_noastro(SimulationOptions *simulation_options,
                                     MatterOptions *matter_options, CosmoParams *cosmo_params);

void set_external_table_path(ConfigSettings *params, const char *value);
char *get_external_table_path(ConfigSettings *params);
void set_wisdoms_path(ConfigSettings *params, const char *value);
char *get_wisdoms_path(ConfigSettings *params);

/* Previously, we had a few structures spread throughout the code e.g simulation_options_ufunc which
   were all globally defined and separately broadcast at different times. Several of these were used
   across different files and some inside #defines (e.g indexing.h), so for now I've combined
   the parameter structures to avoid confusion (we shouldn't have the possibility of two files using
   different parameters).

   In future we should have a parameter structure in each .c file containing ONLY parameters
   relevant to it (look at EmissivityFields.c), and force the broadcast at each _compute() step (or
   even decorate any library call) However this would require us to be very careful about
   initialising the globals when ANY function from that file is called */
// The structs declared here defined in InputParameters.c
extern SimulationOptions *simulation_options_global;
extern MatterOptions *matter_options_global;
extern CosmoParams *cosmo_params_global;
extern AstroParams *astro_params_global;
extern AstroOptions *astro_options_global;
extern CosmoTables *cosmo_tables_global;

extern ConfigSettings config_settings;

#ifdef __cplusplus
}
#endif
#endif
