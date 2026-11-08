# Merge of upstream main into the GPU line, November 2026

Forge issue 21cm/21cmFAST #8, branch `8-merge-main`.

- Our side: `new` at `83a65d48` (the July 2026 merge `e7eea948` of the GPU base PR with upstream
  `release-v4.3` as of `a1b0e69f`, plus the gcc 14 / CUDA 13 build fixes).
- Upstream side: `upstream/main` at `c337cca5`, 372 commits ahead; its `src/` and `tests/` are
  identical to the tag `v4.3.1`.
- Merge base: `a1b0e69f`.

The rule throughout: keep our build system (meson, meson-python, nanobind) and our CUDA sources;
take upstream's C, physics, Python and tests. Where upstream's physics no longer matches a GPU
kernel, the GPU build runs upstream's CPU code for that stage and says so in the log.

## Commits on the branch

| Commit | What it does |
|---|---|
| `Merge upstream main (c337cca5, v4.3.1) into the GPU line` | the merge, with every conflict resolved as below |
| `Carry upstream's CFFI header changes into the struct headers` | upstream's struct edits into `InputParameters.h` and `OutputStructs.h` |
| `Build upstream's new sources and require Python 3.12` | `meson.build` source list, `pyproject.toml` |
| `Relink GPU-side callers to upstream's renamed tables and fields` | compile fixes in code our line added |
| `Log when the GPU build runs ionisation and Ts SFRD on the CPU` | the two GPU fall-backs |
| `Catch FFT errors in test_filter_gpu as test_filter does` | the GPU twin of an upstream error-handling change |

## Conflicts and their resolution

Git reported 25 conflicted paths. Each is listed with what conflicted, what was kept and why.

### Build system

| Path | Conflict | Resolution | Why |
|---|---|---|---|
| `build_cffi.py` | deleted by us, modified upstream (4 lines) | kept deleted | our build is meson + nanobind; the CFFI build script has no role |
| `setup.py` | deleted by us, modified upstream | kept deleted; its dependency changes were carried into `pyproject.toml` (see below) | as above |
| `src/py21cmfast/src/_inputparams_wrapper.h` | deleted by us, modified upstream (+70 lines of churn) | kept deleted; every change carried into `InputParameters.h` | our line keeps the struct definitions in `InputParameters.h` (commit `339d57cf`) |
| `src/py21cmfast/src/_outputstructs_wrapper.h` | deleted by us, modified upstream (+115) | kept deleted; every change carried into `OutputStructs.h` | as above, for `OutputStructs.h` |

### C headers

| Path | Conflict | Resolution | Why |
|---|---|---|---|
| `HaloBox.h` | modified by us (an `extern "C"` guard), deleted upstream | taken upstream's deletion | upstream replaced `HaloBox.c/.h` by `EmissivityFields.c/.h`. No `.cu` or `.cpp` file includes it, so the guard is not needed on the replacement. `HaloBox.c` itself merged cleanly as a deletion. |
| `IonisationBox.h` | our `extern "C"` close against upstream's new `ComputeIonizedBox` signature (`HaloBox *` became `EmissivityFields *`) | upstream's prototype inside our guard | both changes are needed |
| `LuminosityFunction.h` | our `extern "C"` open against upstream's new `ComputeLF` signature (double redshifts, separate ACG and MCG turnovers) | upstream's prototype inside our guard | both changes are needed |
| `interp_tables.h` | our `extern "C"` open against upstream's renamed unconditional SFRD functions | upstream's prototypes inside our guard | both changes are needed; our GPU accessors at the end of the file merged cleanly |

### C sources

| Path | Conflict | Resolution | Why |
|---|---|---|---|
| `dft.c` | our change of one log level (wisdom not found: WARNING to DEBUG) against upstream's rewrite (wisdom held in memory, `FFTW_WISDOM_ONLY` throws, `clean_fftw()`) | upstream's file | upstream no longer reads wisdom files in the FFT, so the message we changed no longer exists |
| `filtering.c` | our CPU/GPU split (`filter_box_cpu`, `test_filter_cpu` and two dispatchers) against upstream's named filter constants, the multiple-scattering limits (`R_star == 0`, `R_inner == 0`, `kR == 0`), the `Try` around `test_filter` and four new test functions | upstream's file, then our split re-applied by hand: upstream's `filter_box` renamed `filter_box_cpu`, upstream's `test_filter` renamed `test_filter_cpu` (calling `filter_box_cpu`), our two dispatchers added back | the CPU code must be upstream's; the GPU dispatch must stay. Two comment-only changes our line had made inside `filter_box` (one of them called `R_param` the outer radius, which is wrong) are dropped in favour of upstream's comments. Filter type 5 (multiple scattering) still falls back from the GPU to `filter_box_cpu`, so it gets upstream's new limits. |
| `IonisationBox.c` | our GPU dispatch of `calculate_fcoll_grid` (`calculate_fcoll_grid_gpu`, for `SOURCE_MODEL == E_INTEGRAL` without minihalos) and an unused diagnostic count against upstream's rewrite for the two-population (ACG/MCG) conditional tables | upstream's file | the GPU kernel reads `get_Nion_conditional_table1D` and writes one collapsed-fraction grid; upstream's code has no such single table any more (PLAN.md, Phase 1: ionisation needs a re-port). The diagnostic count was dead code. A one-time log message was added in a follow-up commit. |
| `SpinTemperatureBox.c` | our GPU dispatch of `calculate_sfrd_from_grid` (`calculate_sfrd_from_grid_gpu`), our restructuring of `ts_main` around it and our removal of the `debug_printed` flag, against upstream's split of the file into `EmissivityFields.c`, `RadiationFieldsSetup.c`, `RadiationFields.c` and a much smaller `SpinTemperatureBox.c` (−1,841 lines) | upstream's file | `calculate_sfrd_from_grid` no longer exists upstream: the conditional SFRD is now evaluated per cell in `EmissivityFields.c` and filtered afterwards in `RadiationFields.c`, so the GPU kernel has no place to be called from. Our `ts_main` restructuring had moved the R = 0 part inside `if (!NO_LIGHT)`; that code is gone too. The `debug_printed` removal was cosmetic. A one-time log message was added in a follow-up commit. |

### Python

| Path | Conflict | Resolution | Why |
|---|---|---|---|
| `_cfg.py` (imports) | our `import py21cmfast.c_21cmfast as lib` against upstream's new `deprecation` and `yaml` imports | both | both are needed |
| `_cfg.py` (`_pass_to_backend`) | our plain `setattr` (the nanobind setters copy the string) against upstream's `ffi.new("char[]")` buffers | ours | under nanobind `ConfigSettings` holds `char[200]` buffers that the bound setter copies into; there is no `ffi` |
| `wrapper/_utils.py` | upstream changed one line of `asarray` (`reshape`), which our line deleted | ours (no `asarray`) | `asarray` builds arrays from CFFI pointers; nanobind returns arrays directly |
| `wrapper/inputs.py` (docstring, fields) | our `AVG_BELOW_SAMPLER` docstring and the old `INTEGRATION_METHOD_ATOMIC/MINI` fields against upstream's `INTEGRATION_METHOD_ACGS/MCGS`, the deprecated aliases, `USE_REIONIZATION_PHOTOHEATING_FEEDBACK` and the `USE_MINI_HALOS` property | upstream's side; the auto-merged `AVG_BELOW_SAMPLER` field line was then removed by hand | `AVG_BELOW_SAMPLER` was added to Python in `f6a36ec9` only to match a C struct field that no C code reads; upstream has neither, and the field is removed from `InputParameters.h` too |
| `wrapper/outputs.py` (imports) | our import of `Array` against upstream's `from ..c_21cmfast import lib` and `expose_arrays` | `from .arrays import Array, expose_arrays`; `lib` stays imported once, nanobind style, a few lines above | the CFFI-style `lib` import does not work with the nanobind module (precedent: `45f82a45`) |
| `wrapper/photoncons.py` (imports) | our nanobind `lib` import against upstream's `ffi, lib` import and its new `c_state` import | nanobind `lib` import plus `c_state, init_c_state` | `c_state` is used by upstream's new code; `ffi` does not exist |
| `wrapper/structs.py` (`expose_to_c`) | our `set_<name>` setter call against upstream's `setattr(..., _ary2buf(array._value))` | our setter call, with upstream's rename `array.value` → `array._value` | pointer fields are reachable only through nanobind's `set_` setters (PROJECT-FACTS §7.2) |
| `wrapper/cfuncs.py` (11 blocks) | our nanobind calls of the old C functions against upstream's CFFI calls of the renamed and re-signed functions (`compute_mturns`, `ComputeLF`, `get_unconditional_sfrd`, the conditional SFRD/Nion/X-ray tests, `convert_halo_properties` with 11 columns and the ACG/MCG names) | upstream's side in every block | the C functions behind our side no longer exist; upstream's side has the right functions, arguments and output names, but still calls them through `ffi` (31 uses). Converting them belongs with the wrapper re-port, which decides each function's nanobind signature; our side of each block can be read in `83a65d48:src/py21cmfast/wrapper/cfuncs.py`. |

### Tests

| Path | Conflict | Resolution | Why |
|---|---|---|---|
| `tests/test_halo_sampler.py` (2 blocks) | our `**_kw` (rtol 5e-5, atol 1e-40, from `17a1f1ec`, for subnormal floats on ARM64 macOS) and the old property names against upstream's renamed properties and plain `rtol=5e-5` | upstream's side in both blocks; the `_kw` that merged cleanly into the other two assertions is left as it was | upstream's names are required; tolerances are forge issue #7 and are not changed here |
| `tests/test_data/power_spectra_{inhomo_ts,minimize_mem,ts,ts_nomdz}.h5` | binary, changed on both sides | upstream's files | reference data must come from the physics it tests; ours were regenerated (`60e850ca`) from the pre-merge physics |
| `tests/test_data/power_spectra_mini_gamma_approx.h5` | modified by us, deleted upstream (renamed `..._mcgs_gamma_approx.h5`) | deleted | as above |

Beyond the conflicts, every other file under `tests/test_data/` that differed from upstream (nine
`.h5` files our line had regenerated) was also set to upstream's version in the merge commit, for
the same reason. Our other test changes merged cleanly and were kept: the GPU options in
`conftest.py`, `test_gpu_parity.py` and its reference data, the nanobind calls in
`test_exceptions.py` and `test_filtering.py`, and the loosened lightcone tolerance in
`test_integration_features.py` (issue #7).

## Upstream's struct changes carried into our headers

Upstream's `_inputparams_wrapper.h` and `_outputstructs_wrapper.h` at `c337cca5` were taken as the
source of truth: the struct block of each was copied into `InputParameters.h` and `OutputStructs.h`
in place of ours, keeping our include guards, `#include`s and `extern "C"` guards. The changes this
brings, against `a1b0e69f`:

- New enum typedefs `filter_t`, `sample_method_t`, `perturb_algorithm_t`, `power_spectrum_t`,
  `use_interpolation_tables_t`, `photon_cons_type_t` and `recombination_model_t`, used by the
  reordered `MatterOptions` and `AstroOptions` fields.
- Renames: `MIN_XE_FOR_FCOLL_IN_TAUX` → `MIN_XE_FOR_NION_IN_TAUX`; in `AstroParams`
  `F_STAR10_ACG`, `ALPHA_STAR_ACG`, `ALPHA_STAR_MCG`, `F_STAR7_MCG`, `LX_OVER_SFR_ACG`,
  `LX_OVER_SFR_MCG`, `F_ESC10_ACG`, `F_ESC7_MCG`, `M_TURN_STELLAR_FEEDBACK`; in `AstroOptions`
  `USE_MCGS`, `INTEGRATION_METHOD_ACGS`, `INTEGRATION_METHOD_MCGS`; `EXTRA_EMISSIVITY_FIELDS`;
  the ACG/MCG renames of `PerturbedHaloCatalog` and `IonizedBox`.
- New booleans `USE_METALLICITY` and `USE_REIONIZATION_PHOTOHEATING_FEEDBACK`
  (`LYA_MULTIPLE_SCATTERING` and `USE_ADIABATIC_FLUCTUATIONS` were already in both).
- `HaloBox` and `XraySourceBox` replaced by `EmissivityFields`, `RadiationFieldsSetup` and
  `RadiationFields`.
- `CosmoTables` member order as upstream.

Two of our fields are dropped because no C code reads them: `CosmoParams.SIGMA_8` (upstream
normalises the power spectrum through `CosmoTables.ps_norm`) and `AstroOptions.AVG_BELOW_SAMPLER`.
One difference is kept on purpose: `ConfigSettings.external_table_path` and `wisdoms_path` stay
`char[200]` buffers, because the nanobind setters (`_wrapper.cpp`) `strcpy` into them; upstream has
`char *` pointers to CFFI-owned buffers.

Check: a script parsed every `typedef struct` in upstream's two headers and in ours and compared
the fields by name and type. Both have 230 fields; they are identical except for the two path
buffers.

## meson and pyproject

- `src/py21cmfast/src/meson.build`: `HaloBox.c` replaced by `EmissivityFields.c`;
  `RadiationFields.c` and `RadiationFieldsSetup.c` added. With this every `.c` file in the source
  directory is listed. The CUDA list is unchanged.
- `pyproject.toml`: `requires-python >= 3.12` and the 3.11 classifier dropped, following upstream's
  `setup.py`; the runtime dependencies gain upstream's `classy>=3.3.4,<3.4`, `hmf>=3.6.2`,
  `deprecation` and `packaging` (all imported by the merged code); the `tests` and `dev` groups gain
  `mpmath` and `hmf>=3.6.2`, and require `powerbox>=1.0.0`.

## Changes needed to compile, beyond the conflicts

Code our line had added still used upstream's old names after the merge:

- `Stochasticity.c`, `get_max_nhalo`: `EvaluateSigma` → `evaluate_sigma`, `EvaluateNhalo` →
  `evaluate_nhalo_conditional`. Upstream's `nhalo_conditional` now returns the number per unit
  volume (it multiplies by `RHOcrit * OMm`; compare `hmf.c` `nhalo_conditional` at `c337cca5` with
  `Nhalo_Conditional` at `a1b0e69f`), and upstream's `stoc_set_consts_cond` divides that factor out
  again; `get_max_nhalo` now does the same. The function has no caller.
- `Stochasticity.cu`: the device-side `stoc_set_consts_cond` computes `expected_N` from the device
  copy of the Nhalo table, which now carries the factor `RHOcrit * OMm`. Nothing on the device
  reads `expected_N` (it is only assigned), so results do not change; a comment says so.
  `fcoll_conditional` is `Mcoll_Conditional` renamed, unchanged, so the device's "Mcoll" table
  keeps its meaning, and the inverse table is a ratio of Nhalo integrals, so its normalisation
  cancels.
- `interp_tables.c`, the GPU accessors: `Mcoll_table` → `Fcoll_table`, `SFRD_conditional_table`
  → `SFRD_conditional_table1D_acg`, `Nion_conditional_table1D` → `Nion_conditional_table1D_acg`.
  The last two serve only the two GPU kernels that now have no caller (next section).
- `IonisationBox.cu`: `IonizedBox.unnormalised_nion` → `nion_conditional_filtered_acg`.
- `filtering.cu`, `test_filter_gpu`: wrapped in `Try`/`Catch` as upstream wrapped `test_filter`,
  because the FFTs now `Throw` when FFTW wisdom is requested but not in memory.

Upstream also stopped calling `fftwf_cleanup*()` and `fftwf_forget_wisdom()` at the end of each
compute function; none of our `.cu` files calls them, so the GPU initial conditions are not
affected. `move_grid_masses` (`map_mass.c`), which `MapMass_gpu.cu` mirrors, is unchanged upstream.

## GPU stages that now run on the CPU

| Stage | Before the merge | Now | Why |
|---|---|---|---|
| Ionisation collapsed fraction (`calculate_fcoll_grid_gpu`, `IonisationBox.cu`) | GPU when `SOURCE_MODEL == E_INTEGRAL` without minihalos | upstream's CPU code; `IonisationBox.cu` compiles and links but has no caller | upstream's two-population conditional tables (ACG and MCG, with previous-snapshot tables) replace the single 1-D table the kernel interpolates |
| Spin-temperature conditional SFRD (`calculate_sfrd_from_grid_gpu`, `SpinTemperatureBox.cu`) | GPU when `SOURCE_MODEL == E_INTEGRAL`, HMF interpolation tables, without minihalos | upstream's CPU code; `SpinTemperatureBox.cu` compiles and links but has no caller | upstream removed `calculate_sfrd_from_grid`; the SFRD is evaluated per cell in `EmissivityFields.c` and filtered in `RadiationFields.c` |

In those configurations the GPU build logs, once per process at warning level, "GPU build: the
ionisation collapsed-fraction stage runs on the CPU; its GPU kernel has not been ported to
upstream v4.3.1 yet." and "GPU build: the spin-temperature SFRD stage runs on the CPU; its GPU
kernel has not been ported to upstream v4.3.1 yet." Both stages are for forge issue #9. The
filtering in `RadiationFields.c` and `IonisationBox.c` still goes through `filter_box`, so filter
types 0 to 4 still run on the GPU and type 5 (multiple scattering) on the CPU, as before.

The Ts "small-τ guard" named in PLAN.md (Phase 1) belongs to the GPU spin-temperature kernel of
`f303ad38` (stage S8), which is not on this line; it is part of #9 and #10.

Still on the GPU, unchanged apart from the renames above: initial conditions
(`InitialConditions_gpu.cu`, when `V_CB_MODEL` is off), the mass mapping in `PerturbedField.c`
(`MapMass_gpu.cu`), filtering (`filtering.cu`), and halo sampling (`Stochasticity.cu`,
`HaloField.cu`, with curand).

## Compile state after these commits

Built with meson directly in a scratch directory (not with `build/build.sh`, since the wrapper does
not compile yet): source `trees/merge` at `440ca203`, Python 3.12.15 from the venv `U0-v4.3.1`,
gcc 16.2.1, CUDA 13.4 for `sm_120`, `-j4`. Script and logs under
`harness/tmp/p2-merge/` (`bin/compile.sh`, `meson-G.ninja.log`, `meson-C.ninja.log`).

- GPU configuration (`USE_CUDA=TRUE`): all 32 C files and all 9 compiled CUDA files build. The
  only failure is `_wrapper.cpp`, with 81 errors.
- CPU configuration: all 32 C files build; `_wrapper.cpp` fails with the same 81 errors.
- Link check (`bin/linkcheck.sh`): the CUDA objects device-link (`nvcc -dlink -arch=sm_120`) and
  all C and CUDA objects except the wrapper link into a shared library with
  `-Wl,--no-undefined`; the CPU objects link the same way. So every symbol the C and CUDA code
  uses is defined.

## Left for the binding re-port (next step of #8)

- `_wrapper.cpp`: 81 compile errors, all from upstream's renames and new structures: the
  `AstroParams`/`AstroOptions`/`SimulationOptions`/`ConfigSettings` renames; `SIGMA_8` and
  `AVG_BELOW_SAMPLER`; `PerturbedHaloCatalog` and `IonizedBox` fields; `HaloBox`, `XraySourceBox`,
  `ComputeHaloBox` and `UpdateXraySourceBox`; and the renamed or re-signed table and test
  functions (`initialiseSigmaMInterpTable`, `get_global_SFRD_z`, `get_conditional_SFRD`, ...). New
  things to bind: `EmissivityFields`, `RadiationFieldsSetup`, `RadiationFields`,
  `ComputeEmissivityFields`, `SetupRadiationFields`, `UpdateRadiationFields`, `clean_fftw`,
  `test_dft_cube`, the multiple-scattering test functions, and the booleans `USE_METALLICITY`,
  `USE_REIONIZATION_PHOTOHEATING_FEEDBACK`, `LYA_MULTIPLE_SCATTERING` and
  `USE_ADIABATIC_FLUCTUATIONS` (PROJECT-FACTS §7.4).
- `wrapper/cfuncs.py`: 31 `ffi.new`/`ffi.cast` uses from upstream, and no `ffi` import.
- `_cfg.py` still declares upstream's `_c_string_buffers` comment and dictionary, unused under
  nanobind.
- `tests/test_global_initialization.py` and `tests/test_dft.py` (new upstream) use
  `from py21cmfast.c_21cmfast import lib`, which fails with the nanobind module.
- `tests/data/gpu_parity_reference/*.npz` were produced by the pre-merge physics and will need
  regenerating once the GPU build runs.

## The binding re-port (commit e3c2a47c)

`_wrapper.cpp` now binds every field of the 18 structs in `InputParameters.h` and
`OutputStructs.h` (230 fields) and all 71 functions in `_functionprototypes_wrapper.h`, with no
gaps; the harness's `build/check-bindings.py --tree merge` reports `BINDINGS: PASS (0 known
gaps)`. Scalars are bound read-write; pointer fields have a `set_<name>` setter taking an
ndarray of the element type the C struct declares (`double` for the `RadiationFieldsSetup`
tables and all of `RadiationFields`, `int` for `m_xHII_low_box`, `float` elsewhere).

Calling conventions the Python layer must use, where they differ from upstream's CFFI calls (the
wrapper takes array lengths from the arrays, as before the merge):

- `ComputeLF(component, nbins, z_LF, M_TURNs_ACG, M_TURNs_MCG, M_uv_z, M_h_z, log10phi)`, all
  arrays float64 and the three outputs of `len(z_LF) * nbins` elements; returns the C status code.
- `compute_mturns(z, J_21_LW, vcb, Gamma12, z_reion)` returns the tuple
  `(M_turn_acg, M_turn_mcg)` instead of writing through two `float *`.
- `get_unconditional_sfrd` and `get_unconditional_nion(redshifts, log10_turnovers_acg,
  log10_turnovers_mcg, out_acg, out_mcg)`; `get_conditional_fcoll_eps(z, R, densities, out_fcoll,
  out_dfcoll)`; `get_conditional_sfrd` and `get_conditional_nion(z, R, densities, log10_mturn_acg,
  log10_mturn_mcg, out_acg, out_mcg)`; `get_conditional_xray_emissivity(z, R, densities,
  log10_mturn_acg, log10_mturn_mcg, out_xray)`: no count arguments, float64 arrays.
- `test_halo_props` checks for 11 output properties per halo, as upstream's C now writes.
- `ConfigSettings.set_external_table_path` and `set_wisdoms_path` raise `ValueError` for a path of
  200 characters or more instead of overrunning the C buffer.
