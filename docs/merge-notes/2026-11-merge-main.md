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
| `Log when the GPU build runs the multiple-scattering filter on the CPU` | a log line for the one GPU fall-back that had none |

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

Later on branch `9-gpu-stages` (forge issue #9), the ionisation stage went back onto the GPU in
upstream's form: `calculate_conditional_nion_gpu` (`IonisationBox.cu`) evaluates the conditional
N_ion of both populations, with the previous-redshift term, for Eulerian source grids with HMF
interpolation tables, and reads the filtered grids the device has just made. The ionisation's
warning above is replaced by one that names the cases still on the CPU: Lagrangian (halo) source
grids, and runs without interpolation tables. The coeval outputs of the GPU build are bitwise
identical before and after this change (park19, latest, simple, Munoz21 and Qin20 at tiny; Qin20
and minihalos at small), so the device reproduces the CPU evaluation exactly on the same inputs.

The spin-temperature side was then brought back onto the GPU on the same branch, in upstream's
new structure:

- The GPU SFRD stage (`calculate_sfrd_from_grid_gpu`, `compute_and_reduce`) was removed, with its
  warning. Upstream evaluates the SFRD once per cell and snapshot (`EmissivityFields.c`) and no
  longer reduces it at every shell, so the stage has no counterpart; the dead code also carried
  the missing `__syncwarp` of PROJECT-FACTS §1.4 #9.
- `one_shell_filter` (`RadiationFields.c`) runs wholly on the device for filter types 0 to 4
  (`shell_filter_gpu`, `filtering.cu`): padding, cuFFT's forward transform, the normalisation,
  the filter, the inverse transform and the clipping. Type 5 (multiple scattering) keeps FFTW and
  the CPU filter, as before.
- The per-cell spin temperature (`get_Ts_fast` for every cell of `ComputeTsBox`) runs on the GPU
  (`ts_cells_kernel`, `SpinTemperatureBox.cu`) with every term of the CPU code: CMB and
  Lyman-alpha heating, the small-τ21 expansion, and `kappa_10`, `kappa_10_pH` and
  `kappa_10_elec` with their own branches, interpolating the CPU's own tables
  (`get_kappa_spline_tables`, `get_lya_heating_table` in `heating_helper_progs.c`). This replaces
  the S8 kernel of `f303ad38`, which omitted those terms (PROJECT-FACTS §1.4 #3, #4); that kernel
  was not carried. The first box (above `Z_HEAT_MAX`) is still computed on the CPU.

Still on the CPU in the spin-temperature step: the emissivity per cell (`EmissivityFields.c`),
the setup of the frequency-integral tables (`RadiationFieldsSetup.c`) and the accumulation of each
shell into the radiation fields (`accumulate_radiation_shell`), whose inputs change at every
shell and come from Python.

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

## The Python layer (commits 7cb59fef to 0e2a63ed)

- `wrapper/cfuncs.py`: the 31 CFFI uses are gone. `compute_mturns` takes the tuple the binding
  returns; `ComputeLF`, `get_unconditional_sfrd`/`nion`, `get_conditional_sfrd`/`nion` and
  `get_conditional_xray_emissivity` get numpy arrays and no counts. The `ComputeLF` calls had their
  first two arguments wrong after conflict resolution (component, number of redshifts); the binding
  wants component, then `nbins`. `convert_halo_properties` returns its outputs in the shape of the
  input `halo_masses` again, as upstream does, and `evaluate_halo_sample`'s coordinate buffer is
  float32, as `single_test_sample` declares.
- `_cfg.py`: `Config._c_string_buffers` (CFFI buffers for the path pointers) removed; the nanobind
  setters copy into `char[200]` buffers. `global_evolution.py` no longer imports the C module it
  does not use.
- Tests: `test_dft.py` and `test_global_initialization.py` import the nanobind module as
  `import py21cmfast.c_21cmfast as lib` (precedent `45f82a45`). `test_utils.py`'s test of
  `_utils.asarray` is removed, because the nanobind line has no `asarray` (the bindings take and
  return numpy arrays).
- `tests/conftest.py`: the merge had left two `pytest_collection_modifyitems` hooks, ours (GPU and
  slow skips) and upstream's (small-box warning filters); the second replaced the first, so
  `--skip-gpu` and `--skip-slow` did nothing. One hook now does both.
- Left as upstream has it: `outputs.py` `_remove_array` calls `lib.free` when an array's
  `c_memory` flag is set; nothing sets that flag, in upstream or here, so the branch never runs.

## Checks of the CPU build C-0e2a63ed (2026-11-08)

Built with `build/build.sh --tree new-0e2a63ed --flavour C --jobs 4`; `verify-build.sh` passed,
including `BINDINGS: PASS (0 known gaps)`. The build needed a workaround for a harness fault: the
test in `build/lib/common.sh` that chooses Python 3.12 greps `setup.py` and `pyproject.toml`
together and fails when `setup.py` is missing, so a stand-in `grep` on `PATH` dropped the missing
`setup.py` argument (and changed nothing else); with it build.sh chose Python 3.12.15.

**Sweep against upstream** (`run/dispatch.sh --profile standard --tree 0e2a63ed --u0 v4.3.1
--legs main,cpu`, then `verify/compare.sh`): park19, latest, Munoz21, simple and latest-discrete,
coeval and lightcone, tiny and small (batches `20261108_160106` and `20261108_160226`). Every leg
succeeded and the overall verdict is PASS. Outside the halo-sampling template the largest
differences are the known velocity factor from `-march=native` (rms ratio 3.68e-5 in `velocity_z`
at z = 12, limit 5e-4), 1.1e-5 to 1.8e-5 in the lightcone brightness temperature (which carries
the velocities; C-bind against U0 at `094ad186` gave 1.0e-5), and at most 3.8e-6 in the coeval
brightness temperature. Density (at most 3.4e-7), neutral fraction (4.9e-7) and kinetic
temperature (2.4e-7) are at the noise floor; the spin temperature is too (at most 8.6e-7) except
in Munoz21, which uses the relative velocities (1.3e-6 at z = 12, tiny). The harness labels most C-against-U0 rows "EXPECTED: unbound_flags", because
`verify/known-defects.tsv` attributes that defect to every descendant of `009f23b7`; on this line
the flags are bound, so the label is wrong (a harness change).

latest-discrete at small size differs cell by cell (brightness temperature rms ratio up to 0.34 in
the coeval, 0.99 in one lightcone slice). The halo catalogues show why: the first differences are
single float32 roundings (halo 5 at z = 23.68: 129577072 against 129577080 solar masses), after
which the sampler's discrete choices and the shared random stream diverge; at tiny size the halo
counts stay identical and the fields agree. `verify/ensemble.py halo` passes all four
latest-discrete legs (coeval and lightcone, tiny and small: 196, 127, 268 and 247 tests, none
failed), so both builds sample the same halo distribution.

**Upstream's test suite** (`test/run-tests.sh --mode cpu`, upstream's tolerances; run ids
`20261108T165920`, `20261108T170344`, `20261108T171615`, `20261108T173852` under
`harness/work/tests/`):

| Suite | C-0e2a63ed | U0-v4.3.1 |
|---|---|---|
| unit | 1464 passed, 6 failed, 83 skipped, 65 xfailed | 1471 passed, 72 skipped, 65 xfailed |
| integration | 52 failed | 52 passed |

Every difference is explained:

- 11 more skips: our GPU parity tests, absent upstream, skipped on a CPU build.
- One test fewer: the removed `asarray` test.
- 52 integration failures and `test_cli.py::TestPRFeature::test_simple_run_through`: all raise
  `AttributeError: 'list' object has no attribute 'power'`. The C venv has powerbox 0.8.2 (from the
  harness's `env/requirements/build-py312.txt`), and the tests need powerbox 1.0.0 (our
  `pyproject.toml` test extras say `powerbox>=1.0.0`); U0-v4.3.1 got powerbox 1.0.0 and attrs
  26.1.0 with its test packages. Run with those two packages first on `PYTHONPATH` (copied from
  U0-v4.3.1, otherwise the same pytest command), the integration file gives 52 passed, with every
  loosened global check inside upstream's 1e-3 (largest 6.0e-4), and `test_cli.py` 56 passed.
- 5 failures of `test_filtering.py::test_MS_filter` with `R_star = 1e-3` (R = 1.5 for n = 2, 4, 6,
  8, and R = 5 for n = 2): an upstream test defect. Upstream passes a float64 array through
  `ffi.cast("float *", ...)`, so the C code reads float64 memory as float32; the filtered boxes are
  then full of NaN in both filters, and `assert_allclose` counts NaN against NaN as equal. With
  float32 input, as our test passes, U0-v4.3.1 fails the same five cases by the same amounts as
  C-0e2a63ed (max |SL - MS| 2.0e-3, 3.3e-4, 6.6e-4, 3.6e-4 and 2.0e-4 against atol 1e-4).

`test/check-venv.sh --venv C-0e2a63ed`: bindings PASS, first-ts PASS.

## The GPU build and its checks (2026-11-08)

The CUDA build needed no further source changes: the relinking in `66b561a5` and the wrapper of
`e3c2a47c` were enough. One commit was added, `b885a8e7`, which makes `filter_box_gpu` log a warning
the first time in a process that it hands filter type 5 (multiple scattering) to the CPU, as the
two other fall-backs already do. No harness template uses that filter.

**Build.** `build/build.sh --tree new-b885a8e7 --flavour G --jobs 4` and `--flavour C`: both
`BUILD AND VERIFICATION PASSED` (Python 3.12.15, with the same stand-in `grep` as for C-0e2a63ed).
The G build has exactly one device-linked image, for sm_120, containing all 48 kernels, and
`BINDINGS: PASS (0 known gaps)`. Its import smoke test lists 4 of 8 CUDA entry points as compiled
in and reached (`filter_box_gpu`, `ComputeInitialConditions_gpu`, `calculate_sfrd_from_grid_gpu`,
`init_ionbox_gpu_data`); the last two have no caller on this line (section "GPU stages that now run
on the CPU").

**Which GPU code runs.** Still on the GPU: initial conditions without relative velocities, the mass
mapping of the perturbed field, filter types 0 to 4, and halo sampling with curand. On the CPU, with
a warning once per process: the ionisation collapsed fraction, the spin-temperature SFRD stage, and
filter type 5. The sweep's GPU logs show the warnings where expected (for example both in
latest and park19, only the ionisation one in simple, none in Munoz21, which uses minihalos, and
none in latest-discrete, whose source model is the sampler). Upstream's changes to the code the
kernels copy from were checked by reading: the filters 0 to 4, `move_grid_masses`, the
initial-conditions code (apart from named filter constants and removed FFTW clean-up calls) and the
inverse-CMF sampling table are unchanged; the conditional collapsed-fraction table the device calls
`Mcoll` is upstream's `Fcoll` table with the same contents; only the `Nhalo` table changed units,
and nothing on the device reads it.

**Sweep, G against C** (`run/dispatch.sh --profile standard --tree b885a8e7 --legs cpu,gpu --size
tiny,small --physics park19,latest,Munoz21,simple,latest-discrete`, batch `20261108_175335`; then
`verify/compare.sh`): 40 of 40 legs succeeded; overall PASS (gpu-vs-cpu: 592 PASS, 2032 EXPECTED,
280 SKIP, 26 INFO, no FAIL). Munoz21, which takes the CPU initial-conditions path, passes every row
without a label. Every row of the other templates carries a label, L_FACTOR and 2LPT_zero, plus
early_exit and curand_kernel for latest-discrete. There is no unlabelled difference.

**L_FACTOR diagnostic.** To check that the labels explain the differences rather than hide them, the
harness's `lfactor` diagnostic (physconst.l_factor in the three GPU smoothing calls) was re-applied
to `b885a8e7` in a scratch commit on no branch, `3a49a6df`, built as G-3a49a6df (verify-build
passed) and swept against the same C legs (batch `20261108_190906`). Outside latest-discrete every
field then agrees at the noise floor: the largest rms ratio is 1.5e-6 (lightcone brightness
temperature), density 5.7e-7, spin temperature 1.0e-6, against limits of 1e-5 to 5e-2. The only
rows beyond their limits are the all-zero `hires_v*_2LPT` (2LPT_zero). So L_FACTOR and the zero 2LPT
velocities account for all of G against C in park19, latest and simple.

**latest-discrete.** The GPU halo sampler, with curand, gives a different halo mass function from
the CPU's: `verify/ensemble.py halo` fails 34 to 140 of the mass-function bins per leg even with
L_FACTOR fixed (for example 218,765 against 273,904 halos at log10 M 8.00-8.26, z = 8.36, coeval
tiny), while the halo-property moments and normal-draw tests pass. This is not caused by the
merge: the pre-merge builds G-e42ba483 and C-e42ba483 (batch `20261108_193346`) give the same
ensemble results, bin for bin, as G-b885a8e7 and C-b885a8e7 (coeval tiny and lightcone tiny
identical; coeval small differs by one halo in four bins). It is the known defect of the unrepaired
2024 kernel with curand and its early exit (PROJECT-FACTS F§1.4 #10 and #11), for issue #4.

**CUDA test suite** (`test/run-tests.sh --venv G-b885a8e7 --mode cuda`, upstream's tolerances):

| Suite | Result | Run id under `harness/work/tests/` |
|---|---|---|
| unit | 1472 passed, 9 failed, 72 skipped, 65 xfailed | `20261108T185405-gru-G-b885a8e7-cuda-unit` |
| integration, one test per process, powerbox 1.0.0 overlay | 40 passed, 12 failed | `20261108T191955-gru-G-b885a8e7-cuda-integration-pbx-isolated` |

Unit failures: three from the expected-failure map (`test_filters[3-1.5]`, R_const; the two
`TestGPUCPUComparison` parity tests, L_FACTOR, with correlations 0.98563 and 0.99882, the July values
to the digits shown, which also shows that the parity reference files still fit this line); and six
the map does not list, all explained in the CPU section above: `test_cli` (powerbox 0.8.2 in the
venv) and the five `test_MS_filter` cases (upstream's test defect; filter type 5 runs on the CPU in
both builds).

The integration file was run with a copy of `run-tests.sh` whose only change puts U0-v4.3.1's
powerbox 1.0.0 and attrs 26.1.0 first on `PYTHONPATH`; with the harness's own copy all 52 tests
fail on powerbox 0.8.2. Eight failures are in the map (L_FACTOR; curand halo sampling). Four are
not:

- `test_power_spectra_lightcone[ts]`, `[ts_nomdz]` and `[inhomo_ts]`: the global brightness
  temperature is off by 0.41% to 0.51% against upstream's 0.1%. All three pass on G-3a49a6df
  (run `20261108T194352-gru-G-3a49a6df-cuda-files-pbx-lfdiag-isolated`), so they are L_FACTOR. The
  harness's map attributes them to the GPU spin-temperature kernel (F§1.4 #3, #4), which is not on
  this line; they passed in July only at the fork's loosened 5e-2.
- `test_power_spectra_lightcone[sampler_mcgs]`: 0.76% in the global brightness temperature, the
  same on G-3a49a6df. It uses relative velocities (CPU initial conditions) and the halo sampler, so
  the cause is the curand GPU halo sampling (F§1.4 #11), as for `sampler_ts`; it passes at the
  fork's 5e-2.

## Adversarial check of the whole branch (2026-11-08)

A last pass tried to break the claims above. Scripts and outputs are under
`harness/tmp/p2-merge/m5/`.

**Bindings, checked independently of `build/check-bindings.py`** (`m5/bindcheck.py`, run in
C-b885a8e7 and G-b885a8e7). It parses every `typedef struct` in `InputParameters.h` and
`OutputStructs.h` (18 structs, 230 fields), checks in `_wrapper.cpp` that every `def_rw` and every
`set_` lambda names the same member of the same struct it is bound as, then pokes every field
through the built module: scalars and enums are set to a distinctive value and read back, the two
path buffers go through their `set_`/`get_` pair, and every pointer field's setter is called with an
array of the C element type. It also checks that every array `outputs.py` allocates for a pointer
field has the C element type (a mismatch would make nanobind convert into a temporary and leave the
struct pointing at freed memory: 89 pointer fields, no mismatch), and that the default
`InputParameters` of py21cmfast reaches every field of the five input structs (`cstruct` equals
`cdict` for every C field, and no C field is missing from `cdict`). Result: no failure in either
venv.

**The four booleans reach the C code** (`m5/flags/`): `latest` at tiny size, seed 1, coeval at
z = 8, run in U0-v4.3.1, C-b885a8e7 and G-b885a8e7, once as the template has it and once each with
`USE_ADIABATIC_FLUCTUATIONS` off, `LYA_MULTIPLE_SCATTERING` on, `USE_METALLICITY` on and
`USE_REIONIZATION_PHOTOHEATING_FEEDBACK` on. Each flag changes the fields by the same amount in C
as in U0 (as rms of the change over the field's standard deviation: 6.0e-4 in the kinetic
temperature for the adiabatic flag, 0.14 in the spin temperature for multiple scattering, 2.8 in
the kinetic temperature for metallicity, 0.053 in the neutral fraction for photo-heating feedback,
equal to four digits), and with each flag C agrees with U0 to 2.4e-7 to 5.2e-7. G changes by
similar amounts and differs from C by its known L_FACTOR difference (7e-2 to 2e-1).

**Python calls into the module** (`m5/libcalls.py`): all 64 `lib.X(...)` calls in
`src/py21cmfast` and `tests` name a bound function with a matching argument count, except two that
are upstream's own and unreachable: `outputs.py`'s `lib.free` (nothing sets `c_memory`) and
`photoncons.get_photoncons_dz`, which passes three arguments to the four-argument
`adjust_redshifts_for_photoncons` exactly as upstream does and has no caller.

**Differences from upstream outside the GPU code and the binding layer.** Every C file except the
GPU dispatch points and the headers' `extern "C"` guards is upstream's. The differences that remain
were on our line before this merge and are unchanged by it:

- `interpolation.c`: `allocate_RGTable2D` keeps the table in one flat block (so the GPU can copy
  it), and `EvaluateRGTable1D_f` clamps an out-of-range index and prints `[OOB]` to stderr, where
  upstream reads past the table. No log of any sweep under `harness/work` contains `[OOB]`, so the
  clamp has not changed a result we have compared.
- `cosmology.c`: `transfer_function_CLASS` sets its freed spline pointers to NULL and frees the
  velocity spline whenever it exists, guarding against a double free.
- `Stochasticity.c`: the GPU dispatch and the unused `get_max_nhalo`.
- `photoncons.py`: the calibration's neutral-fraction list starts with 1.0, so that it has as many
  entries as the redshift list (section on the Python layer above).
- Tests: the fork's loosened tolerances (`_kw` in `test_halo_sampler.py`, rtol 5e-2 in
  `test_integration_features.py`; issue #7), `test_exceptions.py` expecting `PhotonConsError`, a
  subclass of upstream's `ParameterError`, and the removed `asarray` test.

One defect was found and fixed: the `21cmfast` console script pointed at `py21cmfast.cli:main`,
which does not exist, so the installed command failed with ImportError. It now points at
`py21cmfast.cli:app`, as upstream's `setup.py` does (commit `Point the 21cmfast console script at
cli:app`). C-afbb36e4, built from that commit with `build.sh` (with M3's stand-in grep), passed
verification and runs `21cmfast --help`.

**Numbers, rerun on the final code** (batch `20261108_195616`, `--no-resume`, park19 and latest,
coeval and lightcone, tiny and small, U0-v4.3.1, C-b885a8e7 and G-b885a8e7; 24 of 24 legs
succeeded; `verify/compare.sh` overall PASS):

- C against U0: all 1,096 judged rows inside their limits, although the harness still labels most
  of them `unbound_flags`. Largest rms ratios: density 3.4e-7, neutral fraction 4.9e-7, spin
  temperature 8.6e-7, lightcone brightness temperature 1.1e-5, velocity_z 3.68e-5 (limit 5e-4).
- G against C: every row outside its limit is labelled L_FACTOR or 2LPT_zero (754 rows); no
  unlabelled difference.
- `verify/compare.sh --cross` against the GPU step's batch `20261108_175335`: every C and G leg of
  the eight scripts is bitwise identical, dataset by dataset, so those results are reproducible.

The CPU unit suite on C-afbb36e4 (`work/tests/20261108T201434-gru-C-afbb36e4-cpu-unit`) gives
1464 passed, 6 failed, 83 skipped, 65 xfailed, the same as on C-0e2a63ed: five `test_MS_filter`
cases (upstream's test defect) and `test_cli` (powerbox 0.8.2 in the harness venv).
`test/check-venv.sh --venv C-afbb36e4`: bindings PASS (0 known gaps), first-ts PASS.
