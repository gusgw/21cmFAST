# 21cmFAST test suite

The tests are ordinary pytest tests: pytest collects every `test_*.py` file under `tests/`
(including `tests/io/`), with the options in `[tool.pytest.ini_options]` of `pyproject.toml`.
This page describes how the suite is organised rather than listing its files, so that it does not
go out of date as tests are added.

## Running the tests

```bash
pytest tests/                          # everything
pytest tests/ -n auto                  # in parallel (pytest-xdist)
pytest tests/test_filtering.py         # one file
pytest tests/ -m "not slow"            # leave out the slow tests
pytest tests/ --skip-gpu               # leave out the GPU tests (see below)
pytest tests/ --cov=py21cmfast         # with coverage
```

## What the files cover

- **Units and structures**: one file per module or concept, for example the input and output
  structures, serialisation, templates, configuration and exceptions.
- **The C functions**: the filters, the Fourier transforms, the interpolation tables and the other
  functions called through the binding (`test_cfuncs.py`, `test_c_interpolation_tables.py`,
  `test_filtering.py`, `test_dft.py`).
- **Single steps and drivers**: initial conditions, perturbed fields, the single-field functions,
  the coeval and lightcone drivers, the lightconer and the global evolution.
- **Regression against stored data**: `test_integration_features.py` compares power spectra and
  perturbed fields with the reference files in `tests/test_data/`. Each test's tolerance is set in
  the test itself. The reference files are made by `tests/produce_integration_test_data.py`, which
  also lists the physics configurations they cover.
- **Input and output**: caching, HDF5, file compatibility and migration (`tests/io/`), and the
  high-level I/O.
- **GPU builds**: `test_gpu_parity.py` compares the GPU and CPU code paths.

## Markers and options

Two markers are declared in `pyproject.toml`:

- `slow`: deselect with `-m "not slow"`, or skip with `--skip-slow`.
- `gpu`: these tests run only when `nvidia-smi` finds a GPU (and `test_gpu_parity.py` also needs
  an extension built with CUDA);
  otherwise they are skipped. `--skip-gpu` skips them in any case.

`conftest.py` also adds warning filters for the advisories that small test boxes always trigger
(for example "Resolution is likely too low"), so that the suite can run with `-W error`, as the
CI does.

## Fixtures

Shared fixtures are in `tests/conftest.py`: temporary directories (session-, module- and
test-scoped), and session-scoped defaults for the seed and the input structures, from which the
tests build their own inputs.

## Adding a test

1. Put it in the file for the module or step it tests, or start a new `test_<topic>.py`.
2. Use the fixtures of `conftest.py` and a small box; mark expensive tests `slow`, and tests that
   need a GPU `gpu`.
3. For a regression test, add the configuration to `produce_integration_test_data.py` and
   regenerate its reference data there.
