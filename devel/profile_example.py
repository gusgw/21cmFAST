"""A small coeval run to profile: the "simple" template at HII_DIM 64, BOX_LEN 128 Mpc.

The profiling guides (devel/cpu_profiling.md, devel/gpu_profiling.md) use it as their example
workload, for example ``python -m cProfile -o profile.pstats devel/profile_example.py``.
It writes nothing to the cache.
"""

import py21cmfast as p21c

inputs = p21c.InputParameters.from_template(
    "simple", random_seed=1234
).evolve_input_structs(HII_DIM=64, DIM=192, BOX_LEN=128)
coevals = p21c.run_coeval(out_redshifts=[8.0], inputs=inputs, write=False)
print(
    f"brightness temperature at z = 8: mean {coevals[0].brightness_temp.mean():.3f} mK"
)
