# CPU Profiling Guide for 21cmFAST

This guide documents tools and techniques for profiling CPU performance in 21cmFAST.

## Python Profiling with cProfile

### Basic Usage

```bash
# Profile a script and save results
python -m cProfile -o profile.pstats devel/profile_example.py

# View results with pstats
python -c "import pstats; p = pstats.Stats('profile.pstats'); p.sort_stats('cumulative').print_stats(20)"
```

### Visualizing cProfile Results

```bash
# Install visualization tools
pip install snakeviz

# Generate visualization
snakeviz profile.pstats
```

## C/C++ Profiling with perf

### Basic Sampling

```bash
# Record performance data
perf record -g python devel/profile_example.py

# View report interactively
perf report

# View report as text
perf report --stdio > perf_report.txt
```

### Recording Specific Events

```bash
# CPU cycles
perf record -e cycles -g python devel/profile_example.py

# Cache misses
perf record -e cache-misses -g python devel/profile_example.py

# Branch mispredictions
perf record -e branch-misses -g python devel/profile_example.py
```

### Flame Graphs

```bash
# Install flamegraph tools
git clone https://github.com/brendangregg/FlameGraph.git

# Generate flame graph
perf record -g python devel/profile_example.py
perf script | FlameGraph/stackcollapse-perf.pl | FlameGraph/flamegraph.pl > flamegraph.svg
```

## Debugging with gdb

### Basic Usage

```bash
# Start debugger
gdb --args python devel/profile_example.py

# Common commands:
# run          - start execution
# bt           - backtrace
# break file.c:line - set breakpoint
# print var    - print variable
# cont         - continue execution
```

### Debug Build

For better debugging, build with debug symbols:

```bash
PY21C_DEBUG=TRUE pip install -e . --no-deps
```

### Attaching to Running Process

```bash
# Find process ID
ps aux | grep python

# Attach gdb
gdb -p <PID>
```

## Memory Profiling

### Valgrind for Memory Leaks

Use the suppression files in `devel/` to reduce noise from Python:

```bash
valgrind --suppressions=devel/valgrind-python.supp \
         --suppressions=devel/valgrind-suppress-all-but-c.supp \
         --leak-check=full \
         python devel/profile_example.py
```

### Python Memory Profiling

```bash
pip install memory_profiler

# Add @profile decorator to functions of interest
python -m memory_profiler script.py
```

## OpenMP Thread Analysis

### Thread Timing

```bash
# Set thread count
export OMP_NUM_THREADS=4

# Enable timing
export OMP_DISPLAY_ENV=TRUE

# Run with timing
python devel/profile_example.py
```

### Intel VTune (if available)

```bash
# Basic hotspot analysis
vtune -collect hotspots python devel/profile_example.py

# Thread analysis
vtune -collect threading python devel/profile_example.py
```

## Performance Metrics

### Key Metrics to Monitor

1. **Total execution time** - Compare between builds
2. **Per-function time** - Identify hot spots
3. **Memory allocation** - Check for leaks
4. **Cache performance** - L1/L2/L3 cache hit rates
5. **OpenMP scaling** - Speedup vs thread count

### Collecting Metrics

```bash
# Time execution
time python devel/profile_example.py

# Memory high-water mark
/usr/bin/time -v python devel/profile_example.py

# CPU usage
perf stat python devel/profile_example.py
```

## Example: Full Profiling Session

```bash
# 1. Build with debug symbols (from the repository root)
PY21C_OPT_LEVEL=debug pip install -e . --no-deps

# 2. Run cProfile
python -m cProfile -o profile.pstats devel/profile_example.py

# 3. Run perf
perf record -g python devel/profile_example.py

# 4. Check memory
valgrind --leak-check=summary python devel/profile_example.py

# 5. Rebuild for production
PY21C_OPT_LEVEL=release pip install -e . --no-deps
```

## See Also

- `devel/profile_example.py` - The example workload used above
- `devel/gpu_profiling.md` - GPU profiling guide
- `devel/valgrind-python.supp` - Valgrind suppression file
- `devel/performance.py` - Performance measurement utilities
