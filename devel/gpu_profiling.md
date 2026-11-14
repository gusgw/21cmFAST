# GPU Profiling Guide for 21cmFAST

This guide documents tools and techniques for profiling GPU performance in 21cmFAST.

## Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit installed, with `nvcc` on the PATH
- GPU build: `PY21C_USE_CUDA=TRUE pip install -e . --no-deps`

## NVIDIA Nsight Systems

Nsight Systems provides system-wide performance analysis, including CPU-GPU interactions.

### Basic Usage

```bash
# Profile a script
nsys profile --stats=true python devel/profile_example.py

# Save to file for GUI analysis
nsys profile -o nsys_profile python devel/profile_example.py
# Opens with: nsys-ui nsys_profile.qdrep
```

### Key Metrics to Capture

```bash
# Capture CUDA API calls and GPU kernels
nsys profile --trace=cuda,nvtx python devel/profile_example.py

# Capture memory operations
nsys profile --cuda-memory-usage=true python devel/profile_example.py

# Capture with sampling
nsys profile --sample=cpu python devel/profile_example.py
```

### Analysis Focus Areas

1. **GPU Kernel Time** - Total time spent in kernels
2. **Host-Device Transfers** - memcpy times (minimize these)
3. **Kernel Launch Overhead** - Time between kernel launches
4. **GPU Idle Time** - Periods where GPU is waiting

## NVIDIA Nsight Compute

Nsight Compute provides detailed kernel-level analysis.

**Note:** Requires V100 or newer GPU (not P100).

### Basic Usage

```bash
# Profile all kernels
ncu python devel/profile_example.py

# Profile specific kernel
ncu --kernel-name "perturb_density_field_kernel" python devel/profile_example.py

# Full metrics set
ncu --set full python devel/profile_example.py
```

### Key Metrics

```bash
# Memory throughput
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed python devel/profile_example.py

# Occupancy
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active python devel/profile_example.py

# Memory bandwidth
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed python devel/profile_example.py
```

## compute-sanitizer

Memory error detection for CUDA code.

### Memory Check

```bash
# Check for memory errors
compute-sanitizer --tool memcheck python devel/profile_example.py
```

### Race Detection

```bash
# Check for race conditions
compute-sanitizer --tool racecheck python devel/profile_example.py
```

### Initialization Check

```bash
# Check for uninitialized memory
compute-sanitizer --tool initcheck python devel/profile_example.py
```

## cuda-gdb

CUDA-aware debugger for kernel debugging.

### Build with Debug Symbols

```bash
PY21C_CUDA_DEBUG=TRUE pip install -e . --no-deps
```

### Basic Usage

```bash
# Start debugger
cuda-gdb --args python devel/profile_example.py

# Common commands:
# run          - start execution
# cuda thread  - switch to CUDA thread
# cuda block   - show current block
# info cuda kernels - list running kernels
# break file.cu:line - set breakpoint
```

## nvprof (Legacy)

For older CUDA versions or simpler analysis:

```bash
# Basic profiling
nvprof python devel/profile_example.py

# Detailed timeline
nvprof --print-gpu-trace python devel/profile_example.py

# Memory operations
nvprof --print-gpu-summary python devel/profile_example.py
```

## Performance Optimization Checklist

### Host-Device Transfers

1. Minimize data transfers between CPU and GPU
2. Use pinned memory for frequent transfers
3. Overlap transfers with computation where possible

### Kernel Optimization

1. Ensure sufficient occupancy (>50%)
2. Minimize warp divergence
3. Use shared memory for frequently accessed data
4. Coalesce global memory accesses

### Memory Patterns

1. Check for uncoalesced memory access
2. Monitor L2 cache hit rate
3. Use texture memory for read-only data with spatial locality

## Example: Full GPU Profiling Session

```bash
# 1. Build the GPU version with debug symbols (from the repository root)
PY21C_CUDA_DEBUG=TRUE PY21C_USE_CUDA=TRUE pip install -e . --no-deps

# 2. Check for memory errors first
compute-sanitizer --tool memcheck python devel/profile_example.py

# 3. Profile with Nsight Systems
nsys profile --stats=true -o gpu_profile python devel/profile_example.py

# 4. Detailed kernel analysis (on V100/A100)
ncu --set full --kernel-name "perturb_density_field_kernel" python devel/profile_example.py

# 5. Rebuild for production
PY21C_USE_CUDA=TRUE pip install -e . --no-deps
```

## Common Issues

### cuFFT INTERNAL_ERROR

- Check CUDA context state
- Ensure sufficient GPU memory
- Try explicit cuFFT workspace allocation

### Out of Memory

- Monitor with `nvidia-smi`
- Check `PY21C_CACHE` location
- Reduce box size for testing

### Low Occupancy

- Increase block size
- Reduce register usage per thread
- Use shared memory instead of local arrays

## Tool Compatibility Matrix

| Tool              | P100 (Pascal)      | A100 (Ampere) | Output Format | Use Case                       |
|-------------------|:------------------:|:------------:|---------------|--------------------------------|
| nsys              | ✅                 | ✅           | .nsys-rep     | System-wide CPU-GPU profiling  |
| ncu               | ❌                 | ✅           | .ncu-rep      | Kernel-level metrics           |
| nvprof            | ✅                 | ✅           | .nvvp         | Legacy kernel profiling        |
| compute-sanitizer | ✅                 | ✅           | text log      | CUDA memory error detection    |

**Notes:**
- ncu requires Volta (V100) or newer; P100 (Pascal) not supported
- nvprof is deprecated but functional; prefer ncu on A100
- All four tools come with the CUDA Toolkit

## See Also

- `devel/cpu_profiling.md` - CPU profiling guide
- `devel/profile_example.py` - The example workload used above
- NVIDIA Nsight documentation: https://developer.nvidia.com/nsight-systems
