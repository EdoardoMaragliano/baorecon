# 🌌 baorecon

`baorecon` is a Python package for BAO reconstruction in cosmology. It builds density fields from tracer catalogs, solves for the displacement field, and shifts objects to reconstruct large-scale structure using the Zel'dovich approximation.

[![CI Status](https://github.com/EdoardoMaragliano/baorecon/actions/workflows/run-tests.yml/badge.svg)](https://github.com/EdoardoMaragliano/baorecon/actions/workflows/run-tests.yml)
[![codecov](https://codecov.io/gh/EdoardoMaragliano/baorecon/graph/badge.svg)](https://codecov.io/gh/EdoardoMaragliano/baorecon)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21628034.svg)](https://doi.org/10.5281/zenodo.21628034)

<sub>Coverage excludes `@njit`/`@cuda.jit` kernel bodies: coverage.py cannot trace compiled numba code, so these are measured by test *correctness*, not line coverage (see `[tool.coverage.report]` in `pyproject.toml`).</sub>

## ✨ Why `baorecon`?

In contrast to many existing implementations, `baorecon` is designed to be **lightweight, transparent, and highly modular**, stepping away from black-box C++ wrappers:

* 🐍 **100% Pure Python:** Written entirely in Python with no C++ wrapper layer or complex compilation steps required.
* ⚡ **JIT & GPU Accelerated:** Heavy mesh operations are extremely fast thanks to `njit`-compiled CPU kernels and `numba.cuda` GPU kernels.
* 🪶 **Lightweight Dependencies:** Relies on common, standard scientific Python packages (NumPy, SciPy, pandas) rather than specialized or heavy external frameworks.
* 🧩 **Highly Modular API:** Provides a one-line high-level API entry point, a survey-ready config-driven pipeline (YAML or INI), and a modular structure that allows you to use individual components (e.g., solvers, density managers) independently.
* 🧮 **Multiple Solvers:** Includes both FFT-based solvers and a Multigrid backend. *(Note: The multigrid backend currently includes standard Jacobi smoothing as well as a semi-experimental V-cycle solver based on multi-color Gauss-Seidel).*

## ⚙️ How it works

The reconstruction is organized in three modular layers:

1. `DensityManager` formats the input catalogs, infers or normalizes the box parameters, applies the chosen mass-assignment scheme, and builds the mesh overdensity divided by the bias (`delta_on_mesh`).
2. A solver (`FFTSolverCPU`/`FFTSolverGPU`, or `MultigridSolver`) consumes the mesh field and exposes lazy `potential` and `displacement` properties.
3. The orchestrator (`BAOReconstructor`, or the one-call `reconstruct_positions`) interpolates the displacement back to the tracers and returns the shifted catalogs in the requested reconstruction mode.

The numerical core follows the [Burden, Percival & Howlett (2015)](https://arxiv.org/abs/1504.02591) IFFT reconstruction scheme or the [Martin White MultiGrid scheme](https://github.com/martinjameswhite/recon_code), with JIT-compiled kernels for the heavy mesh operations.

## Basic usage

The quickest entry point is the functional API:

```python
import numpy as np
from baorecon import reconstruct_positions

data_pos = np.random.rand(10000, 3) * 1000.0
random_pos = np.random.rand(10000, 3) * 1000.0

shifted_galaxies, shifted_randoms = reconstruct_positions(
    data_pos, random_pos, f=0.78, bias=1.5,
    nmesh=256, smoothing=15.0, los="z", device="cpu",
)
```

For full control use `BAOReconstructor` directly:

```python
import numpy as np
from baorecon import BAOReconstructor

data_pos = np.random.rand(10000, 3) * 1000.0
random_pos = np.random.rand(10000, 3) * 1000.0
boxsize = 1000.0
boxcentre = np.array([boxsize / 2.0] * 3)

reconstructor = BAOReconstructor(
    data_pos=data_pos,
    random_pos=random_pos,
    RSDspace="RedshiftSpace",
    nmesh=256,            # scalar (cubic) or a length-3 array (anisotropic)
    boxsize=boxsize,      # scalar (cubic) or a length-3 array (rectangular)
    boxcentre=boxcentre,
    los="z",              # 'x'/'y'/'z' (plane-parallel) or None (local/radial)
    R_sm=15.0,
    pbc=False,
    rectype="rec-sym",
    f=0.78,               # growth rate (line-of-sight term of the shift)
    bias=1.5,             # the density is divided by it
    # beta=0.52,          # solver RSD parameter; default f / bias
    MAS="CIC",
    solver_type="ifft",   # or "multigrid"
    device="cpu",         # or "gpu"
)

shifted_galaxies, shifted_randoms = reconstructor.run_reconstruction()
```

Instead of `nmesh`/`boxsize` you may pass a target `cellsize` (mutually
exclusive with them); the per-axis grid is then derived from the catalogue
extent and rounded up to a multigrid-friendly size.

`run_reconstruction()` is a thin wrapper around three lazy steps (density,
solve, interpolate), each available on its own, and the solvers can be driven
directly on a `delta_on_mesh` you already have. The annotated notebook
[examples/bao_reconstructor_walkthrough.ipynb](examples/bao_reconstructor_walkthrough.ipynb)
builds a mock catalog, runs `BAOReconstructor` step by step, inspects the
overdensity, potential and displacement fields, splits the per-tracer shift
into its real-space and RSD parts, and shows the standalone solver layer.

## Pipeline

For survey-style workflows with FITS or Parquet catalogs, use the config-driven
pipeline in `baorecon/pipeline`. It loads data and random catalogs, converts
RA/DEC/redshift to Cartesian coordinates, optionally aligns the survey cone with
the `z` axis, runs `BAOReconstructor`, converts back, and saves the results to a
tokenized output folder. The config is YAML or a 2PCF/Euclid-style INI parameter
file, picked from the extension.

```bash
python examples/run_bao_pipeline.py examples/bao_pipeline_example.yaml
```

See [baorecon/pipeline/README.md](baorecon/pipeline/README.md) for the full
workflow (catalog formats, cone alignment, output control, writing against a
FITS template, compute backend), with
[examples/bao_pipeline_example.yaml](examples/bao_pipeline_example.yaml) and the
equivalent [examples/bao_pipeline_parfile.ini](examples/bao_pipeline_parfile.ini)
as annotated templates.

## Working precision

Catalogs and mesh arrays are held at a configurable floating-point precision.
The default is **float32**, which roughly halves the memory footprint of the
(often multi-million-row) random catalog versus float64. `BAOReconstructor`
downcasts float64 inputs to the working precision automatically; pass
`dtype=np.float64` (or set `reconstruction.dtype: float64` in the pipeline
config) to opt into double precision end-to-end.

## Multithreading

The CPU path is parallel throughout, and each backend (numba kernels, BLAS,
FFT) has its own thread pool set by an environment variable:

| Variable | Controls |
|---|---|
| `NUMBA_NUM_THREADS` | numba JIT kernels (MAS, interpolation, divergence, multigrid) |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | BLAS / OpenMP library threads |
| `BAORECON_FFT_THREADS` | FFTW threads (only when `BAORECON_FFT=pyfftw`) |

All of them are read **once, at import time**: set them in the shell or at the
very top of your script, before importing NumPy or baorecon. Unset, every
backend uses all cores. See [docs/threading.md](docs/threading.md) for the
details and the three safe ways to set them.

## Installation

Install from PyPI:

```bash
pip install baorecon
```

Or from a local checkout, with optional extras:

```bash
pip install .                            # runtime only
pip install ".[test]"                    # + test suite
pip install ".[notebook]"                # + notebook/example dependencies
pip install ".[gpu]"                     # + CUDA GPU backend (see below)
pip install ".[docs]"                    # + Sphinx docs build
pip install -e ".[test,notebook,docs]"   # editable dev install, combined extras
```

### GPU support (optional)

The density assignment, FFT solver and field interpolation can run on a CUDA
GPU via [CuPy](https://cupy.dev/): pass `device="gpu"` to `BAOReconstructor`
or set `device: "gpu"` in the pipeline config. The multigrid solver always runs
on CPU. The `gpu` extra installs CuPy for CUDA 12.x; for CUDA 11.x install
`cupy-cuda11x` afterwards instead. If CuPy is not installed or no GPU is
detected, the CPU path is used and GPU-only tests are skipped.

For the CUDA environment variables CuPy needs, and how to fix a
`cannot open source file "cuda_fp16.h"` compile error, see
[docs/gpu_environment.md](docs/gpu_environment.md).

### Faster FITS reads (optional)

Installing [`fitsio`](https://github.com/esheldon/fitsio) enables true
column-subset reads for FITS catalogs, so only the configured columns are
pulled off disk. Without it, FITS reads fall back to Astropy and prune columns
in memory. Parquet reads always push column selection down to the reader.

### Low-memory CPU FFT backend (optional)

The FFT solver has an opt-in in-place CPU backend built on
[`pyfftw`](https://pyfftw.readthedocs.io) that cuts the CPU peak memory by
roughly half. Enable it with `BAORECON_FFT=pyfftw` in the environment; without
`pyfftw` installed the run falls back to scipy. See
[docs/pyfftw_backend.md](docs/pyfftw_backend.md) for thread control, FFTW
planning/wisdom, and measured memory savings.

## Documentation map

Package READMEs:

- [baorecon/reconstruction/README.md](baorecon/reconstruction/README.md): orchestrator (`BAOReconstructor`) and density preparation (`DensityManager`)
- [baorecon/pipeline/README.md](baorecon/pipeline/README.md): config-driven catalog pipeline and output flow
- [baorecon/mesh/README.md](baorecon/mesh/README.md): mesh geometry and the line-of-sight strategies (`mesh/los.py`)
- [baorecon/mas/README.md](baorecon/mas/README.md): mass assignment (`assign`) and read-out (`readout`), CPU/GPU kernels
- [baorecon/utils/README.md](baorecon/utils/README.md): formatting, logging, backend selection, reference frames, and utility helpers
- [benchmarks/README.md](benchmarks/README.md): profiling scripts comparing baorecon (CPU/GPU) against pyrecon
- [tests/README.md](tests/README.md): the pytest regression suite

Packages without a README:

- `baorecon/solvers/`: FFT (`fft/{cpu,gpu}.py`) and multigrid (`multigrid/`) displacement solvers behind the shared `PoissonSolver` interface
- `baorecon/field_ops/`: mesh field operations (divergence, smoothing, interpolation), CPU/GPU split
- `baorecon/io/`: catalog I/O with pluggable FITS/Parquet backends (`io/backends/`), YAML/INI config parsing, and output naming

Guides:

- [docs/threading.md](docs/threading.md): thread control for numba, BLAS and FFT
- [docs/pyfftw_backend.md](docs/pyfftw_backend.md): optional in-place, low-memory CPU FFT backend (`BAORECON_FFT=pyfftw`)
- [docs/gpu_environment.md](docs/gpu_environment.md): CUDA environment variables for CuPy
- [examples/bao_reconstructor_walkthrough.ipynb](examples/bao_reconstructor_walkthrough.ipynb): interactive walkthrough on a mock catalog

## License

This package is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
