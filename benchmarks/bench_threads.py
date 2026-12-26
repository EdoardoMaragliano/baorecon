"""Thread-scaling benchmark of the CPU solvers, per phase, on one node.

For each mesh size and thread count the end-to-end reconstruction of
``bench_bao_reconstructor.py`` (same mock, same parameters) is split into its
phases and each is timed separately, so the plot of time versus threads shows
*where* the scaling stops:

* ``paint_data``   -- CIC paint of the data catalogue (numba; serial unless
                      ``--mas_parallel``),
* ``smooth_data``  -- Gaussian smoothing of that grid (two 3D FFTs, scipy.fft),
* ``density``      -- the whole density step (two paints, two smoothings, delta),
* ``solve``        -- the displacement solve: Burden iterations for ``ifft``
                      (scipy.fft), FMG cycles for ``multigrid_*`` (numba stencils),
* ``shift``        -- displacement read-out at data + randoms and the shift,
* ``total``        -- the sum of density + solve + shift (one full run).

Every configuration runs in its own subprocess (see ``bench_common.spawn_worker``)
with the thread variables of ``docs/threading.md`` set for that process only:
``NUMBA_NUM_THREADS`` (paint, interpolation, multigrid stencils),
``BAORECON_FFT_THREADS`` (scipy.fft workers of the iFFT solver and smoothing),
``OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS`` (BLAS, and pyrecon's OpenMP).

NUMA comparison (``--pin``): each configuration can be run unpinned (the kernel
spreads the threads over both sockets) and pinned to NUMA node 0 (``numactl
--cpunodebind=0 --membind=0`` when numactl is installed, otherwise ``taskset`` on
node 0's CPU list, which pins the threads but not the memory). The pinned variant
is only run for thread counts that fit on node 0.

``pyrecon`` is run as the reference at the thread counts given by
``--pyrecon_threads`` (its OpenMP threads follow ``OMP_NUM_THREADS``), timed in
the same three coarse phases: density, solve, shift.

Run::

    python benchmarks/bench_threads.py                       # full sweep
    python benchmarks/bench_threads.py --quick                # smoke test
    python benchmarks/bench_threads.py --nmesh 1024 --threads 8 16 32 --pin none

Output: ``<results_dir>/bench_threads.csv`` with the standard columns plus
``solver``, ``threads`` and ``pin``.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import bench_common as bc

# Same mock and reconstruction parameters as bench_bao_reconstructor.py. They are
# copied rather than imported: that module fixes the thread variables in
# os.environ at import time, which would override the per-worker setting here.
F_GROWTH = 0.8
BIAS = 2.0
R_SMOOTH = 15.0
PADDING = 0.02
SEED_DATA = 1
SEED_RANDOM = 2


def _make_mock_xyz(n):
    """Deterministic RA/DEC/z mock converted to Cartesian (data, randoms)."""
    from baorecon.utils.coordinates import create_cosmology, radec_z_to_xyz

    cosmo = create_cosmology()
    d_ra, d_dec, d_z = bc.gen_radec_z(n, seed=SEED_DATA)
    r_ra, r_dec, r_z = bc.gen_radec_z(n, seed=SEED_RANDOM)
    data_xyz, _ = radec_z_to_xyz(d_ra, d_dec, d_z, cosmo=cosmo)
    random_xyz, _ = radec_z_to_xyz(r_ra, r_dec, r_z, cosmo=cosmo)
    return data_xyz, random_xyz

THREAD_ENV = (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BAORECON_FFT_THREADS",
)
SOLVERS = ("ifft", "multigrid_jacobi", "multigrid_mcgs")
NMESH = [512, 1024]
THREADS = [1, 2, 4, 8, 16, 32, 64]
PYRECON_THREADS = [8, 16]
N_PARTICLES = int(1e6)
WORKER_TIMEOUT = 4 * 3600.0

CSV_COLUMNS = tuple(bc.CSV_COLUMNS) + ("solver", "threads", "pin")


# ---------------------------------------------------------------------------
# NUMA pinning
# ---------------------------------------------------------------------------
def node0_cpulist() -> Optional[str]:
    """CPU list of NUMA node 0 (e.g. ``0-15,32-47``), or None if unknown."""
    try:
        with open("/sys/devices/system/node/node0/cpulist", encoding="utf-8") as handle:
            return handle.read().strip() or None
    except OSError:
        return None


def _expand_cpulist(cpulist: str) -> List[int]:
    cpus: List[int] = []
    for part in cpulist.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def pin_prefix(pin: str) -> Optional[List[str]]:
    """Command prefix that pins a worker to NUMA node 0 (or None for no pinning)."""
    if pin == "none":
        return None
    if shutil.which("numactl"):
        return ["numactl", "--cpunodebind=0", "--membind=0"]
    cpulist = node0_cpulist()
    if cpulist is None:
        raise SystemExit("--pin node0 needs numactl or /sys/devices/system/node/node0/cpulist")
    return ["taskset", "-c", cpulist]


def pin_capacity() -> int:
    """How many threads fit on NUMA node 0 (logical CPUs)."""
    cpulist = node0_cpulist()
    return len(_expand_cpulist(cpulist)) if cpulist else 0


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------
def _timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def _stats(samples: Dict[str, List[float]]) -> Dict[str, bc.Measurement]:
    rss_mb = bc._ru_maxrss_kb() / 1024.0
    delta_mb = max(0.0, (bc._ru_maxrss_kb() - bc._memory_baseline_kb()) / 1024.0)
    out = {}
    for step, values in samples.items():
        out[step] = bc.Measurement(time_mean=float(np.mean(values)), time_std=float(np.std(values)),
                                   memory_peak_mb=delta_mb if step == "total" else 0.0,
                                   memory_total_mb=rss_mb if step == "total" else 0.0)
    return out


def _worker_baorecon(solver: str, n: int, nmesh: int, repeats: int, mas_parallel: bool):
    from baorecon.field_ops import smoothed_field
    from baorecon.mas import assign
    from baorecon.reconstruction.bao_reconstructor import BAOReconstructor

    solver_type, _, smoother = solver.partition("_")
    smoother = smoother or "jacobi"

    data_xyz, random_xyz = _make_mock_xyz(n)
    weights_d = np.ones(len(data_xyz), dtype=np.float32)
    weights_r = np.ones(len(random_xyz), dtype=np.float32)
    lo = np.minimum(data_xyz.min(axis=0), random_xyz.min(axis=0))
    hi = np.maximum(data_xyz.max(axis=0), random_xyz.max(axis=0))
    boxcentre = (lo + hi) / 2.0
    boxsize = float((hi - lo).max()) * (1.0 + PADDING)
    bc.reset_memory_baseline()

    def fresh():
        return BAOReconstructor(
            data_pos=data_xyz, random_pos=random_xyz,
            data_weights=weights_d, random_weights=weights_r,
            RSDspace="RedshiftSpace", nmesh=nmesh, boxsize=boxsize, boxcentre=boxcentre,
            padding=0.0, los=None, R_sm=R_SMOOTH, pbc=False, rectype="rec-sym",
            f=F_GROWTH, bias=BIAS, MAS="CIC", dtype=np.float32,
            solver_type=solver_type, device="cpu", mas_parallel=mas_parallel,
            solver_args={"smoother": smoother},
        )

    def phases(recon):
        """Run one reconstruction phase by phase, returning the per-phase seconds."""
        t: Dict[str, float] = {}
        # Density: both paints, both smoothings and the delta arithmetic (cached after).
        _, t["density"] = _timed(lambda: recon.delta_on_mesh)
        # The two ingredients of the density step, timed on the data catalogue alone.
        mesh = recon.mesh
        rho, t["paint_data"] = _timed(lambda: assign(
            data_xyz, weights_d, mesh, scheme="CIC", device="cpu", pbc=False,
            parallel=mas_parallel, survey_frame=True))
        _, t["smooth_data"] = _timed(lambda: smoothed_field(rho, mesh, R_SMOOTH))
        del rho
        # Solve: the displacement grid (ifft) or the potential (multigrid), cached after.
        if solver_type == "ifft":
            _, t["solve"] = _timed(lambda: recon.solver.displacement)
        else:
            _, t["solve"] = _timed(lambda: recon.solver.potential)
        # Everything is cached now: what is left is read-out + shift of data and randoms.
        _, t["shift"] = _timed(recon.run_reconstruction)
        t["total"] = t["density"] + t["solve"] + t["shift"]
        return t

    phases(fresh())  # warmup: numba JIT, FFT plans
    samples: Dict[str, List[float]] = {}
    for _ in range(repeats):
        for step, secs in phases(fresh()).items():
            samples.setdefault(step, []).append(secs)
    return [m.as_row("baorecon_cpu", n, nmesh, step) for step, m in _stats(samples).items()]


def _worker_pyrecon(solver: str, n: int, nmesh: int, repeats: int):
    from pyrecon import IterativeFFTReconstruction, MultiGridReconstruction

    solver_type = solver.partition("_")[0]
    data_xyz, random_xyz = _make_mock_xyz(n)
    weights_d = np.ones(len(data_xyz), dtype=np.float32)
    weights_r = np.ones(len(random_xyz), dtype=np.float32)
    lo, hi = random_xyz.min(axis=0), random_xyz.max(axis=0)
    boxcenter = (lo + hi) / 2.0
    boxsize = float((hi - lo).max()) * (1.0 + PADDING)
    bc.reset_memory_baseline()

    def phases():
        cls = IterativeFFTReconstruction if solver_type == "ifft" else MultiGridReconstruction
        recon = cls(f=F_GROWTH, bias=BIAS, los=None, nmesh=nmesh, boxsize=boxsize,
                    boxcenter=boxcenter, dtype="f4")
        t: Dict[str, float] = {}

        def density():
            recon.assign_data(data_xyz, weights_d)
            recon.assign_randoms(random_xyz, weights_r)
            recon.set_density_contrast(smoothing_radius=R_SMOOTH)

        def shift():
            return recon.read_shifted_positions(data_xyz), recon.read_shifted_positions(random_xyz)

        _, t["density"] = _timed(density)
        _, t["solve"] = _timed(recon.run)
        _, t["shift"] = _timed(shift)
        t["total"] = t["density"] + t["solve"] + t["shift"]
        return t

    phases()  # warmup (thread pool, plans)
    samples: Dict[str, List[float]] = {}
    for _ in range(repeats):
        for step, secs in phases().items():
            samples.setdefault(step, []).append(secs)
    return [m.as_row("pyrecon", n, nmesh, step) for step, m in _stats(samples).items()]


def worker(spec):
    backend = str(spec["backend"])
    solver = str(spec["solver"])
    n = int(spec["n_particles"])
    nmesh = int(spec["nmesh"])
    repeats = int(spec["repeats"])
    mas_parallel = bool(spec.get("mas_parallel", False))
    if backend == "pyrecon":
        rows = _worker_pyrecon(solver, n, nmesh, repeats)
    else:
        rows = _worker_baorecon(solver, n, nmesh, repeats, mas_parallel)
    # Record what the worker actually saw, not what the parent asked for.
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        affinity = os.cpu_count()
    for row in rows:
        row["solver"] = solver
        row["threads"] = int(spec["threads"])
        row["pin"] = str(spec["pin"])
        row["affinity_cpus"] = affinity
    return rows


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------
def save_csv(path: Path, rows: Sequence[Dict[str, object]], info: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(CSV_COLUMNS) + ["affinity_cpus"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        for line in bc._header_comment_lines(info):
            handle.write(line + "\n")
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    print(f"\nSaved {len(rows)} rows -> {path}")


def run(nmeshes, threads, solvers, pyrecon_threads, pins, repeats, n_particles, mas_parallel):
    info = bc.system_info()
    info["n_particles"] = str(n_particles)
    info["mas_parallel"] = str(mas_parallel)
    info["pin_tool"] = "numactl" if shutil.which("numactl") else "taskset"
    info["node0_cpus"] = node0_cpulist() or "unknown"
    capacity = pin_capacity()
    rows: List[Dict[str, object]] = []
    out_path = bc.RESULTS_DIR / "bench_threads.csv"

    print(f"Thread scaling | nmesh={nmeshes} threads={threads} solvers={solvers} "
          f"pins={pins} repeats={repeats} ({info['pin_tool']}, node0={info['node0_cpus']})\n")
    for nmesh in nmeshes:
        for nthreads in threads:
            for pin in pins:
                if pin == "node0" and nthreads > capacity:
                    continue
                prefix = pin_prefix(pin)
                env = {var: str(nthreads) for var in THREAD_ENV}
                configs = [("baorecon_cpu", s) for s in solvers]
                if nthreads in pyrecon_threads:
                    configs += [("pyrecon", s) for s in ("ifft", "multigrid")
                                if s in {x.partition("_")[0] for x in solvers}]
                for backend, solver in configs:
                    label = f"{backend} {solver} nmesh={nmesh} threads={nthreads} pin={pin}"
                    print(f"-> {label}", flush=True)
                    spec = {"backend": backend, "solver": solver, "n_particles": n_particles,
                            "nmesh": nmesh, "repeats": repeats, "threads": nthreads,
                            "pin": pin, "mas_parallel": mas_parallel}
                    rows.extend(bc.spawn_worker(__file__, spec, label=label,
                                                timeout=WORKER_TIMEOUT, prefix=prefix,
                                                extra_env=env))
                    save_csv(out_path, rows, info)  # checkpoint after every worker
    bc.print_table(rows, title="Thread scaling (per phase)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny smoke run")
    parser.add_argument("--nmesh", type=int, nargs="+", default=None)
    parser.add_argument("--threads", type=int, nargs="+", default=None)
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS))
    parser.add_argument("--pyrecon_threads", type=int, nargs="*", default=None,
                        help=f"thread counts at which pyrecon is run too (default {PYRECON_THREADS}; "
                             "give none to skip pyrecon)")
    parser.add_argument("--pin", choices=["none", "node0", "both"], default="both",
                        help="NUMA pinning: unpinned, node 0 only, or both variants (default)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n_particles", type=int, default=N_PARTICLES)
    parser.add_argument("--mas_parallel", action="store_true")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="absolute, or relative to benchmarks/ (overrides BAORECON_BENCH_RESULTS)")
    parser.add_argument(bc.WORKER_FLAG, type=str, help="internal use by bench_common")
    args = parser.parse_args()

    if bc.is_worker():
        bc.run_worker(worker)
        return

    if args.results_dir is not None:
        results_dir = Path(args.results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(__file__).resolve().parent / results_dir
        bc.RESULTS_DIR = results_dir

    pins = ["none", "node0"] if args.pin == "both" else [args.pin]
    pyrecon_threads = PYRECON_THREADS if args.pyrecon_threads is None else args.pyrecon_threads
    if args.quick:
        quick_threads = args.threads or [1, 2]
        run(args.nmesh or [64], quick_threads, args.solvers,
            quick_threads[-1:] if args.pyrecon_threads is None else pyrecon_threads,
            pins, repeats=1, n_particles=int(1e4), mas_parallel=args.mas_parallel)
    else:
        run(args.nmesh or NMESH, args.threads or THREADS, args.solvers, pyrecon_threads,
            pins, repeats=args.repeats, n_particles=args.n_particles,
            mas_parallel=args.mas_parallel)


if __name__ == "__main__":
    main()
