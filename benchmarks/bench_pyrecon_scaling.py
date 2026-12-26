"""pyrecon scaling: one configuration per process, appended to a CSV.

The counterpart of ``bench_threads.py`` for the reference code, which that
script only runs at 8 and 16 threads and never under MPI:

* ``multigrid`` is parallel through OpenMP: the thread count is
  ``OMP_NUM_THREADS`` of the process.
* ``ifft`` does its FFTs with pmesh/pfft, parallel through MPI only: the core
  count is the number of ranks, ``mpiexec -n N python bench_pyrecon_scaling.py``
  with ``OMP_NUM_THREADS=1``.

Same mock, parameters, phases (density, solve, shift, total) and CSV columns as
``bench_threads.py``, plus ``parallel`` (omp/mpi) and ``bind`` (free text set by
the launcher). ``threads`` is the core count: OpenMP threads times MPI ranks.
Under MPI the catalogues live on rank 0 and pyrecon scatters them
(``mpiroot=0``); times are taken on rank 0 between barriers, memory is the sum
of the ranks' peak RSS.

Run::

    OMP_NUM_THREADS=24 python bench_pyrecon_scaling.py --solver multigrid --nmesh 512 --out out.csv
    OMP_NUM_THREADS=1 mpiexec -n 24 python bench_pyrecon_scaling.py --solver ifft --nmesh 512 --out out.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import resource
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

import bench_threads as bt

COLUMNS = ["backend", "n_particles", "nmesh", "step", "time_mean", "time_std", "memory_peak_mb",
           "memory_total_mb", "vram_peak_mb", "solver", "threads", "pin", "affinity_cpus",
           "parallel", "bind", "mpi_ranks", "omp_threads"]


def rss_mb(comm) -> float:
    """Peak RSS summed over the ranks, in MiB."""
    return comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def run(solver: str, n: int, nmesh: int, repeats: int):
    from pyrecon import IterativeFFTReconstruction, MultiGridReconstruction

    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    data_xyz = random_xyz = weights_d = weights_r = None
    box = None
    if root:
        data_xyz, random_xyz = bt._make_mock_xyz(n)
        weights_d = np.ones(len(data_xyz), dtype=np.float32)
        weights_r = np.ones(len(random_xyz), dtype=np.float32)
        lo, hi = random_xyz.min(axis=0), random_xyz.max(axis=0)
        box = ((lo + hi) / 2.0, float((hi - lo).max()) * (1.0 + bt.PADDING))
    boxcenter, boxsize = comm.bcast(box, root=0)
    baseline_mb = rss_mb(comm)
    cls = IterativeFFTReconstruction if solver == "ifft" else MultiGridReconstruction

    def timed(func):
        comm.Barrier()
        start = time.perf_counter()
        out = func()
        comm.Barrier()
        return out, time.perf_counter() - start

    def phases():
        recon = cls(f=bt.F_GROWTH, bias=bt.BIAS, los=None, nmesh=nmesh, boxsize=boxsize,
                    boxcenter=boxcenter, dtype="f4", mpiroot=0, mpicomm=comm)
        t = {}

        def density():
            recon.assign_data(data_xyz, weights_d)
            recon.assign_randoms(random_xyz, weights_r)
            recon.set_density_contrast(smoothing_radius=bt.R_SMOOTH)

        def shift():
            return recon.read_shifted_positions(data_xyz), recon.read_shifted_positions(random_xyz)

        _, t["density"] = timed(density)
        _, t["solve"] = timed(recon.run)
        shifted, t["shift"] = timed(shift)
        t["total"] = t["density"] + t["solve"] + t["shift"]
        return t, shifted

    phases()  # warmup (thread pool, FFT plans)
    samples = {}
    shifted = None
    for _ in range(repeats):
        t, shifted = phases()
        for step, secs in t.items():
            samples.setdefault(step, []).append(secs)
    total_mb = rss_mb(comm)
    checksum = float(np.abs(np.asarray(shifted[0], dtype=np.float64)).sum()) if root else None
    return samples, total_mb - baseline_mb, total_mb, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--solver", choices=["ifft", "multigrid"], required=True)
    parser.add_argument("--nmesh", type=int, required=True)
    parser.add_argument("--n_particles", type=int, default=bt.N_PARTICLES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bind", default="none", help="label of the launcher's binding policy")
    parser.add_argument("--pin", default="none")
    parser.add_argument("--out", required=True, help="CSV file, appended to")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    ranks = comm.size
    omp = int(os.environ.get("OMP_NUM_THREADS", "0"))
    samples, peak_mb, total_mb, checksum = run(args.solver, args.n_particles, args.nmesh, args.repeats)
    affinity = comm.allreduce(len(os.sched_getaffinity(0)), op=MPI.MAX)
    if comm.rank != 0:
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for step, values in samples.items():
            is_total = step == "total"
            writer.writerow({
                "backend": "pyrecon", "n_particles": args.n_particles, "nmesh": args.nmesh,
                "step": step, "time_mean": float(np.mean(values)), "time_std": float(np.std(values)),
                "memory_peak_mb": peak_mb if is_total else 0.0,
                "memory_total_mb": total_mb if is_total else 0.0, "vram_peak_mb": 0.0,
                "solver": args.solver, "threads": ranks * max(omp, 1), "pin": args.pin,
                "affinity_cpus": affinity, "parallel": "mpi" if ranks > 1 else "omp",
                "bind": args.bind, "mpi_ranks": ranks, "omp_threads": omp,
            })
    line = "  ".join(f"{step}={np.mean(v):.3f}" for step, v in samples.items())
    print(f"pyrecon {args.solver} nmesh={args.nmesh} ranks={ranks} omp={omp} bind={args.bind} | "
          f"{line} s | peak {peak_mb:.0f} MB | checksum {checksum:.6e}", flush=True)


if __name__ == "__main__":
    main()
