"""Where the time goes in the density step and in the CPU FFT solver.

``bench_threads.py`` shows that both stop scaling early (serial fraction ~20-35%).
This script splits each of the two phases into exclusive ("self") times, to tell
the threaded parts from the single-threaded numpy arithmetic between them:

    density   paint (mass assignment) | FFTs | smoothing arithmetic |
              delta arithmetic (alpha, subtract, divide, masks) | other
    solve     FFTs | numba LOS kernels | divergence arithmetic | inv_k2 |
              solver loop arithmetic (numpy ufuncs on the whole mesh) | other

The split is done by wrapping the functions involved with a timer that keeps a
call stack, so time spent in a wrapped callee is not charged to its caller. The
wrappers add a few microseconds to calls that last tenths of a second.

The thread count is whatever the environment says (``NUMBA_NUM_THREADS``,
``OMP_NUM_THREADS``, ``BAORECON_FFT_THREADS``...): set them before starting, one
process per thread count -- numba fixes its pool size at import. Same mock and
parameters as ``bench_threads.py``.

Run::

    NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 BAORECON_FFT_THREADS=24 \\
        python benchmarks/profile_fft_density.py --nmesh 512 --out profile_512_t24.json
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import bench_threads as bt

THREAD_ENV = bt.THREAD_ENV


class SelfTimer:
    """Exclusive wall time per label, through wrappers that share one call stack."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self._stack = []  # [label, start, time spent in wrapped callees]

    def wrap(self, func, label):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            frame = [label, time.perf_counter(), 0.0]
            self._stack.append(frame)
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - frame[1]
                self._stack.pop()
                self.seconds[label] += elapsed - frame[2]
                self.calls[label] += 1
                if self._stack:
                    self._stack[-1][2] += elapsed
        return wrapper

    def patch(self, owner, name, label):
        setattr(owner, name, self.wrap(getattr(owner, name), label))

    def run(self, func, other_label="other"):
        """Time ``func``; return ({label: (seconds, calls)}, total seconds)."""
        self.seconds.clear()
        self.calls.clear()
        self.wrap(func, other_label)()
        out = {label: (self.seconds[label], self.calls[label]) for label in self.seconds}
        return out, sum(self.seconds.values())


FFT = "FFTs (scipy.fft, threaded)"
PAINT = "paint (mass assignment)"
SMOOTH = "smoothing arithmetic (numpy)"
DELTA = "delta arithmetic (numpy)"
LOOP = "solver loop arithmetic (numpy)"
DIVERGENCE = "divergence arithmetic (numpy)"
INV_K2 = "inv_k2 build (numpy)"
LOS = "LOS projection kernels (numba)"
OTHER = "other (setup, inputs)"


def instrument(timer: SelfTimer) -> None:
    import scipy.fft as sfft

    import baorecon.reconstruction.density as density
    import baorecon.solvers.fft.cpu as fft_cpu

    for name in ("rfftn", "irfftn"):
        timer.patch(sfft, name, FFT)
    timer.patch(density, "assign", PAINT)
    timer.patch(density, "smoothed_field", SMOOTH)
    manager = next(obj for obj in vars(density).values()
                   if isinstance(obj, type) and "compute_delta" in vars(obj))
    timer.patch(manager, "compute_delta", DELTA)
    timer.patch(fft_cpu, "build_inv_k2", INV_K2)
    timer.patch(fft_cpu, "divergence_from_components", DIVERGENCE)
    timer.patch(fft_cpu, "project_grad_onto_los", LOS)
    timer.patch(fft_cpu, "reconstruct_parallel_vector", LOS)
    timer.patch(fft_cpu.FFTSolverCPU, "_compute_displacement_iterative_potential", LOOP)


def make_reconstructor(n: int, nmesh: int):
    from baorecon.reconstruction.bao_reconstructor import BAOReconstructor

    data_xyz, random_xyz = bt._make_mock_xyz(n)
    weights_d = np.ones(len(data_xyz), dtype=np.float32)
    weights_r = np.ones(len(random_xyz), dtype=np.float32)
    lo = np.minimum(data_xyz.min(axis=0), random_xyz.min(axis=0))
    hi = np.maximum(data_xyz.max(axis=0), random_xyz.max(axis=0))
    boxsize = float((hi - lo).max()) * (1.0 + bt.PADDING)

    def fresh():
        return BAOReconstructor(
            data_pos=data_xyz, random_pos=random_xyz,
            data_weights=weights_d, random_weights=weights_r,
            RSDspace="RedshiftSpace", nmesh=nmesh, boxsize=boxsize, boxcentre=(lo + hi) / 2.0,
            padding=0.0, los=None, R_sm=bt.R_SMOOTH, pbc=False, rectype="rec-sym",
            f=bt.F_GROWTH, bias=bt.BIAS, MAS="CIC", dtype=np.float32,
            solver_type="ifft", device="cpu", mas_parallel=False,
        )
    return fresh


def profile(n: int, nmesh: int, repeats: int):
    timer = SelfTimer()
    instrument(timer)
    fresh = make_reconstructor(n, nmesh)

    def one():
        recon = fresh()
        density, t_density = timer.run(lambda: recon.delta_on_mesh, OTHER)
        solve, t_solve = timer.run(lambda: recon.solver.displacement, OTHER)
        return {"density": density, "solve": solve}, {"density": t_density, "solve": t_solve}

    one()  # warmup: numba JIT, FFT plans
    samples = [one() for _ in range(repeats)]
    result = {}
    for phase in ("density", "solve"):
        totals = [s[1][phase] for s in samples]
        labels = sorted({lab for s in samples for lab in s[0][phase]})
        parts = {}
        for label in labels:
            secs = [s[0][phase].get(label, (0.0, 0))[0] for s in samples]
            parts[label] = {"seconds": float(np.mean(secs)), "std": float(np.std(secs)),
                            "calls": samples[0][0][phase].get(label, (0.0, 0))[1]}
        result[phase] = {"total": float(np.mean(totals)), "total_std": float(np.std(totals)),
                         "parts": parts}
    return result


def report(result, header: str) -> str:
    lines = [header]
    for phase, data in result.items():
        lines.append(f"\n{phase}: {data['total']:.3f} s (+- {data['total_std']:.3f})")
        lines.append(f"  {'part':<36} {'calls':>5} {'self [s]':>10} {'share':>7}")
        for label, part in sorted(data["parts"].items(), key=lambda kv: -kv[1]["seconds"]):
            lines.append(f"  {label:<36} {part['calls']:>5} {part['seconds']:>10.3f} "
                         f"{100 * part['seconds'] / data['total']:>6.1f}%")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nmesh", type=int, default=512)
    parser.add_argument("--n_particles", type=int, default=bt.N_PARTICLES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=None, help="JSON file for the result")
    args = parser.parse_args()

    env = {var: os.environ.get(var, "unset") for var in THREAD_ENV}
    result = profile(args.n_particles, args.nmesh, args.repeats)
    header = (f"nmesh={args.nmesh} N={args.n_particles:.0e} repeats={args.repeats} | "
              + " ".join(f"{k}={v}" for k, v in env.items()))
    print(report(result, header), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"nmesh": args.nmesh, "n_particles": args.n_particles,
                                   "repeats": args.repeats, "env": env,
                                   "affinity_cpus": len(os.sched_getaffinity(0)),
                                   "phases": result}, indent=2))


if __name__ == "__main__":
    main()
