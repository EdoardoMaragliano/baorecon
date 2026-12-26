"""Device-memory peak of the GPU pipeline, stage by stage.

``bench_bao_reconstructor.py`` records one number per run (the CuPy pool
high-water mark). This script says where that peak is reached and what is alive
there, without touching the library: a CuPy memory hook tracks the pool after
every allocation, and the ``cupy.fft`` transforms are wrapped to delimit the
stages of the iterative FFT solver and to measure each transform on its own.

Stages: density (paint + smoothing + delta), solve split into the initial
``rfftn``, each Burden iteration and the final displacement build, then the
read-out/shift. For every stage: memory in use on entry, peak inside, in use on
exit, and what was running when the peak was hit. For every FFT: what the call
adds on top of its input (output + plan work area + any hidden copy).

Memory is reported in GiB and in units of U, one real grid (nmesh^3 * 4 bytes;
the complex half-grid is ~1 U as well). Two runs: with an empty cuFFT plan cache
and with the plans of the first run still cached.

Run (one GPU)::

    CUDA_VISIBLE_DEVICES=0 python benchmarks/profile_gpu_memory.py --nmesh 512 1024 --out_dir out/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np

import bench_threads as bt

GIB = 1024.0 ** 3


class PoolTracker(cp.cuda.MemoryHook):
    """High-water marks of the default pool, with a label of what was running."""

    name = "PoolTracker"

    def __init__(self):
        self.pool = cp.get_default_memory_pool()
        self.context = "start"
        self.device_total = cp.cuda.Device().mem_info[1]
        self.reset()
        self.run_peak = 0
        self.run_reserved = 0
        self.run_device = 0

    def reset(self):
        self.peak = self.pool.used_bytes()
        self.peak_context = self.context
        self.call_peak = self.peak

    def malloc_postprocess(self, **kwargs):
        used = self.pool.used_bytes()
        if used > self.peak:
            self.peak, self.peak_context = used, self.context
        self.call_peak = max(self.call_peak, used)
        self.run_peak = max(self.run_peak, used)
        self.run_reserved = max(self.run_reserved, self.pool.total_bytes())

    def sample_device(self):
        """Memory in use on the device as the driver sees it (pool + everything else)."""
        free, total = cp.cuda.Device().mem_info
        self.run_device = max(self.run_device, total - free)
        return total - free


class Profile:
    def __init__(self, tracker: PoolTracker, n_iterations: int):
        self.t = tracker
        self.stages = []
        self.ffts = []
        self.fft_index = 0
        self.n_iterations = n_iterations
        self.in_solve = False
        self._open = None

    # -- stages ------------------------------------------------------------
    def begin(self, name):
        self.end()
        self.t.context = name
        self.t.reset()
        self._open = {"stage": name, "used_in": self.t.pool.used_bytes()}

    def end(self):
        if self._open is None:
            return
        self._open.update(peak=self.t.peak, peak_at=self.t.peak_context,
                          used_out=self.t.pool.used_bytes(), device=self.t.sample_device())
        self.stages.append(self._open)
        self._open = None

    # -- FFT wrappers ------------------------------------------------------
    def wrap(self, func, kind):
        def wrapper(a, *args, **kwargs):
            self.fft_index += 1
            index = self.fft_index
            stage = self._open["stage"] if self._open else "?"
            previous = self.t.context
            self.t.context = f"{kind} #{index} ({stage})"
            used_in = self.t.pool.used_bytes()
            self.t.call_peak = used_in
            out = func(a, *args, **kwargs)
            self.ffts.append({"index": index, "kind": kind, "stage": stage, "used_in": used_in,
                              "peak": self.t.call_peak, "used_out": self.t.pool.used_bytes(),
                              "in_bytes": int(a.nbytes), "out_bytes": int(out.nbytes)})
            self.t.context = f"after {kind} #{index} ({stage})"
            if self.in_solve:
                self._solve_boundary(index - self.solve_first + 1)
            return out
        return wrapper

    def _solve_boundary(self, k):
        """Close a solver stage at the exit of its last transform (radial LOS: 8 per iteration)."""
        per_iter = 8
        if k == 1:
            self.begin("solve: iteration 1" if self.n_iterations else "solve: final displacement")
        elif (k - 1) % per_iter == 0 and (k - 1) // per_iter <= self.n_iterations:
            done = (k - 1) // per_iter
            self.begin(f"solve: iteration {done + 1}" if done < self.n_iterations
                       else "solve: final displacement")


def make_reconstructor(n, nmesh):
    from baorecon.reconstruction.bao_reconstructor import BAOReconstructor

    data_xyz, random_xyz = bt._make_mock_xyz(n)
    weights_d = np.ones(len(data_xyz), dtype=np.float32)
    weights_r = np.ones(len(random_xyz), dtype=np.float32)
    lo = np.minimum(data_xyz.min(axis=0), random_xyz.min(axis=0))
    hi = np.maximum(data_xyz.max(axis=0), random_xyz.max(axis=0))
    boxsize = float((hi - lo).max()) * (1.0 + bt.PADDING)
    return lambda: BAOReconstructor(
        data_pos=data_xyz, random_pos=random_xyz, data_weights=weights_d, random_weights=weights_r,
        RSDspace="RedshiftSpace", nmesh=nmesh, boxsize=boxsize, boxcentre=(lo + hi) / 2.0,
        padding=0.0, los=None, R_sm=bt.R_SMOOTH, pbc=False, rectype="rec-sym",
        f=bt.F_GROWTH, bias=bt.BIAS, MAS="CIC", dtype=np.float32,
        solver_type="ifft", device="gpu")


def one_run(fresh, tracker, n_iterations=3):
    pool = tracker.pool
    pool.free_all_blocks()
    tracker.run_peak = tracker.run_reserved = pool.used_bytes()
    tracker.run_device = 0
    prof = Profile(tracker, n_iterations)
    originals = (cp.fft.rfftn, cp.fft.irfftn)
    cp.fft.rfftn = prof.wrap(originals[0], "rfftn")
    cp.fft.irfftn = prof.wrap(originals[1], "irfftn")
    baseline = pool.used_bytes()
    try:
        recon = fresh()
        prof.begin("density")
        recon.delta_on_mesh
        prof.begin("solve: initial rfftn")
        prof.in_solve, prof.solve_first = True, prof.fft_index + 1
        recon.solver.displacement
        prof.in_solve = False
        prof.begin("shift (read-out)")
        recon.run_reconstruction()
        prof.end()
    finally:
        cp.fft.rfftn, cp.fft.irfftn = originals
    held = pool.used_bytes()
    del recon
    pool.free_all_blocks()
    cache = cp.fft.config.get_plan_cache()
    return {"baseline": baseline, "stages": prof.stages, "ffts": prof.ffts,
            "run_peak": tracker.run_peak, "run_reserved": tracker.run_reserved,
            "run_device": tracker.run_device, "held_at_end": held,
            "residual_after_free": pool.used_bytes(),
            "plan_cache": {"plans": cache.get_curr_size(), "bytes": cache.get_curr_memsize()}}


def report(result, nmesh, label):
    unit = nmesh ** 3 * 4
    g = lambda b: f"{b / GIB:6.2f} GiB {b / unit:5.2f} U"
    lines = [f"\n=== nmesh={nmesh} | {label} | U = {unit / GIB:.2f} GiB ===",
             f"in use before the run (cached plans): {g(result['baseline'])}",
             f"{'stage':<28} {'in use on entry':>20} {'peak':>20} {'on exit':>20}  peak reached at"]
    for s in result["stages"]:
        lines.append(f"{s['stage']:<28} {g(s['used_in']):>20} {g(s['peak']):>20} "
                     f"{g(s['used_out']):>20}  {s['peak_at']}")
    lines.append(f"run peak, pool in use : {g(result['run_peak'])}")
    lines.append(f"run peak, pool reserved: {g(result['run_reserved'])}   (what the benchmark reports)")
    lines.append(f"device in use, sampled at stage ends: {g(result['run_device'])}")
    lines.append(f"left after the run (pool freed): {g(result['residual_after_free'])} | plan cache: "
                 f"{result['plan_cache']['plans']} plans, {g(result['plan_cache']['bytes'])}")
    lines.append("FFT calls: extra memory at the peak of the call, on top of what was in use on entry")
    lines.append(f"  {'#':>3} {'kind':<7} {'stage':<28} {'extra at peak':>14} {'kept on exit':>13}")
    for f in result["ffts"]:
        lines.append(f"  {f['index']:>3} {f['kind']:<7} {f['stage']:<28} "
                     f"{(f['peak'] - f['used_in']) / unit:>12.2f} U {(f['used_out'] - f['used_in']) / unit:>11.2f} U")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nmesh", type=int, nargs="+", default=[512])
    parser.add_argument("--n_particles", type=int, default=bt.N_PARTICLES)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    device = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(device.id)["name"].decode()
    print(f"GPU {device.id}: {name}, {device.mem_info[1] / GIB:.1f} GiB | cupy {cp.__version__}")
    out = {"gpu": name, "cupy": cp.__version__, "n_particles": args.n_particles, "runs": []}
    tracker = PoolTracker()
    with tracker:
        for nmesh in args.nmesh:
            fresh = make_reconstructor(args.n_particles, nmesh)
            cp.fft.config.get_plan_cache().clear()
            for label in ("empty plan cache", "plans cached from the previous run"):
                result = one_run(fresh, tracker)
                print(report(result, nmesh, label), flush=True)
                out["runs"].append({"nmesh": nmesh, "label": label, **result})
            cp.fft.config.get_plan_cache().clear()
            cp.get_default_memory_pool().free_all_blocks()
    if args.out_dir:
        path = Path(args.out_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "gpu_memory_profile.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
