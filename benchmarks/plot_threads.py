"""Thread-scaling figures from a ``bench_threads.py`` sweep.

Reads ``<results-dir>/nmesh*/bench_threads.csv`` and writes four figures
(PDF and PNG) to ``--out-dir``:

    threads_time      end-to-end wall time vs threads, one panel per mesh
    threads_speedup   speedup over the 1-thread run (meshes that have one)
    threads_phases    wall time of every pipeline phase vs threads, one mesh
    threads_pinning   time pinned to NUMA node 0 / time unpinned

Colour is the baorecon solver throughout (FFT, multigrid Jacobi, multigrid
MCGS); the pyrecon reference points are grey with hollow markers. The first
three figures use the unpinned runs unless ``--pin node0`` is given.

Run::

    python benchmarks/plot_threads.py
    python benchmarks/plot_threads.py --results-dir results_g2farm10_threads_20261207
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent

INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"

# (backend, solver) -> label, colour, marker. Colour follows the solver.
BAORECON = [
    (("baorecon_cpu", "ifft"), "baorecon FFT", "#257de0", "o"),
    (("baorecon_cpu", "multigrid_jacobi"), "baorecon multigrid (Jacobi)", "#f47230", "s"),
    (("baorecon_cpu", "multigrid_mcgs"), "baorecon multigrid (MCGS)", "#00b894", "^"),
]
PYRECON = [
    (("pyrecon", "ifft"), "pyrecon FFT", MUTED, "o"),
    (("pyrecon", "multigrid"), "pyrecon multigrid", MUTED, "^"),
]
PHASES = [
    ("paint_data", "Mass assignment"),
    ("smooth_data", "Smoothing"),
    ("density", "Density (total)"),
    ("solve", "Solve"),
    ("shift", "Shift"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


def load(results_dir: Path) -> tuple[pd.DataFrame, str]:
    files = sorted(results_dir.glob("nmesh*/bench_threads.csv"))
    if not files:
        files = sorted(results_dir.glob("bench_threads.csv"))
    if not files:
        raise SystemExit(f"no bench_threads.csv under {results_dir}")
    cpu = ""
    for line in files[0].read_text().splitlines():
        if line.startswith("# cpu:"):
            cpu = line.split(":", 1)[1].strip()
            break
    data = pd.concat(pd.read_csv(f, comment="#") for f in files)
    return data, cpu


def series(data, key, nmesh, step, pin):
    sel = data[(data.backend == key[0]) & (data.solver == key[1]) & (data.nmesh == nmesh)
               & (data.step == step) & (data.pin == pin)]
    return sel.sort_values("threads")


def thread_axis(ax, threads, cores=None, label=True):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(threads))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="x", labelsize=8)
    if label:
        ax.set_xlabel("Threads")
    if cores:
        ax.axvline(cores, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)


def plain_log_y(ax):
    low, high = ax.dataLim.intervaly
    if high / low < 2:
        # Nearly flat: a log axis would have no labelled tick, so show it from zero.
        ax.set_ylim(0, high * 1.15)
        return
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if str(f"{v:e}")[0] in "25" else ""))
    ax.tick_params(axis="y", which="minor", labelsize=8)


def legend_handles(with_pyrecon=True, extra=()):
    handles = [Line2D([], [], color=c, marker=m, label=lab, markeredgecolor="white",
                      markeredgewidth=0.8) for _, lab, c, m in BAORECON]
    if with_pyrecon:
        handles += [Line2D([], [], color=c, marker=m, ls="--", lw=1.2, label=lab,
                           markerfacecolor="white", markeredgewidth=1.4)
                    for _, lab, c, m in PYRECON]
    return handles + list(extra)


def finish(fig, handles, title, note, out_dir, name, ncol=None):
    height = fig.get_figheight()
    # Fixed bands in inches: title on top, legend and note underneath the axes.
    fig.tight_layout(rect=(0, 0.75 / height, 1, 1 - 0.4 / height), w_pad=1.5)
    fig.suptitle(title, x=0.01, y=1 - 0.05 / height, ha="left", va="top", fontsize=12,
                 fontweight="bold")
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.3 / height),
               ncol=ncol or len(handles), fontsize=9, handlelength=2.4, columnspacing=1.6)
    fig.text(0.01, 0.05 / height, note, fontsize=8, color=MUTED, va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf / .png")


def draw_baorecon(ax, data, nmesh, step, pin, transform=None):
    """Plot the three baorecon solvers; ``transform(frame) -> (y, yerr)``."""
    drawn = False
    for key, _, color, marker in BAORECON:
        s = series(data, key, nmesh, step, pin)
        if s.empty:
            continue
        y, err = transform(s) if transform else (s.time_mean, s.time_std)
        ax.errorbar(s.threads, y, yerr=err, color=color, marker=marker, markeredgecolor="white",
                    markeredgewidth=0.8, capsize=0, elinewidth=1, zorder=3)
        drawn = True
    return drawn


def fig_time(data, meshes, pin, cores, note, out_dir):
    fig, axes = plt.subplots(1, len(meshes), figsize=(4.1 * len(meshes), 3.9), squeeze=False)
    for ax, nmesh in zip(axes[0], meshes):
        draw_baorecon(ax, data, nmesh, "total", pin)
        for key, _, color, marker in PYRECON:
            s = series(data, key, nmesh, "total", pin)
            ax.errorbar(s.threads, s.time_mean, yerr=s.time_std, color=color, marker=marker,
                        ls="--", lw=1.2, markerfacecolor="white", markeredgewidth=1.4,
                        capsize=0, zorder=2)
        threads = sorted(data[(data.nmesh == nmesh)].threads.unique())
        thread_axis(ax, threads, cores)
        plain_log_y(ax)
        ax.set_title(f"{nmesh}$^3$ mesh", loc="left")
    axes[0, 0].set_ylabel("End-to-end wall time [s]")
    finish(fig, legend_handles(), "Wall time vs threads", note, out_dir, "threads_time")


def fig_speedup(data, meshes, pin, cores, note, out_dir):
    meshes = [n for n in meshes
              if not series(data, BAORECON[0][0], n, "total", pin).query("threads == 1").empty]
    if not meshes:
        print("no mesh has a 1-thread run: skipping threads_speedup")
        return
    steps = [("total", "end to end"), ("solve", "solve phase only")]
    fig, axes = plt.subplots(len(steps), len(meshes), figsize=(4.4 * len(meshes), 3.5 * len(steps)),
                             squeeze=False, sharex=True, sharey=True)

    def speedup(s):
        base = s[s.threads == 1].iloc[0]
        y = base.time_mean / s.time_mean
        return y, y * ((s.time_std / s.time_mean) ** 2 + (base.time_std / base.time_mean) ** 2) ** 0.5

    for i, (step, step_label) in enumerate(steps):
        for j, nmesh in enumerate(meshes):
            ax = axes[i, j]
            threads = sorted(data[(data.nmesh == nmesh) & (data.backend == "baorecon_cpu")
                                  & (data.pin == pin)].threads.unique())
            ideal = [t for t in threads if not cores or t <= cores]
            ax.plot(ideal, ideal, color=MUTED, lw=1, ls=":", zorder=1)
            draw_baorecon(ax, data, nmesh, step, pin, speedup)
            thread_axis(ax, threads, cores, label=i == len(steps) - 1)
            ax.set_yscale("log", base=2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_ylim(0.9, 34)
            ax.set_title(f"{nmesh}$^3$ mesh, {step_label}", loc="left")
        axes[i, 0].set_ylabel("Speedup over 1 thread")
    ideal_handle = Line2D([], [], color=MUTED, lw=1, ls=":", label="ideal")
    finish(fig, legend_handles(False, [ideal_handle]), "Speedup over the 1-thread run",
           note, out_dir, "threads_speedup")


def fig_phases(data, nmesh, pin, cores, note, out_dir):
    fig, axes = plt.subplots(1, len(PHASES), figsize=(3.3 * len(PHASES), 3.6), squeeze=False)
    threads = sorted(data[(data.nmesh == nmesh) & (data.backend == "baorecon_cpu")
                          & (data.pin == pin)].threads.unique())
    for ax, (step, label) in zip(axes[0], PHASES):
        draw_baorecon(ax, data, nmesh, step, pin)
        thread_axis(ax, threads, cores)
        plain_log_y(ax)
        ax.set_title(label, loc="left")
    axes[0, 0].set_ylabel("Wall time [s]")
    finish(fig, legend_handles(False), f"Wall time per phase vs threads, {nmesh}$^3$ mesh",
           note + "  ·  each panel has its own time axis", out_dir, f"threads_phases_{nmesh}")


def fig_pinning(data, meshes, node_cores, note, out_dir):
    fig, axes = plt.subplots(1, len(meshes), figsize=(4.1 * len(meshes), 3.6), squeeze=False,
                             sharey=True)
    for ax, nmesh in zip(axes[0], meshes):
        threads = set()
        for key, _, color, marker in BAORECON:
            a = series(data, key, nmesh, "total", "node0").set_index("threads")
            b = series(data, key, nmesh, "total", "none").set_index("threads")
            ratio = (a.time_mean / b.time_mean).dropna()
            ax.plot(ratio.index, ratio.values, color=color, marker=marker,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            threads |= set(ratio.index)
        ax.axhline(1, color=INK, lw=0.8, zorder=1)
        thread_axis(ax, sorted(threads), node_cores)
        ax.set_title(f"{nmesh}$^3$ mesh", loc="left")
    axes[0, 0].set_ylabel("Time pinned to node 0 / time unpinned")
    finish(fig, legend_handles(False), "Cost of pinning to one NUMA node (above 1 = pinning is slower)",
           note, out_dir, "threads_pinning")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", default="results_farm01_threads_20261216")
    parser.add_argument("--out-dir", default=None,
                        help="default: figures/<name of the results dir>")
    parser.add_argument("--pin", default="none", choices=("none", "node0"),
                        help="which runs the time, speedup and phase figures use")
    parser.add_argument("--phases-nmesh", type=int, nargs="*", default=None,
                        help="meshes for the per-phase figure (default: all)")
    parser.add_argument("--cores", type=int, default=48,
                        help="physical cores of the machine, drawn as a dashed line (0 = none)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = BENCH_DIR / results_dir
    out_dir = Path(args.out_dir) if args.out_dir else BENCH_DIR / "figures" / results_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    data, cpu = load(results_dir)
    meshes = sorted(data.nmesh.unique())
    n_part = data.n_particles.iloc[0]
    pin_note = "unpinned" if args.pin == "none" else "pinned to NUMA node 0"
    base = f"N = {n_part:.0e} tracers  ·  {cpu}".replace("e+0", "e")
    cores_note = f"  ·  dashed line: {args.cores} physical cores" if args.cores else ""
    note = f"{base}  ·  {pin_note}{cores_note}"

    fig_time(data, meshes, args.pin, args.cores, note, out_dir)
    fig_speedup(data, meshes, args.pin, args.cores, note, out_dir)
    for nmesh in args.phases_nmesh or meshes:
        fig_phases(data, nmesh, args.pin, args.cores, note, out_dir)
    half = args.cores // 2 if args.cores else None
    pin_fig_note = base + (f"  ·  dashed line: {half} physical cores of node 0" if half else "")
    fig_pinning(data, meshes, half, pin_fig_note, out_dir)


if __name__ == "__main__":
    main()
