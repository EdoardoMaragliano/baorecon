"""Bar charts comparing baorecon (IFFT / Multigrid) against pyrecon.

Two metrics, each in a CPU-only and a GPU-inclusive variant -- four PDFs:

    august_performance_cpu.pdf   august_performance_gpu.pdf
    august_memory_cpu.pdf        august_memory_gpu.pdf

Layout follows fig3_reconstructor_performance_comparison.pdf: bars grouped by
``nmesh``, one colour per *method*, a single legend. A method is a
(backend, solver) pair collapsed into one categorical series -- "IFFT (SciPy)",
"Multigrid (Jacobi)", "PyRecon (IFFT)" and so on -- so colour is the only
encoding and nothing needs a second legend.

The y axis is logarithmic everywhere: the GPU is one to two orders of magnitude
faster than the CPU backends, so on a linear scale its bar collapses onto the
axis.

Only the Jacobi smoother is plotted -- MCGS is slower than Jacobi at nearly
every mesh size (``--include-mcgs`` puts it back if you want to check).

Data sources. CPU and pyrecon bars come from ``--results-dir`` (default
``results_g2farm10_20260730``, a CPU-only node). The GPU bars come from
``--gpu-from`` (default ``results_teogpu02``), a dedicated --gpu_only run on an
A40: that is the only run reaching nmesh=1024, which the 32 GB V100S in the
earlier sweep could not fit. The two therefore come from different nodes -- the
figures do not say so themselves unless ``--footnote`` is passed, so the caption
has to. The multigrid bars (baorecon and the pyrecon multigrid baseline) come
from ``--multigrid-from`` (default ``results_20261103``, same CPU node, the
November re-run with the FMG defaults of the 0.x release); pass 'none' to keep
the multigrid rows of ``--results-dir``.

Memory note: ``memory_peak_mb`` is a host-RSS delta and is always 0.0 for GPU
rows, so the GPU-inclusive memory figure plots ``vram_peak_mb`` (the CuPy pool
high-water mark) for ``baorecon_gpu``. The figure footnote says so -- host RSS
and device VRAM are different quantities.

Run::

    python benchmarks/plot_august.py
    python benchmarks/plot_august.py --results-dir results --include-pyfftw
    python benchmarks/plot_august.py --gpu-from none
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent

# Same texlive the BOSS DR12 2pcf figures were rendered with, see
# local_tests/boss_dr12_migration/phase4_validation.ipynb.
TEXLIVE_BIN = "/farmdisk1/cosmology/Libraries/texlive/2024/bin/x86_64-linux"

plt.rcParams.update({
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.frameon": True,
    # No autolayout: it fights with the bbox_inches="tight" used at save time.
    "figure.autolayout": False,
})


def enable_latex() -> bool:
    """Render text through LaTeX, matching the BOSS DR12 2pcf figures.

    Returns False (and leaves matplotlib's own fonts in place) when the texlive
    install is not reachable, so the script still produces figures off-cluster.
    """
    if Path(TEXLIVE_BIN).is_dir() and TEXLIVE_BIN not in os.environ.get("PATH", ""):
        os.environ["PATH"] = TEXLIVE_BIN + os.pathsep + os.environ.get("PATH", "")
    missing = [t for t in ("latex", "dvipng") if shutil.which(t) is None]
    if missing:
        print(f"[warn] {', '.join(missing)} not found -- falling back to "
              "matplotlib's own fonts; pass --no-latex to silence this")
        return False

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif")
    plt.rc("font", serif="Computer Modern Roman")
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    plt.rcParams.update({
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "axes.labelsize": 14,
        "legend.fontsize": 13,
        "font.size": 13,
    })
    return True


def tex_escape(text: str) -> str:
    """Make a CSV-derived string safe to typeset.

    Only needed for the footnote, which carries CPU/GPU model names straight
    out of the result headers. Note ``|`` is not merely special but silently
    wrong in text mode: OT1 typesets it as an em dash.
    """
    if not plt.rcParams.get("text.usetex"):
        return text
    for char in ("\\", "&", "%", "$", "#", "_", "{", "}"):
        text = text.replace(char, "\\" + char)
    return text.replace("|", r"$\vert$")

# One method = one (backend, variant) pair = one colour = one legend entry.
# Order here is the order bars appear inside each nmesh group.
METHODS = [
    (("baorecon_gpu", "ifft_scipy"), "baorecon IFFT (GPU)", "#ff7f0e"),
    (("baorecon_gpu", "ifft_pyfftw"), "baorecon IFFT PyFFTW (GPU)", "#e377c2"),
    (("baorecon_cpu", "ifft_scipy"), "baorecon IFFT (CPU)", "#1f77b4"),
    (("baorecon_cpu", "ifft_pyfftw"), "baorecon IFFT PyFFTW (CPU)", "#8c564b"),
    (("baorecon_cpu", "multigrid_jacobi"), "baorecon Multigrid", "#d62728"),
    (("baorecon_cpu", "multigrid_mcgs"), "baorecon Multigrid (MCGS)", "#9467bd"),
    (("pyrecon", "ifft_scipy"), "pyrecon IFFT", "#2ca02c"),
    (("pyrecon", "multigrid_jacobi"), "pyrecon Multigrid", "#17becf"),
]
METHOD_ORDER = [key for key, _, _ in METHODS]
METHOD_LABEL = {key: label for key, label, _ in METHODS}
METHOD_COLOR = {key: color for key, _, color in METHODS}

# Explicit file -> variant map. A glob would also pick up
# bao_reconstructor_multigrid.csv (an older run on a different node, no smoother
# recorded) and double-count the multigrid curve, so inputs are listed by hand.
SOURCES = [
    # (filename, variant tag, opt-in flag or None)
    ("bao_reconstructor_ifft_scipy.csv", "ifft_scipy", None),
    ("bao_reconstructor_multigrid_jacobi.csv", "multigrid_jacobi", None),
    ("bao_reconstructor_ifft_pyfftw.csv", "ifft_pyfftw", "include_pyfftw"),
    ("bao_reconstructor_multigrid_mcgs.csv", "multigrid_mcgs", "include_mcgs"),
]

# CPU and pyrecon bars come from a dedicated CPU-only node (Xeon Gold 5416S,
# 2026-07-30). Preferred over the plain results/ folder, which accumulates runs
# from several nodes and dates -- the per-node folders exist precisely to stop
# that. Note it carries no pyfftw run, so --include-pyfftw is a no-op here.
CPU_RESULTS_DIR = "results_g2farm10_20260730"

# The GPU numbers come from a dedicated --gpu_only run on teogpu02 (A40, 48 GB):
# that run is the one reaching nmesh=1024, which the 32 GB V100S in the earlier
# sweep could not fit. CPU and GPU bars therefore come from different nodes by
# design, which the footnote states. Pass --gpu-from none to use the GPU rows in
# --results-dir instead (a CPU-only node has none).
GPU_RESULTS_DIR = "results_teogpu02"
GPU_RESULTS_FILE = "bao_reconstructor_ifft_scipy_gpu.csv"

# The multigrid rows come from the 2026-11-03 re-run on the same g2farm10 node
# (results_20261103): the July run predates the per-smoother FMG defaults, and
# the pyrecon multigrid baseline was re-measured in the same session.
MG_RESULTS_DIR = "results_20261103"
MG_RESULTS_FILE = "bao_reconstructor_multigrid_jacobi.csv"


def _read_header(path: Path) -> dict[str, str]:
    """Pull the ``# key: value`` provenance block off the top of a results CSV."""
    meta: dict[str, str] = {}
    with path.open() as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if ":" in line:
                key, _, value = line[1:].partition(":")
                meta[key.strip()] = value.strip()
    return meta


def _load(results_dir: Path, name: str) -> Optional[pd.DataFrame]:
    path = results_dir / name
    if not path.exists():
        print(f"[skip] {name} not found in {results_dir.name}")
        return None
    df = pd.read_csv(path, comment="#")
    if df.empty:
        print(f"[skip] {name} is empty")
        return None
    df.attrs["meta"] = _read_header(path)
    return df


def load_all(results_dir: Path, include_pyfftw: bool, include_mcgs: bool):
    """Concatenate the per-solver CSVs into one frame tagged with a variant column."""
    flags = {"include_pyfftw": include_pyfftw, "include_mcgs": include_mcgs}
    frames, meta = [], {}
    for name, variant, flag in SOURCES:
        if flag is not None and not flags[flag]:
            continue
        df = _load(results_dir, name)
        if df is None:
            continue
        df = df[df["step"] == "total"].copy()
        df["variant"] = variant
        meta = meta or df.attrs.get("meta", {})
        frames.append(df)
    if not frames:
        return None, {}
    return pd.concat(frames, ignore_index=True), meta


def overlay_gpu(df: pd.DataFrame, gpu_dir: Path) -> pd.DataFrame:
    """Replace the baorecon_gpu IFFT rows with a GPU-only run from another node.

    This is the default (see GPU_RESULTS_DIR): the dedicated GPU run is the only
    one that reaches nmesh=1024. It mixes hardware -- the CPU and pyrecon bars
    still come from --results-dir -- so the figure footnote records the source.
    """
    gpu = _load(gpu_dir, GPU_RESULTS_FILE)
    if gpu is None:
        print(f"[warn] no GPU-only CSV in {gpu_dir.name}, keeping original rows")
        return df
    gpu = gpu[(gpu["step"] == "total") & (gpu["backend"] == "baorecon_gpu")].copy()
    gpu["variant"] = "ifft_scipy"
    kept = df[~((df["backend"] == "baorecon_gpu") & (df["variant"] == "ifft_scipy"))]
    print(f"[ok] overlaid {len(gpu)} GPU rows from {gpu_dir.name}")
    return pd.concat([kept, gpu], ignore_index=True)


def overlay_multigrid(df: pd.DataFrame, mg_dir: Path) -> pd.DataFrame:
    """Replace the multigrid_jacobi rows (baorecon and pyrecon) with another run.

    Same node as --results-dir by default, only a later date (see
    MG_RESULTS_DIR), so the CPU footnote stays truthful.
    """
    mg = _load(mg_dir, MG_RESULTS_FILE)
    if mg is None:
        print(f"[warn] no multigrid CSV in {mg_dir.name}, keeping original rows")
        return df
    mg = mg[mg["step"] == "total"].copy()
    mg["variant"] = "multigrid_jacobi"
    kept = df[df["variant"] != "multigrid_jacobi"]
    print(f"[ok] overlaid {len(mg)} multigrid rows from {mg_dir.name}")
    return pd.concat([kept, mg], ignore_index=True)


def _memory_column(df: pd.DataFrame) -> pd.DataFrame:
    """Pick the meaningful memory column per backend.

    CPU backends report a host-RSS delta in memory_peak_mb. GPU rows leave that
    at 0.0 (the CuPy pool has given everything back by the time the step ends),
    so their footprint lives in vram_peak_mb instead.
    """
    df = df.copy()
    is_gpu = df["backend"] == "baorecon_gpu"
    df["memory_mb"] = df["memory_peak_mb"].where(~is_gpu, df["vram_peak_mb"])
    return df


def _draw(ax, df, value_col, err_col, methods, meshes):
    """Grouped bars: one x group per nmesh, one coloured bar per method.

    Bars are anchored to an explicit floor rather than to zero: on a log axis a
    zero-based rectangle reaches -inf, which makes the tight bounding box at
    save time blow up to thousands of inches.
    """
    n = len(methods)
    width = 0.8 / n
    lookup = df.set_index(["backend", "variant", "nmesh"])

    # Pass 1: collect, so the floor is known before anything is drawn.
    plan = []
    for i, key in enumerate(methods):
        offset = (i - (n - 1) / 2) * width
        points, missing = [], []
        for j, mesh in enumerate(meshes):
            pos = j + offset
            try:
                row = lookup.loc[(key[0], key[1], mesh)]
            except KeyError:
                missing.append(pos)
                continue
            points.append((pos, float(row[value_col]),
                           float(row[err_col]) if err_col else 0.0))
        plan.append((key, points, missing))

    values = [v for _, points, _ in plan for _, v, _ in points]
    floor = min(values) / 5.0
    ceiling = max(values) * 5.0

    ax.set_yscale("log")
    ax.set_ylim(floor, ceiling)

    # Pass 2: draw.
    for key, points, missing in plan:
        if points:
            xs = [p for p, _, _ in points]
            ys = [v - floor for _, v, _ in points]
            errs = [e for _, _, e in points]
            ax.bar(xs, ys, bottom=floor, width=width * 0.9,
                   color=METHOD_COLOR[key], edgecolor="black", linewidth=0.5,
                   zorder=3, yerr=errs if err_col else None,
                   error_kw={"ecolor": "black", "lw": 0.8, "capsize": 2, "zorder": 4})
        # Mark combinations that were never measured, so a gap in the group is
        # not read as a zero.
        for pos in missing:
            ax.text(pos, floor * 1.3, "n/a", rotation=90, ha="center",
                    va="bottom", fontsize=7, color="grey")

    ax.set_xticks(range(len(meshes)))
    ax.set_xticklabels([str(m) for m in meshes])
    ax.set_xlabel("Mesh Size (nmesh)")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def _footnote(fig, meta, *, with_gpu, extra):
    """Stamp the hardware provenance under the axes. Off unless --footnote.

    The figures mix nodes -- CPU bars from --results-dir, GPU bars from
    --gpu-from -- so when the caption does not already say where the numbers
    come from, this is what records it.
    """
    bits = []
    if meta.get("cpu"):
        bits.append(meta["cpu"])
    # With --gpu-from the base run's GPU is no longer the one on the chart, so
    # name the overlay source instead of both.
    if with_gpu and not extra and meta.get("gpu") and meta["gpu"] != "none":
        bits.append(meta["gpu"])
    if extra:
        bits.append(extra)
    if not bits:
        return
    fig.text(0.5, -0.02, tex_escape(" | ".join(bits)), ha="center", va="top",
             fontsize=8, color="#555555")


def make_figure(df, meta, *, metric, with_gpu, out_dir, extra="", footnote=False):
    df = df if with_gpu else df[df["backend"] != "baorecon_gpu"]
    if metric == "memory":
        df = _memory_column(df)
        value_col, err_col = "memory_mb", None
        ylabel = "Peak Memory [MB] (log)"
        title = "Peak Memory Usage Comparison"
    else:
        value_col, err_col = "time_mean", "time_std"
        ylabel = "Time [s] (log)"
        title = "Full Pipeline Performance Comparison"

    df = df.dropna(subset=[value_col])
    df = df[df[value_col] > 0]
    if df.empty:
        print(f"[skip] {metric} ({'gpu' if with_gpu else 'cpu'}): no usable data")
        return

    meshes = sorted(df["nmesh"].unique())
    present = set(zip(df["backend"], df["variant"]))
    methods = [k for k in METHOD_ORDER if k in present]
    unknown = present - set(METHOD_ORDER)
    for key in sorted(unknown):
        print(f"[warn] no method entry for {key}, not plotted")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    _draw(ax, df, value_col, err_col, methods, meshes)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    handles = [Patch(facecolor=METHOD_COLOR[k], edgecolor="black", linewidth=0.5,
                     label=METHOD_LABEL[k]) for k in methods]
    ax.legend(handles=handles, title="Method", loc="upper left")

    if footnote:
        _footnote(fig, meta, with_gpu=with_gpu, extra=extra)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"august_{metric}_{'gpu' if with_gpu else 'cpu'}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=CPU_RESULTS_DIR,
                   help="results folder supplying the CPU and pyrecon rows "
                        f"(default: {CPU_RESULTS_DIR}); absolute, or relative "
                        "to benchmarks/")
    p.add_argument("--out-dir", default="figures",
                   help="output folder (absolute, or relative to benchmarks/)")
    p.add_argument("--gpu-from", default=GPU_RESULTS_DIR,
                   help="results folder supplying the baorecon_gpu IFFT rows "
                        f"(default: {GPU_RESULTS_DIR}); pass 'none' to use the "
                        "GPU rows already in --results-dir")
    p.add_argument("--multigrid-from", default=MG_RESULTS_DIR,
                   help="results folder supplying the multigrid_jacobi rows "
                        f"(default: {MG_RESULTS_DIR}); pass 'none' to use the "
                        "multigrid rows already in --results-dir")
    p.add_argument("--include-pyfftw", action="store_true",
                   help="also plot the pyfftw IFFT run as a separate method")
    p.add_argument("--include-mcgs", action="store_true",
                   help="also plot the MCGS multigrid run (slower than Jacobi)")
    p.add_argument("--footnote", action="store_true",
                   help="stamp the CPU/GPU provenance under the axes; off by "
                        "default, so state it in the caption instead")
    p.add_argument("--no-latex", dest="latex", action="store_false",
                   help="skip LaTeX text rendering and use matplotlib's fonts")
    args = p.parse_args()

    if args.latex:
        enable_latex()

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else BENCH_DIR / path

    results_dir = resolve(args.results_dir)
    if not results_dir.is_dir():
        raise SystemExit(f"no such results dir: {results_dir}")

    df, meta = load_all(results_dir, args.include_pyfftw, args.include_mcgs)
    if df is None:
        raise SystemExit(f"no usable CSVs in {results_dir}")

    if args.multigrid_from and args.multigrid_from.lower() != "none":
        df = overlay_multigrid(df, resolve(args.multigrid_from))

    extra = ""
    if args.gpu_from and args.gpu_from.lower() != "none":
        gpu_dir = resolve(args.gpu_from)
        df = overlay_gpu(df, gpu_dir)
        gpu_meta = _read_header(gpu_dir / GPU_RESULTS_FILE)
        extra = f"GPU {gpu_meta.get('gpu', '?')}"

    out_dir = resolve(args.out_dir)
    for metric in ("performance", "memory"):
        for with_gpu in (False, True):
            make_figure(df, meta, metric=metric, with_gpu=with_gpu,
                        out_dir=out_dir, extra=extra if with_gpu else "",
                        footnote=args.footnote)


if __name__ == "__main__":
    main()
