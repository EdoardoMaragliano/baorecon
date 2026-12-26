#!/bin/bash
# mcgs-only leg of the CPU benchmark sweep (bench_cpu.sbatch), pinned to the node the
# other legs ran on so the three CSVs share the CPU model. Written 2026-12-06 to redo
# the mcgs run after the demeaning fix (d79a9ad) landed while the full sweep was running.
#
# Submit (from a node where sbatch works, e.g. teogpu02):
#   BENCH_OUT=results_20261206 BENCH_NODE=farm01-el9 sbatch --export=ALL,BENCH_OUT,BENCH_NODE \
#       --nodelist=$BENCH_NODE benchmarks/slurm/bench_mcgs.sbatch
#
#SBATCH --job-name=bench_mcgs
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
#SBATCH --error=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
set -u

PY=/farmdisk1/emaragliano/miniconda3/envs/BAOFit/bin/python
BENCH_DIR=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks
OUT=${BENCH_OUT:-results_$(date +%Y%m%d)}
LOGS="$BENCH_DIR/$OUT/logs"
REPEATS=5

cd "$BENCH_DIR" || exit 1
mkdir -p "$LOGS"
exec > "$LOGS/session_mcgs_${SLURM_JOB_ID}.log" 2>&1

echo "=== job $SLURM_JOB_ID on $(hostname) | $(date '+%F %T') ==="
lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core"
echo "git: $(git -C "$BENCH_DIR/.." rev-parse --short HEAD) ($(git -C "$BENCH_DIR/.." rev-parse --abbrev-ref HEAD))"

echo "=== [$(date '+%F %T')] START multigrid_mcgs ==="
"$PY" -u bench_bao_reconstructor.py --results_dir "$OUT" --repeats "$REPEATS" \
    --solver multigrid --smoother mcgs --skip_pyrecon 2>&1 | tee "$LOGS/multigrid_mcgs.log"
echo "=== [$(date '+%F %T')] END multigrid_mcgs (exit ${PIPESTATUS[0]}) ==="
