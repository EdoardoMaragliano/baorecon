#!/bin/bash
# Profile of the density step and of the CPU FFT solver (profile_fft_density.py)
# on farm01-el9, whole node, same code snapshot as the thread-scaling sweep.
#
# One process per (nmesh, threads): the split of each phase into FFTs, numba
# kernels and single-threaded numpy arithmetic, as text and JSON under
# $BENCH_OUT/profile/.
#
# Submit (from a node where sbatch works, e.g. teogpu02):
#   export BENCH_OUT=<repo>/benchmarks/results_farm01_threads_20261216
#   sbatch --export=ALL,BENCH_OUT benchmarks/slurm/profile_fft_density.sbatch
#
#SBATCH --job-name=profile_fft_density
#SBATCH --partition=long
#SBATCH --nodelist=farm01-el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=04:00:00
# teogpu02 sees the home as /auto_home/..., which does not exist on farm01-el9.
#SBATCH --chdir=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks
#SBATCH --output=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
#SBATCH --error=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
set -u

PY=/farmdisk1/emaragliano/miniconda3/envs/BAOFit/bin/python
: "${BENCH_OUT:?set BENCH_OUT to the results directory that holds the src snapshot}"
SRC=$BENCH_OUT/src
OUT=$BENCH_OUT/profile
REPEATS=${BENCH_REPEATS:-3}
# One leg per line: "<nmesh> <thread counts...>".
PLAN=${BENCH_PLAN:-"512 1 24 48
1024 1 24 48"}

[ -d "$SRC/baorecon" ] || { echo "no code snapshot in $SRC"; exit 1; }
mkdir -p "$OUT"
JOB=${SLURM_JOB_ID:-local}
# The profiler is not part of the snapshot: keep the copy that actually ran.
cp profile_fft_density.py "$OUT/profile_fft_density_$JOB.py"
exec > "$OUT/session_$JOB.log" 2>&1

echo "=== job $JOB on $(hostname) | $(date '+%F %T') | git $(cat "$SRC/GIT_REV") ==="
echo "CPUs usable by the job: $(nproc)"

LOADLOG=$OUT/load_$JOB.log
while true; do
    others=$(ps -eo user:20,pcpu --no-headers | awk -v me="$(id -un)" '$1!=me && $2>20 {c[$1]+=$2; n[$1]++} END {for (u in c) printf " %s:%d_procs:%.0f%%",u,n[u],c[u]}')
    echo "$(date '+%F %T') $(cut -d' ' -f1-3 /proc/loadavg) others:${others:- none}"
    sleep 60
done > "$LOADLOG" &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null' EXIT

status=0
export PYTHONPATH=$SRC:$SRC/benchmarks
while read -r nmesh threads; do
    [ -n "$nmesh" ] || continue
    for t in $threads; do
        echo "=== [$(date '+%F %T')] START nmesh=$nmesh threads=$t ==="
        NUMBA_NUM_THREADS=$t OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
        NUMEXPR_NUM_THREADS=$t BAORECON_FFT_THREADS=$t \
            "$PY" -u "$OUT/profile_fft_density_$JOB.py" --nmesh "$nmesh" --repeats "$REPEATS" \
            --out "$OUT/profile_nmesh${nmesh}_t${t}.json" < /dev/null 2>&1 | grep -v " - INFO - "
        rc=${PIPESTATUS[0]}
        [ "$rc" -eq 0 ] || status=$rc
        echo "=== [$(date '+%F %T')] END nmesh=$nmesh threads=$t (exit $rc) ==="
    done
done <<< "$PLAN"
exit $status
