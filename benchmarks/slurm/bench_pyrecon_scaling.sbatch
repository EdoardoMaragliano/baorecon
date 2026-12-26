#!/bin/bash
# pyrecon scaling (bench_pyrecon_scaling.py) on farm01-el9, whole node: the
# reference curves for the baorecon thread sweep of results_farm01_threads_*.
#
#   multigrid   OpenMP threads (OMP_NUM_THREADS), default placement and with
#               OMP_PROC_BIND=close on physical cores
#   ifft        MPI ranks (mpiexec -n N, one thread each), unbound and bound
#
# Submit (from a node where sbatch works, e.g. teogpu02):
#   export BENCH_OUT=<repo>/benchmarks/results_farm01_threads_20261216
#   sbatch --export=ALL,BENCH_OUT benchmarks/slurm/bench_pyrecon_scaling.sbatch
#
#SBATCH --job-name=bench_pyrecon_scaling
#SBATCH --partition=long
#SBATCH --nodelist=farm01-el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=30:00:00
# teogpu02 sees the home as /auto_home/..., which does not exist on farm01-el9.
#SBATCH --chdir=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks
#SBATCH --output=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
#SBATCH --error=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
set -u

BIN=/farmdisk1/emaragliano/miniconda3/envs/BAOFit/bin
: "${BENCH_OUT:?set BENCH_OUT to the results directory that holds the src snapshot}"
SRC=$BENCH_OUT/src
OUT=$BENCH_OUT/pyrecon_scaling
REPEATS=${BENCH_REPEATS:-3}
CORES=${BENCH_CORES:-48}          # physical cores: above it, bind to hardware threads
# One leg per line: "<nmesh> <core counts...>".
PLAN=${BENCH_PLAN:-"512 1 2 4 8 16 24 48 96
1024 8 16 24 48 96
256 1 2 4 8 16 24 48 96"}

[ -f "$SRC/benchmarks/bench_threads.py" ] || { echo "no code snapshot in $SRC"; exit 1; }
mkdir -p "$OUT"
JOB=${SLURM_JOB_ID:-local}
# The script is not part of the snapshot: keep the copy that actually ran.
SCRIPT=$OUT/bench_pyrecon_scaling_$JOB.py
cp bench_pyrecon_scaling.py "$SCRIPT"
CSV=$OUT/pyrecon_scaling_$JOB.csv
exec > "$OUT/session_$JOB.log" 2>&1

echo "=== job $JOB on $(hostname) | $(date '+%F %T') | git $(cat "$SRC/GIT_REV") ==="
echo "CPUs usable by the job: $(nproc)"
"$BIN/mpichversion" | head -2

LOADLOG=$OUT/load_$JOB.log
while true; do
    others=$(ps -eo user:20,pcpu --no-headers | awk -v me="$(id -un)" '$1!=me && $2>20 {c[$1]+=$2; n[$1]++} END {for (u in c) printf " %s:%d_procs:%.0f%%",u,n[u],c[u]}')
    echo "$(date '+%F %T') $(cut -d' ' -f1-3 /proc/loadavg) others:${others:- none}"
    sleep 60
done > "$LOADLOG" &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null' EXIT

export PYTHONPATH=$SRC:$SRC/benchmarks
# Hydra must start the ranks itself: under slurm it would go through srun.
export HYDRA_BOOTSTRAP=fork HYDRA_RMK=user
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1

status=0
one() {  # one <label> <command...>
    local label=$1; shift
    echo "--- [$(date '+%F %T')] $label"
    timeout 4h "$@" < /dev/null 2>&1 | grep -v " - WARNING - \|FutureWarning"
    local rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || { status=$rc; echo "    FAILED (exit $rc): $label"; }
}

# Preflight: the riskiest piece (MPI ranks started inside a slurm job) on a tiny mesh,
# so that a broken launcher shows in the first minute and not hours in.
OMP_NUM_THREADS=1 one "preflight ifft mpi=4 bind=core nmesh=64" \
    "$BIN/mpiexec" -bind-to core -n 4 "$BIN/python" -u "$SCRIPT" --solver ifft --bind core \
    --nmesh 64 --repeats 1 --out "$OUT/preflight_$JOB.csv"
[ "$status" -eq 0 ] || { echo "preflight failed: stopping"; exit "$status"; }

while read -r nmesh counts; do
    [ -n "$nmesh" ] || continue
    echo "=== [$(date '+%F %T')] START nmesh=$nmesh cores=$counts ==="
    for n in $counts; do
        args=(--nmesh "$nmesh" --repeats "$REPEATS" --out "$CSV")
        unit=core; places=cores
        [ "$n" -gt "$CORES" ] && { unit=hwthread; places=threads; }

        # Multigrid: OpenMP threads.
        OMP_NUM_THREADS=$n one "multigrid omp=$n bind=none" \
            "$BIN/python" -u "$SCRIPT" --solver multigrid --bind none "${args[@]}"
        if [ "$n" -gt 1 ]; then
            OMP_NUM_THREADS=$n OMP_PROC_BIND=close OMP_PLACES=$places one "multigrid omp=$n bind=close/$places" \
                "$BIN/python" -u "$SCRIPT" --solver multigrid --bind "close-$places" "${args[@]}"
        fi

        # Iterative FFT: MPI ranks, one thread each.
        OMP_NUM_THREADS=1 one "ifft mpi=$n bind=none" \
            "$BIN/mpiexec" -n "$n" "$BIN/python" -u "$SCRIPT" --solver ifft --bind none "${args[@]}"
        if [ "$n" -gt 1 ]; then
            OMP_NUM_THREADS=1 one "ifft mpi=$n bind=$unit" \
                "$BIN/mpiexec" -bind-to "$unit" -n "$n" "$BIN/python" -u "$SCRIPT" --solver ifft --bind "$unit" "${args[@]}"
        fi
    done
    echo "=== [$(date '+%F %T')] END nmesh=$nmesh ==="
done <<< "$PLAN"
echo "=== [$(date '+%F %T')] DONE (status $status) ==="
exit $status
