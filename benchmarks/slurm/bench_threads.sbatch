#!/bin/bash
# Thread-scaling benchmark (bench_threads.py) on one whole node of farm01-el9
# (2 x 24-core Xeon Gold 6418H, 96 logical CPUs), reserved with --exclusive.
#
# Three legs, each with its own bench_threads.csv:
#   nmesh512    all thread counts: the main curve, speedup relative to 1 thread
#   nmesh1024   from 8 threads up: checks the trend on the production mesh
#   nmesh256    all thread counts: the small-mesh regime (field ~ L3 cache size)
#
# The code is NOT run from the working tree but from a snapshot made at submission
# time, so commits or edits made while the job waits or runs cannot affect it.
#
# Submit (from a node where sbatch works, e.g. teogpu02), from the repo root:
#   export BENCH_OUT=$PWD/benchmarks/results_farm01_threads_$(date +%Y%m%d)
#   mkdir -p $BENCH_OUT/src && git archive HEAD | tar -x -C $BENCH_OUT/src
#   git rev-parse HEAD > $BENCH_OUT/src/GIT_REV
#   sbatch --export=ALL,BENCH_OUT benchmarks/slurm/bench_threads.sbatch
#
#SBATCH --job-name=bench_threads
#SBATCH --partition=long
#SBATCH --nodelist=farm01-el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=36:00:00
# teogpu02 sees the home as /auto_home/..., which does not exist on farm01-el9.
#SBATCH --chdir=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks
#SBATCH --output=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
#SBATCH --error=/mnt/project_mnt/home_fs/emaragliano/Work/Projects/Dottorato/baorecon/benchmarks/slurm/%x_%j.out
set -u

PY=/farmdisk1/emaragliano/miniconda3/envs/BAOFit/bin/python
: "${BENCH_OUT:?set BENCH_OUT to the results directory that holds the src snapshot}"
SRC=$BENCH_OUT/src
REPEATS=${BENCH_REPEATS:-3}
# One leg per line: "<nmesh> <thread counts...>".
PLAN=${BENCH_PLAN:-"512 1 2 4 8 16 24 48 96
1024 8 16 24 48 96
256 1 2 4 8 16 24 48 96"}

[ -f "$SRC/benchmarks/bench_threads.py" ] || { echo "no code snapshot in $SRC"; exit 1; }
mkdir -p "$BENCH_OUT/logs"
JOB=${SLURM_JOB_ID:-local}
exec > "$BENCH_OUT/logs/session_$JOB.log" 2>&1

echo "=== job $JOB on $(hostname) | $(date '+%F %T') | git $(cat "$SRC/GIT_REV") ==="
lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|NUMA node"
echo "CPUs usable by the job: $(nproc)"

# Load log: one line a minute, with other users' processes above 20% CPU, to spot
# contamination afterwards (--exclusive keeps slurm jobs out, not ssh logins).
LOADLOG=$BENCH_OUT/logs/load_$JOB.log
while true; do
    others=$(ps -eo user:20,pcpu --no-headers | awk -v me="$(id -un)" '$1!=me && $2>20 {c[$1]+=$2; n[$1]++} END {for (u in c) printf " %s:%d_procs:%.0f%%",u,n[u],c[u]}')
    echo "$(date '+%F %T') $(cut -d' ' -f1-3 /proc/loadavg) others:${others:- none}"
    sleep 60
done > "$LOADLOG" &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null' EXIT

status=0
cd "$SRC/benchmarks" || exit 1
while read -r nmesh threads; do
    [ -n "$nmesh" ] || continue
    echo "=== [$(date '+%F %T')] START nmesh=$nmesh threads=$threads ==="
    # shellcheck disable=SC2086
    "$PY" -u bench_threads.py --results_dir "$BENCH_OUT/nmesh$nmesh" --repeats "$REPEATS" \
        --nmesh "$nmesh" --threads $threads --pin both < /dev/null 2>&1 |
        while IFS= read -r line; do printf '[%(%F %T)T] %s\n' -1 "$line"; done
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || status=$rc
    echo "=== [$(date '+%F %T')] END nmesh=$nmesh (exit $rc) ==="
done <<< "$PLAN"
exit $status
