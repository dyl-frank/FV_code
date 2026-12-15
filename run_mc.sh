#!/bin/bash
# Monte Carlo tsunami runs, as many samples as fit in the wall-time limit.
#
# Each spatial ORDER (1 or 2) and grid resolution RES (arc-minutes) has its own results folder,
#   extension/monte_carlo/MC-RESULTS.ORDER.<ORDER>.RES.<RES>/mc_samples.bin
# and its own figures, extension/monte_carlo/figures/MC-RESULTS.ORDER.<ORDER>.RES.<RES>/.
# Submit from the repository root. Any number of jobs of one ORDER and RES can run at once or one
# after another: they append to the same file. Every node, job, run and worker draws from its own
# seed stream (base SEED + job id + array task id + random session + worker + sample number, all
# stored with each sample), so no sample is drawn twice.
#   qsub -t 1-8 -N mc_o1_r3 -v ORDER=1,RES=3 run_mc.sh    # 8 nodes in parallel (array job), 48 h each
#   qsub -t 1-8 -N mc_o2_r3 -v ORDER=2,RES=3 run_mc.sh    # second order, same grid, its own folder
#   qsub -N mc_o2_r3 -v ORDER=2,RES=3 run_mc.sh           # one more node later: adds to the same file
#   (all jobs of one folder need the same SEED and HOURS; a job name per run keeps -hold_jid apart)
# Analysis of one run, once its jobs have finished (one slot is enough):
#   qsub -hold_jid mc_o2_r3 -pe smp 1 -l h_rt=2:00:00 -v ANALYZE_ONLY=1,ORDER=2,RES=3 run_mc.sh
#
# Each job runs samples until shortly before its time limit (or N samples if N > 0).
# Read the file with mc_store.read(), or mc_common.load_results() as the analysis scripts do.
#$ -S /bin/bash
#$ -N mc_tsunami
#$ -cwd
#$ -V
#$ -j y
#$ -q long
#$ -pe smp 24
#$ -l h_rt=48:00:00

START=$(date +%s)
WALLTIME=${WALLTIME:-172800}     # seconds; keep equal to h_rt above (or to -l h_rt given to qsub)
MARGIN=${MARGIN:-600}            # stop starting new samples this long before the limit

N=${N:-10000}; SEED=${SEED:-0}; HOURS=${HOURS:-2}; RES=${RES:-3}
ORDER=${ORDER:-1}                              # spatial order: 1 = first order, 2 = MUSCL (minmod)
SLOTS=${NSLOTS:-24}
THREADS=${THREADS:-1}                          # numba threads per sample; 1 = one independent sample per core,
WORKERS=${WORKERS:-$(( SLOTS / THREADS ))}     # the highest throughput for this small grid
PYTHON=${PYTHON:-$HOME/venvs/cfd/bin/python}   # python of your virtualenv
OUT=${OUT:-$PWD/extension/monte_carlo/MC-RESULTS.ORDER.$ORDER.RES.$RES}

# the venv python needs libpython3.12 of the cluster's python/3.12.15 module (batch shells do not load it)
export LD_LIBRARY_PATH=/software/p/python/3.12.15/gcc/11.5.0/lib:$LD_LIBRARY_PATH
export MPLBACKEND=Agg PYTHONUNBUFFERED=1      # unbuffered: progress shows up in the log right away
# one thread pool per worker only: no BLAS/OpenMP oversubscription across the WORKERS processes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=$THREADS
# compiled-kernel cache on the node's own disk: jobs on many nodes rewriting one cache on the shared
# home directory at the same time gave "Stale file handle" errors
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/numba_cache_$USER}

cd extension/monte_carlo || exit 1

if [ "${ANALYZE_ONLY:-0}" = 1 ]; then
    $PYTHON mc_analyze.py --results "$OUT"
    $PYTHON mc_convergence.py --results "$OUT"
    exit
fi

echo "$(date '+%F %T')  job ${JOB_ID:-?}.${SGE_TASK_ID:-?} on $(hostname): $WORKERS workers x $THREADS thread(s), ORDER=$ORDER RES=$RES HOURS=$HOURS SEED=$SEED -> $OUT"
$PYTHON mc_tsunami.py -n "$N" --seed "$SEED" --hours "$HOURS" --res "$RES" --order "$ORDER" --workers "$WORKERS" --out "$OUT" \
        --stop-at $(( START + WALLTIME - MARGIN )) --progress-every "${PROGRESS_EVERY:-600}" --summary-every "${SUMMARY_EVERY:-900}"
echo "$(date '+%F %T')  finished"
