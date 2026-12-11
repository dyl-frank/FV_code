#!/bin/bash
# PCE training runs: the model at the N points of a fixed experimental design (Latin hypercube by
# default), the polynomial chaos counterpart of run_mc.sh. Each spatial ORDER (1 or 2) and grid
# resolution RES has its own folder, extension/pce/PCE-RESULTS.ORDER.<ORDER>.RES.<RES>/pce_samples.bin,
# and figures in extension/pce/figures/PCE-RESULTS.ORDER.<ORDER>.RES.<RES>/. Each design point is
# run exactly once, by whichever job gets it.
#
# Submit from the repository root:
#   qsub -t 1-4 -N pce_o1_r3 -v ORDER=1,RES=3 run_pce.sh   # 4 nodes share the design (5000 runs ~ 25 min at ORDER=1 RES=3)
#   qsub -t 1-4 -N pce_o2_r3 -v ORDER=2,RES=3 run_pce.sh   # second order (~1.6x the cost per run)
#   qsub -N pce_o1_r3 -v ORDER=1,RES=3 run_pce.sh          # more nodes any time: they take the points not yet run
#   qsub -v N=8000,RULE=sobol,OUT=... run_pce.sh            # other design (a new design needs a new OUT folder)
# Analysis (fit, statistics, Sobol, validation against MC-RESULTS.ORDER.<ORDER>.RES.<RES>), when all runs are done:
#   qsub -hold_jid pce_o1_r3 -pe smp 1 -l h_rt=4:00:00 -l mem_free=16G -v ANALYZE_ONLY=1,ORDER=1,RES=3 run_pce.sh
#
# Keep HOURS (and the boundary condition) equal to the Monte Carlo run to compare the two.
#$ -S /bin/bash
#$ -N mc_pce
#$ -cwd
#$ -V
#$ -j y
#$ -q long
#$ -pe smp 24
#$ -l h_rt=12:00:00

START=$(date +%s)
WALLTIME=${WALLTIME:-43200}      # seconds; keep equal to h_rt above (or to -l h_rt given to qsub)
MARGIN=${MARGIN:-600}            # stop starting new runs this long before the limit

N=${N:-10000}; RULE=${RULE:-lhs}; DESIGN_SEED=${DESIGN_SEED:-0}; HOURS=${HOURS:-2}; RES=${RES:-3}
ORDER=${ORDER:-1}                # spatial order: 1 = first order, 2 = MUSCL (minmod)
PMAX=${PMAX:-5}                  # highest PCE degree tried in the analysis (needs N >= 2 x terms: p=5 -> 4004)
SLOTS=${NSLOTS:-24}
THREADS=${THREADS:-1}
WORKERS=${WORKERS:-$(( SLOTS / THREADS ))}
PYTHON=${PYTHON:-$HOME/venvs/cfd/bin/python}   # python of your virtualenv
OUT=${OUT:-$PWD/extension/pce/PCE-RESULTS.ORDER.$ORDER.RES.$RES}
MC=${MC:-$PWD/extension/monte_carlo/MC-RESULTS.ORDER.$ORDER.RES.$RES}   # test set of the analysis (same order, res)

# the venv python needs libpython3.12 of the cluster's python/3.12.15 module (batch shells do not load it)
export LD_LIBRARY_PATH=/software/p/python/3.12.15/gcc/11.5.0/lib:$LD_LIBRARY_PATH
export MPLBACKEND=Agg PYTHONUNBUFFERED=1      # unbuffered: progress shows up in the log right away
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=$THREADS
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/numba_cache_$USER}   # node-local (see run_mc.sh)

cd extension/pce || exit 1

if [ "${ANALYZE_ONLY:-0}" = 1 ]; then
    export OMP_NUM_THREADS=${NSLOTS:-1} OPENBLAS_NUM_THREADS=${NSLOTS:-1} MKL_NUM_THREADS=${NSLOTS:-1}
    $PYTHON pce_analyze.py --results "$OUT" --mc "$MC" --pmax "$PMAX"
    exit
fi

echo "$(date '+%F %T')  job ${JOB_ID:-?}.${SGE_TASK_ID:-?} on $(hostname): $WORKERS workers x $THREADS thread(s), design $RULE N=$N seed $DESIGN_SEED, ORDER=$ORDER RES=$RES HOURS=$HOURS -> $OUT"
$PYTHON pce_tsunami.py -n "$N" --rule "$RULE" --design-seed "$DESIGN_SEED" --hours "$HOURS" --res "$RES" --order "$ORDER" \
        --workers "$WORKERS" --out "$OUT" --stop-at $(( START + WALLTIME - MARGIN )) \
        --progress-every "${PROGRESS_EVERY:-600}" --summary-every "${SUMMARY_EVERY:-900}"
echo "$(date '+%F %T')  finished"
