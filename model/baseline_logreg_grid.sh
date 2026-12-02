#!/bin/bash
# 8 processes x 2 threads: {past, full} x C grid; each fit retried up to 2 times.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
fit() { for a in 0 1 2; do [ -f runs/logreg_$1_C$2/results.json ] && return; python baseline_logreg.py $1 $2 >> runs/logreg_$1_C$2.log 2>&1; done; }
for m in past full; do for c in ${GRID:-0.1 0.3 1 3}; do fit $m $c & done; done; wait
python baseline_logreg.py select
