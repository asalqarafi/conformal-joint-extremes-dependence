#!/bin/bash
# Regenerate every file in results/ (run from the repository root). The exact computations for large n are
# slow (the n = 32000 hidden Markov runs take several hours each); each line is independent and can be run
# on its own. Single-threaded BLAS keeps one process per core.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
R=../results
PY=${PY:-python3}

# Exact miss probabilities for hidden Markov scores (Algorithm 2): switching and cycle models
: > $R/hmm_exact_grid.jsonl
for spec in 'msw|{"p":0.9}' 'msw|{"p":0.99}' 'cyc|{"eps":0.8,"mu":[0,0,0],"sig":[1,2,4]}' 'cyc|{"eps":0.8,"mu":[0,0,0],"sig":[1,2,4],"reverse":1}'; do
  IFS="|" read m p <<< "$spec"
  for n in 250 500 1000 2000 4000 8000; do
    $PY hmm_exact2.py --model $m --prm "$p" --n $n --alphas 0.05,0.01,0.005 --gaps 1,2,5,10,100,1000,100000 >> $R/hmm_exact_grid.jsonl
  done
done
$PY hmm_exact2.py --model msw --prm '{"p":0.99}' --n 32000 --alphas 0.01,0.005 --gaps 1,2,5,10,100,1000,100000 >> $R/hmm_exact_grid.jsonl

# Ordered supports: model A (exact rationals for small n, floating point otherwise), the cycle and its reversal
{ $PY ordered_exact.py --alpha 0.2 --ns 10,20,30,40 --gaps 1,2,5,20 --mode fraction
  $PY ordered_exact.py --alpha 0.2 --ns 20,40,80,160,320,640 --gaps 1,2,5,20 --mode float
  $PY ordered_exact.py --alpha 0.2 --ns 1280 --gaps 1,2,5,20 --mode float; } > $R/ordered_A.jsonl
: > $R/ordered_A_growing_gap.jsonl
for n in 160 320 640 1280; do m=$((n+1)); s=$($PY -c "import math; print(math.isqrt($m))")
  $PY ordered_exact.py --alpha 0.2 --ns $n --gaps 1,$s,$m --mode float >> $R/ordered_A_growing_gap.jsonl; done
CYC='[[0.5,0.5,0],[0,0.5,0.5],[0.5,0,0.5]]'; REV='[[0.5,0,0.5],[0.5,0.5,0],[0,0.5,0.5]]'
$PY ordered_exact.py --T "$CYC" --alpha 0.45 --ns 20,40,80,160,320,640 --gaps 1,2,3,5 --mode float > $R/ordered_cycle.jsonl
$PY ordered_exact.py --T "$REV" --alpha 0.45 --ns 20,40,80,160,320,640 --gaps 1,2,3,5 --mode float > $R/ordered_cycle_rev.jsonl
# Corrected randomised rank with the exact coefficient (exact)
$PY ordered_exact.py --T "$CYC" --alpha 0.45 --ns 160,320,640,1280 --gaps 1,2,5 --mode float --corrected 1 > $R/corrected_exact_cycle.jsonl
$PY ordered_exact.py --T "$REV" --alpha 0.45 --ns 160,320,640,1280 --gaps 1,2,5 --mode float --corrected 1 > $R/corrected_exact_cycle_rev.jsonl

# First-difference lemma (quadrature) and tail limits
: > $R/first_differences.jsonl
for p in 0.9 0.99; do for a in 0.05 0.01; do for sh in 0 1 -1 2; do
  $PY diff_check.py --p $p --alpha $a --shift $sh >> $R/first_differences.jsonl; done; done; done
$PY tail_limits.py > $R/tail_limits.jsonl

# Gaussian VAR(1): boundary sums, finite-n predictions and Monte Carlo against the gap
for phi in 0.5 0.9; do $PY var_boundary.py --phi $phi --ns 2000 --gaps 1 > $R/var_boundary_phi$phi.jsonl; done
$PY var_boundary.py --phi 0.99 --ns 2000 --gaps 1,20,100,500,3000 > $R/var_gap_prediction.jsonl
: > $R/var_gap_mc.jsonl
seed=1
for g in 1 20 100 500 3000; do
  $PY sim_cov.py --model var1 --prm '{"phi":0.99,"r":0.5}' --n 2000 --batch 500 --seed $seed --gap $g --reps 200000 \
    | $PY -c 'import json,sys; d=json.load(sys.stdin); a=d["args"]; print(json.dumps({"gap":a["gap"],"n":a["n"],"reps":a["reps"],"prm":json.loads(a["prm"]),"res":d["res"]}))' >> $R/var_gap_mc.jsonl
  seed=$((seed+1)); done
for g in 1 500; do
  $PY sim_cov.py --model msw --prm '{"p":0.99,"r":0.5,"sig0":1,"sig1":3}' --n 2000 --batch 500 --seed $seed --gap $g --reps 200000 \
    | $PY -c 'import json,sys; d=json.load(sys.stdin); a=d["args"]; print(json.dumps({"gap":a["gap"],"n":a["n"],"reps":a["reps"],"prm":json.loads(a["prm"]),"res":d["res"]}))' >> $R/var_gap_mc.jsonl
  seed=$((seed+1)); done

# Corrected rule with the coefficient estimated on an independent pilot series (Monte Carlo)
: > $R/corrected_mc.jsonl
for spec in 'var1|{"phi":0.0,"r":0.5}|50|20000' 'var1|{"phi":0.9,"r":0.5}|100|50000' 'msw|{"p":0.99,"r":0.5,"sig0":1,"sig1":3}|800|200000' 'var1|{"phi":0.99,"r":0.5}|1500|200000'; do
  IFS="|" read m p L np <<< "$spec"
  for n in 250 500 1000 2000; do for a in 0.1 0.05; do
    $PY sim_correct.py --model $m --prm "$p" --n $n --alpha $a --reps 400000 --batch 2000 --npilot $np --L $L --seed $((n*7+${#m})) >> $R/corrected_mc.jsonl
  done; done
done
: > $R/iid_recheck.jsonl
for s in 101 202; do
  $PY sim_correct.py --model var1 --prm '{"phi":0.0,"r":0.5}' --n 2000 --alpha 0.05 --reps 400000 --batch 2000 --npilot 20000 --L 50 --seed $s >> $R/iid_recheck.jsonl
done

# Case study (needs data/ from code/fetch_data.sh)
$PY app_heat.py > $R/app_heat.json
