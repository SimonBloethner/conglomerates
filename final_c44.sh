#!/bin/bash
#SBATCH --job-name=c44_final
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/c44_final_%j.out
#SBATCH --error=logs/c44_final_%j.err

# C44: after the run, trace and cell arrays (sbatch --dependency=afterok:<A>:<B>:<C>:<D> final_c44.sh <C39 results>):
# identity re-summary, tidy appends (A, B), the trace merges and the trace pipeline on the 27 new traces (appending
# to the summary files), the report, and the tests. Stops at the first failure (set -e).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda/py312_25.1.1-2
A=0.5,0.7,0.9
TR=pilot_d/traces_c44

python analytics/c44.py --resummary-lookback "$1" diagnostics/identity_c44_lookback.csv
python analytics/c44.py --append-tidy-c pilot_c/results_c44
python analytics/c44.py --append-tidy-d pilot_d/results_c44

python analysis/run_traces.py $TR --merge --pilot d --alphas $A
python analysis/run_traces.py $TR --merge-matching --pilot d --alphas $A
python analysis/run_panel.py $TR --merge --pilot d --alphas $A
python analysis/run_decomposition.py $TR --merge --pilot d --alphas $A
python analysis/burstiness.py $TR --pilot d --alphas $A
python analysis/growth_distributions.py $TR --pilot d --alphas $A
python analysis/rank_mobility.py $TR --pilot d --alphas $A
python analysis/rank_mobility.py $TR --range-sd --pilot d --alphas $A
python analytics/c44.py --merge-cells 0.3,$A

# existing text of every appended file unchanged (the *_c43_stored copies are taken before the job)
{
  echo ''
  echo 'Appended files, existing text kept byte for byte (prefix check against the copies taken before C44):'
  echo ''
  for f in pilot_c/tidy.csv pilot_d/tidy.csv pilot_d/event_study_summary.csv pilot_d/event_study_matching_by_rep.csv \
           pilot_d/event_study_matching.csv pilot_d/status_panel_summary.csv pilot_d/status_panel_decomposition.csv \
           pilot_d/burstiness_summary.csv pilot_d/growth_distributions.csv pilot_d/growth_distributions_exclusions.csv \
           pilot_d/rank_mobility.csv pilot_d/rank_range_sd.csv; do
    s=pre_c44/$f
    n_old=$(($(wc -l < "$s") - 1)); n_new=$(($(wc -l < "$f") - 1))
    if cmp -s -n "$(stat -c %s "$s")" "$s" "$f"; then r=identical; else r=CHANGED; fi
    echo "- \`$f\`: $n_old existing rows $r, $((n_new - n_old)) appended"
  done
} > diagnostics/identity_c44_appends.md
cat diagnostics/identity_c44_appends.md
if grep -q CHANGED diagnostics/identity_c44_appends.md; then echo 'EXISTING ROWS CHANGED'; exit 1; fi

python analytics/c44.py --report
python -m pytest -q tests/test_pilot_d_design.py tests/test_pilot_c_design.py tests/test_pilot_d_outputs.py \
    tests/test_tidy_schema.py tests/test_c43_outputs.py tests/test_c44_outputs.py
echo 'C44 final complete'
