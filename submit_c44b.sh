#!/bin/bash
#SBATCH --job-name=c44b_prep
#SBATCH --output=logs/c44b_%x_%j.out
#SBATCH --error=logs/c44b_%x_%j.err
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# C44b, run from the C44 tree on /scratch. Stage "prep": regenerate pilot_c/scenarios.json (pilot_design.py) and check
# its 2,205 existing scenarios against pre_c44b/; stage "final": append the 50 tidy rows, check the tidy prefix
# against pre_c44b/, write the report, run the tests, copy the pickles to /groups (dd oflag=sync) and verify by md5.
# Usage: sbatch submit_c44b.sh prep ; sbatch --dependency=afterok:<runs> submit_c44b.sh final <runs job id>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda/py312_25.1.1-2
if [ "$1" = prep ]; then
    python pilot_design.py > logs/c44b_pilot_design.out
    python analytics/c44b.py --design-identity pre_c44b/pilot_c_scenarios.json diagnostics/identity_c44b_design_c.csv
    mkdir -p pilot_c/lists_c44b
    seq 2205 2254 > pilot_c/lists_c44b/lookback_twins.txt
else
    python analytics/c44b.py --append-tidy pilot_c/results_c44b
    python - <<'PY'
old, new = open('pre_c44b/pilot_c_tidy.csv').read(), open('pilot_c/tidy.csv').read()
assert new.startswith(old) and old.count('\n') == 2206 and new.count('\n') == 2256, 'pilot_c/tidy.csv prefix changed'
print('pilot_c/tidy.csv: 2205 existing rows identical, 50 appended')
PY
    WT=$(sacct -j "$2" -X -n -P -o Elapsed | sort | awk 'NR==1{a=$1} END{print "Run walltime per scenario: "a" to "$1" (50 array tasks, limit 6 h)."}')
    python analytics/c44b.py --report "$WT"
    python -m pytest -q tests/test_c44b_outputs.py tests/test_c44_outputs.py tests/test_pilot_c_design.py \
        tests/test_pilot_d_design.py tests/test_tidy_schema.py
    G=/groups/m-larch/bt307958/IOxEE_c44/pilot_c/results_c44b
    mkdir -p "$G"
    for f in pilot_c/results_c44b/*; do dd if="$f" of="$G/$(basename "$f")" bs=64k oflag=sync status=none; done
    (cd pilot_c/results_c44b && md5sum *) > /tmp/c44b_src_$$.md5
    (cd "$G" && md5sum *) > /tmp/c44b_dst_$$.md5
    cmp /tmp/c44b_src_$$.md5 /tmp/c44b_dst_$$.md5 && echo "SYNC OK: $(wc -l < /tmp/c44b_src_$$.md5) files"
    echo "C44b final complete"
fi
