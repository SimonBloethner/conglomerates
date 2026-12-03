#!/bin/bash
#SBATCH --job-name=c44_runs
#SBATCH --output=logs/c44_runs_%A_%a.out
#SBATCH --error=logs/c44_runs_%A_%a.err
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

# C44 Parts A and B: one scenario per array task (line k+1 of <id list>).
# Usage, from the C44 tree on /scratch:  sbatch --array=0-<n-1> submit_c44_runs.sh <id list> <pilot c|d> <out dir>
#   Part A: pilot_c/lists_c44/loggain_twins.txt c pilot_c/results_c44   (60, pilot C ids 2145-2204)
#   Part B: pilot_d/lists/c44_lookback_normal.txt d pilot_d/results_c44 (50, pilot D ids 2145-2194)

cd "$SLURM_SUBMIT_DIR"
module load miniconda/py312_25.1.1-2

SCENARIO_IDX=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
python run_pilot_c.py $SCENARIO_IDX --pilot "$2" --out "$3" || exit 1  # a failure must show in sacct
echo "Scenario $SCENARIO_IDX complete"
