#!/bin/bash
#SBATCH --job-name=c44_cells03
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/c44_cells03_%A_%a.out
#SBATCH --error=logs/c44_cells03_%A_%a.err

# C44 Part C (i): the status panel's cell counts on the nine C37 traces at alpha = 0.3, the reference row of the
# report (no model run). Usage:  sbatch --array=0-8 submit_c44_cells03.sh <C37 trace dir>
cd "$SLURM_SUBMIT_DIR"
module load miniconda/py312_25.1.1-2
python analytics/c44.py --panel-cells "$1" --index $SLURM_ARRAY_TASK_ID --alphas 0.3 || exit 1
