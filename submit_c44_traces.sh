#!/bin/bash
#SBATCH --job-name=c44_traces
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/c44_traces_%A_%a.out
#SBATCH --error=logs/c44_traces_%A_%a.err

# C44 Part C: the 27 traced pilot D runs at alpha 0.5 (main), 0.7 (alpha-gap), 0.9 (alpha-0.9), power law,
# 3 families x reps 0-2, moment rule, one per array task (as submit_traces_d.sh for the C37 traces): the traced run
# and its event study, the four matchings (A14), the status panel, the floor / no-floor decomposition, and the
# panel's cell counts (analytics/c44.py --panel-cells). pilot_d/results must hold the result pickles of these runs.
# Usage, from the C44 tree:  sbatch --array=0-26 submit_c44_traces.sh

cd "$SLURM_SUBMIT_DIR"
module load miniconda/py312_25.1.1-2
K=$SLURM_ARRAY_TASK_ID
A=0.5,0.7,0.9
TR=pilot_d/traces_c44

python analysis/run_traces.py $TR --index $K --pilot d --alphas $A || exit 1
python analysis/run_traces.py $TR --matching --index $K --pilot d --alphas $A || exit 1
python analysis/run_panel.py $TR --index $K --pilot d --alphas $A || exit 1
python analysis/run_decomposition.py $TR --index $K --pilot d --alphas $A || exit 1
python analytics/c44.py --panel-cells $TR --index $K --alphas $A || exit 1
echo "Trace $K complete"
