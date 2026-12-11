#!/bin/bash
#SBATCH --job-name=nba-roberta      # name shown in the queue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                # one GPU
#SBATCH --time=03:00:00             # upper limit; the run should need well under an hour
#SBATCH --output=slurm-%j.out       # log file (%j = job number)

# Extra arguments are passed on, e.g.:  sbatch scaleup.slurm --limit 2000 --out test_labels.jsonl.gz
module purge
PY=/scratch/network/$USER/conda-envs/nba/bin/python   # environment made with anaconda3/2026.7: torch + transformers
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # everything needed is in model_best/

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY predict_scaleup.py --model model_best --inp roberta_inputs.jsonl.gz --out scaleup_labels.jsonl.gz "$@"
