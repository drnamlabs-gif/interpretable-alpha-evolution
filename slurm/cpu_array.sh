#!/bin/bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Blind arms (gp, random): one array task per run (lines of slurm/cpu_jobs.txt: level arm seed).
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --job-name=llmopcpu
#SBATCH --output=slurm/logs/cpu_%A_%a.out
cd ${REPO:-$HOME/interpretable-alpha-evolution}
read LV ARM SEED <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" slurm/cpu_jobs.txt)"
export OMP_NUM_THREADS=1
python src/run.py --arm $ARM --seed $SEED --budget 1000 --snr $LV
