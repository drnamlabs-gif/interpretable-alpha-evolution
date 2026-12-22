#!/bin/bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# One GPU job = one group file of LLM runs (lines: level arm seed model), all run concurrently against one own Ollama server.
#SBATCH --partition=nvgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_GEN:HOPPER
#SBATCH --time=04:00:00
#SBATCH --job-name=llmop
#SBATCH --output=slurm/logs/gpu_%j.out
GROUP=$1
cd ${REPO:-$HOME/interpretable-alpha-evolution}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama_models}
module load ollama/0.9.0
NP=$(wc -l < $GROUP)
PORT=$((21000 + SLURM_JOB_ID % 1000))
INST="${USER}-${SLURM_JOB_ID}"
apptainer instance start --nv --writable-tmpfs $OLLAMA_CONTAINER $INST
apptainer exec --env OLLAMA_HOST=127.0.0.1:$PORT --env OLLAMA_MODELS=$OLLAMA_MODELS --env OLLAMA_NUM_PARALLEL=$NP \
   --env OLLAMA_CONTEXT_LENGTH=4096 --env OLLAMA_KEEP_ALIVE=24h --env OLLAMA_FLASH_ATTENTION=1 instance://$INST ollama serve &
URL=http://127.0.0.1:$PORT
for i in $(seq 1 60); do curl -s $URL/api/tags >/dev/null && break; sleep 5; done
MODEL=$(awk 'NR==1{print $4}' $GROUP)
apptainer exec --env OLLAMA_HOST=127.0.0.1:$PORT instance://$INST ollama pull $MODEL || { echo "PULL FAILED"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while read LV ARM SEED M; do
  python src/run.py --arm $ARM --seed $SEED --budget 1000 --snr $LV --model $M --url $URL/api/chat \
     > slurm/logs/run_${LV}_${ARM}_${M//:/}_s${SEED}.txt 2>&1 &
  PIDS="$PIDS $!"
done < $GROUP
wait $PIDS
apptainer instance stop $INST
