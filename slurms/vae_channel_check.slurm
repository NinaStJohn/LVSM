#!/bin/bash
#SBATCH --job-name=vae_channel_check
#SBATCH --account=bjvg-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o sout/%x-%j.out
#SBATCH -e sout/%x-%j.err

set -euo pipefail
mkdir -p sout

source /u/$USER/miniconda3/etc/profile.d/conda.sh
conda activate /work/nvme/bdxf/nstjohn/conda_envs/LVSM

cd /u/nstjohn/LVSM
python scripts/vae_channel_check.py \
    --config configs/LVSM/LVSM_scene_decode_only_ae.yaml \
    training.batch_size_per_gpu=2 training.num_workers=4 \
    check_batches=40 check_out=/work/hdd/bjvg/nstjohn/LVSM/vae_channel_check.csv
