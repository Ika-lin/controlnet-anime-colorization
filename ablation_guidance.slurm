#!/bin/bash
#SBATCH --job-name=ablation_guidance
#SBATCH --output=/scratch/yl13132/cv_final_data/ablation_%j.log
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

cd /scratch/yl13132/cv_final_data

singularity exec --nv /scratch/yl13132/cv_pytorch.ext3 python3 ablation_guidance.py
