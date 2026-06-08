#!/bin/bash
# Upload ablation scripts to HPC

echo "Uploading ablation scripts to HPC..."

scp ablation_guidance.py torch:/scratch/yl13132/cv_final_data/
scp ablation_guidance.slurm torch:/scratch/yl13132/cv_final_data/
scp eval_ablation.py torch:/scratch/yl13132/cv_final_data/
scp eval_ablation.slurm torch:/scratch/yl13132/cv_final_data/

echo "Done! Now SSH to HPC and run:"
echo "  ssh torch"
echo "  cd /scratch/yl13132/cv_final_data"
echo "  sbatch ablation_guidance.slurm"
echo "  # Wait for completion, then:"
echo "  sbatch eval_ablation.slurm"
