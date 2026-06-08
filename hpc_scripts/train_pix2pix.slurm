#!/bin/bash
#SBATCH --job-name=pix2pix_baseline
#SBATCH --account=REPLACE_WITH_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/yl13132/cv_final_data/logs/pix2pix_%j.out
#SBATCH --error=/scratch/yl13132/cv_final_data/logs/pix2pix_%j.err

NETID="yl13132"
SCRATCH="/scratch/$NETID"
WORKDIR="$SCRATCH/cv_final_data"
OVERLAY="$WORKDIR/cv_pytorch.ext3"
SIF="/scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"

mkdir -p $WORKDIR/logs

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"

srun singularity exec --nv \
    --overlay $OVERLAY:ro \
    $SIF \
    /bin/bash -c "
        source /ext3/env.sh
        python $WORKDIR/hpc_scripts/train_pix2pix.py \
            --data_root $WORKDIR/processed \
            --output_dir $WORKDIR/pix2pix_output \
            --epochs 5 \
            --batch_size 16
    "

echo "End: $(date)"

tar czf /archive/$NETID/pix2pix_output_job${SLURM_JOB_ID}.tar.gz \
    -C $WORKDIR pix2pix_output/
echo "归档完成"
