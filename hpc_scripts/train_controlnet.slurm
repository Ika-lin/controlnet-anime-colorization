#!/bin/bash
#SBATCH --job-name=controlnet_lineart
#SBATCH --account=REPLACE_WITH_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/yl13132/cv_final_data/logs/controlnet_%j.out
#SBATCH --error=/scratch/yl13132/cv_final_data/logs/controlnet_%j.err

# ── 路径配置 ──────────────────────────────────────────────────
NETID="yl13132"
SCRATCH="/scratch/$NETID"
WORKDIR="$SCRATCH/cv_final_data"
OVERLAY="$WORKDIR/cv_pytorch.ext3"
SIF="/scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"

mkdir -p $WORKDIR/logs

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"

# ── 运行训练 ─────────────────────────────────────────────────
srun singularity exec --nv \
    --overlay $OVERLAY:ro \
    $SIF \
    /bin/bash -c "
        source /ext3/env.sh
        python $WORKDIR/train_controlnet.py \
            --full \
            --max_steps 20000 \
            --data_root $WORKDIR/processed
    "

echo "End: $(date)"

# ── 训练完成后自动归档 checkpoint ─────────────────────────────
echo "归档 checkpoint 到 archive..."
tar czf /archive/$NETID/controlnet_output_job${SLURM_JOB_ID}.tar.gz \
    -C $WORKDIR output/
echo "归档完成"
