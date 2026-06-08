#!/bin/bash
# ================================================================
# NYU Torch HPC — 环境一次性配置脚本
# 在登录节点运行：bash setup_env.sh
# ================================================================

set -e

NETID="yl13132"
SCRATCH="/scratch/$NETID"
WORKDIR="$SCRATCH/cv_final_data"
OVERLAY_NAME="cv_pytorch.ext3"
OVERLAY_PATH="$WORKDIR/$OVERLAY_NAME"
SIF="/scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
OVERLAY_TEMPLATE="/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz"

echo "=== Step 1: 创建工作目录 ==="
mkdir -p $WORKDIR

echo "=== Step 2: 复制并解压 overlay 模板（约15GB，需几分钟）==="
if [ ! -f "$OVERLAY_PATH" ]; then
    cp $OVERLAY_TEMPLATE $WORKDIR/
    gunzip $WORKDIR/overlay-15GB-500K.ext3.gz
    mv $WORKDIR/overlay-15GB-500K.ext3 $OVERLAY_PATH
    echo "overlay 创建完成: $OVERLAY_PATH"
else
    echo "overlay 已存在，跳过"
fi

echo ""
echo "=== Step 3: 启动交互式 GPU job 安装依赖 ==="
echo "运行以下命令进入交互环境，然后执行 install_inside.sh："
echo ""
echo "  srun --cpus-per-task=4 --mem=16GB --gres=gpu:1 --time=02:00:00 --pty /bin/bash"
echo ""
echo "进入后运行："
echo "  singularity exec --fakeroot --overlay $OVERLAY_PATH:rw $SIF /bin/bash /scratch/$NETID/cv_final_data/hpc_scripts/install_inside.sh"
echo ""
echo "安装完成后 exit 退出 srun。"
