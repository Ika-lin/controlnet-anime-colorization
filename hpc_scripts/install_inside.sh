#!/bin/bash
# ================================================================
# 在 Singularity 容器内运行，安装 Python 环境
# singularity exec --fakeroot --overlay cv_pytorch.ext3:rw cuda12.sif /bin/bash install_inside.sh
# ================================================================

set -e

echo "=== 安装 Miniforge ==="
if [ ! -d /ext3/miniforge3 ]; then
    wget -q --no-check-certificate \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
        -O /tmp/miniforge.sh
    bash /tmp/miniforge.sh -b -p /ext3/miniforge3
    rm /tmp/miniforge.sh
fi

echo "=== 创建 env.sh ==="
cat > /ext3/env.sh << 'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export PYTHONPATH=/ext3/miniforge3/bin:$PATH
EOF

source /ext3/env.sh

echo "=== 安装 PyTorch (CUDA 12.1) ==="
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo "=== 安装项目依赖 ==="
pip install --quiet \
    diffusers==0.27.2 \
    transformers==4.40.0 \
    accelerate \
    tqdm \
    pillow \
    torchvision \
    lpips \
    clean-fid \
    open-clip-torch

echo ""
echo "✓ 安装完成！运行 exit 退出容器，再 exit 退出 srun job。"
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
