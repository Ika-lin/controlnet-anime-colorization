"""
将 ComfyUI 的 safetensors 转换为 diffusers 格式
跳过 safety_checker，只转换训练需要的核心组件
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from diffusers.pipelines.stable_diffusion.convert_from_ckpt import download_from_original_stable_diffusion_ckpt

ckpt_path  = "D:/AI/ComfyUI_windows_portable/ComfyUI/models/checkpoints/v1-5-pruned-emaonly.safetensors"
output_dir = "G:/cv_final_data/sd15_diffusers"

print(f"转换: {ckpt_path}")
print(f"输出: {output_dir}")

pipe = download_from_original_stable_diffusion_ckpt(
    ckpt_path,
    from_safetensors=True,
    device="cpu",
    load_safety_checker=False,   # 跳过 safety checker
)
pipe.save_pretrained(output_dir)
print("转换完成！")
