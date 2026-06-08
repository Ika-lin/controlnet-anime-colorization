"""
Evaluate ablation results: compute metrics for each guidance scale
"""
import torch
from pathlib import Path
from PIL import Image
import numpy as np
from torchvision import transforms
from tqdm import tqdm

# Metrics
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from skimage.metrics import structural_similarity as ssim

ABLATION_DIR = Path("/scratch/yl13132/cv_final_data/ablation_guidance")
COLOR_DIR = Path("/scratch/yl13132/cv_final_data/processed/color")
GUIDANCE_SCALES = [3.0, 5.0, 7.0, 9.0]

device = torch.device("cuda")
to_tensor = transforms.ToTensor()

results = {}

for guidance_scale in GUIDANCE_SCALES:
    print(f"\n=== Evaluating Guidance Scale: {guidance_scale} ===")
    output_dir = ABLATION_DIR / f"guidance_{guidance_scale}"

    gen_imgs = sorted([p for p in output_dir.glob("*.png") if not p.stem.endswith("_lineart")])

    # Initialize metrics
    fid = FrechetInceptionDistance(normalize=True).to(device)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(device)
    ssim_scores = []

    for gen_path in tqdm(gen_imgs):
        img_id = gen_path.stem
        gt_path = COLOR_DIR / f"{img_id}.png"

        gen_img = Image.open(gen_path).convert("RGB").resize((512, 512))
        gt_img = Image.open(gt_path).convert("RGB").resize((512, 512))

        gen_tensor = to_tensor(gen_img).unsqueeze(0).to(device)
        gt_tensor = to_tensor(gt_img).unsqueeze(0).to(device)

        # FID
        fid.update((gen_tensor * 255).byte(), real=False)
        fid.update((gt_tensor * 255).byte(), real=True)

        # LPIPS
        lpips_val = lpips(gen_tensor * 2 - 1, gt_tensor * 2 - 1)

        # SSIM
        gen_np = np.array(gen_img)
        gt_np = np.array(gt_img)
        ssim_val = ssim(gt_np, gen_np, channel_axis=2, data_range=255)
        ssim_scores.append(ssim_val)

    fid_score = fid.compute().item()
    lpips_score = lpips.compute().item()
    ssim_score = np.mean(ssim_scores)

    results[guidance_scale] = {
        'FID': fid_score,
        'LPIPS': lpips_score,
        'SSIM': ssim_score
    }

    print(f"FID:   {fid_score:.4f}")
    print(f"LPIPS: {lpips_score:.4f}")
    print(f"SSIM:  {ssim_score:.4f}")

print("\n" + "="*60)
print("ABLATION RESULTS SUMMARY")
print("="*60)
print(f"{'Guidance':<12} {'FID':<12} {'LPIPS':<12} {'SSIM':<12}")
print("-"*60)
for gs in GUIDANCE_SCALES:
    r = results[gs]
    print(f"{gs:<12.1f} {r['FID']:<12.4f} {r['LPIPS']:<12.4f} {r['SSIM']:<12.4f}")
