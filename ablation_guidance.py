"""
Ablation study: Test different guidance scales for ControlNet inference
"""
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import random

# Config
CONTROLNET_PATH = "/scratch/yl13132/cv_final_data/output/controlnet-final"
BASE_MODEL = "/scratch/yl13132/cv_final_data/sd15_diffusers"
LINEART_DIR = Path("/scratch/yl13132/cv_final_data/processed/lineart")
CAPTION_DIR = Path("/scratch/yl13132/cv_final_data/processed/captions")
OUTPUT_DIR = Path("/scratch/yl13132/cv_final_data/ablation_guidance")

GUIDANCE_SCALES = [3.0, 5.0, 7.0, 9.0]
NUM_SAMPLES = 20
SEED = 42

device = torch.device("cuda")
random.seed(SEED)

# Load model
print("Loading ControlNet...")
controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    BASE_MODEL,
    controlnet=controlnet,
    torch_dtype=torch.float16,
    safety_checker=None
).to(device)

# Sample images
all_ids = sorted([p.stem for p in LINEART_DIR.glob("*.png")])
sample_ids = random.sample(all_ids, NUM_SAMPLES)

# Run ablation
for guidance_scale in GUIDANCE_SCALES:
    print(f"\n=== Guidance Scale: {guidance_scale} ===")
    output_dir = OUTPUT_DIR / f"guidance_{guidance_scale}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for img_id in tqdm(sample_ids):
        lineart = Image.open(LINEART_DIR / f"{img_id}.png").convert("RGB").resize((512, 512))
        caption_path = CAPTION_DIR / f"{img_id}.txt"
        caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else ""

        generator = torch.Generator(device=device).manual_seed(SEED)
        image = pipe(
            prompt=caption,
            image=lineart,
            num_inference_steps=20,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]

        image.save(output_dir / f"{img_id}.png")
        lineart.save(output_dir / f"{img_id}_lineart.png")

print(f"\nDone! Results saved to {OUTPUT_DIR}")
