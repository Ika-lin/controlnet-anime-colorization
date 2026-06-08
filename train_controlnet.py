"""
ControlNet 训练脚本 — 动漫线稿上色
纯 PyTorch + GradScaler fp16，不依赖 accelerate mixed_precision hook

用法：
    python train_controlnet.py              # 本地模式（batch=1，gradient checkpointing）
    python train_controlnet.py --full       # 机房模式（batch=4）

修改路径只需改下方 CONFIG 部分。
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer

# ══════════════════════════════════════════════════════════
# CONFIG — 到机房只需改这里的路径
# ══════════════════════════════════════════════════════════
DATA_ROOT    = Path("G:/cv_final_data/processed")
COLOR_DIR    = DATA_ROOT / "color"
LINEART_DIR  = DATA_ROOT / "lineart"
CAPTION_DIR  = DATA_ROOT / "captions"
OUTPUT_DIR   = Path("G:/cv_final_data/output")

BASE_MODEL   = "G:/cv_final_data/sd15_diffusers"

# 训练超参
MAX_TRAIN_STEPS   = 50_000
SAVE_STEPS        = 5_000
LEARNING_RATE     = 1e-5
LR_WARMUP_STEPS   = 500
# ══════════════════════════════════════════════════════════

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true", help="机房模式：大batch，关gradient checkpointing")
parser.add_argument("--max_steps", type=int, default=MAX_TRAIN_STEPS)
parser.add_argument("--data_root", type=str, default=str(DATA_ROOT))
parser.add_argument("--resume", type=str, default=None, help="从checkpoint恢复，传入checkpoint目录路径")
args = parser.parse_args()

if args.data_root != str(DATA_ROOT):
    DATA_ROOT   = Path(args.data_root)
    COLOR_DIR   = DATA_ROOT / "color"
    LINEART_DIR = DATA_ROOT / "lineart"
    CAPTION_DIR = DATA_ROOT / "captions"

BATCH_SIZE            = 4 if args.full else 1
GRADIENT_ACCUM        = 4 if args.full else 8   # 等效batch=16/32
GRADIENT_CHECKPOINTING = not args.full

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# ── Dataset ───────────────────────────────────────────────
class LineartDataset(Dataset):
    def __init__(self, color_dir, lineart_dir, caption_dir, size=512):
        self.color_dir   = Path(color_dir)
        self.lineart_dir = Path(lineart_dir)
        self.caption_dir = Path(caption_dir)
        color_stems   = {p.stem for p in self.color_dir.glob("*.png")}
        lineart_stems = {p.stem for p in self.lineart_dir.glob("*.png")}
        self.ids = sorted(color_stems & lineart_stems)
        print(f"Dataset: {len(self.ids)} pairs")

        self.img_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        self.ctrl_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        stem = self.ids[idx]
        color   = Image.open(self.color_dir   / f"{stem}.png").convert("RGB")
        lineart = Image.open(self.lineart_dir / f"{stem}.png").convert("RGB")
        caption_path = self.caption_dir / f"{stem}.txt"
        caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else ""
        return {
            "pixel_values":             self.img_transform(color),
            "conditioning_pixel_values": self.ctrl_transform(lineart),
            "caption":                  caption,
        }

def collate_fn(batch):
    return {
        "pixel_values":             torch.stack([b["pixel_values"] for b in batch]),
        "conditioning_pixel_values": torch.stack([b["conditioning_pixel_values"] for b in batch]),
        "captions":                 [b["caption"] for b in batch],
    }

# ── 主训练流程 ────────────────────────────────────────────
def main():
    print("Loading models...")
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    tokenizer       = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
    text_encoder    = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder",
                                                    torch_dtype=torch.float16).to(device)
    vae             = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae",
                                                    torch_dtype=torch.float16).to(device)
    unet            = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet",
                                                           torch_dtype=torch.float16).to(device)

    print("Initializing ControlNet...")
    controlnet = ControlNetModel.from_unet(unet).to(device)   # fp16，因为unet是fp16

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.train()

    if GRADIENT_CHECKPOINTING:
        controlnet.enable_gradient_checkpointing()

    dataset    = LineartDataset(COLOR_DIR, LINEART_DIR, CAPTION_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            collate_fn=collate_fn, num_workers=0, pin_memory=False)

    # fp32 optimizer params（从fp16 controlnet参数转换，避免梯度下溢）
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=LEARNING_RATE,
                                  betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)

    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=LR_WARMUP_STEPS * GRADIENT_ACCUM,
        num_training_steps=args.max_steps * GRADIENT_ACCUM,
    )

    scaler = GradScaler()

    # 恢复训练
    global_step = 0
    if args.resume:
        ckpt = Path(args.resume)
        controlnet.load_state_dict(torch.load(ckpt / "controlnet.pt", map_location=device))
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))
        scaler.load_state_dict(torch.load(ckpt / "scaler.pt", map_location="cpu"))
        global_step = int((ckpt / "step.txt").read_text())
        print(f"Resumed from step {global_step}")

    print(f"VRAM after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"Training for {args.max_steps} steps, batch={BATCH_SIZE}, accum={GRADIENT_ACCUM}")

    progress_bar = tqdm(total=args.max_steps, initial=global_step, desc="Training")
    accum_loss = 0.0
    optimizer.zero_grad()

    data_iter = iter(dataloader)

    while global_step < args.max_steps:
        # gradient accumulation loop
        for accum_step in range(GRADIENT_ACCUM):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            pv = batch["pixel_values"].to(device)
            cv = batch["conditioning_pixel_values"].to(device)

            with torch.autocast("cuda", dtype=torch.float16):
                with torch.no_grad():
                    latents = vae.encode(pv).latent_dist.sample() * vae.config.scaling_factor

                noise     = torch.randn_like(latents)
                bsz       = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                          (bsz,), device=device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                with torch.no_grad():
                    tokens = tokenizer(
                        batch["captions"], padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt"
                    ).input_ids.to(device)
                    encoder_hidden_states = text_encoder(tokens)[0]

                down_samples, mid_sample = controlnet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=cv,
                    return_dict=False,
                )

                noise_pred = unet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                ).sample

            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            loss = loss / GRADIENT_ACCUM
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        # optimizer step
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        lr_scheduler.step()
        optimizer.zero_grad()

        global_step += 1
        progress_bar.update(1)
        progress_bar.set_postfix(
            loss=f"{accum_loss:.4f}",
            lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
            vram=f"{torch.cuda.memory_allocated()/1e9:.1f}G",
        )
        accum_loss = 0.0

        # 保存 checkpoint
        if global_step % SAVE_STEPS == 0:
            ckpt_dir = OUTPUT_DIR / f"checkpoint-{global_step}"
            ckpt_dir.mkdir(exist_ok=True)
            torch.save(controlnet.state_dict(), ckpt_dir / "controlnet.pt")
            torch.save(optimizer.state_dict(),  ckpt_dir / "optimizer.pt")
            torch.save(scaler.state_dict(),     ckpt_dir / "scaler.pt")
            (ckpt_dir / "step.txt").write_text(str(global_step))
            # 也保存 diffusers 格式（方便推理）
            controlnet.save_pretrained(str(OUTPUT_DIR / f"controlnet-{global_step}"))
            print(f"\nSaved checkpoint at step {global_step}")

    # 最终保存
    controlnet.save_pretrained(str(OUTPUT_DIR / "controlnet-final"))
    print(f"\nTraining done. Model saved to {OUTPUT_DIR}/controlnet-final")

if __name__ == "__main__":
    main()
