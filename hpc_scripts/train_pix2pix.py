"""
Pix2Pix baseline — 动漫线稿上色
对比实验：与 ControlNet 结果做定量/定性比较

用法：
    python train_pix2pix.py --data_root /scratch/yl13132/cv_final_data/processed \
                            --output_dir /scratch/yl13132/cv_final_data/pix2pix_output \
                            --epochs 5 --batch_size 16
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════
# 参数
# ══════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--data_root",   type=str,   required=True)
parser.add_argument("--output_dir",  type=str,   required=True)
parser.add_argument("--epochs",      type=int,   default=5)
parser.add_argument("--batch_size",  type=int,   default=16)
parser.add_argument("--lr",          type=float, default=2e-4)
parser.add_argument("--lambda_l1",   type=float, default=100.0)
parser.add_argument("--img_size",    type=int,   default=256)
parser.add_argument("--save_every",  type=int,   default=1,    help="每N个epoch保存一次")
parser.add_argument("--val_samples", type=int,   default=200,  help="验证集大小")
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "samples").mkdir(exist_ok=True)
(OUTPUT_DIR / "checkpoints").mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ══════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════
class LineartColorDataset(Dataset):
    def __init__(self, data_root, img_size=256):
        root = Path(data_root)
        color_stems   = {p.stem for p in (root / "color").glob("*.png")}
        lineart_stems = {p.stem for p in (root / "lineart").glob("*.png")}
        self.ids = sorted(color_stems & lineart_stems)
        self.color_dir   = root / "color"
        self.lineart_dir = root / "lineart"
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        self.transform_gray = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        print(f"Dataset: {len(self.ids)} pairs")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        stem = self.ids[idx]
        color   = Image.open(self.color_dir   / f"{stem}.png").convert("RGB")
        lineart = Image.open(self.lineart_dir / f"{stem}.png").convert("L")
        return self.transform_gray(lineart), self.transform(color)


# ══════════════════════════════════════════════════════════════
# Generator — U-Net 256
# ══════════════════════════════════════════════════════════════
class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=True, use_bn=True, dropout=False):
        super().__init__()
        layers = []
        if down:
            layers.append(nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False))
        else:
            layers.append(nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)
        self.act = nn.LeakyReLU(0.2) if down else nn.ReLU()

    def forward(self, x):
        return self.act(self.block(x))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # encoder: 1ch → 512ch
        self.e1 = nn.Conv2d(1, 64, 4, 2, 1)                          # 128
        self.e2 = UNetBlock(64,  128)                                  # 64
        self.e3 = UNetBlock(128, 256)                                  # 32
        self.e4 = UNetBlock(256, 512)                                  # 16
        self.e5 = UNetBlock(512, 512)                                  # 8
        self.e6 = UNetBlock(512, 512)                                  # 4
        self.e7 = UNetBlock(512, 512)                                  # 2
        self.bottleneck = nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU())  # 1

        # decoder: skip connections double channels
        self.d1 = UNetBlock(512,  512, down=False, dropout=True)
        self.d2 = UNetBlock(1024, 512, down=False, dropout=True)
        self.d3 = UNetBlock(1024, 512, down=False, dropout=True)
        self.d4 = UNetBlock(1024, 512, down=False)
        self.d5 = UNetBlock(1024, 256, down=False)
        self.d6 = UNetBlock(512,  128, down=False)
        self.d7 = UNetBlock(256,   64, down=False)
        self.out = nn.Sequential(
            nn.ConvTranspose2d(128, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        b  = self.bottleneck(e7)
        d1 = self.d1(b)
        d2 = self.d2(torch.cat([d1, e7], 1))
        d3 = self.d3(torch.cat([d2, e6], 1))
        d4 = self.d4(torch.cat([d3, e5], 1))
        d5 = self.d5(torch.cat([d4, e4], 1))
        d6 = self.d6(torch.cat([d5, e3], 1))
        d7 = self.d7(torch.cat([d6, e2], 1))
        return self.out(torch.cat([d7, e1], 1))


# ══════════════════════════════════════════════════════════════
# Discriminator — 70×70 PatchGAN
# ══════════════════════════════════════════════════════════════
class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1+3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, 1),
        )

    def forward(self, lineart, color):
        return self.model(torch.cat([lineart, color], 1))


# ══════════════════════════════════════════════════════════════
# 训练
# ══════════════════════════════════════════════════════════════
def train():
    dataset = LineartColorDataset(args.data_root, args.img_size)
    val_size  = min(args.val_samples, len(dataset) // 10)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=8, shuffle=False, num_workers=2)

    G = Generator().to(device)
    D = PatchDiscriminator().to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scaler_G = GradScaler()
    scaler_D = GradScaler()
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.L1Loss()

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        loss_G_sum = loss_D_sum = 0

        for lineart, color in loop:
            lineart, color = lineart.to(device), color.to(device)
            bs = lineart.size(0)

            # ── Train D ──────────────────────────────────────
            with autocast():
                fake  = G(lineart)
                real_pred = D(lineart, color)
                fake_pred = D(lineart, fake.detach())
                loss_D = (bce(real_pred, torch.ones_like(real_pred)) +
                          bce(fake_pred, torch.zeros_like(fake_pred))) * 0.5

            opt_D.zero_grad()
            scaler_D.scale(loss_D).backward()
            scaler_D.step(opt_D)
            scaler_D.update()

            # ── Train G ──────────────────────────────────────
            with autocast():
                fake      = G(lineart)
                fake_pred = D(lineart, fake)
                loss_G = (bce(fake_pred, torch.ones_like(fake_pred)) +
                          args.lambda_l1 * l1(fake, color))

            opt_G.zero_grad()
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            loss_G_sum += loss_G.item()
            loss_D_sum += loss_D.item()
            global_step += 1
            loop.set_postfix(G=f"{loss_G.item():.3f}", D=f"{loss_D.item():.3f}")

        n = len(train_loader)
        print(f"Epoch {epoch} | G: {loss_G_sum/n:.4f} | D: {loss_D_sum/n:.4f}")

        # 保存样本
        G.eval()
        with torch.no_grad():
            lineart_v, color_v = next(iter(val_loader))
            lineart_v = lineart_v.to(device)
            fake_v = G(lineart_v)
            grid = torch.cat([lineart_v.repeat(1,3,1,1), fake_v, color_v.to(device)], dim=0)
            save_image(grid * 0.5 + 0.5,
                       OUTPUT_DIR / "samples" / f"epoch_{epoch:03d}.png",
                       nrow=8)

        if epoch % args.save_every == 0:
            ckpt_path = OUTPUT_DIR / "checkpoints" / f"epoch_{epoch:03d}.pt"
            torch.save({
                "epoch": epoch,
                "G": G.state_dict(),
                "D": D.state_dict(),
                "opt_G": opt_G.state_dict(),
                "opt_D": opt_D.state_dict(),
            }, ckpt_path)
            print(f"Checkpoint saved: {ckpt_path}")

    print("训练完成！")


if __name__ == "__main__":
    train()
