"""
Step 2: Process raw images into (color, lineart) pairs
Run after download_danbooru.py completes.

Install dependencies:
    pip install opencv-python numpy tqdm
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


# ── Config ────────────────────────────────────────────────
INPUT_DIR  = Path("G:/cv_final_data/raw")       # raw downloaded images
COLOR_DIR  = Path("G:/cv_final_data/processed/color")
LINE_DIR   = Path("G:/cv_final_data/processed/lineart")
MAX_IMAGES = 100_000
IMG_SIZE   = 512
# ─────────────────────────────────────────────────────────


def xdog(gray: np.ndarray,
         sigma: float = 0.5,
         k: float = 1.6,
         gamma: float = 0.98,
         epsilon: float = 0.1,
         phi: float = 10.0) -> np.ndarray:
    """eXtended Difference of Gaussians — produces clean anime-style line art."""
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma * k)
    diff = g1 - gamma * g2
    diff = diff / (diff.max() + 1e-8)
    mask = diff >= epsilon
    result = mask * 1.0 + ~mask * (1.0 + np.tanh(phi * (diff - epsilon)))
    return (result * 255).clip(0, 255).astype(np.uint8)


def process(img_path: Path, color_dir: Path, line_dir: Path) -> bool:
    img = cv2.imread(str(img_path))
    if img is None:
        return False

    # Skip images smaller than target size
    h, w = img.shape[:2]
    if h < IMG_SIZE or w < IMG_SIZE:
        return False

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lineart = xdog(gray)

    name = img_path.stem
    cv2.imwrite(str(color_dir  / f"{name}.png"), img)
    cv2.imwrite(str(line_dir   / f"{name}.png"), lineart)
    return True


def main():
    COLOR_DIR.mkdir(parents=True, exist_ok=True)
    LINE_DIR.mkdir(parents=True, exist_ok=True)

    all_imgs = list(INPUT_DIR.rglob("*.jpg")) + \
               list(INPUT_DIR.rglob("*.jpeg")) + \
               list(INPUT_DIR.rglob("*.png"))

    print(f"Found {len(all_imgs)} images. Processing up to {MAX_IMAGES}...")

    saved = 0
    skipped = 0
    for p in tqdm(all_imgs):
        if saved >= MAX_IMAGES:
            break
        if process(p, COLOR_DIR, LINE_DIR):
            saved += 1
        else:
            skipped += 1

    print(f"\nDone. Saved: {saved} pairs | Skipped (too small / unreadable): {skipped}")
    print(f"Color images : {COLOR_DIR}")
    print(f"Line art     : {LINE_DIR}")


if __name__ == "__main__":
    main()
