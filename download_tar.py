"""
Download danbooru tar files from hf-mirror with resume support.
"""
import os
import requests
from pathlib import Path
from tqdm import tqdm

# Read token
token_file = "C:/Users/LeeYb/.cache/huggingface/token"
with open(token_file) as f:
    TOKEN = f.read().strip()

BASE_URL = "https://hf-mirror.com/datasets/KBlueLeaf/danbooru2023-webp-4Mpixel/resolve/main/512px"
TAR_DIR = Path("G:/cv_final_data/tars")
TAR_DIR.mkdir(parents=True, exist_ok=True)

# Download first 5 tars to test speed (each ~= a few hundred MB)
NUM_TARS = 5  # change to 4020 for full download

def download_file(url, dest):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    # Resume support
    resume_pos = dest.stat().st_size if dest.exists() else 0
    if resume_pos:
        headers["Range"] = f"bytes={resume_pos}-"

    resp = requests.get(url, headers=headers, stream=True, timeout=30)
    if resp.status_code == 416:  # already complete
        print(f"  Already complete: {dest.name}")
        return
    resp.raise_for_status()

    total = int(resp.headers.get("Content-Length", 0)) + resume_pos
    mode = "ab" if resume_pos else "wb"

    with open(dest, mode) as f, tqdm(
        total=total, initial=resume_pos, unit="B", unit_scale=True,
        unit_divisor=1024, desc=dest.name, leave=False
    ) as bar:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            f.write(chunk)
            bar.update(len(chunk))

for i in range(NUM_TARS):
    name = f"data-{i:04d}.tar"
    url = f"{BASE_URL}/{name}"
    dest = TAR_DIR / name
    print(f"[{i+1}/{NUM_TARS}] {name}")
    try:
        download_file(url, dest)
        print(f"  Done: {dest.stat().st_size / 1e6:.1f} MB")
    except Exception as e:
        print(f"  Error: {e}")

print("Finished.")
