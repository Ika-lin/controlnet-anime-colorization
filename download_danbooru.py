"""
Download Danbooru images via direct parquet file download from hf-mirror.com.
Bypasses datasets library to avoid connection issues.
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import io
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image

SAVE_DIR   = Path("G:/cv_final_data/raw")
MAX_IMAGES = 100_000
MIN_SIZE   = 512
SAVE_DIR.mkdir(parents=True, exist_ok=True)

HF_BASE    = "https://hf-mirror.com/datasets/KBlueLeaf/danbooru2023-webp-4Mpixel/resolve/main"
HF_TOKEN   = os.environ.get("HF_TOKEN", "")
SESSION    = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Authorization": f"Bearer {HF_TOKEN}",
})

def count_existing():
    return len(list(SAVE_DIR.glob("*.jpg")))

def get_parquet_list():
    """从hf-mirror直接获取parquet文件列表"""
    api_url = "https://hf-mirror.com/api/datasets/KBlueLeaf/danbooru2023-webp-4Mpixel/parquet/default/train"
    r = SESSION.get(api_url, timeout=30)
    print(f"API状态: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        print(f"返回类型: {type(data)}, 内容预览: {str(data)[:300]}")
        # data可能是list of dicts，或者直接是list of urls，或者是dict
        if isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], dict):
                # 找url字段
                url_key = next((k for k in data[0] if "url" in k.lower()), None)
                if url_key:
                    return [item[url_key].replace("https://huggingface.co", "https://hf-mirror.com") for item in data]
            elif len(data) > 0 and isinstance(data[0], str):
                return [u.replace("https://huggingface.co", "https://hf-mirror.com") for u in data]
        elif isinstance(data, dict):
            print(f"dict keys: {list(data.keys())}")
    print(f"API返回 {r.status_code}，尝试手动列出文件...")
    return None

def download_parquet(url, local_path):
    """下载单个parquet文件，带进度条"""
    if local_path.exists():
        return True
    try:
        r = SESSION.get(url, timeout=60, stream=True)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(local_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=local_path.name, leave=False) as pbar:
            for chunk in r.iter_content(chunk_size=1024*1024):
                f.write(chunk)
                pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"下载失败 {url}: {e}")
        if local_path.exists():
            local_path.unlink()
        return False

def extract_images_from_parquet(parquet_path, saved, pbar):
    """从parquet文件中提取图片"""
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        print(f"读取parquet失败: {e}")
        return saved

    # 找图片列
    img_col = None
    for col in ["image", "jpg", "png", "webp", "image_bytes"]:
        if col in df.columns:
            img_col = col
            break
    if img_col is None:
        print(f"找不到图片列，列名: {list(df.columns)}")
        return saved

    for _, row in df.iterrows():
        if saved >= MAX_IMAGES:
            break
        try:
            val = row[img_col]
            if isinstance(val, dict) and "bytes" in val:
                img_data = val["bytes"]
            elif isinstance(val, (bytes, bytearray)):
                img_data = val
            else:
                continue

            img = Image.open(io.BytesIO(img_data))
            if img.width < MIN_SIZE or img.height < MIN_SIZE:
                continue
            img = img.convert("RGB")
            out_path = SAVE_DIR / f"{saved:06d}.jpg"
            img.save(out_path, "JPEG", quality=95)
            saved += 1
            pbar.update(1)
        except Exception:
            continue

    return saved

# ── 主流程 ──────────────────────────────────────────────

already = count_existing()
print(f"已有 {already} 张图，目标 {MAX_IMAGES} 张")

if already >= MAX_IMAGES:
    print("已完成！")
    exit(0)

print("获取parquet文件列表...")
parquet_urls = get_parquet_list()

if parquet_urls is None:
    print("无法获取文件列表，退出")
    exit(1)

print(f"共 {len(parquet_urls)} 个parquet文件")

PARQUET_CACHE = Path("G:/cv_final_data/parquet_cache")
PARQUET_CACHE.mkdir(exist_ok=True)

saved = already
with tqdm(total=MAX_IMAGES, initial=already, unit="img", desc="总进度") as pbar:
    for url in parquet_urls:
        if saved >= MAX_IMAGES:
            break
        filename = url.split("/")[-1].split("?")[0]
        local_path = PARQUET_CACHE / filename

        print(f"\n下载 {filename}...")
        if not download_parquet(url, local_path):
            continue

        saved = extract_images_from_parquet(local_path, saved, pbar)

print(f"\n完成！共保存 {saved} 张图到 {SAVE_DIR}")
