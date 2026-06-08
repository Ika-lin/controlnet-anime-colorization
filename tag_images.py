"""
WD14 Tagger — 对 processed/color/ 里的图自动生成 danbooru 风格 tags
输出：processed/captions/ 目录，每张图对应一个同名 .txt 文件

依赖：pip install timm huggingface_hub pillow tqdm torch torchvision
模型：SmilingWolf/wd-vit-tagger-v3（自动从 hf-mirror 下载）
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import csv
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from huggingface_hub import hf_hub_download
import timm

# ── 配置 ──────────────────────────────────────────────────
COLOR_DIR   = Path("G:/cv_final_data/processed/color")
CAPTION_DIR = Path("G:/cv_final_data/processed/captions")
MODEL_REPO  = "SmilingWolf/wd-vit-tagger-v3"
THRESH_GENERAL   = 0.35   # general tags 阈值
THRESH_CHARACTER = 0.85   # 角色 tags 阈值
BATCH_SIZE  = 32
IMG_SIZE    = 448          # WD tagger 输入尺寸

CAPTION_DIR.mkdir(parents=True, exist_ok=True)

# ── 下载模型 ──────────────────────────────────────────────
print("下载 WD14 tagger 模型...")
model_path = hf_hub_download(MODEL_REPO, "model.onnx")   # 先试 onnx
# 如果 onnx 不可用就用 timm safetensors
try:
    import onnxruntime as ort
    USE_ONNX = True
    print("使用 ONNX Runtime 推理")
except ImportError:
    USE_ONNX = False
    print("使用 PyTorch 推理")

csv_path = hf_hub_download(MODEL_REPO, "selected_tags.csv")

# 读 tag 列表
with open(csv_path, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    tags_data = list(reader)

tag_names      = [r["name"] for r in tags_data]
general_idx    = [i for i, r in enumerate(tags_data) if r["category"] == "0"]
character_idx  = [i for i, r in enumerate(tags_data) if r["category"] == "4"]

# ── 模型加载 ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

if USE_ONNX:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, providers=providers)
    input_name = session.get_inputs()[0].name
else:
    # timm 直接用 hf_hub: 加载 safetensors（自动处理格式）
    model = timm.create_model("hf_hub:SmilingWolf/wd-vit-tagger-v3", pretrained=True)
    model.eval().to(device)

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32)
    arr = arr[:, :, ::-1]   # RGB → BGR (WD tagger 约定)
    arr = np.expand_dims(arr, 0)
    return arr

def predict_batch(arrays: list[np.ndarray]) -> np.ndarray:
    batch = np.concatenate(arrays, axis=0)
    if USE_ONNX:
        probs = session.run(None, {input_name: batch})[0]
    else:
        t = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device) / 255.0
        with torch.no_grad():
            probs = torch.sigmoid(model(t)).cpu().numpy()
    return probs

def probs_to_caption(probs: np.ndarray) -> str:
    general_probs = [(tag_names[i], probs[i]) for i in general_idx if probs[i] > THRESH_GENERAL]
    char_probs    = [(tag_names[i], probs[i]) for i in character_idx if probs[i] > THRESH_CHARACTER]
    general_probs.sort(key=lambda x: -x[1])
    char_probs.sort(key=lambda x: -x[1])
    tags = [t for t, _ in char_probs] + [t for t, _ in general_probs]
    # danbooru tags 用逗号+空格分隔，下划线换空格
    return ", ".join(t.replace("_", " ") for t in tags)

# ── 主循环 ──────────────────────────────────────────────
all_imgs = sorted(COLOR_DIR.glob("*.png"))
todo = [p for p in all_imgs if not (CAPTION_DIR / p.with_suffix(".txt").name).exists()]
print(f"共 {len(all_imgs)} 张图，待打标 {len(todo)} 张")

batch_imgs, batch_paths = [], []

def flush_batch():
    if not batch_imgs:
        return
    probs_batch = predict_batch(batch_imgs)
    for path, probs in zip(batch_paths, probs_batch):
        caption = probs_to_caption(probs)
        out = CAPTION_DIR / path.with_suffix(".txt").name
        out.write_text(caption, encoding="utf-8")
    batch_imgs.clear()
    batch_paths.clear()

with tqdm(total=len(todo), unit="img") as pbar:
    for img_path in todo:
        try:
            img = Image.open(img_path)
            arr = preprocess(img)
            batch_imgs.append(arr)
            batch_paths.append(img_path)
        except Exception:
            batch_paths_skip = img_path
            continue

        if len(batch_imgs) >= BATCH_SIZE:
            flush_batch()
            pbar.update(BATCH_SIZE)

    flush_batch()
    pbar.update(len(batch_paths))

print("打标完成！")
print(f"caption 文件保存于: {CAPTION_DIR}")

# 抽查几条
samples = sorted(CAPTION_DIR.glob("*.txt"))[:3]
for s in samples:
    print(f"\n{s.name}: {s.read_text()[:120]}")
