import os
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from huggingface_hub import list_repo_files

import requests

token_file = "C:/Users/LeeYb/.cache/huggingface/token"
with open(token_file) as f:
    TOKEN = f.read().strip()

headers = {"Authorization": f"Bearer {TOKEN}"}

datasets = [
    "bghira/anime-aesthetic",
    "Animelover-Art/anime-image-dataset",
    "nyanko7/danbooru2022",
    "p1atdev/danbooru-aesthetic-2024",
]

for ds in datasets:
    url = f"https://hf-mirror.com/api/datasets/{ds}"
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            siblings = data.get("siblings", [])
            tags = data.get("cardData", {}).get("size_categories", "unknown")
            storage = data.get("usedStorage", 0)
            print(f"{ds}: {len(siblings)} files, size={tags}, storage={storage/1e9:.1f}GB")
        else:
            print(f"{ds}: {resp.status_code}")
    except Exception as e:
        print(f"{ds}: error {e}")

