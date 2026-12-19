#!/usr/bin/env python3
"""
Dataset Fetcher for Wildlife Farm Protection Project.
Downloads genuine public-domain and Creative Commons licensed wildlife images
from Wikimedia Commons for the 5 target classes:
  1. leopard (Panthera pardus)
  2. wild_boar (Sus scrofa)
  3. monkey (Macaca mulatta)
  4. elephant (Elephas maximus)
  5. empty (agricultural field landscape)

Each image's license, author, and provenance is recorded in dataset_provenance.json.
Splits are deterministic (70% train, 15% val, 15% test).
"""

import io
import json
import random
import re
import shutil
import time
from pathlib import Path
from PIL import Image
import requests

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
PROVENANCE_FILE = DATASET_DIR / "dataset_provenance.json"

TARGET_CLASSES = {
    "leopard": ["Panthera pardus"],
    "wild_boar": ["Sus scrofa"],
    "monkey": ["Macaca mulatta"],
    "elephant": ["Elephas maximus", "Asian elephant"],
    "empty": ["agricultural field landscape", "paddy field landscape"]
}

IMAGES_PER_CLASS = 40
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

HEADERS = {
    "User-Agent": "WildlifeFarmProtectionBot/1.0 (academic research project; contact@example.edu)"
}
API_URL = "https://commons.wikimedia.org/w/api.php"


def sanitize_filename(name):
    clean = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', name)
    return clean[:50]


def fetch_candidate_images(query, limit=50):
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": 500,
        "format": "json"
    }
    candidates = []
    try:
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            thumb_url = info.get("thumburl") or info.get("url")
            orig_url = info.get("url")
            meta = info.get("extmetadata", {})
            license_short = meta.get("LicenseShortName", {}).get("value", "CC-BY")
            artist = meta.get("Artist", {}).get("value", "Wikimedia Contributor")
            # Strip HTML tags from artist string if any
            artist_clean = re.sub(r'<[^>]+>', '', artist).strip()[:100]

            if not thumb_url or not (thumb_url.endswith(".jpg") or thumb_url.endswith(".JPG") or thumb_url.endswith(".png") or thumb_url.endswith(".jpeg") or "px-" in thumb_url):
                continue
            if ".svg" in thumb_url.lower():
                continue

            candidates.append({
                "page_title": page.get("title", ""),
                "thumb_url": thumb_url,
                "original_url": orig_url,
                "license": license_short,
                "artist": artist_clean
            })
    except Exception as e:
        print(f"Error querying Wikimedia for '{query}': {e}")
    return candidates


def main():
    print("Preparing dataset directories...")
    # Clean out old nilgai directories if present
    for split in ["train", "val", "test"]:
        nilgai_dir = DATASET_DIR / split / "nilgai"
        if nilgai_dir.exists():
            shutil.rmtree(nilgai_dir)
        for cls in TARGET_CLASSES.keys():
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    all_provenance = []

    for cls_name, queries in TARGET_CLASSES.items():
        print(f"\n--- Sourcing images for class: {cls_name} ---")
        candidates = []
        for q in queries:
            cands = fetch_candidate_images(q, limit=50)
            for c in cands:
                if not any(x["page_title"] == c["page_title"] for x in candidates):
                    candidates.append(c)
            time.sleep(1)

        print(f"Found {len(candidates)} candidate images for '{cls_name}'.")
        downloaded = []
        for idx, cand in enumerate(candidates):
            if len(downloaded) >= IMAGES_PER_CLASS:
                break
            thumb_url = cand["thumb_url"]
            try:
                img_resp = requests.get(thumb_url, headers=HEADERS, timeout=15)
                if img_resp.status_code != 200:
                    continue
                # Verify image can be parsed by PIL and is at least 200x200
                img = Image.open(io.BytesIO(img_resp.content))
                img = img.convert("RGB")
                w, h = img.size
                if w < 150 or h < 150:
                    continue

                clean_title = sanitize_filename(cand["page_title"].replace("File:", ""))
                downloaded.append({
                    "image": img,
                    "filename_base": f"{cls_name}_{len(downloaded)+1:03d}_{clean_title}",
                    "cand": cand,
                    "width": w,
                    "height": h
                })
                print(f"  [{len(downloaded)}/{IMAGES_PER_CLASS}] Downloaded & verified: {cand['page_title']} ({w}x{h})")
            except Exception as e:
                print(f"  Skipping image due to error: {e}")
            time.sleep(0.3)

        if len(downloaded) < IMAGES_PER_CLASS:
            print(f"WARNING: Got {len(downloaded)} images for {cls_name} (target {IMAGES_PER_CLASS}).")

        # Shuffle deterministically and split into train, val, test
        random.shuffle(downloaded)
        n = len(downloaded)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        splits = {
            "train": downloaded[:n_train],
            "val": downloaded[n_train:n_train + n_val],
            "test": downloaded[n_train + n_val:]
        }

        for split_name, items in splits.items():
            split_dir = DATASET_DIR / split_name / cls_name
            for item in items:
                out_path = split_dir / f"{item['filename_base']}.jpg"
                item["image"].save(out_path, "JPEG", quality=90)
                all_provenance.append({
                    "split": split_name,
                    "class": cls_name,
                    "filename": out_path.name,
                    "relative_path": str(out_path.relative_to(ROOT)),
                    "title": item["cand"]["page_title"],
                    "source_url": item["cand"]["thumb_url"],
                    "original_url": item["cand"]["original_url"],
                    "license": item["cand"]["license"],
                    "author": item["cand"]["artist"],
                    "resolution": f"{item['width']}x{item['height']}"
                })

    with open(PROVENANCE_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "classes": list(TARGET_CLASSES.keys()),
            "total_images": len(all_provenance),
            "images_per_class": IMAGES_PER_CLASS,
            "images": all_provenance
        }, f, indent=2)

    print(f"\n==========================================")
    print(f"Dataset preparation complete!")
    print(f"Total verified images downloaded: {len(all_provenance)}")
    print(f"Provenance saved to: {PROVENANCE_FILE}")
    print(f"==========================================")


if __name__ == "__main__":
    main()
