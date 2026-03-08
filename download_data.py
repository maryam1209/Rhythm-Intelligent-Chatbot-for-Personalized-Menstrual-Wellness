"""
pipeline/download_data.py
=========================
Downloads all datasets:
  1. ChatDoctor-HealthCareMagic-100k  (Hugging Face)
  2. MedQuad-MedicalQnADataset        (Hugging Face)
  3. medical_meadow_health_advice     (Hugging Face)
  4. MENST Menstrual Health Dataset   (Hugging Face — CSV direct download)
  5. PCOS Dataset                     (Harvard Dataverse)
"""

import os
import sys
import requests
import pandas as pd
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

RAW_HF  = PROJECT_ROOT / "data/raw/huggingface"
RAW_HAR = PROJECT_ROOT / "data/raw/harvard_pcos"
RAW_HF.mkdir(parents=True, exist_ok=True)
RAW_HAR.mkdir(parents=True, exist_ok=True)


# ── 1–3. Hugging Face datasets ───────────────────────────────────────────────

HF_DATASETS = [
    {"id": "lavita/ChatDoctor-HealthCareMagic-100k", "name": "chatdoctor_100k",  "split": "train"},
    {"id": "keivalya/MedQuad-MedicalQnADataset",     "name": "medquad",          "split": "train"},
    {"id": "medalpaca/medical_meadow_health_advice",  "name": "medical_meadow",   "split": "train"},
]


def download_hf_datasets():
    for ds in HF_DATASETS:
        out = RAW_HF / f"{ds['name']}.parquet"
        if out.exists():
            print(f"  [SKIP] {ds['name']} already downloaded.")
            continue
        print(f"  [DOWNLOAD] {ds['id']} ...")
        try:
            df = load_dataset(ds["id"], split=ds["split"], trust_remote_code=True).to_pandas()
            df.to_parquet(out, index=False)
            print(f"    ✓ {len(df):,} rows → {out}")
        except Exception as e:
            print(f"    ✗ Failed: {e}")


# ── 4. MENST dataset (direct CSV — HF loader has column mismatch bug) ────────
# Columns: Question, Answer, Age Group, Region, Topic, Keywords, Document Id, LLM Used, Set
# Bug: training2K.csv has 'Region ' (trailing space) instead of 'Region'
# We download raw CSVs and fix schema ourselves in clean_and_filter.py

MENST_FILES = [
    {
        "url":  "https://huggingface.co/datasets/proadhikary/MENST/resolve/main/training2K.csv",
        "name": "menst_training2k.csv",
    },
    {
        "url":  "https://huggingface.co/datasets/proadhikary/MENST/resolve/main/test500.csv",
        "name": "menst_test500.csv",
    },
]


def download_menst():
    out_dir = RAW_HF / "menst"
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rhythm-ResearchApp/1.0"}

    for fc in MENST_FILES:
        out = out_dir / fc["name"]
        if out.exists():
            print(f"  [SKIP] {fc['name']} already downloaded.")
            continue
        print(f"  [DOWNLOAD] MENST: {fc['name']} ...")
        try:
            r = requests.get(fc["url"], headers=headers, timeout=60, stream=True)
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(out, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
                    bar.update(len(chunk))
            print(f"    ✓ Saved → {out}")
        except Exception as e:
            print(f"    ✗ Failed: {e}")
            print(f"    → Download manually: https://huggingface.co/datasets/proadhikary/MENST/tree/main")
            print(f"    → Save to: data/raw/huggingface/menst/")


# ── 5. Harvard Dataverse PCOS ────────────────────────────────────────────────

HARVARD_FILES = [
    {
        "url":  "https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/BDWLHZ/PCOS_data_without_infertility.xlsx",
        "name": "pcos_data_without_infertility.xlsx",
    },
    {
        "url":  "https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/BDWLHZ/PCOS_data_with_infertility.xlsx",
        "name": "pcos_data_with_infertility.xlsx",
    },
]


def download_harvard_pcos():
    headers = {"User-Agent": "Rhythm-ResearchApp/1.0"}
    for fc in HARVARD_FILES:
        out = RAW_HAR / fc["name"]
        if out.exists():
            print(f"  [SKIP] {fc['name']} already downloaded.")
            continue
        print(f"  [DOWNLOAD] Harvard PCOS: {fc['name']} ...")
        try:
            r = requests.get(fc["url"], headers=headers, timeout=60, stream=True)
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(out, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
                    bar.update(len(chunk))
            print(f"    ✓ Saved → {out}")
        except Exception as e:
            print(f"    ✗ {e}")
            readme = RAW_HAR / "DOWNLOAD_INSTRUCTIONS.md"
            readme.write_text(
                "# Harvard PCOS Data\n\n"
                "Download from: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/BDWLHZ\n"
                "Place xlsx files in: data/raw/harvard_pcos/\n\n"
                "Citation: Kottarathil, Prasoon (2020). PCOS. Harvard Dataverse. doi:10.7910/DVN/BDWLHZ\n"
            )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("RHYTHM — Data Download Pipeline")
    print("=" * 60)

    print("\n[1/4] Hugging Face general medical datasets...")
    download_hf_datasets()

    print("\n[2/4] MENST Menstrual Health Dataset...")
    download_menst()

    print("\n[3/4] Harvard Dataverse PCOS data...")
    download_harvard_pcos()

    print("\n✅ Downloads complete.")
    print("   Next: python pipeline/clean_and_filter.py")
