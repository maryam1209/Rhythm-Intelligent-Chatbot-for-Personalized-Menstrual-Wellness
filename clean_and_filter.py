"""
pipeline/clean_and_filter.py
============================
Reads raw datasets, filters for women's/menstrual health,
cleans and deduplicates, then writes:
  data/processed/qa_cleaned.jsonl
  data/processed/pcos_symptoms.csv
  data/processed/cycle_stats.csv
"""

import json, re, os, sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

RAW_HF  = PROJECT_ROOT / "data/raw/huggingface"
RAW_HAR = PROJECT_ROOT / "data/raw/harvard_pcos"
PROC    = PROJECT_ROOT / "data/processed"
PROC.mkdir(parents=True, exist_ok=True)

# ── Topic filter ──────────────────────────────────────────────────────────────

INCLUDE_KW = [
    "menstrual","menstruation","period","periods","cycle","ovulat","luteal",
    "follicular","uterus","uterine","endometrium","cramp","cramping",
    "dysmenorrhea","amenorrhea","oligomenorrhea","menorrhagia","spotting",
    "progesterone","estrogen","oestrogen","hormonal","hormone",
    "pcos","polycystic","endometriosis","adenomyosis","fibroids","fibroid",
    "ovarian","cervical","vaginal","vulvar","pelvic","pap smear",
    "contraception","birth control","iud","fertility","infertility","ovary",
    "pregnancy","prenatal","postpartum","menopause","perimenopause",
    "pmdd","pms","premenstrual","breast health","mammogram",
    "iron deficiency","anaemia","anemia","thyroid","prolactin",
    "testosterone","androgens","hirsutism","bloating","mood swing",
    "fatigue women","vitamin d women","folic acid",
    "hi","hello","hey","how","what","why","when","can you",
    "i feel","i have","i am","my","tell me","explain","should i",
]

EXCLUDE_KW = [
    "suicide","self harm","self-harm","overdose","cutting",
    "anorexia tips","how to purge","laxative abuse",
    "drug abuse","illegal drug","recreational drug",
]

TAG_MAP = {
    "menstrual_cycle": ["period","menstrual","cycle","ovulation","luteal","follicular"],
    "pcos":            ["pcos","polycystic"],
    "endometriosis":   ["endometriosis","adenomyosis"],
    "pain":            ["cramp","dysmenorrhea","pain","pelvic pain"],
    "mood":            ["pms","pmdd","mood","anxiety","depression"],
    "nutrition":       ["iron","calcium","vitamin","nutrition","diet","food"],
    "fertility":       ["fertility","infertility","ovulate","conception"],
    "hormones":        ["estrogen","progesterone","testosterone","hormone"],
    "contraception":   ["contraception","birth control","iud","pill"],
    "pregnancy":       ["pregnancy","prenatal","postpartum"],
    "menopause":       ["menopause","perimenopause"],
    "fibroids":        ["fibroid","fibroids"],
    "thyroid":         ["thyroid","hypothyroid","hyperthyroid"],
    "flow":            ["heavy flow","light flow","spotting","clot","heavy period"],
}

MENST_TOPIC_TAGS = {
    "Irregular Periods":     ["menstrual_cycle","pain"],
    "Normal Menstruation":   ["menstrual_cycle","hormones"],
    "PCOS":                  ["pcos","hormones"],
    "PMS":                   ["mood","menstrual_cycle"],
    "Anatomy":               ["menstrual_cycle"],
    "Pregnancy":             ["pregnancy","fertility"],
    "Menopause":             ["menopause","hormones"],
    "Myths":                 ["menstrual_cycle"],
    "Lifestyle":             ["nutrition"],
    "Support":               ["mood"],
    "Society":               ["menstrual_cycle"],
    "Abnormal Menstruation": ["pain","flow","menstrual_cycle"],
}


def _ok(text):
    t = text.lower()
    if any(e in t for e in EXCLUDE_KW):
        return False
    return any(k in t for k in INCLUDE_KW)


def _tags(text):
    t = text.lower()
    return [tag for tag, kws in TAG_MAP.items() if any(k in t for k in kws)]


def _clean(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"http\S+", "", text)
    return text.replace("\u2019","'").replace("\u201c",'"').replace("\u201d",'"').strip()


def _col_map(df):
    m = {}
    for c in df.columns:
        if c.lower() in ["input","question","instruction"]:
            m["q"] = c
        elif c.lower() in ["output","answer","response"]:
            m["a"] = c
    return m


# ── HF datasets ───────────────────────────────────────────────────────────────

def _process_parquet(fname, source_name, source_url):
    p = RAW_HF / fname
    if not p.exists():
        print(f"  [SKIP] {fname} not found.")
        return []
    print(f"  [PROCESS] {fname} ...")
    df  = pd.read_parquet(p)
    cm  = _col_map(df)
    if "q" not in cm or "a" not in cm:
        print(f"    ✗ Cannot map columns: {list(df.columns)}")
        return []
    recs = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"    filtering"):
        q = _clean(str(row[cm["q"]]))
        a = _clean(str(row[cm["a"]]))
        if len(q) < 10 or len(a) < 20 or not _ok(q + " " + a):
            continue
        recs.append({"question": q, "answer": a, "source": source_name,
                     "source_url": source_url, "topic_tags": _tags(q + " " + a),
                     "metadata": {}})
    print(f"    ✓ {len(recs):,} kept")
    return recs


# ── MENST ─────────────────────────────────────────────────────────────────────

def process_menst():
    menst_dir = RAW_HF / "menst"
    if not menst_dir.exists():
        print("  [SKIP] MENST directory not found.")
        return []
    csvs = list(menst_dir.glob("*.csv"))
    if not csvs:
        print("  [SKIP] No MENST CSV files found.")
        return []

    print(f"  [PROCESS] MENST ({len(csvs)} CSV files)...")
    dfs = []
    for p in csvs:
        try:
            df = pd.read_csv(p, encoding="utf-8", on_bad_lines="skip")
            # Fix known column bugs: strip trailing spaces from all column names
            df.columns = [c.strip() for c in df.columns]
            # Add missing columns with empty values
            for col in ["Topic","Region","Age Group","Keywords","Document Id","LLM Used"]:
                if col not in df.columns:
                    df[col] = ""
            dfs.append(df)
            print(f"    Loaded {len(df):,} rows — {p.name}")
        except Exception as e:
            print(f"    ✗ {p.name}: {e}")

    if not dfs:
        return []

    combined = pd.concat(dfs, ignore_index=True)
    recs = []
    for _, row in tqdm(combined.iterrows(), total=len(combined), desc="    MENST filtering"):
        q = _clean(str(row.get("Question", "")))
        a = _clean(str(row.get("Answer", "")))
        if len(q) < 5 or len(a) < 10:
            continue
        topic    = str(row.get("Topic", "")).strip()
        keywords = str(row.get("Keywords", "")).strip()
        age_grp  = str(row.get("Age Group", "")).strip()
        region   = str(row.get("Region", "")).strip()
        doc_id   = str(row.get("Document Id", "")).strip()
        tags     = MENST_TOPIC_TAGS.get(topic, ["menstrual_cycle"])
        recs.append({
            "question":   q,
            "answer":     a,
            "source":     "MENST-MenstrualHealth",
            "source_url": "https://huggingface.co/datasets/proadhikary/MENST",
            "topic_tags": tags,
            "metadata": {
                "topic":     topic,
                "keywords":  keywords,
                "age_group": age_grp,
                "region":    region,
                "doc_id":    doc_id,
                "dataset":   "MENST",
            },
        })
    print(f"    ✓ {len(recs):,} MENST Q&A pairs kept")
    return recs


# ── Harvard PCOS ──────────────────────────────────────────────────────────────

PCOS_COL_MAP = {
    "Age (yrs)": "age", "BMI": "bmi",
    "Cycle(R/I)": "cycle_regularity", "Cycle length(days)": "cycle_length_days",
    "Weight gain(Y/N)": "weight_gain", "hair growth(Y/N)": "hair_growth",
    "Skin darkening (Y/N)": "skin_darkening", "Hair loss(Y/N)": "hair_loss",
    "Pimples(Y/N)": "pimples", "Reg.Exercise(Y/N)": "regular_exercise",
    "Follicle No. (L)": "follicle_count_left", "Follicle No. (R)": "follicle_count_right",
    "Endometrium (mm)": "endometrium_mm", "PCOS (Y/N)": "pcos_diagnosis",
    "FSH(mIU/mL)": "fsh", "LH(mIU/mL)": "lh", "FSH/LH": "fsh_lh_ratio",
    "AMH(ng/mL)": "amh", "PRL(ng/mL)": "prolactin",
    "TSH (mIU/L)": "tsh", "Weight (Kg)": "weight_kg",
    "Waist:Hip Ratio": "waist_hip_ratio",
}


def process_harvard_pcos():
    dfs = []
    for fname in ["pcos_data_without_infertility.xlsx","pcos_data_with_infertility.xlsx"]:
        p = RAW_HAR / fname
        if not p.exists():
            print(f"  [SKIP] {fname}")
            continue
        try:
            df = pd.read_excel(p)
            df["source_file"] = fname
            dfs.append(df)
            print(f"  Loaded {len(df):,} rows — {fname}")
        except Exception as e:
            print(f"  ✗ {e}")

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)
    rename   = {k: v for k, v in PCOS_COL_MAP.items() if k in combined.columns}
    combined = combined.rename(columns=rename)
    keep     = [v for v in rename.values() if v in combined.columns] + ["source_file"]
    combined = combined[[c for c in keep if c in combined.columns]]

    for col in combined.columns:
        if combined[col].dtype == object:
            combined[col] = combined[col].map({"Y":1,"N":0,1:1,0:0,"1":1,"0":0}).fillna(combined[col])

    if "pcos_diagnosis" in combined.columns:
        combined = combined.dropna(subset=["pcos_diagnosis"])

    if "cycle_length_days" in combined.columns and "pcos_diagnosis" in combined.columns:
        stats = combined.groupby("pcos_diagnosis")["cycle_length_days"].describe()
        stats.index = stats.index.map({0:"non_pcos", 1:"pcos"})
        stats.to_csv(PROC / "cycle_stats.csv")
        print(f"  ✓ Cycle stats → data/processed/cycle_stats.csv")

    combined.to_csv(PROC / "pcos_symptoms.csv", index=False)
    print(f"  ✓ PCOS data → data/processed/pcos_symptoms.csv ({len(combined):,} rows)")


# ── Deduplicate ───────────────────────────────────────────────────────────────

def deduplicate(records):
    seen, unique = set(), []
    for r in records:
        key = r["question"][:120].lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("RHYTHM — Clean & Filter Pipeline")
    print("=" * 60)

    all_records = []

    print("\n[HF 1/3] ChatDoctor...")
    all_records.extend(_process_parquet(
        "chatdoctor_100k.parquet",
        "ChatDoctor-HealthCareMagic-100k",
        "https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k",
    ))

    print("\n[HF 2/3] MedQuad...")
    all_records.extend(_process_parquet(
        "medquad.parquet",
        "MedQuad-NIH",
        "https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset",
    ))

    print("\n[HF 3/3] Medical Meadow...")
    all_records.extend(_process_parquet(
        "medical_meadow.parquet",
        "MedAlpaca-HealthAdvice",
        "https://huggingface.co/datasets/medalpaca/medical_meadow_health_advice",
    ))

    print("\n[HF 4/4] MENST Menstrual Health Dataset...")
    all_records.extend(process_menst())

    print(f"\n[DEDUP] Before: {len(all_records):,}")
    all_records = deduplicate(all_records)
    print(f"        After:  {len(all_records):,}")

    # Show MENST contribution
    menst_count = sum(1 for r in all_records if r["source"] == "MENST-MenstrualHealth")
    print(f"        MENST records: {menst_count:,}")

    out = PROC / "qa_cleaned.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✓ Saved {len(all_records):,} Q&A pairs → {out}")

    print("\n[HARVARD] Processing PCOS data...")
    process_harvard_pcos()

    print("\n✅ Clean & filter complete.")
    print("   Next: python pipeline/embed_and_index.py")
