"""
download_dataset.py
====================

Downloads a real, open-source Kannada sentiment dataset for training.

Primary source: AI4Bharat IndicSentiment (HuggingFace)
  https://huggingface.co/datasets/ai4bharat/IndicSentiment
  - data/test/kn.json  (1,000 Kannada sentiment records)
  - data/validation/kn.json (156 Kannada sentiment records)
  Each record has ENGLISH REVIEW, INDIC REVIEW (Kannada script), and LABEL
  (Positive / Negative).  License: see the HF dataset card.

Fallback: tries the DravidianCodeMix GitHub URLs (no public sentiment
dataset found there at time of writing), then a small built-in seed dataset
clearly marked as seed data (NOT real training data).

Supports CSV and TSV manual placement in data/raw/ as well.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Dict

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# HuggingFace AI4Bharat IndicSentiment Kannada files (JSONL format)
HF_KANNADA_URLS: List[str] = [
    "https://huggingface.co/datasets/ai4bharat/IndicSentiment/resolve/main/data/test/kn.json",
    "https://huggingface.co/datasets/ai4bharat/IndicSentiment/resolve/main/data/validation/kn.json",
]

# DravidianCodeMix candidate URLs (kept for reference; no public sentiment
# dataset was found at these paths at the time of writing).
DRAVIDIAN_URLS: List[str] = [
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/Kannada-English/train.tsv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/kannada-english/train.tsv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/Kannada-English/train.csv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/kannada-english/train.csv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/sentiment_analysis/kannada-english/train.tsv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/sentiment_analysis/kannada-english/train.csv",
]

EXPECTED_TEXT_COLUMNS = ["text", "sentence", "tweet", "comment", "review", "content"]
EXPECTED_LABEL_COLUMNS = ["label", "sentiment", "class", "target", "category"]

SEED_DATA = [
    # English
    ("The movie was fantastic and I loved every moment of it.", "Positive"),
    ("This product is terrible, complete waste of money.", "Negative"),
    ("It is an average film, nothing special.", "Neutral"),
    ("I really enjoyed the acting and the story.", "Positive"),
    ("Worst experience ever, would not recommend.", "Negative"),
    ("The food was okay, nothing great.", "Neutral"),
    ("Superb performance by the lead actor.", "Positive"),
    ("I hated the ending of the movie.", "Negative"),
    ("It was fine, passable entertainment.", "Neutral"),
    ("Absolutely brilliant direction and screenplay.", "Positive"),
    # Kannada Unicode
    ("ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.", "Positive"),
    ("ಈ product tumba worst ide.", "Negative"),
    ("ನಾನು tomorrow college ge hogtini.", "Neutral"),
    ("ಈ food ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.", "Positive"),
    ("Service chennagilla, waste of money.", "Negative"),
    ("Super guru, excellent acting.", "Positive"),
    ("Nanage ee phone ishta illa.", "Negative"),
    ("Today college ide.", "Neutral"),
    # Code-mixed
    ("Movie tumba chennagide!", "Positive"),
    ("Ee product tumba worst ide.", "Negative"),
    ("Naanu tomorrow college ge hogtini.", "Neutral"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _looks_like_sentiment_file(path: Path) -> bool:
    """Heuristic: file has a text column and a sentiment/label column."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            sample = f.read(4096)
        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(sample, delimiters="\t,")
        except csv.Error:
            dialect = csv.excel
        f.seek(0)
        reader = csv.reader(f, dialect)
        header = next(reader, [])
        header_lower = [h.strip().lower() for h in header]
        has_text = any(c in header_lower for c in EXPECTED_TEXT_COLUMNS)
        has_label = any(c in header_lower for c in EXPECTED_LABEL_COLUMNS)
        return has_text and has_label
    except Exception:
        return False


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    """Download a single file with a progress bar. Returns True on success."""
    try:
        with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as f, tqdm(
                desc=f"Downloading {dest.name}",
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
        return dest.exists() and dest.stat().st_size > 0
    except Exception as exc:  # noqa: BLE001
        logging.warning("Failed to download %s: %s", url, exc)
        return False


def find_text_and_label_columns(path: Path) -> tuple[Optional[str], Optional[str]]:
    """Identify text and sentiment columns from a CSV/TSV file."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            sample = f.read(8192)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="\t,")
        except csv.Error:
            dialect = csv.excel
        f.seek(0)
        reader = csv.reader(f, dialect)
        header = next(reader, [])
        header_map = {h.strip().lower(): h.strip() for h in header}
        text_col = None
        label_col = None
        for key, original in header_map.items():
            if text_col is None and key in EXPECTED_TEXT_COLUMNS:
                text_col = original
            if label_col is None and key in EXPECTED_LABEL_COLUMNS:
                label_col = original
        return text_col, label_col
    except Exception:
        return None, None


def load_dataset(path: Path) -> Optional:
    """Load a CSV/TSV dataset into a pandas DataFrame with text and label columns."""
    import pandas as pd

    text_col, label_col = find_text_and_label_columns(path)
    if text_col is None or label_col is None:
        return None
    try:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, encoding="utf-8", on_bad_lines="skip")
        df = df[[text_col, label_col]].copy()
        df.columns = ["text", "sentiment"]
        df = df.dropna(subset=["text", "sentiment"])
        df = df.drop_duplicates(subset=["text"])
        df["text"] = df["text"].astype(str).str.strip()
        df["sentiment"] = df["sentiment"].astype(str).str.strip()
        df = df[df["text"] != ""]
        return df
    except Exception as exc:  # noqa: BLE001
        logging.error("Error loading %s: %s", path, exc)
        return None


def normalize_labels(df) -> None:
    """Normalize sentiment labels to Positive / Negative / Neutral in place."""
    import pandas as pd

    mapping: Dict[str, str] = {}
    for v in ["positive", "pos", "1", "good", "happy", "p", "+"]:
        mapping[v] = "Positive"
    for v in ["negative", "neg", "0", "bad", "sad", "n", "-"]:
        mapping[v] = "Negative"
    for v in ["neutral", "neu", "2", "okay", "ok", "average", "u"]:
        mapping[v] = "Neutral"

    def norm(val: str) -> str:
        key = val.strip().lower()
        return mapping.get(key, val)

    df["sentiment"] = df["sentiment"].apply(norm)
    valid = {"Positive", "Negative", "Neutral"}
    before = len(df)
    df[:] = df[df["sentiment"].isin(valid)].copy()
    dropped = before - len(df)
    if dropped:
        logging.info(
            "Dropped %d records with non-target sentiment labels "
            "(kept Positive/Negative/Neutral only)", dropped,
        )


def save_seed_dataset(path: Path) -> None:
    """Save the small built-in seed dataset (clearly marked as seed data)."""
    import pandas as pd

    df = pd.DataFrame(SEED_DATA, columns=["text", "sentiment"])
    df["source"] = "seed"
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"[INFO] Saved built-in seed dataset to {path} ({len(df)} records)")


def download_hf_kannada() -> Optional:
    """
    Download Kannada sentiment data from AI4Bharat IndicSentiment (HuggingFace).

    Returns a pandas DataFrame with columns: text, sentiment, source
    or None on failure.
    """
    import pandas as pd

    rows: List[Dict] = []
    for url in HF_KANNADA_URLS:
        split = url.split("/")[-2]  # "test" or "validation"
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            logging.warning("Failed to download %s: %s", url, exc)
            continue

        # File is JSONL (one JSON object per line)
        for line in r.text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            english = rec.get("ENGLISH REVIEW") or ""
            english = english.strip()
            indic = rec.get("INDIC REVIEW") or ""
            indic = indic.strip()
            label = rec.get("LABEL") or ""
            label = label.strip()

            if not label:
                continue

            # Normalize label
            label_map = {
                "positive": "Positive", "negative": "Negative", "neutral": "Neutral",
            }
            label = label_map.get(label.lower(), label)

            if english:
                rows.append({
                    "text": english,
                    "sentiment": label,
                    "source": f"hf_indicsentiment_{split}_english",
                })
            if indic:
                rows.append({
                    "text": indic,
                    "sentiment": label,
                    "source": f"hf_indicsentiment_{split}_kannada",
                })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["text", "sentiment"])
    df = df.drop_duplicates(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df = df[df["text"] != ""]
    return df


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 60)
    print("Kannada-English Code-Mixed Sentiment - Dataset Downloader")
    print("=" * 60)
    print(f"Raw data directory: {RAW_DIR}")
    print()

    df: Optional = None
    source_name = ""

    # 1. Try HuggingFace AI4Bharat IndicSentiment (real open-source Kannada data)
    print("[TRY] HuggingFace AI4Bharat IndicSentiment (Kannada)")
    df = download_hf_kannada()
    if df is not None and len(df) > 0:
        source_name = "HuggingFace AI4Bharat IndicSentiment (Kannada)"
        print(f"[OK]  Downloaded {len(df)} records from {source_name}")
    else:
        print("[SKIP] No data from HuggingFace IndicSentiment")

    # 2. Try DravidianCodeMix GitHub URLs (reference; likely 404)
    if df is None or len(df) == 0:
        for url in DRAVIDIAN_URLS:
            filename = url.split("/")[-1]
            dest = RAW_DIR / filename
            print(f"[TRY] {url}")
            if download_file(url, dest):
                if _looks_like_sentiment_file(dest):
                    print(f"[OK]  Valid dataset saved: {dest}")
                    df = load_dataset(dest)
                    source_name = "DravidianCodeMix GitHub"
                    break
                else:
                    print(f"[SKIP] Not a sentiment dataset: {dest}")
                    dest.unlink(missing_ok=True)
            else:
                dest.unlink(missing_ok=True)

    # 3. Check for manually placed CSV/TSV in data/raw/
    if df is None or len(df) == 0:
        for f in sorted(RAW_DIR.iterdir()):
            if f.suffix.lower() in (".csv", ".tsv") and f.name != "seed_dataset.csv":
                print(f"[TRY] Manual file: {f}")
                candidate = load_dataset(f)
                if candidate is not None and len(candidate) > 0:
                    df = candidate
                    source_name = f"Manual file: {f.name}"
                    print(f"[OK]  Loaded {len(df)} records from {f.name}")
                    break

    # 4. Normalize labels
    if df is not None and len(df) > 0:
        normalize_labels(df)
        print(f"[INFO] Class distribution:\n{df['sentiment'].value_counts().to_string()}")

        # Save processed dataset
        processed_path = PROCESSED_DIR / "train_normalized.csv"
        df.to_csv(processed_path, index=False, encoding="utf-8")
        print(f"\n[SUCCESS] Dataset ready: {processed_path}")
        print(f"          Source: {source_name}")
        print(f"          Records: {len(df)}")
        return 0

    # 5. All automatic sources failed — fall back to seed dataset
    print("\n[INFO] Automatic download failed or no valid dataset found.")
    print("       Falling back to built-in seed dataset (for pipeline testing only).")
    print("       This seed data is NOT real training data.")
    print()
    print("MANUAL DOWNLOAD INSTRUCTIONS:")
    print("  Option A (recommended): The script automatically downloads from")
    print("      https://huggingface.co/datasets/ai4bharat/IndicSentiment")
    print("      (Kannada test + validation splits). Re-run this script.")
    print()
    print("  Option B: Place your own CSV/TSV file with text and sentiment/label")
    print("      columns in:")
    print(f"      {RAW_DIR}")
    print("      Then re-run: python download_dataset.py")
    print()
    print("  Option C: Use the built-in seed dataset below (21 records, demo only).")

    seed_path = RAW_DIR / "seed_dataset.csv"
    save_seed_dataset(seed_path)
    processed_path = PROCESSED_DIR / "train_normalized.csv"
    import pandas as pd
    df = pd.read_csv(seed_path)
    df.to_csv(processed_path, index=False, encoding="utf-8")
    print(f"[INFO] Seed dataset copied to {processed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())