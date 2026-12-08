"""
download_dataset.py
====================

Downloads the publicly available Kannada-English code-mixed sentiment analysis
dataset from the DravidianCodeMix GitHub repository.

Repository: https://github.com/Dravidian-NLP/DravidianCodeMix

License: The dataset is released under the terms of the DravidianCodeMix
project. Users should review the LICENSE file in the repository before use.

If automatic download fails, this script prints manual download instructions
and falls back to a small built-in seed dataset so the rest of the pipeline
can still be exercised (clearly marked as seed data, NOT real training data).
"""

from __future__ import annotations

import os
import sys
import csv
import logging
from pathlib import Path
from typing import Optional, List, Dict

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Candidate dataset URLs (tried in order).  The DravidianCodeMix repository
# organises datasets by language/task; these are the most common locations
# for the Kannada-English code-mixed sentiment TSV/CSV files.
CANDIDATE_URLS: List[str] = [
    # Kannada-English code-mixed sentiment (DravidianCodeMix main repo)
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/Kannada-English/train.tsv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/kannada-english/train.tsv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/Kannada-English/train.csv",
    "https://raw.githubusercontent.com/Dravidian-NLP/DravidianCodeMix/main/kannada-english/train.csv",
    # Alternate sentiment-analysis subfolder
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


def _looks_like_sentiment_file(path: Path) -> bool:
    """Heuristic: file has a text column and a sentiment/label column."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            sample = f.read(4096)
        # detect delimiter
        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(sample, delimiters="\t,")
        except csv.Error:
            dialect = csv.excel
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
    # Positive variants
    for v in ["positive", "pos", "1", "good", "happy", "p", "+"]:
        mapping[v] = "Positive"
    # Negative variants
    for v in ["negative", "neg", "0", "bad", "sad", "n", "-"]:
        mapping[v] = "Negative"
    # Neutral variants
    for v in ["neutral", "neu", "2", "okay", "ok", "average", "u", "0"]:
        mapping[v] = "Neutral"

    def norm(val: str) -> str:
        key = val.strip().lower()
        return mapping.get(key, val)

    df["sentiment"] = df["sentiment"].apply(norm)
    # Keep only the three target categories; drop anything else
    valid = {"Positive", "Negative", "Neutral"}
    before = len(df)
    df[:] = df[df["sentiment"].isin(valid)].copy()
    dropped = before - len(df)
    if dropped:
        logging.info(
            "Dropped %d records with non-target sentiment labels (kept Positive/Negative/Neutral only)",
            dropped,
        )


def save_seed_dataset(path: Path) -> None:
    """Save the small built-in seed dataset (clearly marked as seed data)."""
    import pandas as pd

    df = pd.DataFrame(SEED_DATA, columns=["text", "sentiment"])
    # Add a source column so it is unmistakably seed data
    df["source"] = "seed"
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"[INFO] Saved built-in seed dataset to {path} ({len(df)} records)")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 60)
    print("Kannada-English Code-Mixed Sentiment - Dataset Downloader")
    print("=" * 60)
    print(f"Raw data directory: {RAW_DIR}")
    print()

    # Try automatic download from candidate URLs
    downloaded_path: Optional[Path] = None
    for url in CANDIDATE_URLS:
        filename = url.split("/")[-1]
        dest = RAW_DIR / filename
        print(f"[TRY] {url}")
        if download_file(url, dest):
            if _looks_like_sentiment_file(dest):
                print(f"[OK]  Valid dataset saved: {dest}")
                downloaded_path = dest
                break
            else:
                print(f"[SKIP] Downloaded file does not look like a sentiment dataset: {dest}")
                dest.unlink(missing_ok=True)
        else:
            dest.unlink(missing_ok=True)

    if downloaded_path is not None:
        df = load_dataset(downloaded_path)
        if df is not None:
            normalize_labels(df)
            processed_path = Path(__file__).resolve().parent / "data" / "processed" / "train_normalized.csv"
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(processed_path, index=False, encoding="utf-8")
            print(f"\n[SUCCESS] Dataset ready: {processed_path}")
            print(f"          Records: {len(df)}")
            print(f"          Class distribution:\n{df['sentiment'].value_counts().to_string()}")
            return 0
        else:
            print("[WARN] Downloaded file could not be parsed as a sentiment dataset.")

    # Automatic download failed — fall back to seed dataset
    print("\n[INFO] Automatic download failed or no valid dataset found.")
    print("       Falling back to built-in seed dataset (for pipeline testing only).")
    print("       This seed data is NOT real training data.")
    print()
    print("MANUAL DOWNLOAD INSTRUCTIONS:")
    print("  1. Visit: https://github.com/Dravidian-NLP/DravidianCodeMix")
    print("  2. Locate the Kannada-English code-mixed sentiment dataset")
    print("     (CSV or TSV format with text and sentiment/label columns).")
    print("  3. Download the file and place it in:")
    print(f"     {RAW_DIR}")
    print("  4. Re-run this script, or point train.py at the file manually.")
    print()

    seed_path = RAW_DIR / "seed_dataset.csv"
    save_seed_dataset(seed_path)
    processed_path = Path(__file__).resolve().parent / "data" / "processed" / "train_normalized.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    df = pd.read_csv(seed_path)
    df.to_csv(processed_path, index=False, encoding="utf-8")
    print(f"[INFO] Seed dataset copied to {processed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())