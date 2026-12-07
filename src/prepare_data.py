"""Clean the compact Crowdflower search relevance CSV."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "train.csv"
DEST = ROOT / "data" / "processed" / "products.csv"


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Download train.csv as {SOURCE}. Instructions are in README.md.")
    raw = pd.read_csv(SOURCE)
    needed = {"query", "product_title", "median_relevance"}
    if missing := needed - set(raw.columns):
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    keep = [c for c in ["id", "query", "product_title", "product_description", "median_relevance"] if c in raw.columns]
    data = raw[keep].copy()
    data["query"] = data["query"].fillna("").astype(str).str.strip()
    data["product_title"] = data.product_title.fillna("").astype(str).str.strip()
    if "product_description" not in data:
        data["product_description"] = ""
    data["product_description"] = data.product_description.fillna("").astype(str)
    data["grade"] = pd.to_numeric(data.median_relevance, errors="coerce")
    data = data.dropna(subset=["grade"])
    data = data[data["query"].ne("") & data.product_title.ne("")]
    data["grade"] = data.grade.astype(int)
    data["gain"] = data.grade - 1
    data["high_relevance"] = (data.grade >= 3).astype(int)
    data = data.drop_duplicates(["query", "product_title"], keep="first")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DEST, index=False)

    print(f"Saved {len(data):,} cleaned rows across {data['query'].nunique():,} queries to {DEST}")
    print("Relevance grades:")
    print(data.grade.value_counts().sort_index().to_string())
    print(f"Rows missing titles after cleaning: {(data.product_title == '').sum():,}")


if __name__ == "__main__":
    main()
