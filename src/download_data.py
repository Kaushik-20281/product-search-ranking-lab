"""Download the compact labeled Crowdflower training CSV."""
from pathlib import Path
from urllib.request import Request, urlopen
import os

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "train.csv"
URL = "https://huggingface.co/datasets/napsternxg/kaggle_crowdflower_ecommerce_search_relevance/resolve/main/train.csv?download=true"


def main():
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Dataset already exists: {DEST} ({DEST.stat().st_size:,} bytes)")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temporary = DEST.with_suffix(".csv.part")
    request = Request(URL, headers={"User-Agent": "ProductSearchRankingLab/1.0"})
    print("Downloading the 4.91 MB labeled training CSV...")
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        size = temporary.stat().st_size
        if size < 1_000_000:
            raise RuntimeError(f"Downloaded file is unexpectedly small ({size:,} bytes).")
        os.replace(temporary, DEST)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    print(f"Saved {size:,} bytes to {DEST}")


if __name__ == "__main__":
    main()
