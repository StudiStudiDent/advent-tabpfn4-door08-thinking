"""
Download volcano eruption data from multiple public sources.

Datasets:
1. Smithsonian GVP via GitHub mirror — eruptions.csv (~800 rows, eruption intensity)
2. UCI / Kaggle volcano dataset as fallback
3. UCI Breast Cancer + Pima Diabetes for contrast (sklearn built-in)

Target for volcano: vei (Volcanic Explosivity Index, 0–8 scale, ordinal regression)
"""
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Smithsonian GVP data via public GitHub mirror
VOLCANO_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-05-12/eruptions.csv"
VOLCANO_META_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-05-12/volcano.csv"
EVENTS_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-05-12/events.csv"


def download_volcano() -> Path:
    out = DATA_DIR / "eruptions.csv"
    if out.exists():
        print(f"Already downloaded: {out}")
    else:
        print("Downloading Smithsonian GVP eruptions...")
        urllib.request.urlretrieve(VOLCANO_URL, out)

    df = pd.read_csv(out)
    df_valid = df[df["vei"].notna()]
    print(f"  Eruptions total: {len(df):,}  With VEI: {len(df_valid):,}")
    print(f"  VEI distribution:\n{df_valid['vei'].value_counts().sort_index()}")

    # Also download volcano metadata for join
    meta = DATA_DIR / "volcano_meta.csv"
    if not meta.exists():
        urllib.request.urlretrieve(VOLCANO_META_URL, meta)

    events = DATA_DIR / "events.csv"
    if not events.exists():
        urllib.request.urlretrieve(EVENTS_URL, events)

    return out


def download_contrast_datasets() -> None:
    """Small UCI datasets for Thinking contrast experiments."""
    from sklearn.datasets import load_breast_cancer, load_diabetes  # type: ignore

    bc = load_breast_cancer(as_frame=True)
    bc_df = bc.frame
    bc_df.to_csv(DATA_DIR / "breast_cancer.csv", index=False)
    print(f"  Breast Cancer: {len(bc_df):,} rows, {bc_df.shape[1]} cols")

    # Pima Diabetes from URL (sklearn diabetes is regression, not Pima)
    pima_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
    pima_path = DATA_DIR / "pima_diabetes.csv"
    if not pima_path.exists():
        cols = ["pregnancies","glucose","blood_pressure","skin_thickness",
                "insulin","bmi","diabetes_pedigree","age","outcome"]
        df = pd.read_csv(pima_url, header=None, names=cols)
        df.to_csv(pima_path, index=False)
    df = pd.read_csv(pima_path)
    print(f"  Pima Diabetes: {len(df):,} rows, {df.shape[1]} cols")


if __name__ == "__main__":
    download_volcano()
    print("\nDownloading contrast datasets (UCI)...")
    download_contrast_datasets()
    print("\nAll done.")
