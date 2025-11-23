import os
import pandas as pd
from MedCode import CodeMapping

RAW_DIR = "data/raw/mimic-iii-clinical-database-1.4"

OUT_PATH = "data/aux/ndc_to_atc3.csv"

def atc4_to_atc3(atc4: str) -> str:
    """Convert ATC level-4 code to level-3 (first 4 chars)."""
    if not isinstance(atc4, str):
        return None
    atc4 = atc4.strip()
    if len(atc4) < 4:
        return None
    return atc4[:4]

# works for both the 10k and the full MIMIC-III datasets
def load_prescriptions_any_layout(raw_dir: str) -> pd.DataFrame:
    gz_path = os.path.join(raw_dir, "PRESCRIPTIONS.csv.gz")
    csv_path = os.path.join(raw_dir, "PRESCRIPTIONS.csv")

    if os.path.exists(gz_path):
        path = gz_path
    elif os.path.exists(csv_path):
        path = csv_path
    else:
        base = os.path.join(raw_dir, "PRESCRIPTIONS")
        sorted_path = os.path.join(base, "PRESCRIPTIONS_sorted.csv")
        random_path = os.path.join(base, "PRESCRIPTIONS_random.csv")

        if os.path.exists(sorted_path):
            path = sorted_path
        elif os.path.exists(random_path):
            path = random_path
        else:
            raise FileNotFoundError(
                f"Could not find PRESCRIPTIONS file in:\n"
                f"  {gz_path}\n  {csv_path}\n  {sorted_path}\n  {random_path}"
            )

    print(f"Loading PRESCRIPTIONS from: {path}")
    return pd.read_csv(path)

def main():
    prx = load_prescriptions_any_layout(RAW_DIR)

    lower_cols = [c.lower() for c in prx.columns]
    if "ndc" in lower_cols:
        ndc_col = prx.columns[lower_cols.index("ndc")]
    else:
        raise ValueError(
            f"'ndc' column not found in PRESCRIPTIONS. Columns: {prx.columns}"
        )

    ndc_series = (
        prx[ndc_col]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )
    print(f"Found {len(ndc_series)} unique non-null NDCs in PRESCRIPTIONS.")

    tool = CodeMapping("NDC10", "NDC11", "RXCUI", "ATC4")
    print("Loading MedCode mapping files (this may take a moment)...")
    tool.load()

    has_ndc10 = hasattr(tool, "NDC10_to_ATC4")
    has_ndc11 = hasattr(tool, "NDC11_to_ATC4")

    ndc_to_atc3_rows = []

    for ndc in ndc_series:
        atc4 = None

        if has_ndc10 and ndc in tool.NDC10_to_ATC4:
            atc4 = tool.NDC10_to_ATC4[ndc]
        elif has_ndc11 and ndc in tool.NDC11_to_ATC4:
            atc4 = tool.NDC11_to_ATC4[ndc]

        if atc4:
            atc3 = atc4_to_atc3(atc4)
            if atc3:
                ndc_to_atc3_rows.append({"ndc": ndc, "atc3": atc3})

    mapping_df = pd.DataFrame(ndc_to_atc3_rows).drop_duplicates()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    mapping_df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(mapping_df)} NDC→ATC3 mappings to {OUT_PATH}")


if __name__ == "__main__":
    main()
