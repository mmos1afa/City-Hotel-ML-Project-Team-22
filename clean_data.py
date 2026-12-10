"""Leakage-free data cleaning for the City Hotel (H2) dataset.

All operations here are strictly row-wise or constant-value transformations.
Statistical imputations (such as median imputation for ``Children``) are
intentionally deferred to the scikit-learn ``Pipeline`` so they are fitted
exclusively on each training fold / training split.
"""

from pathlib import Path
import pandas as pd


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Apply constant-only missing-value cleaning without global statistics.

    - ``Children``: missing values are intentionally preserved as ``NaN`` so
      ``SimpleImputer`` inside the ML pipeline fits exclusively on training data.
    - ``Country``: missing values are replaced with the constant ``"Unknown"``.
    - ``Agent`` / ``Company``: literal ``"NULL"`` / missing placeholders are
      replaced with the constant ``"Unknown"``.
    """
    df = df.copy()

    print("===== BEFORE CLEANING =====")
    print("Missing Children (preserved for pipeline):", int(df["Children"].isna().sum()))
    print("Missing Country:", int(df["Country"].isna().sum()))

    # Constant-value replacements only (no dataset-level statistics)
    df["Country"] = df["Country"].fillna("Unknown").astype(str).str.strip()
    df.loc[df["Country"].isin(["", "NULL", "nan"]), "Country"] = "Unknown"

    for column in ("Agent", "Company"):
        cleaned = df[column].fillna("Unknown").astype(str).str.strip()
        cleaned = cleaned.replace({"NULL": "Unknown", "": "Unknown", "nan": "Unknown"})
        df[column] = cleaned

    print("\n===== AFTER CLEANING =====")
    print("Missing Children (still preserved):", int(df["Children"].isna().sum()))
    print("Missing Country:", int(df["Country"].isna().sum()))
    print("Agent Unknown:", int((df["Agent"] == "Unknown").sum()))
    print("Company Unknown:", int((df["Company"] == "Unknown").sum()))

    return df


def remove_zero_guest_bookings(df: pd.DataFrame) -> pd.DataFrame:
    """Remove bookings with zero total guests without mutating ``Children`` NaNs."""
    df = df.copy()
    total_guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]

    print("Rows before zero-guest filter:", len(df))
    df = df.loc[total_guests > 0].copy()
    print("Rows after zero-guest filter:", len(df))

    return df


def validate_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and parse ``ReservationStatusDate``."""
    df = df.copy()
    parsed_dates = pd.to_datetime(
        df["ReservationStatusDate"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    invalid_dates = df["ReservationStatusDate"].notna() & parsed_dates.isna()
    print("Invalid reservation dates:", int(invalid_dates.sum()))
    df["ReservationStatusDate"] = parsed_dates
    return df


def clean_h2_dataset(
    raw_path: Path,
    output_path: Path,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Run leakage-free cleaning on H2.csv and write a versioned cleaned CSV."""
    df = pd.read_csv(raw_path)
    print("Original rows:", len(df))

    df = clean_missing_values(df)
    df = remove_zero_guest_bookings(df)
    df = validate_dates(df)

    # Remove documented single extreme data-entry outlier (ADR = 5400)
    df = df.loc[df["ADR"] != 5400].copy()

    if drop_duplicates:
        dup_count = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()
        print("Exact duplicate rows removed:", dup_count)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\n===== FINAL CLEANED RESULTS =====")
    print("Remaining rows:", len(df))
    print("Remaining exact duplicates:", int(df.duplicated().sum()))
    print("Missing Children (preserved for pipeline):", int(df["Children"].isna().sum()))
    print("Missing Country:", int(df["Country"].isna().sum()))
    print("Maximum ADR:", df["ADR"].max())
    print("Saved versioned cleaned dataset to:", output_path)
    return df


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    raw_h2_path = project_dir / "data" / "precleaned" / "H2.csv"
    versioned_clean_path = project_dir / "data" / "cleaned" / "H2_cleaned3_v2.csv"
    clean_h2_dataset(raw_h2_path, versioned_clean_path, drop_duplicates=True)
