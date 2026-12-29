"""Step 0: cleaning and the random 80:10:10 split (seed 42)."""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_FILE, SEED, SOURCE_COL, SPLIT_DIR, TARGET_COL, TEST_FRAC, TRAIN_FRAC, VAL_FRAC

# ==========================
# Main
# ==========================

def main():

    # Read Excel file
    df = pd.read_excel(RAW_FILE)

    required = [SOURCE_COL, TARGET_COL]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing expected columns {missing}.\n"
            f"Available columns are:\n{list(df.columns)}"
        )

    before = len(df)

    # Remove missing values
    df = df.dropna(subset=required)

    # Remove duplicate sentence pairs
    df = df.drop_duplicates(subset=[SOURCE_COL, TARGET_COL])

    # Strip spaces
    df[SOURCE_COL] = df[SOURCE_COL].astype(str).str.strip()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()

    # Remove empty strings
    df = df[
        (df[SOURCE_COL].str.len() > 0) &
        (df[TARGET_COL].str.len() > 0)
    ]

    print(f"Rows before cleaning : {before}")
    print(f"Rows after cleaning  : {len(df)}")

    # ==========================
    # Train / Validation / Test Split
    # ==========================

    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - TRAIN_FRAC),
        random_state=SEED,
        shuffle=True
    )

    val_size = VAL_FRAC / (VAL_FRAC + TEST_FRAC)

    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_size,
        random_state=SEED,
        shuffle=True
    )

    os.makedirs(SPLIT_DIR, exist_ok=True)

    train_df.to_csv(os.path.join(SPLIT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLIT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLIT_DIR, "test.csv"), index=False)

    print("\nDataset Split")
    print("-----------------------------")
    print(f"Train : {len(train_df)}")
    print(f"Validation : {len(val_df)}")
    print(f"Test : {len(test_df)}")

    print(f"\nFiles saved in: {SPLIT_DIR}")


if __name__ == "__main__":
    main()
