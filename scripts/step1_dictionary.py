"""Step 1: word dictionary learned from the training split (S1)."""

import os
import pandas as pd
from collections import Counter, defaultdict

import config
import common_eval


def build_dictionary(train_df):
    """
    Build a simple word-level dictionary from the training data.
    """

    counts = defaultdict(Counter)

    for _, row in train_df.iterrows():

        src_words = str(row[config.SOURCE_COL]).split()
        tgt_words = str(row[config.TARGET_COL]).split()

        if len(src_words) == len(tgt_words) and len(src_words) > 0:

            for s, t in zip(src_words, tgt_words):
                counts[s][t] += 1

    lookup = {
        src: counter.most_common(1)[0][0]
        for src, counter in counts.items()
    }

    return lookup


def translate(sentence, lookup):

    words = str(sentence).split()

    return " ".join(
        lookup.get(word, word)
        for word in words
    )


def main():

    train_df = pd.read_csv(
        os.path.join(config.SPLIT_DIR, "train.csv")
    )

    test_df = pd.read_csv(
        os.path.join(config.SPLIT_DIR, "test.csv")
    )

    lookup = build_dictionary(train_df)

    print(f"Dictionary built with {len(lookup)} mappings.")

    predictions = [
        translate(sentence, lookup)
        for sentence in test_df[config.SOURCE_COL]
    ]

    references = test_df[config.TARGET_COL].astype(str).tolist()

    metrics = common_eval.compute_metrics(
        predictions,
        references
    )

    common_eval.log_result(
        model_name="Tier1_RuleBased_Dictionary",
        metrics=metrics,
        notes=f"{len(lookup)} word mappings learned from training data."
    )

    # ==========================
    # Save predictions
    # ==========================

    SAVE_PATH = os.path.join(config.DRIVE_ROOT, "predictions_tier1_rulebased.csv")

    test_df["prediction"] = predictions

    test_df.to_csv(
        SAVE_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nPredictions saved successfully!")
    print(SAVE_PATH)


if __name__ == "__main__":
    main()
