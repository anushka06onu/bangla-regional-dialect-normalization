"""
Step 5: two-sided Wilcoxon signed-rank test on sentence BLEU, Rule+mBART (S8) against mBART-50 (S5),
initial setting, text as saved. Prints W, Z, p, the number of nonzero differences and the rank-biserial correlation.
"""

import os

import numpy as np
import pandas as pd
import sacrebleu
from scipy.stats import rankdata, wilcoxon

import config


def sentence_scores(file_name):
    df = pd.read_csv(os.path.join(config.DRIVE_ROOT, file_name), keep_default_na=False)
    return np.array([round(sacrebleu.sentence_bleu(str(p), [str(r)]).score, 4) for r, p in zip(df[config.TARGET_COL], df["prediction"])])


def main():
    d = sentence_scores("predictions_ensemble_rule_mbart50.csv") - sentence_scores("predictions_mbart50.csv")
    d = np.round(d, 8)  # equal differences must tie exactly
    d = d[d != 0]
    test = wilcoxon(d, alternative="two-sided", method="approx")
    ranks = rankdata(np.abs(d))
    up, down = ranks[d > 0].sum(), ranks[d < 0].sum()
    print(f"W = {test.statistic:,.1f}, |Z| = {abs(test.zstatistic):.2f}, p = {test.pvalue:.3g}, "
          f"nonzero differences = {len(d)}, rank-biserial = {(up - down) / (up + down):.3f}")


if __name__ == "__main__":
    main()
