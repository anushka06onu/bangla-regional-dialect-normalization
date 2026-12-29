"""
Shared evaluation utilities. Every training script (rule-based, BiLSTM, transformers, ensemble)
calls compute_metrics() and log_result() so that ALL results land in the same results.json file --
you never have to re-run a model just to get one more number.
"""

import json
import os
from collections import defaultdict

import sacrebleu
import jiwer

import config


def compute_metrics(predictions, references):
    """
    predictions, references: lists of strings (same length, same order).
    Returns a dict of BLEU, chrF, CER, WER.
    METEOR is intentionally omitted here (needs nltk wordnet data which is heavy to ship);
    use compute_meteor() separately if you have `evaluate` + nltk data available in Colab.
    """
    assert len(predictions) == len(references), "predictions and references must be the same length"

    bleu = sacrebleu.corpus_bleu(predictions, [references]).score
    chrf = sacrebleu.corpus_chrf(predictions, [references]).score

    # jiwer expects non-empty strings; guard against empty predictions
    safe_preds = [p if p.strip() else " " for p in predictions]
    safe_refs = [r if r.strip() else " " for r in references]
    cer = jiwer.cer(safe_refs, safe_preds)
    wer = jiwer.wer(safe_refs, safe_preds)

    return {"BLEU": round(bleu, 4), "chrF": round(chrf, 4), "CER": round(cer, 4), "WER": round(wer, 4)}


def compute_meteor(predictions, references):
    """Optional: requires `pip install evaluate nltk` and nltk.download('wordnet') once in Colab."""
    import evaluate as hf_evaluate
    meteor = hf_evaluate.load("meteor")
    result = meteor.compute(predictions=predictions, references=references)
    return round(result["meteor"], 4)


def per_region_metrics(predictions, references, groups):
    """
    OPTIONAL utility -- NOT called by default in this pipeline, since the dataset
    has no region/category column. Kept here in case you later add a category label
    (e.g. sentence length bucket, or a region column if you obtain one) and want a
    breakdown by that label. `groups` is any list of labels aligned with predictions/references.
    """
    buckets = defaultdict(lambda: {"preds": [], "refs": []})
    for p, r, g in zip(predictions, references, groups):
        buckets[g]["preds"].append(p)
        buckets[g]["refs"].append(r)

    out = {}
    for group, data in buckets.items():
        out[group] = compute_metrics(data["preds"], data["refs"])
    return out


def bootstrap_significance(predictions_a, predictions_b, references, n_bootstrap=1000, seed=42):
    """
    Paired bootstrap resampling significance test between two systems' BLEU scores.
    Returns the fraction of bootstrap samples where system A's BLEU > system B's BLEU
    (a value close to 1.0 or 0.0 indicates a significant difference; near 0.5 means no clear winner).
    """
    import random
    random.seed(seed)
    n = len(references)
    a_wins = 0
    for _ in range(n_bootstrap):
        idx = [random.randrange(n) for _ in range(n)]
        sample_a = [predictions_a[i] for i in idx]
        sample_b = [predictions_b[i] for i in idx]
        sample_refs = [references[i] for i in idx]
        bleu_a = sacrebleu.corpus_bleu(sample_a, [sample_refs]).score
        bleu_b = sacrebleu.corpus_bleu(sample_b, [sample_refs]).score
        if bleu_a > bleu_b:
            a_wins += 1
    return round(a_wins / n_bootstrap, 4)


def log_result(model_name, metrics, breakdown=None, notes=""):
    """Appends/updates one model's results in the shared results.json file. Safe to call repeatedly.
    `breakdown` is optional (e.g. from per_region_metrics if you add a category column later)."""
    os.makedirs(os.path.dirname(config.RESULTS_PATH), exist_ok=True)
    if os.path.exists(config.RESULTS_PATH):
        with open(config.RESULTS_PATH, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    else:
        all_results = {}

    all_results[model_name] = {
        "overall": metrics,
        "breakdown": breakdown or {},
        "notes": notes,
    }

    with open(config.RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"Logged results for '{model_name}' -> {config.RESULTS_PATH}")
    print(json.dumps(all_results[model_name]["overall"], indent=2))


def load_all_results():
    if not os.path.exists(config.RESULTS_PATH):
        return {}
    with open(config.RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def print_results_table():
    """Pretty-prints Table 2 (the six-tier comparison) from whatever has been logged so far."""
    results = load_all_results()
    if not results:
        print("No results logged yet.")
        return
    header = f"{'Model':35s} {'BLEU':>8s} {'chrF':>8s} {'CER':>8s} {'WER':>8s}"
    print(header)
    print("-" * len(header))
    for name, data in results.items():
        m = data["overall"]
        print(f"{name:35s} {m.get('BLEU', 'NA'):>8} {m.get('chrF', 'NA'):>8} {m.get('CER', 'NA'):>8} {m.get('WER', 'NA'):>8}")
