"""
Scoring functions shared by the scripts. Every system calls compute_metrics() and log_result(), so all scores are
stored in one results.json file.
"""

import json
import os

import sacrebleu
import jiwer

import config


def compute_metrics(predictions, references):
    """
    predictions, references: lists of strings (same length, same order).
    Returns a dict of BLEU, chrF, CER, WER.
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


def log_result(model_name, metrics, breakdown=None, notes=""):
    """Appends/updates one model's results in the shared results.json file. Safe to call repeatedly."""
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
