"""
Step 4: perplexity selection between two saved outputs, on the text as saved.

    python step4_perplexity_selection.py --pair banglat5_mbart50   # S6
    python step4_perplexity_selection.py --pair rule_banglat5      # S7
    python step4_perplexity_selection.py --pair rule_mbart50       # S8

The output with the lower Bengali GPT-2 perplexity is kept; a tie goes to the first system.
"""

import argparse
import os

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import config
import common_eval


@torch.no_grad()
def sentence_perplexity(sentence, lm_model, lm_tokenizer, device):
    if not sentence.strip():
        return float("inf")

    inputs = lm_tokenizer(sentence, return_tensors="pt").to(device)

    if inputs["input_ids"].shape[1] < 2:
        return float("inf")

    outputs = lm_model(**inputs, labels=inputs["input_ids"])
    return torch.exp(outputs.loss).item()


# pair: first system, second system, output file
PAIRS = {
    "banglat5_mbart50": ("predictions_banglat5.csv", "predictions_mbart50.csv", "predictions_ensemble_bt5_mbart50.csv"),
    "rule_banglat5": ("predictions_tier1_rulebased.csv", "predictions_banglat5.csv", "predictions_ensemble_rule_bt5.csv"),
    "rule_mbart50": ("predictions_tier1_rulebased.csv", "predictions_mbart50.csv", "predictions_ensemble_rule_mbart50.csv"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", choices=sorted(PAIRS), required=True)
    pair = parser.parse_args().pair
    first_file, second_file, out_file = PAIRS[pair]

    first = pd.read_csv(os.path.join(config.DRIVE_ROOT, first_file))
    second = pd.read_csv(os.path.join(config.DRIVE_ROOT, second_file))
    assert len(first) == len(second), "Prediction files must have the same number of samples."

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm_tokenizer = AutoTokenizer.from_pretrained(config.BANGLA_GPT2_ID)
    lm_model = AutoModelForCausalLM.from_pretrained(config.BANGLA_GPT2_ID).to(device)
    lm_model.eval()

    chosen = []
    for a, b in zip(first["prediction"].astype(str), second["prediction"].astype(str)):
        ppl_a = sentence_perplexity(a, lm_model, lm_tokenizer, device)
        ppl_b = sentence_perplexity(b, lm_model, lm_tokenizer, device)
        chosen.append(a if ppl_a <= ppl_b else b)

    metrics = common_eval.compute_metrics(chosen, first[config.TARGET_COL].astype(str).tolist())
    common_eval.log_result(f"Selection_{pair}", metrics, notes="Lower Bengali GPT-2 perplexity, text as saved.")
    first.assign(prediction=chosen).to_csv(os.path.join(config.DRIVE_ROOT, out_file), index=False)
    print(f"Predictions saved to {out_file}")


if __name__ == "__main__":
    main()
