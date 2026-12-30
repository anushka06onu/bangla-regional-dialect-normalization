# Bangla Regional Dialect Normalization: Limited Gains from Perplexity-Based Selection over Fine-Tuned Models

This repository contains the code, notebooks, and results of the paper of the same title, 7th International Conference on
Electrical Engineering and Information & Communication Technology (ICEEICT 2027).

**Authors:** Fateha Hossain Anushka, Sabbir Sharif, S M Mahbub Rahman, Md. Sayed Sheikh, Md Sazzadur Ahamed
(Daffodil International University, Dhaka, Bangladesh)

## Overview

Bangla dialect normalization rewrites regional text in Standard Bangla while preserving its meaning. The study compares
five direct systems on 5,003 test pairs from ten regions. It then examines whether choosing the output with the lower
perplexity under a Bengali GPT-2 model improves on the stronger of two systems.

| ID | System | Type |
|---|---|---|
| S0 | Unchanged input | Baseline |
| S1 | Word dictionary (Rule) | Direct |
| S2 | BiLSTM with attention | Direct |
| S3 | mT5 (`google/mt5-base`) | Direct |
| S4 | BanglaT5 (`csebuetnlp/banglat5`) | Direct |
| S5 | mBART-50 (`facebook/mbart-large-50-many-to-many-mmt`) | Direct |
| S6 | BanglaT5+mBART | Perplexity selection |
| S7 | Rule+BanglaT5 | Perplexity selection |
| S8 | Rule+mBART | Perplexity selection |

S3 to S5 were trained in a *base* setting (learning rate 1e-5) and a *tuned* setting (learning rate chosen on validation data).

## Main results

BLEU on the 5,003 test pairs after Unicode normalization (NFC). Run 1 and run 2 are separate training runs.

| System | Base, run 1 | Base, run 2 | Tuned, run 1 | Tuned, run 2 |
|---|---:|---:|---:|---:|
| Unchanged input | 19.88 | – | – | – |
| Dictionary | 45.11 | – | – | – |
| BiLSTM | 18.20 | 17.00 | – | – |
| mT5 | 25.27 | – | 58.29 | 58.21 |
| BanglaT5 | 31.30 | – | **60.75** | **61.11** |
| mBART-50 | 52.08 | 52.42 | 59.20 | 59.14 |

A dash marks a combination that does not apply or was not run. The unchanged input and the dictionary involve no
training, so they have a single score. The BiLSTM was trained with one learning rate only. For mT5 and BanglaT5, the
second run was carried out with the tuned learning rate.

| Selection with base models | Run | BLEU | Difference, all rows (95% interval) | Difference, unseen rows (95% interval) |
|---|---:|---:|---:|---:|
| BanglaT5+mBART | 1 | 42.34 | -9.74 | – |
| Rule+BanglaT5 | 1 | 37.88 | -7.23 | – |
| Rule+mBART | 1 | **53.37** | +1.29 (0.85 to 1.72) | +1.22 (0.78 to 1.66) |
| Rule+mBART | 2 | **53.71** | +1.29 (0.89 to 1.69) | +1.19 (0.76 to 1.65) |

| Selection with tuned models | Run | BLEU | Difference, all rows (95% interval) | Difference, unseen rows (95% interval) |
|---|---:|---:|---:|---:|
| BanglaT5+mBART | 1 | **61.33** | +0.58 (0.10 to 1.08) | +0.69 (0.20 to 1.19) |
| BanglaT5+mBART | 2 | **61.61** | +0.50 (0.04 to 0.96) | +0.66 (0.18 to 1.12) |
| Rule+BanglaT5 | 1 | 60.01 | -0.74 (-1.04 to -0.43) | -0.69 (-0.99 to -0.37) |
| Rule+BanglaT5 | 2 | 60.34 | -0.77 (-1.05 to -0.48) | -0.79 (-1.10 to -0.51) |
| Rule+mBART | 1 | 58.67 | -0.53 (-0.90 to -0.19) | -0.63 (-1.00 to -0.27) |
| Rule+mBART | 2 | 58.43 | -0.70 (-1.07 to -0.35) | -0.80 (-1.19 to -0.43) |

Each difference is taken from the stronger system of the pair. Unseen rows are the 4,635 test rows whose dialect input
does not occur in the training split. A dash marks a difference that was not
computed on NFC text.

The gain of the tuned BanglaT5+mBART pair is supported by the bootstrap intervals, but not by the signed-rank test on
sentence BLEU after Bonferroni correction (p = 0.0305 and 0.0035, limit 0.00071). The gain of the base Rule+mBART pair is
confirmed by that test, but not by the human rating of 100 inputs (p = 0.192). Within single regions the gain of the tuned BanglaT5+mBART pair is uncertain: across the ten
regions and two runs, the 95% interval excludes zero only for Chittagong (+1.86) and Sylhet (-2.05), both in run 2
(`10D_tuned_scores_per_region.csv`).

## Repository structure

```
notebooks/   experiments, in the order of their numbers
scripts/     data split, base systems, perplexity selection, and the Wilcoxon test
results/     score tables reported in the paper
```

### Notebooks

| Notebook | Content | Result tables |
|---|---|---|
| `0_data_split_and_base_systems` | Cleaning, 80:10:10 split, dictionary, BiLSTM, BanglaT5 in the base setting | |
| `1_scores_from_saved_outputs` | Base scores, unchanged input, rows without training overlap, Unicode forms, ten regions, split statistics | `A` to `G` |
| `2_gpt2_selection` | Perplexity selection on NFC text, with random-choice controls | `2A` to `2C` |
| `3_human_rating_sheets` | Blind rating sheets for 100 test inputs | |
| `4_mbart50_second_run_and_attention` | Second base run of mBART-50 and cross-attention | `4A`, `4B` |
| `5_source_conditioned_selector` | Selection with a source-conditioned score | `5A` to `5C` |
| `6_banglat5_mt5_learning_rates` | Learning rates for BanglaT5 and mT5, selection with the tuned BanglaT5 | `6A` to `6D` |
| `7_human_rating_results` | Human rating scores and rater agreement | `3A`, `3B` |
| `8_second_runs` | Second runs of BanglaT5, mT5, and the BiLSTM | `8A` to `8E` |
| `9_mbart50_learning_rates` | Learning rates for mBART-50, its second run, selection with both models tuned | `9A` to `9G` |
| `10_tuned_models_unseen_and_regions` | Tuned models and selections on unseen rows and in each region | `10B` to `10D` |
| `11_unchanged_input_and_dictionary_scores` | All five measures for the unchanged input and the dictionary, unchanged pairs in each split | `11A`, `11B` |
| `12_error_types_and_selection_behaviour` | Rule-based error types, choices of the selectors, Wilcoxon signed-rank tests | `12A` to `12F` |

The notebooks contain their saved outputs. Outputs that would display corpus sentences, together with download progress
bars, storage messages, and file listings, are omitted.

### Scripts

| Script | Purpose |
|---|---|
| `config.py` | Folders and settings; the environment variable `DIALECT_ROOT` sets the main folder |
| `common_eval.py` | Scoring functions |
| `step0_data_split.py` | Cleaning and the 80:10:10 split (seed 42) |
| `step1_dictionary.py` | Dictionary (S1) |
| `step2_bilstm.py` | BiLSTM with attention (S2); no seed was fixed in the first run |
| `step3_train_transformer.py` | mT5, BanglaT5, and mBART-50 in the base setting (S3 to S5) |
| `step4_perplexity_selection.py` | Perplexity selection on the text as saved (S6 to S8) |
| `step5_wilcoxon.py` | Wilcoxon signed-rank test on sentence BLEU, S8 against S5 |
| `qwen_zero_shot.py`, `qwen_three_shot.py` | Exploratory prompting with Qwen2.5-3B-Instruct; scores are in `E1_unicode_rescoring.csv` |

### Location of the reported results

| Reported result | Computation | Values |
|---|---|---|
| Unchanged input and dictionary | `step1`, notebook 11 | `11A`, `11B` |
| Direct systems, base setting | `step1` to `step3`, notebook 1 | `E1` (NFC), `A` (text as saved) |
| Direct systems, tuned setting | Notebooks 6 and 9 | `6C`, `9B` |
| Second training runs (seed 1234) | Notebooks 4, 8, 9 | `4A`, `8A`, `8C`, `8D`, `8E`, `9E` |
| Perplexity selection with 95% bootstrap intervals and random controls | `step4`, notebooks 2, 6, 8, 9 | `2A` to `2C`, `6D`, `8B`, `9D`, `9F` |
| Error types | Notebook 12, sections 3, 4, and 6 | `12A` (text as saved), `12C` (NFC) |
| Selection behaviour | Notebook 12, section 7 | `12D` |
| Wilcoxon signed-rank tests | `step5`, notebook 12, section 8 | `12E`, `step5_wilcoxon` (text as saved), `12F` (NFC) |
| Unseen rows | Notebooks 1 and 10 | `C`, `10B`, `10C` |
| Ten regions, tuned setting: BLEU of all tuned systems, the dictionary, and the unchanged input in both runs, with all 20 intervals of the BanglaT5+mBART gain | Notebook 10, section 9 | [`10D`](results/10D_tuned_scores_per_region.csv) |
| Ten regions, base setting, text as saved | Notebook 1 | `F` |
| Source-conditioned score | Notebook 5 | `5A` to `5C` |
| Human rating | Notebooks 3 and 7 | `3A`, `3B` |
| Cross-attention | Notebook 4 | `4B` |

**Confidence intervals.** All intervals are paired percentile bootstrap intervals of corpus BLEU with 1,000 replicates and
seed 42 (function `bootstrap` in the setup cell of notebooks 1 to 12). For a region, only the rows of that region are drawn.

**Error types.** Each output receives one label from fixed rules that compare its words with the reference, in this order:
exact match, omission, addition, pronoun, order, lexical, and multiple. The labels are assigned automatically.

**Wilcoxon tests.** The tests are two-sided and paired by test sentence, on sentence BLEU; pairs with equal scores are left
out. In the tables, a positive rank-biserial correlation favors the second system of a pair. In the paper, it favors
the system that is named first, so the sign is reversed where the two orders differ. Table `12F` holds 70 contrasts, with a
Bonferroni limit of 0.05/70 = 0.000714.

**Source-conditioned score.** The candidates are the dictionary output and the output of the second base run of mBART-50
(seed 1234), both in NFC. Each candidate receives (1 - w) times its mean token log-probability under Bengali GPT-2 plus w
times its mean token log-likelihood under mBART-50 given the dialect input, without the language token and with at most 64
tokens. The higher score is selected, and a tie goes to the dictionary. The weight w was chosen from 0 to 1 in steps of
0.05 by validation BLEU, which gave w = 0.30.

**Human rating.** Two raters scored 181 distinct outputs for 100 test inputs from 1 to 5. The two scores of an output are
averaged. Outputs that are identical after NFC conversion count as one, and their scores are averaged as well. The system
score is the mean over the 100 inputs, and "meaning kept" is the share of inputs with a mean score of 4 or more. Agreement
is the quadratic weighted kappa, and systems are compared with the two-sided Wilcoxon signed-rank test. Individual ratings
are not included.

### Result tables

Unless a table says otherwise, scores were computed after NFC conversion. Tables `A` to `C`, `F`, `12A`, and `12E`, `step5_wilcoxon`,
and the rows marked "text as saved" were computed without it. "Unseen rows" are the 4,635 test rows whose dialect input
does not occur in the training split. BLEU, chrF, and EM are on a scale of 0 to 100; WER and CER are ratios.

## Data

The Upobhasha corpus is documented at https://doi.org/10.5281/zenodo.22997452. Its files are under restricted
access. This repository therefore contains no corpus sentences, model outputs, dictionary entries, prompt examples, rating sheets, or region labels of individual rows, and
the experiments can be repeated only with access to the corpus.

## Usage

1. Install the libraries: `pip install -r requirements.txt`.
2. Place the corpus file in the main folder and set `DIALECT_ROOT` to that folder.
3. Run the scripts from `scripts/` in the order of their step numbers:

   ```
   python step0_data_split.py
   python step1_dictionary.py
   python step2_bilstm.py
   python step3_train_transformer.py --model_key banglat5     # also mt5 and mbart50
   python step4_perplexity_selection.py --pair rule_mbart50   # also banglat5_mbart50 and rule_banglat5
   python step5_wilcoxon.py
   ```

4. Run the notebooks in Google Colab in the order 1 to 6, 8 to 12; notebook 7 needs the completed rating sheets. Set
   `FOLDER_ID` in the setup cell to the Drive folder that holds `data_split/` and the prediction files. Results are saved
   in its subfolder `results`. Notebooks 1 and 10 also need `results/test_regions.csv`, with the region of each test row, and notebook 12 needs the saved
   error counts, `Error_Type_Summary.csv`, in the main folder.

The notebooks that train models (4, 6, 8, 9) and notebook 5 were run on an NVIDIA T4 GPU. The rating scale is described
in Section IV-D of the paper.

## Software

`requirements.txt` lists the versions used for training and evaluation. Notebooks 1 to 3, 7, 11, and 12 were run with
Transformers 5.24.1, Tokenizers 0.23.3, and SentencePiece 0.2.3, as shown in their outputs. BanglaT5 text was normalized
with `csebuetnlp/normalizer` (base setting: commit `d405944`; tuned setting: version 0.0.1).

## Citation

```bibtex
@inproceedings{anushka2027bangla,
  title     = {Bangla Regional Dialect Normalization: Limited Gains from Perplexity-Based Selection over Fine-Tuned Models},
  author    = {Anushka, Fateha Hossain and Sharif, Sabbir and Rahman, S M Mahbub and Sheikh, Md. Sayed and Ahamed, Md Sazzadur},
  booktitle = {7th International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  year      = {2027}
}
```
