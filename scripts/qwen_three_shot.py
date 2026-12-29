"""Exploratory three-shot prompting run with Qwen2.5-3B-Instruct.

few_shot_examples.csv holds three pairs from the restricted corpus and is not included here;
its columns are "Dialect Sentence" and "Standard Bangla".

Run it in the folder that holds data_split/.
"""

import os
import gc
import torch
import pandas as pd

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
# =====================================================
# Configuration
# =====================================================

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

INPUT_CSV = "data_split/test.csv"

FEW_SHOT_FILE = "few_shot_examples.csv"

OUTPUT_CSV = "qwen_few_predictions_final.csv"

SAVE_EVERY = 200

BATCH_SIZE = 16

MAX_NEW_TOKENS = 16

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv(INPUT_CSV)

if "Prediction" not in df.columns:
    df["Prediction"] = ""

few_examples = pd.read_csv(FEW_SHOT_FILE)

print("Total Test Samples :", len(df))
print("Few-shot Examples  :", len(few_examples))

# =====================================================
# 4-bit Quantization
# =====================================================

bnb_config = BitsAndBytesConfig(

    load_in_4bit=True,

    bnb_4bit_quant_type="nf4",

    bnb_4bit_compute_dtype=torch.float16,

    bnb_4bit_use_double_quant=True

)

# =====================================================
# Tokenizer
# =====================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Tokenizer Loaded!")

# =====================================================
# Model
# =====================================================

print("\nLoading Qwen...")

model = AutoModelForCausalLM.from_pretrained(

    MODEL_NAME,

    quantization_config=bnb_config,

    device_map="auto",

    torch_dtype=torch.float16,

    trust_remote_code=True

)

model.eval()

print("Qwen Loaded Successfully!")
# =====================================================
# Build Few-shot Context
# =====================================================

few_shot_context = ""

for _, row in few_examples.iterrows():

    few_shot_context += f"""Input:
{row['Dialect Sentence']}

Output:
{row['Standard Bangla']}

###

"""

print("Few-shot prompt prepared.")

# =====================================================
# Batch Translation
# =====================================================

def translate_batch(sentences):

    prompts = []

    for sentence in sentences:

        prompt = few_shot_context + f"""Input:
{sentence}

Output:
"""

        prompts.append(prompt)

    inputs = tokenizer(

        prompts,

        return_tensors="pt",

        padding=True,

        truncation=True,

        max_length=512

    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(

            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=False,

            temperature=0.0,

            repetition_penalty=1.2,

            no_repeat_ngram_size=4,

            pad_token_id=tokenizer.eos_token_id,

            eos_token_id=tokenizer.eos_token_id,

            use_cache=True

        )

    predictions = []

    input_lengths = inputs["attention_mask"].sum(dim=1)

    for i in range(len(sentences)):

        generated = outputs[i][input_lengths[i]:]

        prediction = tokenizer.decode(

            generated,

            skip_special_tokens=True

        ).strip()

        prediction = prediction.split("\n")[0]

        prediction = prediction.replace('"', "").strip()

        # Remove prompt artifacts if they appear
        bad_prefixes = [
            "Input:",
            "Output:",
            "###",
            "Assistant:",
            "assistant:",
            "Response:",
            "Answer:"
        ]

        for prefix in bad_prefixes:

            if prediction.startswith(prefix):

                prediction = prediction[len(prefix):].strip()

        predictions.append(prediction)

    return predictions
# =====================================================
# Resume Support
# =====================================================

start_index = 0

if os.path.exists(OUTPUT_CSV):

    old_df = pd.read_csv(OUTPUT_CSV)

    if "Prediction" in old_df.columns:

        df = old_df

        for i in range(len(df)):

            pred = str(df.loc[i, "Prediction"]).strip()

            if pred != "" and pred.lower() != "nan":

                start_index = i + 1

print(f"\nResuming from row {start_index}")

# =====================================================
# Memory Cleanup
# =====================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()
# =====================================================
# Few-shot Inference
# =====================================================

print("\nStarting Few-shot Translation...\n")

for start in tqdm(range(start_index, len(df), BATCH_SIZE)):

    end = min(start + BATCH_SIZE, len(df))

    batch = df.iloc[start:end]

    sentences = batch["Dialect Sentence"].astype(str).tolist()

    try:

        predictions = translate_batch(sentences)

    except Exception as e:

        print(f"\nError in rows {start}-{end}: {e}")

        predictions = [""] * len(sentences)

    df.loc[start:end-1, "Prediction"] = predictions

    if (end % SAVE_EVERY == 0) or (end == len(df)):

        df.to_csv(OUTPUT_CSV, index=False)

        clear_memory()

# =====================================================
# Final Save
# =====================================================

df.to_csv(OUTPUT_CSV, index=False)

print("\nFinished Successfully!")

print(f"Predictions saved to: {OUTPUT_CSV}")

# =====================================================
# GPU Usage
# =====================================================

if torch.cuda.is_available():

    allocated = torch.cuda.memory_allocated() / 1024**3

    reserved = torch.cuda.memory_reserved() / 1024**3

    print(f"\nGPU Allocated : {allocated:.2f} GB")
    print(f"GPU Reserved  : {reserved:.2f} GB")
