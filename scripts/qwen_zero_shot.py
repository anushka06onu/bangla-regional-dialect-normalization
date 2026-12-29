"""Exploratory zero-shot prompting run with Qwen2.5-3B-Instruct.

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

OUTPUT_CSV = "qwen_zero_predictions.csv"

SAVE_EVERY = 50

BATCH_SIZE = 8

MAX_NEW_TOKENS = 40

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv(INPUT_CSV)

if "Prediction" not in df.columns:
    df["Prediction"] = ""

print("Total samples:", len(df))

# =====================================================
# BitsAndBytes Configuration
# =====================================================

bnb_config = BitsAndBytesConfig(

    load_in_4bit=True,

    bnb_4bit_quant_type="nf4",

    bnb_4bit_compute_dtype=torch.float16,

    bnb_4bit_use_double_quant=True,
)

# =====================================================
# Load Tokenizer
# =====================================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer loaded.")

# =====================================================
# Load Model
# =====================================================

print("Loading Qwen...")

model = AutoModelForCausalLM.from_pretrained(

    MODEL_NAME,

    quantization_config=bnb_config,

    device_map="auto",

    torch_dtype=torch.float16,

    trust_remote_code=True,
)

model.eval()

print("Model Loaded!")

# =====================================================
# Zero-shot Prompt
# =====================================================

SYSTEM_PROMPT = """
You are an expert Bangla linguist.

Your task is to convert Bangla regional dialect into Standard Bangla.

Rules:

1. Preserve the meaning exactly.
2. Translate ONLY into Standard Bangla.
3. Do not explain anything.
4. Do not add extra words.
5. Output ONLY the translated sentence.
"""

# =====================================================
# Batch Translation Function
# =====================================================

def translate_batch(sentences):

    prompts = []

    for sentence in sentences:

        messages = [

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": sentence
            }

        ]

        prompt = tokenizer.apply_chat_template(

            messages,

            tokenize=False,

            add_generation_prompt=True

        )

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

            top_p=1.0,

            pad_token_id=tokenizer.eos_token_id,

            eos_token_id=tokenizer.eos_token_id,

            use_cache=True

        )

    predictions = []

    attention_mask = inputs["attention_mask"]

    input_lengths = attention_mask.sum(dim=1)

    for i in range(len(sentences)):

        generated_ids = outputs[i][input_lengths[i]:]

        prediction = tokenizer.decode(

            generated_ids,

            skip_special_tokens=True

        ).strip()

        prediction = prediction.replace("\n", " ").strip()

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

print(f"Resuming from row {start_index}")

# =====================================================
# Memory Cleanup
# =====================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

# =====================================================
# Fast Batch Inference
# =====================================================

print("\nStarting inference...")

for start in tqdm(range(start_index, len(df), BATCH_SIZE)):

    end = min(start + BATCH_SIZE, len(df))

    batch = df.iloc[start:end]

    sentences = batch["Dialect Sentence"].astype(str).tolist()

    try:

        predictions = translate_batch(sentences)

    except Exception as e:

        print(f"\nError at rows {start}-{end}: {e}")

        predictions = [""] * len(sentences)

    df.loc[start:end-1, "Prediction"] = predictions

    # Save periodically
    if (end % SAVE_EVERY == 0) or (end == len(df)):

        df.to_csv(OUTPUT_CSV, index=False)

        clear_memory()

# =====================================================
# Final Save
# =====================================================

df.to_csv(OUTPUT_CSV, index=False)

print("\nFinished!")

print(f"Saved predictions to: {OUTPUT_CSV}")

# =====================================================
# GPU Memory Usage
# =====================================================

if torch.cuda.is_available():

    allocated = torch.cuda.memory_allocated() / 1024**3

    reserved = torch.cuda.memory_reserved() / 1024**3

    print(f"\nGPU Allocated : {allocated:.2f} GB")

    print(f"GPU Reserved  : {reserved:.2f} GB")
