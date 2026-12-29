"""
Step 3: fine-tuning of mT5 (S3), BanglaT5 (S4) and mBART-50 (S5) with the base setting in config.py.

    python step3_train_transformer.py --model_key banglat5
    python step3_train_transformer.py --model_key mt5
    python step3_train_transformer.py --model_key mbart50

--resume continues from the last checkpoint. The Trainer's default seed (42) is used.
"""

import argparse
import os

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

import config
import common_eval


def get_normalizer(model_key):
    """BanglaT5 expects the csebuetnlp text normalizer applied before tokenization."""
    if model_key != "banglat5":
        return lambda x: x
    try:
        from normalizer import normalize
        return normalize
    except ImportError:
        print("WARNING: csebuetnlp normalizer not installed. Run:")
        print("  !pip install git+https://github.com/csebuetnlp/normalizer")
        print("Proceeding WITHOUT normalization -- results will be worse than expected for BanglaT5.")
        return lambda x: x


def load_datasets(tokenizer, normalizer, model_key):
    train_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "test.csv"))

    for df in (train_df, val_df, test_df):
        df[config.SOURCE_COL] = df[config.SOURCE_COL].astype(str).map(normalizer)
        df[config.TARGET_COL] = df[config.TARGET_COL].astype(str).map(normalizer)

    def preprocess(batch):
        model_inputs = tokenizer(
            batch[config.SOURCE_COL], max_length=config.MAX_SOURCE_LEN, truncation=True, padding=False
        )
        labels = tokenizer(
            text_target=batch[config.TARGET_COL], max_length=config.MAX_TARGET_LEN, truncation=True, padding=False
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = Dataset.from_pandas(train_df[[config.SOURCE_COL, config.TARGET_COL]]).map(preprocess, batched=True)
    val_ds = Dataset.from_pandas(val_df[[config.SOURCE_COL, config.TARGET_COL]]).map(preprocess, batched=True)

    return train_ds, val_ds, test_df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", choices=sorted(config.MODEL_IDS), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    model_id = config.MODEL_IDS[args.model_key]
    output_dir = os.path.join(config.CHECKPOINT_DIR, args.model_key)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading tokenizer/model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    # mBART50 requires explicit source/target language codes -- both are Bangla here.
    if args.model_key == "mbart50":
        tokenizer.src_lang = "bn_IN"
        tokenizer.tgt_lang = "bn_IN"

    normalizer = get_normalizer(args.model_key)
    train_ds, val_ds, test_df = load_datasets(tokenizer, normalizer, args.model_key)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM_STEPS,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHS,
        fp16=config.FP16,
        predict_with_generate=False,
        generation_max_length=config.MAX_TARGET_LEN,
        save_steps=config.SAVE_STEPS,
        save_total_limit=2,
        logging_steps=config.LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=config.SAVE_STEPS,
        report_to="none",
    )


    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    resume_ckpt = None
    if args.resume:
        resume_ckpt = True
    trainer.train(resume_from_checkpoint=resume_ckpt)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

    # ---- Generate predictions on the TEST split and evaluate ----
    test_sources = test_df[config.SOURCE_COL].astype(str).map(normalizer).tolist()
    references = test_df[config.TARGET_COL].astype(str).tolist()

    predictions = []
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    batch_size = config.EVAL_BATCH_SIZE
    for i in range(0, len(test_sources), batch_size):
        batch = test_sources[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=config.MAX_SOURCE_LEN).to(model.device)
        gen_kwargs = {"max_length": config.MAX_TARGET_LEN}
        if args.model_key == "mbart50":
            gen_kwargs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids("bn_IN")
        generated = model.generate(**inputs, **gen_kwargs)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        predictions.extend(decoded)

    metrics = common_eval.compute_metrics(predictions, references)
    common_eval.log_result(
        f"Tier_{args.model_key}", metrics,
        notes=f"Fine-tuned {model_id} for {config.NUM_EPOCHS} epochs, lr={config.LEARNING_RATE}, "
              f"effective batch size={config.TRAIN_BATCH_SIZE * config.GRAD_ACCUM_STEPS}.",
    )

    pred_path = os.path.join(config.DRIVE_ROOT, f"predictions_{args.model_key}.csv")
    test_df.assign(prediction=predictions).to_csv(pred_path, index=False)
    print(f"Predictions saved to {pred_path}")


if __name__ == "__main__":
    main()
