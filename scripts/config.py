"""Shared settings: folders, column names, split, and the base training settings."""

import os

# Folder with the corpus file; the split, the predictions and the checkpoints are saved here too.
DRIVE_ROOT = os.environ.get("DIALECT_ROOT", "/content/drive/MyDrive/Dialect Sentence -> Standard Sentence")

RAW_FILE = os.path.join(DRIVE_ROOT, "Dialect Sentence -_ Standard Bangla.xlsx")
SPLIT_DIR = os.path.join(DRIVE_ROOT, "data_split")
CHECKPOINT_DIR = os.path.join(DRIVE_ROOT, "checkpoints")
RESULTS_PATH = os.path.join(DRIVE_ROOT, "results.json")

SOURCE_COL = "Dialect Sentence"
TARGET_COL = "Standard Bangla"

# Split
SEED = 42
TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
TEST_FRAC = 0.10

# Models
MODEL_IDS = {
    "banglat5": "csebuetnlp/banglat5",
    "mt5": "google/mt5-base",
    "mbart50": "facebook/mbart-large-50-many-to-many-mmt",
}
BANGLA_GPT2_ID = "flax-community/gpt2-bengali"

# Pretrained models, initial setting (effective batch size 4 x 4 = 16)
MAX_SOURCE_LEN = 64
MAX_TARGET_LEN = 64
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4
NUM_EPOCHS = 3
LEARNING_RATE = 1e-5
FP16 = False
SAVE_STEPS = 1000
LOGGING_STEPS = 50

# BiLSTM
BILSTM_EMBED_DIM = 256
BILSTM_HIDDEN_DIM = 512
BILSTM_EPOCHS = 15
BILSTM_BATCH_SIZE = 32
BILSTM_MAX_LEN = 40
BILSTM_LR = 1e-3

os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
