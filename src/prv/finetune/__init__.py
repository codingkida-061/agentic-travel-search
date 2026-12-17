"""Phase 6: training data and evaluation files for the fine-tuned shorthand planner (RQ3).

The file names below are shared by the exporter (prv.finetune.export) and the Colab notebook
(notebooks/finetune_planner_colab.ipynb). Only UPLOAD_FILES leave this machine; GOLD stays here for scoring.
"""

from pathlib import Path

COLAB_DIR = Path("data/finetune/colab")
TRAIN_CHAT = "train_chat.jsonl"
DEV_CHAT = "dev_chat.jsonl"
PROMPTS_ZERO = "prompts_zero.jsonl"
PROMPTS_FEW = "prompts_few.jsonl"
GOLD = "gold.jsonl"
UPLOAD_FILES = (TRAIN_CHAT, DEV_CHAT, PROMPTS_ZERO, PROMPTS_FEW)
UPLOAD_ZIP = "planner_upload.zip"  # UPLOAD_FILES in one file, for Google Drive or a Kaggle dataset
