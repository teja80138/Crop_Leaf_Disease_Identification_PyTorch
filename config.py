from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parent
PLANTVILLAGE_DIR = ROOT_DIR / "plantvillage dataset"
SOURCE_DIR = PLANTVILLAGE_DIR / "color"
DATA_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "crop_leaf_disease.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 1e-3
SEED = 42
NUM_WORKERS = 0

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
