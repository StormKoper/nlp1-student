from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent
DATA_PATH: Path = ROOT / "data" / "snli"
DATASET_PATH: Path = ROOT / "data" / "cross_validation_sets.pkl"
OOD_PATH: Path = ROOT / "data" / "ood_set.pkl"
ADAPTERS: Path = ROOT / "lora-models"
PREDICTIONS: Path = ROOT / "predictions"
PARAPHRASES: Path = ROOT / "paraphrases" / "DipperParaphraser" / "0"
MODEL: str = "qwen-0.5b-instruct"

# Folding and Seed
K: int = 5
SEED: int = 42
