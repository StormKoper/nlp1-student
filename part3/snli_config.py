from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent
DATA_PATH: Path = ROOT / "data" / "snli"
DATASET_PATH: Path = ROOT / "data" / "cross_validation_sets.pkl"

# Folding and Seed
K: int = 5
SEED: int = 42