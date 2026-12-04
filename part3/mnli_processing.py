import argparse
import pickle
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset, load_from_disk
from sklearn.model_selection import StratifiedKFold

from .snli_config import (
    OOD_DATA_PATH,
    OOD_DATASET_PATH,
    SEED,
    K,
)


# Helper function to perform quality control on the data
def valid(example):
    return (
        example["label"] in (0, 1, 2)
        and isinstance(example["premise"], str)
        and isinstance(example["hypothesis"], str)
        and example["premise"].strip()
        and example["hypothesis"].strip()
    )


def get_mnli_dataset():
    # Check whether the dataset already exists
    if OOD_DATA_PATH.exists():
        return load_from_disk(OOD_DATA_PATH)

    # 1. Download MultiNLI from Hugging Face.
    # Splits: train, validation_matched, validation_mismatched.
    mnli = load_dataset("nyu-mll/multi_nli")

    # 2. Prune bad examples with invalid labels or empty inputs.
    mnli = DatasetDict({
        split: data.filter(valid)
        for split, data in mnli.items()
    })

    # 3. Save the processed dataset locally.
    mnli.save_to_disk(OOD_DATA_PATH)
    print(f"\nSaved dataset to {OOD_DATA_PATH}")

    return mnli


def examples_from_split(mnli, split):
    return [
        (f"Premise: {premise}\nHypothesis: {hypothesis}", int(label))
        for premise, hypothesis, label in zip(
            mnli[split]["premise"], mnli[split]["hypothesis"], mnli[split]["label"]
        )
    ]


def build_ood_cross_validation_sets(mnli):
    # Out-of-domain data: the mismatched validation split (genres/domains SNLI was not trained on).
    # Partition it into K stratified folds so each fold has training=[] and validation=one fold of OOD.
    # This lets us report mean +/- std across the 5 OOD folds (experimental uncertainty).
    examples = examples_from_split(mnli, "validation_mismatched")
    labels = [label for _, label in examples]

    fold_ids = np.empty(len(examples), dtype=int)
    kf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    for fold, (_, val_indices) in enumerate(kf.split(examples, labels)):
        fold_ids[val_indices] = fold

    folds = {}
    for fold in sorted(set(fold_ids)):
        validation = [ex for ex, fid in zip(examples, fold_ids) if fid == fold]
        folds[int(fold)] = {"training": [], "validation": validation}

    return [folds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", type=Path, default=OOD_DATASET_PATH)
    args = parser.parse_args()

    mnli = get_mnli_dataset()
    cross_validation_sets = build_ood_cross_validation_sets(mnli)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("wb") as file:
        pickle.dump(cross_validation_sets, file)

    print(f"Saved MNLI OOD cross-validation sets to {args.output_path}")


if __name__ == "__main__":
    main()
