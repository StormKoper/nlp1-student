import argparse
import pickle
from pathlib import Path

import numpy as np
from datasets import DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from sklearn.model_selection import StratifiedKFold

from .snli_config import (
    DATA_PATH,
    DATASET_PATH,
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

# Helper function to assign folds to data
# Used for cross-validation in the training set
def assign_folds(data):
    fold_ids = np.empty(len(data), dtype=int)
    
    kf = StratifiedKFold(
        n_splits=K, 
        shuffle=True, 
        random_state=SEED
    ) 

    # Assiging an element the id of the fold in which it is in the validation set
    for fold, (_, val_indices) in enumerate(kf.split(data, data["label"])):
        fold_ids[val_indices] = fold

    # Reconfigure the training dataset to have these k-fold ids
    # The test set will be used for testing, and the validation set will be unused
    return data.add_column("cv_fold", fold_ids.tolist()), fold_ids


def get_snli_dataset():
    # Check whether the dataset already exists
    if DATA_PATH.exists():
        snli = load_from_disk(DATA_PATH)
        fold_ids = np.array(snli["train"]["cv_fold"])
        return snli, fold_ids

    # 1. Download SNLI from Hugging Face
    snli = load_dataset("stanfordnlp/snli")

    # 2. Prune bad examples with invalid labels or empty inputs
    snli = DatasetDict({
        split: data.filter(valid)
        for split, data in snli.items()
    })

    # 3. Assign each training example to one of K folds
    snli["train"], fold_ids = assign_folds(snli["train"])

    # 4. Merge the validation set into the test set
    snli["test"] = concatenate_datasets([snli["validation"], snli["test"]])
    del snli["validation"]

    # 5. Save the processed dataset locally
    snli.save_to_disk(DATA_PATH)
    print(f"\nSaved dataset to {DATA_PATH}")

    return snli, fold_ids


def build_cross_validation_sets(snli, fold_ids):
    train = snli["train"]
    examples = [
        (f"Premise: {premise}\nHypothesis: {hypothesis}", int(label))
        for premise, hypothesis, label in zip(
            train["premise"], train["hypothesis"], train["label"]
        )
    ]

    folds = {}
    for fold in sorted(set(fold_ids)):
        training = []
        validation = []
        for example, assigned_fold in zip(examples, fold_ids):
            (validation if assigned_fold == fold else training).append(example)
        folds[int(fold)] = {"training": training, "validation": validation}

    return [folds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", type=Path, default=DATASET_PATH)
    args = parser.parse_args()

    snli, fold_ids = get_snli_dataset()
    cross_validation_sets = build_cross_validation_sets(snli, fold_ids)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("wb") as file:
        pickle.dump(cross_validation_sets, file)

    print(f"Saved SNLI cross-validation sets to {args.output_path}")


if __name__ == "__main__":
    main()
