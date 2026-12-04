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
    SWAP_DATASET_PATH,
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


def build_swap_dataset(cross_validation_sets):
    # Stress test: swap premise and hypothesis. Entailment is directional, so a correct
    # model should change its answer on entailment pairs (P -> H does not imply H -> P).
    # Symmetry-mapped gold labels: entailment(0)->neutral(1), neutral(1)->neutral(1),
    # contradiction(2)->contradiction(2). Original order is preserved within each fold so
    # predictions can be aligned index-by-index with the non-swapped validation set.
    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets
    label_map = {0: 1, 1: 1, 2: 2}
    prefix = "Premise: "
    sep = "\nHypothesis: "

    swap_folds = {}
    for fold, data in folds.items():
        swapped = []
        for sentence, label in data["validation"]:
            rest = sentence.removeprefix(prefix)
            if sep in rest:
                premise, hypothesis = rest.split(sep, 1)
                swapped_sentence = f"{prefix}{hypothesis}{sep}{premise}"
            else:
                swapped_sentence = sentence
            swapped.append((swapped_sentence, label_map.get(int(label), int(label))))
        swap_folds[int(fold)] = {"training": [], "validation": swapped}

    return [swap_folds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", type=Path, default=DATASET_PATH)
    parser.add_argument("--swap", action="store_true", help="Build the premise/hypothesis swapped stress-test pickle.")
    parser.add_argument("--swap_output_path", type=Path, default=SWAP_DATASET_PATH)
    args = parser.parse_args()

    if args.swap:
        with args.output_path.open("rb") as file:
            cross_validation_sets = pickle.load(file)
        swap_sets = build_swap_dataset(cross_validation_sets)

        args.swap_output_path.parent.mkdir(parents=True, exist_ok=True)
        with args.swap_output_path.open("wb") as file:
            pickle.dump(swap_sets, file)
        print(f"Saved SNLI swapped stress-test sets to {args.swap_output_path}")
        return

    snli, fold_ids = get_snli_dataset()
    cross_validation_sets = build_cross_validation_sets(snli, fold_ids)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("wb") as file:
        pickle.dump(cross_validation_sets, file)

    print(f"Saved SNLI cross-validation sets to {args.output_path}")


if __name__ == "__main__":
    main()
