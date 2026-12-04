import json
import os

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold"""
    # Accept both model_fold_N-shot.json and older model_mode_fold.json files.
    mode = "3-shot" if instruction_type == "few-shot" else instruction_type
    predictions_list = []
    for filename in sorted(os.listdir(output_path)):
        if not filename.startswith(model_name + "_") or not filename.endswith(".json"):
            continue
        fields = filename[len(model_name) + 1:-5].split("_")
        if len(fields) != 2:
            continue
        if fields[1] == mode:
            fold = fields[0]
        elif fields[0] == instruction_type:
            fold = fields[1]
        else:
            continue
        with open(os.path.join(output_path, filename)) as file:
            predictions_list.append((fold, json.load(file)))
    
    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro"),
            "recall": recall_score(gold, preds, average="macro"),
            "f1": f1_score(gold, preds, average="macro")
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")
        
    return dict_performance


def compute_pooled(predictions_list):
    """Compute pooled accuracy / macro-F1 across all folds (concat preds/gold, not average of fold metrics)."""
    all_preds = []
    all_gold = []
    for _, predictions in predictions_list:
        for v in predictions.values():
            all_preds.append(v["predicted_label"])
            all_gold.append(v["label"])

    return {
        "accuracy": accuracy_score(all_gold, all_preds),
        "precision": precision_score(all_gold, all_preds, average="macro", zero_division=0),
        "recall": recall_score(all_gold, all_preds, average="macro", zero_division=0),
        "f1": f1_score(all_gold, all_preds, average="macro", zero_division=0),
    }


def compare_splits(metrics_a, metrics_b):
    """Compare two fold->metrics dicts. Returns per-fold deltas and mean delta for accuracy / f1."""
    folds = sorted(set(metrics_a) & set(metrics_b))
    deltas = {}
    for metric in ("accuracy", "f1"):
        deltas[metric] = {
            fold: metrics_b[fold][metric] - metrics_a[fold][metric]
            for fold in folds
        }
        deltas[metric]["mean"] = sum(deltas[metric][fold] for fold in folds) / len(folds)
    return deltas


def prediction_agreement(id_predictions, transformed_predictions):
    """Compare predictions keyed by index. Returns flip rate and a label-change confusion matrix."""
    common = sorted(set(id_predictions) & set(transformed_predictions))
    if not common:
        return {"flip_rate": float("nan"), "n_common": 0, "confusion": {}}

    flips = 0
    confusion = {}
    for idx in common:
        a = id_predictions[idx]["predicted_label"]
        b = transformed_predictions[idx]["predicted_label"]
        if a != b:
            flips += 1
        confusion[(a, b)] = confusion.get((a, b), 0) + 1

    return {
        "flip_rate": flips / len(common),
        "n_common": len(common),
        "confusion": {f"{a}->{b}": count for (a, b), count in confusion.items()},
    }

