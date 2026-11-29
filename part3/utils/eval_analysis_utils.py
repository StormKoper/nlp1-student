import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset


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

