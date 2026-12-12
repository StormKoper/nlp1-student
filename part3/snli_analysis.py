import argparse
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

from .snli_config import MODEL, PARAPHRASES, PREDICTIONS, ROOT
from .utils.eval_analysis_utils import (
    compare_splits,
    compute_pooled,
    evaluate_predictions,
    prediction_agreement,
)

LABEL_NAMES = {0: "entailment", 1: "neutral", 2: "contradiction"}


def bidirectional_flip_rates(confusion):
    """Entailment<->contradiction flip rates, conditioned on the ID-side label."""
    ent_total = sum(v for k, v in confusion.items() if k.startswith("0->"))
    con_total = sum(v for k, v in confusion.items() if k.startswith("2->"))
    return {
        "entailment_to_contradiction": confusion.get("0->2", 0) / ent_total if ent_total else float("nan"),
        "contradiction_to_entailment": confusion.get("2->0", 0) / con_total if con_total else float("nan"),
        "entailment_n": ent_total,
        "contradiction_n": con_total,
    }


def fold_stats(metrics):
    """Mean +/- std across folds for accuracy and f1."""
    folds = [f for f in metrics if f != "mean"]
    accs = [metrics[f]["accuracy"] for f in folds]
    f1s = [metrics[f]["f1"] for f in folds]
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "n_folds": len(folds),
    }


def load_raw_predictions(output_path, model_name, instruction_type):
    """Load raw predictions grouped by fold from a predictions directory."""
    mode = "3-shot" if instruction_type == "few-shot" else instruction_type
    by_fold = {}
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
        with open(os.path.join(output_path, filename)) as f:
            by_fold[fold] = json.load(f)
    return by_fold


def analyze_directory(output_path, model_name, instruction_type):
    """Return (metrics, pooled, raw_by_fold) for a predictions directory."""
    raw_by_fold = load_raw_predictions(output_path, model_name, instruction_type)
    predictions_list = sorted(raw_by_fold.items())
    metrics = evaluate_predictions(
        output_path, model_name, instruction_type, print_results=False
    )
    pooled = compute_pooled(predictions_list)
    return metrics, pooled, raw_by_fold


def build_para_index_map(para_map_path):
    """Map sequential paraphrase-prediction idx -> original SNLI validation idx."""
    if not para_map_path or not os.path.isfile(para_map_path):
        return None
    with open(para_map_path) as f:
        paraphrases = json.load(f)
    return {i: p["original_order_idx"] for i, p in enumerate(paraphrases)}


def main():
    parser = argparse.ArgumentParser(
        description="Compare ID vs OOD / swap / paraphrase robustness for SNLI classifiers."
    )
    parser.add_argument("--model-name", default=MODEL, help="Model name used in prediction filenames.")
    parser.add_argument("--instruction-type", default="0-shot", help="e.g. 0-shot, 3-shot, few-shot.")
    parser.add_argument("--id-dir", default=str(PREDICTIONS / "id"), help="Directory with in-distribution predictions.")
    parser.add_argument("--ood-dir", default=str(PREDICTIONS / "ood"), help="Directory with OOD predictions.")
    parser.add_argument("--swap-dir", default=str(PREDICTIONS / "swap"), help="Directory with premise/hypothesis-swapped predictions.")
    parser.add_argument("--para-dir", default=str(PREDICTIONS / "paraphrases"), help="Directory with paraphrased predictions.")
    parser.add_argument("--para-map", default=str(PARAPHRASES / "paraphrases.json"), help="paraphrases.json with original_order_idx (for index alignment).")
    parser.add_argument("--output", default=str(ROOT / "robustness_report.json"), help="JSON report output path.")
    args = parser.parse_args()

    conditions = {}
    raw_by_condition = {}

    if args.id_dir and os.path.isdir(args.id_dir):
        metrics, pooled, raw = analyze_directory(
            args.id_dir, args.model_name, args.instruction_type
        )
        conditions["id"] = {"metrics": metrics, "pooled": pooled}
        raw_by_condition["id"] = raw
    else:
        warnings.warn(f"ID dir not found: {args.id_dir}")

    for cond, dir_arg in (("ood", args.ood_dir), ("swap", args.swap_dir), ("para", args.para_dir)):
        if dir_arg and os.path.isdir(dir_arg):
            metrics, pooled, raw = analyze_directory(
                dir_arg, args.model_name, args.instruction_type
            )
            conditions[cond] = {"metrics": metrics, "pooled": pooled}
            raw_by_condition[cond] = raw
        else:
            warnings.warn(f"{cond.upper()} dir not found: {dir_arg}")

    if "id" not in conditions:
        raise FileNotFoundError("--id-dir is required and must exist.")

    id_metrics = conditions["id"]["metrics"]

    # Comparisons: ID vs each condition.
    comparisons = {}
    for cond in ("ood", "swap", "para"):
        if cond in conditions:
            comparisons[f"id_vs_{cond}"] = compare_splits(id_metrics, conditions[cond]["metrics"])

    # Agreement: index-aligned flip rate vs ID.
    agreement = {}
    if "swap" in raw_by_condition:
        flip_rates = []
        confusion_total = {}
        swap_folds = sorted(set(raw_by_condition["id"]) & set(raw_by_condition["swap"]))
        for fold in swap_folds:
            res = prediction_agreement(
                raw_by_condition["id"][fold], raw_by_condition["swap"][fold]
            )
            flip_rates.append(res["flip_rate"])
            for k, v in res["confusion"].items():
                confusion_total[k] = confusion_total.get(k, 0) + v
        agreement["swap"] = {
            "flip_rate_mean": sum(flip_rates) / len(flip_rates) if flip_rates else float("nan"),
            "flip_rates_per_fold": {f: r for f, r in zip(swap_folds, flip_rates)},
            "confusion": confusion_total,
            "entailment_contradiction_flips": bidirectional_flip_rates(confusion_total),
        }

    if "para" in raw_by_condition:
        para_map = build_para_index_map(args.para_map)
        flip_rates = []
        confusion_total = {}
        for fold in sorted(raw_by_condition["para"]):
            para_preds = raw_by_condition["para"][fold]
            id_fold = raw_by_condition["id"].get(fold)
            if id_fold is None:
                continue
            if para_map is not None:
                aligned = {}
                for seq_idx, pred in para_preds.items():
                    orig_idx = para_map.get(int(seq_idx))
                    if orig_idx is not None:
                        aligned[str(orig_idx)] = pred
                res = prediction_agreement(id_fold, aligned)
            else:
                res = prediction_agreement(id_fold, para_preds)
            flip_rates.append(res["flip_rate"])
            for k, v in res["confusion"].items():
                confusion_total[k] = confusion_total.get(k, 0) + v
        agreement["para"] = {
            "flip_rate_mean": sum(flip_rates) / len(flip_rates) if flip_rates else float("nan"),
            "flip_rates_per_fold": dict(zip(sorted(raw_by_condition["para"]), flip_rates)),
            "confusion": confusion_total,
            "aligned_via_original_order_idx": para_map is not None,
            "entailment_contradiction_flips": bidirectional_flip_rates(confusion_total),
        }

    report = {
        "model": args.model_name,
        "instruction_type": args.instruction_type,
        "conditions": conditions,
        "comparisons": comparisons,
        "agreement": agreement,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nRobustness report written to {output_path}")

    # Print Markdown summary table.
    print("\n# Robustness summary\n")
    print("| Condition  | Accuracy        | F1              | ΔAcc vs ID | ΔF1 vs ID  | Flip rate vs ID | Ent->Con | Con->Ent |")
    print("|------------|-----------------|-----------------|------------|------------|-----------------|----------|----------|")

    def fmt(cond):
        c = conditions[cond]
        ps = fold_stats(c["metrics"])
        acc = f"{ps['accuracy_mean']:.3f} ± {ps['accuracy_std']:.3f}"
        f1 = f"{ps['f1_mean']:.3f} ± {ps['f1_std']:.3f}"
        comp = comparisons.get(f"id_vs_{cond}", {})
        dacc = comp.get("accuracy", {}).get("mean", float("nan"))
        df1 = comp.get("f1", {}).get("mean", float("nan"))
        dacc_s = f"{dacc:+.3f}" if not math.isnan(dacc) else "n/a"
        df1_s = f"{df1:+.3f}" if not math.isnan(df1) else "n/a"
        agr = agreement.get(cond, {})
        flip = agr.get("flip_rate_mean", float("nan"))
        flip_s = f"{flip:.3f}" if not math.isnan(flip) else "n/a"
        ec = agr.get("entailment_contradiction_flips", {})
        ec_s = f"{ec.get('entailment_to_contradiction', float('nan')):.3f}" if not math.isnan(ec.get("entailment_to_contradiction", float("nan"))) else "n/a"
        ce_s = f"{ec.get('contradiction_to_entailment', float('nan')):.3f}" if not math.isnan(ec.get("contradiction_to_entailment", float("nan"))) else "n/a"
        return f"| {cond.upper():<10} | {acc:<15} | {f1:<15} | {dacc_s:<10} | {df1_s:<10} | {flip_s:<15} | {ec_s:<8} | {ce_s:<8} |"

    print(fmt("id"))
    for cond in ("ood", "swap", "para"):
        if cond in conditions:
            print(fmt(cond))


if __name__ == "__main__":
    main()

