import argparse
import json
import subprocess
import sys
from shutil import rmtree

from .snli_config import DATA_PATH, DATASET_PATH, MODEL, PREDICTIONS, ROOT
from .utils.eval_analysis_utils import evaluate_predictions


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"part3.{module}", *args], cwd=ROOT.parent, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=0, help="Number of training examples per prompt.")
    parser.add_argument("--fold-size", type=int, help="Use the first N validation examples from each fold.")
    parser.add_argument("--clear-cache", action="store_true", help="Rebuild the Part 3 dataset and folds.")
    args = parser.parse_args(argv)
    if args.shots < 0:
        parser.error("--shots must be nonnegative")
    if args.fold_size is not None and args.fold_size < 1:
        parser.error("--fold-size must be positive")
    if args.clear_cache:
        DATASET_PATH.unlink(missing_ok=True)
        if DATA_PATH.exists():
            rmtree(DATA_PATH)

    if not DATASET_PATH.is_file():
        run("snli_processing")

    output = PREDICTIONS
    options = ["--shots", str(args.shots)]
    if args.fold_size is not None:
        output = PREDICTIONS / f"mini-{args.fold_size}"
        options.extend(["--fold-size", str(args.fold_size)])
    run("utils.generate", *options, "--output_path", str(output))
    metrics = evaluate_predictions(output, MODEL, f"{args.shots}-shot")
    metrics_path = output / f"metrics_{MODEL}_{args.shots}-shot.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def run_shot_sweep(fold_size=None):
    options = [] if fold_size is None else ["--fold-size", str(fold_size)]
    for shots in (0, 3, 6):
        main(["--shots", str(shots), *options])


if __name__ == "__main__":
    main()
