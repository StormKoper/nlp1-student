# Commands for Part 3 experiments

Run data creation and analysis locally with `uv run python -m`. Submit GPU jobs (generation, fine-tuning, paraphrasing) to the cluster with `sbatch jobs/<script>`.

## 1. Create data

Build the SNLI cross-validation sets (if `data/cross_validation_sets.pkl` does not exist):

```
uv run python -m part3.snli_processing
```

Build the premise/hypothesis-swapped stress-test pickle (requires `cross_validation_sets.pkl`):

```
uv run python -m part3.snli_processing --swap
```

Build the out-of-domain (MultiNLI mismatched) OOD pickle:

```
uv run python -m part3.mnli_processing
```

## 2. Paraphrase data (optional, for paraphrase robustness analysis)

Generates DIPPER paraphrases of 100 SNLI validation examples per class from fold 0:

```
sbatch jobs/paraphrase.sh
```

This writes `data/paraphrases/DippleParaphraser/0/paraphrases_for_generation.pkl` (and `paraphrases.json`).

## 3. Fine-tune (LoRA on Qwen 0.5B)

Trains one LoRA adapter per fold on the SNLI training split (first 1,000 examples per fold):

```
sbatch jobs/fine-tuning.sh
```

Adapters are saved to `part3/lora-models/<model>-fold-<N>/lora-adapter`.

## 4. Generate predictions

Each job below limits every fold to the first 1,000 validation examples (`--fold-size 1000`).

### In-distribution baseline (base model)

```
sbatch jobs/generate-0-shot_id.sh
sbatch jobs/generate-3-shot_id.sh
sbatch jobs/generate-6-shot_id.sh
```

Outputs:
- `part3/predictions/id/`
- `part3/predictions/3s/`
- `part3/predictions/6s/`

### Out-of-domain (MultiNLI mismatched)

```
sbatch jobs/generate-0-shot-ood.sh          # base model
sbatch jobs/generate-ft-0-shot-ood.sh       # fine-tuned LoRA
```

Outputs: `part3/predictions/ood/`

### Premise/hypothesis swap stress test

```
sbatch jobs/generate-0-shot-swap.sh          # base model
sbatch jobs/generate-ft-0-shot-swap.sh       # fine-tuned LoRA
```

Outputs: `part3/predictions/swap/`

### Paraphrased inputs (base model)

Requires the paraphrase data from step 2. Generate predictions on the paraphrased set:

```
sbatch jobs/generate-0-shot-paraphrase.sh
```

Outputs: `part3/predictions/paraphrases/` (only fold 0, since paraphrase data is fold-specific).

## 5. Run robustness analysis

Compares ID vs OOD / swap / paraphrase and writes `part3/robustness_report.json` plus a Markdown summary table:

```
uv run python -m part3.snli_analysis
```

Override defaults as needed, e.g. for fine-tuned results:

```
uv run python -m part3.snli_analysis \
  --model-name "qwen-0.5b-instruct-ft-lora" \
  --id-dir "part3/predictions/id" \
  --ood-dir "part3/predictions/ood" \
  --swap-dir "part3/predictions/swap" \
  --para-dir "part3/predictions/paraphrases" \
  --output "part3/robustness_report_ft.json"
```
