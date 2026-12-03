# KLRD-RS SAR V1

This repository contains the SAR V1 radioactive fingerprinting implementation. The required KLRD-RS Python modules are vendored under `klrd_rs/` from commit `b343334444aecce04d5af7db3640721ea34f6b23`; SAR does not import from or require a KLRD-RS checkout at run time.

## Prepare the standalone folder

The frozen E1 receipts/geometry/strength contexts and the E2/E3 prompt selections are private experiment inputs, so Git ignores them instead of publishing them. On a machine with the original KLRD-RS checkout, prepare the bundle once:

```bash
python prepare_sar_assets.py --source-root /path/to/KLRD_RS
```

This verifies the pinned source and upstream checksums, then creates `portable_bundle/` inside SAR. Transfer the whole SAR directory, including this ignored folder, to the server. A Git clone alone contains the code but intentionally does not contain the private artifact bundle.

## Run the complete experiment

From this directory on the server, run:

```bash
bash run_radioactive_sar.sh
```

The launcher runs `inspect`, SAR calibration, teacher generation for `clean`, `klrd`, `sar`, and `random_gate`, one text-only Llama SFT per arm, student evaluation, then report generation. It does not install packages or select a Python executable. Transformers downloads any missing model snapshot from Hugging Face when a model stage first loads it; the server needs network access. The student model `meta-llama/Llama-3.2-3B-Instruct` is gated, so accept its Hugging Face access terms and authenticate on the server (for example, with `hf auth login` or `HF_TOKEN`). The teacher revision is pinned; the student's first resolved revision is recorded and shared across arms. No sibling KLRD-RS folder is needed on the server.

By default, the pipeline uses receipt-verified E3 pilot train/validation prompts and frozen E2 group-0 evaluation prompts. Optional first and second arguments provide custom 2,200-row training/validation JSONL and 1,000-row evaluation JSONL. A third argument selects the output directory, which must remain under `radioactive_sar_runs/` in this repository.

The portable bundle carries the frozen E1 geometry, calibration keys and strength contexts with their original receipts, E2 group-0 prompts, E3 selection and their provenance files. The configured Qwen/Llama model weights must already be available in the server's local cache. Missing or changed receipts stop the run. SAR run outputs go under `radioactive_sar_runs/` and are ignored by Git.

The implementation guide and CPU toy tests are included here. Tests exercise only small fixtures and do not load models or run GPU inference/training.
