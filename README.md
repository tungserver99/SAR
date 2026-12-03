# KLRD-RS SAR V1

This repository contains the SAR V1 radioactive fingerprinting implementation. It reuses the adjacent KLRD-RS checkout as a read-only source for the frozen E1 artifacts, E2 teacher sampler/verifier, and E3 prompt selection and SFT checkpoint primitives.

## Run the complete experiment

From this directory on the server, run:

```bash
bash run_radioactive_sar.sh
```

The launcher runs `inspect`, SAR calibration, teacher generation for `clean`, `klrd`, `sar`, and `random_gate`, one text-only Llama SFT per arm, student evaluation, then report generation. It does not install packages or select a Python executable. It expects the caller's Python environment and local model cache to be ready; the model stages run offline.

By default, the pipeline uses receipt-verified E3 pilot train/validation prompts and frozen E2 group-0 evaluation prompts. Optional first and second arguments provide custom 2,200-row training/validation JSONL and 1,000-row evaluation JSONL. A third argument selects the output directory, which must remain under `radioactive_sar_runs/` in this repository.

Required KLRD-RS artifacts are read from the sibling checkout, including the frozen E1 geometry, calibration keys and strength contexts with their original receipts, E2 group-0 prompts, E3 selection and the configured local Qwen/Llama model weights. Missing or changed receipts stop the run. SAR run artifacts are written under `radioactive_sar_runs/` and are ignored by Git.

The implementation guide and CPU toy tests are included here. Tests exercise only small fixtures and do not load models or run GPU inference/training.
