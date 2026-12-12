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

The launcher runs one SAR-only experiment: frozen E1 calibration, 2,200 SAR teacher responses, one text-only Llama SFT, 1,000 student free generations, KLRD spherical verification, and a report. Progress messages for stages, generation batches, SFT steps and verification batches go to stderr; after the first completed unit, they include a rough ETA based on the observed average. Final JSON results go to stdout. It does not install packages or select a Python executable. Model loading is cache-first: existing Hugging Face cache files are reused, and missing snapshots download from Hugging Face when first needed. The server needs network access for missing files. To explicitly request offline mode, set `HF_HUB_OFFLINE=1` before launching; the pipeline does not enable offline mode itself. The teacher remains pinned to Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The student model `meta-llama/Llama-3.2-3B-Instruct` is gated, so accept its Hugging Face access terms and authenticate on the server (for example, with `hf auth login` or `HF_TOKEN`). SAR records the student's resolved commit SHA in run provenance and reuses that revision for training and evaluation. No sibling KLRD-RS folder is needed on the server.

By default, the pipeline uses receipt-verified E3 pilot train/validation prompts and frozen E2 group-0 evaluation prompts. Optional first and second arguments provide custom 2,200-row training/validation JSONL and 1,000-row evaluation JSONL. A third argument selects the output directory, which must remain under `radioactive_sar_runs/` in this repository.

The portable bundle carries the frozen E1 geometry, calibration keys and strength contexts with their original receipts, E2 group-0 prompts, E3 selection and their provenance files. Missing or changed receipts stop the run. SAR run outputs go under `radioactive_sar_runs/` and are ignored by Git. The default run's final report is `radioactive_sar_runs/pilot_001/report/summary.md` and `summary.json`; teacher/student responses and the resumable LoRA adapter checkpoints are kept in the same `pilot_001/` folder.

## Verify the saved SAR teacher responses

After the pilot has completed student evaluation, verify the teacher fingerprint without rerunning generation, calibration, SFT, or student generation:

```bash
python main_radioactive_sar.py --mode verify-teacher \
  --output radioactive_sar_runs/pilot_001
```

This scores the first 1,000 saved training prompts in cohort order by joining `cohorts/train.jsonl` to `generation/sar/responses.jsonl` on `prompt_id`. It uses the existing frozen E1 geometry and key bank, replays `(prompt, response)` through the unchanged text-only clean-Qwen verifier, and uses `frozen["bank"][0]` as the correct key with the same 20 wrong-key controls as student evaluation. Results are written to `scores/teacher_sar/summary.json`, `group_scores.json`, and `summary.md`. The compact `SAR_pilot_001_review.zip` is rebuilt with teacher and student summaries side by side; raw generations and checkpoints are excluded.

The implementation guide and CPU tests are included here. Tests exercise only small fixtures and do not load models or run GPU inference/training.

To diagnose teacher-to-student fingerprint transfer after the existing pilot has completed, run `python main_radioactive_sar.py --mode diagnose --output radioactive_sar_runs/pilot_001`. This reuses the saved SAR and held-out scores, generates 200 fresh student responses on the first saved training prompts, and compares base-versus-LoRA response-only CE on the saved validation responses. It does not repeat SFT, teacher generation, or calibration. Reports are written to `radioactive_sar_runs/pilot_001/diagnosis.md` and `diagnosis.json`.

## Run a fresh Projected SAR pilot

P-SAR is an independent pilot under `radioactive_sar_runs/psar_pilot_001/`; it does not read or overwrite the SAR-V1 pilot. Upload the ignored `portable_bundle/` directory to the SAR folder on the server, then run:

```bash
bash run_projected_sar.sh
```


## Run the independent SPSR method

SPSR implements Stable Principal Subspace Radioactivity in `spsr/`; it does not modify or reuse SAR/P-SAR carrier algorithms. Upload the ignored `portable_bundle/` directory, then run the teacher-first stage:

```bash
bash spsr/run_teacher.sh
```

This performs the SPSR carrier/key/beta calibration, creates clean and marked Qwen datasets, and evaluates teacher text with the frozen text-only Qwen feature verifier. Outputs are saved under `radioactive_sar_runs/spsr_pilot_001/`. The report records the predeclared teacher gate; if it passes, start clean-versus-marked student distillation and held-out verification with:

```bash
bash spsr/run_student.sh
```

The student stage reuses the existing response-only LoRA SFT implementation for both datasets, then text-verifies free Llama generations using the same saved Qwen references. JSON, CSV, Markdown and feature-shift plots are written under the SPSR run folder. Both stages resume from verified saved batches and calibration artifacts. They require the server's model dependencies and GPU. The SPSR CPU logic tests do not load models or invoke the GPU.

Generation receipts remain eight prompts wide. On a single L40, teacher inference starts with a 32-request microbatch, student inference with 16, and feature extraction with 128 blocks; CUDA OOM automatically halves the active chunk and retries. Clean references keep all four independent responses per prompt and use direct beta-zero block sampling. That is distributionally equivalent to uniform selection among the previous eight clean candidates, but it is not bitwise identical; new batch receipts record this RNG/backend provenance. Previously verified batches remain eligible for reuse.

For PBS jobs, `SPSR_MAX_RUNTIME_HOURS=23` asks the pipeline to pause at an atomic generation or feature checkpoint with a 15-minute scheduler margin. The same launch command resumes from the verified artifacts:

```bash
SPSR_MAX_RUNTIME_HOURS=23 bash spsr/run_teacher.sh
SPSR_MAX_RUNTIME_HOURS=23 bash spsr/run_student.sh
```

To measure just the first missing generation checkpoint (for example, the next clean-reference batch) without proceeding through the full stage, run:

```bash
SPSR_STOP_AFTER_NEW_BATCHES=1 bash spsr/run_teacher.sh
```

This exits with `CHECKPOINTED_PAUSED` after writing one new verified batch. Then rerun `bash spsr/run_teacher.sh` without that variable to continue the experiment.
