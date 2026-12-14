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


## Run Noise-Aware SPSR end to end

Noise-Aware SPSR is a separate experiment and leaves earlier SPSR runs untouched. From the SAR directory, run the complete Teacher → Student pipeline with:

```bash
bash spsr/run_all.sh
```

The run writes to `radioactive_sar_runs/spsr_noise_aware_r128_e3/`. `run_spsr_all.pbs` provides the UTS PBS launcher for the same command. The default runtime budget is 23 hours, checkpoints are written at batch/step boundaries, and resubmitting the same script resumes verified work. Progress is printed to PBS stdout and appended to `logs/pipeline.log` inside the run directory.

At startup the pipeline checks `spsr_pilot_001_r128_e3/` and `spsr_pilot_001/` and imports verified cohorts, paired calibration feature batches, clean Teacher populations, clean references, Original Llama results, and compatible rank-128 Clean Distilled artifacts when available. Source runs are read-only. A new Noise-Aware carrier, key, beta, all marked responses, and carrier-projected verifier features are computed in the new directory. If compatible clean artifacts are unavailable, only those missing populations are generated. The run requires one of the source SPSR artifact directories and the frozen input artifacts it contains; it does not import or require a KLRD-RS checkout at runtime.

The default carrier is 32-dimensional Noise-Aware Stable PCA: paired prompt-conditioned and standalone features are centered within prefix, then solved as a regularized generalized eigenproblem in float64. The original Stable PCA implementation remains available for ablation. The teacher stays pinned to Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; the student stays Llama-3.2-3B-Instruct at the frozen revision recorded by the source experiment. Existing carrier, sampling, SFT, cohort, and verifier settings are preserved. vLLM is attempted first for generation with optimized Transformers fallback; HF models remain responsible for feature extraction. The fallback reason and backend are recorded in provenance.

The Teacher detection gate is reported but does not prevent the student run when the artifacts and numerical validation are valid. The final reports include teacher and student fingerprint metrics, per-control AUC/FPR, operational p-value results, generation quality, and links to prior Stable PCA rank-128/e3 results when present. The exact random-Rademacher test and `1e-4` operational threshold are unchanged. SPSR CPU tests do not load models or run GPU inference.

### Benchmark teacher inference without experiment artifacts

On a CUDA machine with the SPSR dependencies installed, compare clean Transformers, the original SPSR Transformers decoder, and the optimized shared-prefix SPSR Transformers decoder:

```bash
bash spsr/benchmark_inference.sh
```

This standalone microbenchmark uses the pinned Qwen teacher, eight fixed prompts, one warm-up prompt per configuration, and a deterministic synthetic 32-dimensional carrier with beta `1.1845`. The optimized decoder prefills once per prompt, expands the prefix KV cache as zero-copy views for the eight candidates, then carries only the selected candidate cache into the next block. It automatically selects BF16 when supported and FP16 otherwise. The report includes runtime, throughput, peak GPU memory, SPSR stage timings, speedups, and same-input cached/full logits, candidate-score, and selection-probability equivalence checks. It does not need calibration outputs, the portable bundle, UTS data, a student checkpoint, or vLLM. Results and the comparison table are written to `radioactive_sar_runs/spsr_inference_benchmark/benchmark_results.json` and printed in the terminal.
