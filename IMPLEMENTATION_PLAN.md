# SAR Radioactive Fingerprinting Implementation Plan

> **For agentic workers:** Implement inline in the current SAR workspace; do not modify the read-only KLRD_RS checkout.

**Goal:** Add a runnable SAR V1 experiment in this folder that reuses KLRD_RS frozen E1/E2/E3 behavior and provides one shell script for the full server-side sequence.

**Architecture:** Keep the experiment implementation and a pinned copy of the required `klrd_rs` Python package in this SAR folder. Use a local `portable_bundle/` for verified E1/E2/E3 frozen inputs; a preparation script builds it from the supplied KLRD_RS checkout, and Git ignores the private bundle. The server needs only the SAR folder, its prepared bundle, its Python environment, and model cache. A single `.sh` file invokes each CLI stage in order and never configures Python or installs packages.

**Tech Stack:** Python, PyTorch, NumPy, existing KLRD_RS modules; Bash launcher; CPU-only toy tests.

**Spec:** `KLRD_RS_SAR_Radioactive_Codex_Guide.md`

## Global Constraints

- Preserve E1 geometry, keys, receipts, global lambda, E2 sampler protocol and KLRD spherical verifier.
- Teacher Qwen2.5-3B-Instruct stays frozen; student is `meta-llama/Llama-3.2-3B-Instruct` and trains only on text with response-only CE.
- SAR uses analytic tangent, `r=b/a`, calibration-only `r_ref`, clamp `[0.5,2.0]`, and independent lambda calibration at mean KL `<=0.005` and p99 `<=0.05`.
- Never fit thresholds on teacher/student outputs or select settings by held-out p-values.
- Do not download models, install packages, run GPU inference/training, or launch real experiments while coding.
- Missing private artifacts fail clearly; do not generate substitute data or write historic run folders. The private bundle is checksum-verified and excluded from Git.
- The launcher runs `inspect → calibrate → generate → sft → evaluate → report`; execution on the GPU server is user initiated.

## Review Focus

- Degenerate or nonfinite calibration contexts use `w=1`; insufficient valid calibration fails closed.
- Batch-specific directions/strengths broadcast per row without mixing prompt RNG or EOS state.
- Lambda calibration measures `KL(q||p0)` and refuses a zero or infeasible budget result.
- Train/eval/calibration cohorts are disjoint by ID, exact text hash, and normalized hash.
- Student verification consumes generated text replayed with the clean Qwen tokenizer and unchanged verifier.

---

### Task 1: Analytic SAR gate and calibration logic

**Files:**
- Create: `sar_core.py`
- Create: `tests/test_sar_core.py`

**Interfaces:** `directional_statistics(readout, residual, direction, a_floor)`, `fit_gate_reference(a_values, b_values)`, `context_strength(a,b,r_ref,a_floor)`, and a lambda-calibration adapter around `klrd_rs.math.choose_lambda`.

- [x] Write toy tensor tests for centered analytic tangent, finite-difference parity, per-row directions, zero-strength parity, clamp/fallback and fail-closed reference.
- [x] Run tests and observe missing API failures.
- [x] Implement only math and calibration adapter; do not alter KLRD source.
- [x] Run the core test file on CPU.

### Task 2: Cohort and immutable run artifacts

**Files:**
- Create: `sar_pipeline.py`
- Create: `tests/test_sar_cohorts.py`

**Interfaces:** inspect required files without model loading; load frozen source via `load_frozen`; validate user prompt inputs and split overlap; write atomic JSON/JSONL with hashes under the selected run directory.

- [x] Test overlapping IDs/text, matching arms, atomic serialization identity, and missing-artifact diagnostics using temporary fixtures.
- [x] Run tests and observe missing API failures.
- [x] Implement cohort/run identity checks and inspect mode using existing KLRD I/O/cohort helpers where possible.
- [x] Run the cohort test file on CPU.

### Task 3: SAR calibration, E2-backed generation, text-only SFT and evaluation/report CLI

**Files:**
- Modify: `sar_pipeline.py`
- Create: `main_radioactive_sar.py`
- Create: `tests/test_sar_cli.py`

**Interfaces:** CLI modes `inspect`, `calibrate`, `generate`, `sft`, `evaluate`, `report`; arms `clean`, `klrd`, `sar`, `random_gate`. Real model stages resolve exact E2/E3 APIs and fail before model loading if receipts/cohorts are missing or changed. Evaluation calls the unchanged `SphericalBlackBoxVerifier` on returned student text only.

- [x] Test CLI parsing, missing-artifact behavior, mode isolation, CE masking policy and aggregate report behavior with toy fixtures.
- [x] Run tests and observe missing API failures.
- [x] Implement orchestration and row-wise E2 cached sampling, independent calibration receipts, text-only LoRA CE, free generation, and unchanged verifier/report calls.
- [x] Run only CPU/toy CLI tests; never invoke real inference or training.

### Task 4: Single server launcher

**Files:**
- Create: `run_radioactive_sar.sh`

- [x] Add an argument-checked sequential launcher with no environment installation or Python executable path; model loading may fetch missing Hugging Face snapshots, and prompt defaults are explicit and receipt-verified.
- [x] Validate shell syntax and assert it dispatches each stage in order.

### Task 5: Final review and user run commands

- [x] Review every requirement in the guide against implementation and tests.
- [x] Verify source tree remained unchanged and no GPU/model/network command was run.
- [x] Deliver the one `.sh` launcher plus the Python files it calls, exact artifact prerequisites, and CPU verification results.

