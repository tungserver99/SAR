import itertools
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from spsr.carrier import fit_noise_aware_subspace, fit_stable_subspace, transform_features
from spsr.feature_extractor import mean_pool, partition_blocks
from spsr.generator import calibrate_beta, candidate_probabilities, select_candidate
from spsr.inference import (_sample_candidates, _sample_candidates_batch, chat_prompt_ids,
                            SPSRDecoder, _chunks_with_oom_fallback, generate_student_response,
                            generate_student_responses_batch, response_features,
                            VLLMGenerationBackend, OptimizedSPSRDecoder,
                            _cache_object, _legacy_cache, _repeat_cache_view,
                            _select_cache_row, teacher_inference_dtype)
from spsr.statistics import aggregate_query_groups, compare_populations, exact_rademacher_tail, _heldout_tpr_at_fpr
from spsr.pipeline import (_generate_population, _response_features_with_progress,
                           _reusable_batch, _write_batch, SPSRCheckpointedPause,
                           _copy_spsr_student_artifacts, _student_report, load_config)
from spsr.data import prepare_spsr_cohorts
from spsr.benchmark_inference import make_synthetic_carrier, summarize_measurement
from sar_pipeline import atomic_json, atomic_jsonl, sha256_file, stable_digest, validate_prompt_splits


class SPSRCoreTests(unittest.TestCase):
    def test_vllm_backend_uses_prompt_token_ids_and_per_request_sampling_seeds(self):
        class SamplingParams:
            def __init__(self, **kwargs):
                self.values = kwargs

        class LLM:
            def generate(self, prompts, params, lora_request=None, use_tqdm=True):
                self.call = (prompts, params, lora_request, use_tqdm)
                return [type("Request", (), {"outputs": [type("Completion", (), {"token_ids": [seed]})()]})()
                    for seed in [item.values["seed"] for item in params]]

        llm = LLM()
        lora = object()
        backend = VLLMGenerationBackend(llm, SamplingParams, lora_request=lora)
        tokens = backend.generate_token_ids([[1, 2], [3]], [11, 12], max_tokens=17,
            temperature=0.8, top_p=1.0)
        prompts, params, sent_lora, use_tqdm = llm.call
        self.assertEqual(prompts, [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3]}])
        self.assertEqual([item.values["seed"] for item in params], [11, 12])
        self.assertTrue(all(item.values["max_tokens"] == 17 for item in params))
        self.assertIs(sent_lora, lora)
        self.assertFalse(use_tqdm)
        self.assertEqual(tokens, [[11], [12]])

    def test_spsr_imported_cohorts_are_verified_without_portable_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "repo"
            output = Path(temp) / "run"
            cohort_dir = output / "cohorts"
            train = [{"prompt_id": "tr1", "prompt": "train"}]
            validation = [{"prompt_id": "va1", "prompt": "validation"}]
            evaluation = [{"prompt_id": "ev1", "prompt": "evaluation"}]
            calibration = [{"prompt_id": "ca1", "prompt": "calibration"}]
            cohort_dir.mkdir(parents=True)
            atomic_jsonl(cohort_dir / "train.jsonl", train)
            atomic_jsonl(cohort_dir / "train_validation.jsonl", validation)
            atomic_jsonl(cohort_dir / "evaluation.jsonl", evaluation)
            atomic_jsonl(cohort_dir / "spsr_calibration.jsonl", calibration)
            cohort_manifest = {"train_rows_sha256": stable_digest(train),
                "validation_rows_sha256": stable_digest(validation),
                "evaluation_rows_sha256": stable_digest(evaluation)}
            atomic_json(cohort_dir / "manifest.json", cohort_manifest)
            audit = validate_prompt_splits(train, validation, evaluation, calibration)
            atomic_json(cohort_dir / "spsr_calibration_manifest.json", {
                "count": 1, "calibration_rows_sha256": stable_digest(calibration),
                "cohort_manifest_sha256": sha256_file(cohort_dir / "manifest.json"),
                "disjoint_audit": audit})
            with patch("spsr.data.prepare_cohorts", side_effect=AssertionError("must use imported cohorts")):
                result = prepare_spsr_cohorts(root, output, calibration_count=1)
            self.assertEqual(result["spsr_calibration"], calibration)
            self.assertEqual(result["train"], train)

    def test_tpr_at_one_percent_fpr_uses_disjoint_query_groups(self):
        negatives = np.random.default_rng(44).permutation(2000).astype(float)
        results = {
            "positive": {"groups": [{"Q": 10, "group_index": i, "directional_score": 3000.0 + float(score)}
                                      for i, score in enumerate(negatives)]},
            "negative": {"groups": [{"Q": 10, "group_index": i, "directional_score": float(score)}
                                      for i, score in enumerate(negatives)]},
        }
        metric = _heldout_tpr_at_fpr(results, "positive", "negative", 10, 0.01)
        self.assertEqual(metric["tpr"], 1.0)
        self.assertLessEqual(abs(metric["observed_fpr"] - 0.01), 0.015)

    def test_microbenchmark_metrics_use_generated_tokens_and_wall_time(self):
        result = summarize_measurement([
            {"generated_token_count": 12, "visible_token_count": 11},
            {"generated_token_count": 8, "visible_token_count": 8}],
            elapsed_seconds=4.0, peak_allocated_bytes=1_000_000_000,
            peak_reserved_bytes=2_000_000_000,
            stage_times={"candidate_generation": 1.0, "feature_extraction": 2.0,
                         "candidate_selection": .25})
        self.assertEqual(result["response_count"], 2)
        self.assertEqual(result["generated_output_tokens"], 20)
        self.assertEqual(result["visible_output_tokens"], 19)
        self.assertEqual(result["mean_seconds_per_response"], 2.0)
        self.assertEqual(result["tokens_per_second"], 5.0)
        self.assertEqual(result["peak_gpu_memory_gb"], 2.0)
        self.assertEqual(result["spsr_stage_seconds"]["feature_extraction"], 2.0)

    def test_microbenchmark_synthetic_carrier_is_fixed_and_32_dimensional(self):
        first = make_synthetic_carrier(hidden_size=64, seed=23)
        second = make_synthetic_carrier(hidden_size=64, seed=23)
        self.assertEqual(first["basis"].shape, (64, 32))
        self.assertEqual(first["whitening"].shape, (32, 32))
        self.assertEqual(first["key"].shape, (32,))
        self.assertTrue(np.array_equal(first["basis"], second["basis"]))
        self.assertTrue(np.array_equal(first["key"], second["key"]))
        self.assertAlmostEqual(float(np.linalg.norm(first["key"])), 1.0)

    def test_optimized_cache_forks_with_expanded_views_and_selects_one_row(self):
        key = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2)
        value = key + 1
        expanded = _repeat_cache_view(((key, value),), 8)
        self.assertEqual(expanded[0][0].shape, (8, 2, 3, 2))
        self.assertEqual(expanded[0][0].stride(0), 0)
        selected = _select_cache_row(expanded, 5)
        self.assertEqual(selected[0][0].shape, (1, 2, 3, 2))
        self.assertTrue(torch.equal(selected[0][0], key))

    def test_cache_helpers_support_transformers_v5_layer_cache_api(self):
        class Layer:
            def __init__(self, keys, values):
                self.keys, self.values = keys, values

        key = torch.zeros((1, 2, 3, 4))
        value = key + 1
        class LayerCache:
            layers = [Layer(key, value)]

            def __iter__(self):
                return iter(((key, value, None),))

        self.assertEqual(_legacy_cache(LayerCache()), ((key, value),))

        class V5DynamicCache:
            def __init__(self, ddp_cache_data=None):
                self.data = tuple(ddp_cache_data)

        with patch("transformers.cache_utils.DynamicCache", V5DynamicCache):
            converted = _cache_object(((key, value),))
        self.assertEqual(converted.data, ((key, value),))

    def test_optimized_decoder_generates_eight_candidates_from_one_shared_cache(self):
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.batch_sizes = []

            def __call__(self, input_ids, past_key_values, attention_mask, position_ids,
                         use_cache, cache_position=None):
                self.batch_sizes.append(input_ids.shape[0])
                key, value = past_key_values[0]
                appended = input_ids.float().reshape(input_ids.shape[0], 1, 1, 1)
                key = torch.cat((key, appended), dim=-2)
                value = torch.cat((value, appended), dim=-2)
                logits = torch.zeros((input_ids.shape[0], 1, 6), device=input_ids.device)
                logits[..., 1] = 10.0
                return type("Output", (), {"past_key_values": ((key, value),),
                                           "logits": logits})()

        decoder = OptimizedSPSRDecoder.__new__(OptimizedSPSRDecoder)
        decoder.candidate_count = 8
        decoder.top_p = 1.0
        decoder.model = FakeModel()
        decoder.tokenizer = type("Tokenizer", (), {"eos_token_id": 5, "pad_token_id": 0})()
        cache = ((torch.zeros((1, 1, 2, 1)), torch.zeros((1, 1, 2, 1))),)
        logits = torch.tensor([[0.0, 10.0, 0.0, 0.0, 0.0, 0.0]])
        candidates, selected_cache, _, masks = decoder.generate_candidates_with_cache(
            cache, logits, torch.ones((1, 2), dtype=torch.long), max_tokens=3, seed=21)
        self.assertEqual(candidates, [[1, 1, 1]] * 8)
        self.assertEqual(decoder.model.batch_sizes, [8, 8, 8])
        self.assertEqual(selected_cache[0][0].shape, (8, 1, 5, 1))
        self.assertEqual(masks.shape, (8, 5))

    def test_teacher_inference_dtype_uses_fp16_when_bf16_is_unsupported(self):
        self.assertEqual(teacher_inference_dtype(False), torch.float16)
        self.assertEqual(teacher_inference_dtype(True), torch.bfloat16)

    def test_noise_aware_carrier_solves_regularized_generalized_eigenproblem_and_whitens(self):
        rng = np.random.default_rng(412)
        groups, pairs, hidden = 6, 16, 9
        shared = rng.normal(size=(groups, 1, hidden)) * 4.0
        latent = rng.normal(size=(groups, pairs, 3))
        projection = rng.normal(size=(hidden, 3))
        view_a = shared + latent @ projection.T + rng.normal(size=(groups, pairs, hidden)) * 0.2
        view_b = shared + latent @ projection.T + rng.normal(size=(groups, pairs, hidden)) * 0.3
        result = fit_noise_aware_subspace(view_a, view_b, dimension=3)

        self.assertEqual(result["basis"].shape, (hidden, 3))
        self.assertEqual(result["whitening"].shape, (3, 3))
        self.assertTrue(np.all(result["generalized_eigenvalues"] > 0))
        self.assertTrue(np.allclose(result["noise_covariance_regularized"],
                                    result["noise_covariance_regularized"].T))
        left = result["stable_covariance"] @ result["basis"]
        right = result["noise_covariance_regularized"] @ result["basis"]
        self.assertTrue(np.allclose(left, right * result["generalized_eigenvalues"], atol=1e-7, rtol=1e-6))
        self.assertLess(result["whitening_error_fro"], 1e-4)
        self.assertGreater(result["noise_shrinkage"], 0.0)
        self.assertLessEqual(result["noise_shrinkage"], 1.0)
        self.assertGreater(result["noise_regularization"], 0.0)
        self.assertTrue(all(result["basis"][np.argmax(np.abs(result["basis"][:, j])), j] > 0
                            for j in range(3)))

    def test_noise_aware_carrier_rejects_insufficient_positive_generalized_rank(self):
        a = np.zeros((4, 5, 6), dtype=np.float64)
        b = a.copy()
        a[:, :, 0] = np.arange(5)
        b[:, :, 0] = np.arange(5)
        with self.assertRaisesRegex(ValueError, "FEWER_THAN_3_POSITIVE_GENERALIZED_EIGENVALUES"):
            fit_noise_aware_subspace(a, b, dimension=3)

    def test_r128_e3_spsr_config_has_requested_values(self):
        config = load_config()
        self.assertEqual(config["sft"]["train_samples"], 2000)
        self.assertEqual(config["sft"]["validation_samples"], 200)
        self.assertEqual(config["sft"]["epochs"], 3)
        self.assertEqual(config["sft"]["lora_rank"], 128)
        self.assertEqual(config["sft"]["lora_alpha"], 128)
        self.assertEqual(config["sft"]["lora_dropout"], 0.05)
        self.assertEqual(config["sft"]["learning_rate"], 1e-4)
        self.assertEqual(config["sft"]["effective_batch_size"], 8)
        self.assertEqual(config["sft"]["total_optimizer_steps"], 750)

    def test_student_artifact_initializer_reuses_only_teacher_and_original_llama(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, destination = root / "spsr_pilot_001", root / "spsr_pilot_001_r128_e3"
            expected = ["calibration/carrier.npz", "cohorts/manifest.json",
                "generation/clean/responses.jsonl", "generation/marked/responses.jsonl",
                "generation/clean_references/responses.jsonl", "generation/original_llama/responses.jsonl",
                "features/clean_references.npz", "features/original_llama.npz",
                "teacher_evaluation.json", "provenance/student_model.json"]
            for relative in expected + ["sft/clean/adapter/adapter_model.safetensors",
                                        "generation/clean_distilled_llama/responses.jsonl"]:
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(relative, encoding="utf-8")
            _copy_spsr_student_artifacts(source, destination)
            self.assertTrue(all((destination / relative).is_file() for relative in expected))
            self.assertFalse((destination / "sft/clean/adapter/adapter_model.safetensors").exists())
            self.assertFalse((destination / "generation/clean_distilled_llama/responses.jsonl").exists())

    def test_student_auc_and_fpr_are_reported_separately_for_each_negative_population(self):
        key = np.array([1.0, -1.0]) / np.sqrt(2.0)
        negative = np.zeros((40, 2))
        marked_student = np.tile(key * 10.0, (40, 1))
        comparison = compare_populations({
            "clean_qwen": np.tile(key * 100.0, (40, 1)),
            "marked_qwen": np.tile(key * 5.0, (40, 1)),
            "original_llama": negative,
            "clean_distilled_llama": np.tile(key * 1.0, (40, 1)),
            "spsr_distilled_llama": marked_student,
        }, np.zeros_like(negative), key, budgets=(20,))
        row = comparison["comparisons"][0]
        self.assertEqual(row["student_spsr_vs_clean_teacher_auc"], 0.0)
        self.assertEqual(row["student_spsr_vs_original_llama_auc"], 1.0)
        self.assertEqual(row["student_spsr_vs_clean_distilled_llama_auc"], 1.0)
        self.assertIn("clean_teacher_empirical_fpr_at_1e_4", row)
        self.assertIn("original_llama_empirical_fpr_at_1e_4", row)
        self.assertIn("clean_distilled_llama_empirical_fpr_at_1e_4", row)
        self.assertNotIn("student_negative_control_empirical_fpr_at_1e_4", row)

    def test_student_auc_does_not_require_experimental_controls_to_be_present(self):
        key = np.array([1.0, -1.0]) / np.sqrt(2.0)
        values = np.tile(key, (40, 1))
        comparison = compare_populations({
            "clean_qwen": np.zeros_like(values),
            "marked_qwen": values,
            "spsr_distilled_llama": values,
        }, np.zeros_like(values), key, budgets=(20,))
        row = comparison["comparisons"][0]
        self.assertIsNotNone(row["student_spsr_vs_clean_teacher_auc"])
        self.assertIsNone(row["student_spsr_vs_original_llama_auc"])
        self.assertIsNone(row["student_spsr_vs_clean_distilled_llama_auc"])

    def test_student_report_labels_each_auc_and_fpr_negative_population(self):
        comparison = {"Q": 20, "teacher_marked_vs_clean_teacher_auc": None,
            "student_spsr_vs_clean_teacher_auc": 0.7,
            "student_spsr_vs_original_llama_auc": 0.8,
            "student_spsr_vs_clean_distilled_llama_auc": 0.9,
            "spsr_distilled_llama_tpr_at_1e_4": 0.5,
            "clean_teacher_empirical_fpr_at_1e_4": 0.1,
            "original_llama_empirical_fpr_at_1e_4": 0.2,
            "clean_distilled_llama_empirical_fpr_at_1e_4": 0.3}
        result = {"verification": {"comparisons": [comparison], "populations": {
            "spsr_distilled_llama": {"groups": [{"Q": 20, "p_value": 0.01,
                "directional_score": 1.0, "cosine": 0.5, "bit_accuracy": 0.75,
                "minus_log10_p": 2.0, "mean_shift": [0.5, 0.5]}],
                "summary": [{"Q": 20, "independent_groups": 1, "cosine_mean": 0.5,
                    "bit_accuracy_mean": 0.75, "detection_fraction_p_le_1e_4": 0.0,
                    "directional_score_mean": 1.0}]}}}, "sft": {}}
        with tempfile.TemporaryDirectory() as temp:
            _student_report(Path(temp), result)
            markdown = (Path(temp) / "report" / "student.md").read_text(encoding="utf-8")
            csv_text = (Path(temp) / "report" / "student_query_summary.csv").read_text(encoding="utf-8")
        self.assertIn("Student AUC vs Clean Teacher", markdown)
        self.assertIn("Student AUC vs Original Llama", markdown)
        self.assertIn("Student AUC vs Clean Distilled Llama", markdown)
        self.assertIn("Clean Teacher FPR @1e-4", markdown)
        self.assertIn("original_llama_fpr_at_1e_4", csv_text)
        self.assertIn("clean_distilled_llama_fpr_at_1e_4", csv_text)

    def test_beta_zero_batch_generates_each_clean_response_directly_once(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0
            all_special_ids = [0, 2]

            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return [int(messages[0]["content"])]

            def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
                return " ".join(str(token) for token in tokens if token not in self.all_special_ids)

            def encode(self, text, add_special_tokens=False):
                return [int(token) for token in text.split()] if text else []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.config = type("Config", (), {"hidden_size": 1})()
                self.model = type("Inner", (), {"layers": [torch.nn.Identity()]})()
                self.batch_sizes = []

            def generate(self, input_ids, attention_mask, **kwargs):
                self.batch_sizes.append(input_ids.shape[0])
                last = input_ids.masked_fill(attention_mask == 0, -1)[:, -1]
                outputs = []
                for token in last.tolist():
                    outputs.append([5, 2] if token == 1 else ([6, 6] if token == 2 else [2, 2]))
                continuation = torch.tensor(outputs, dtype=torch.long, device=input_ids.device)
                return type("Generated", (), {"sequences": torch.cat([input_ids, continuation], dim=1),
                    "scores": ()})()

        model = Model()
        carrier = {"basis": np.ones((1, 1)), "whitening": np.ones((1, 1)), "feature_mean": np.zeros(1)}
        decoder = SPSRDecoder(model, Tokenizer(), carrier, np.ones(1), beta=0.0,
            block_size=2, max_response_tokens=4, inference_batch_size=2)
        rows = decoder.generate_batch([{"prompt": "1", "prompt_id": "a", "seed": 1},
            {"prompt": "2", "prompt_id": "b", "seed": 2}], beta=0.0, inference_batch_size=2)
        self.assertEqual(model.batch_sizes, [2])
        self.assertEqual([row["prompt_id"] for row in rows], ["a", "b"])
        self.assertEqual([row["block_count"] for row in rows], [1, 1])
        self.assertTrue(rows[0]["eos_terminated"])
        self.assertEqual(rows[0]["sampling"]["inference_implementation"], "spsr_direct_clean_v1")

    def test_legacy_batch_receipt_remains_reusable(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            identity = {"method": "old"}
            rows = [{"prompt_id": "p1", "response": "cached"}]
            _write_batch(directory, 0, identity, rows)
            self.assertEqual(_reusable_batch(directory, 0, identity, ["p1"]), rows)

    def test_feature_batch_checkpoint_is_reused_for_identical_sources(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [int(text)] if text else []

        class Extractor:
            layer_index = 5
            calls = 0

            def standalone_block_features(self, blocks):
                self.calls += 1
                return torch.tensor([[float(block[0]), 1.0] for block in blocks]), torch.ones(len(blocks), dtype=torch.bool)

        carrier = {"basis": np.eye(2), "whitening": np.eye(2), "feature_mean": np.zeros(2)}
        extractor = Extractor()
        with tempfile.TemporaryDirectory() as temp:
            args = (extractor, Tokenizer(), ["1", "2"], carrier, 32, "test features", Path(temp))
            first = _response_features_with_progress(*args, source_order=["a", "b"])
            second = _response_features_with_progress(*args, source_order=["a", "b"])
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertEqual(extractor.calls, 1)

    def test_raw_feature_cache_survives_carrier_changes(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [int(piece) for piece in text.split()] if text else []

        class Extractor:
            layer_index = 5
            calls = 0

            def standalone_block_features(self, blocks):
                self.calls += 1
                return torch.tensor([[float(sum(block)), float(len(block))] for block in blocks]), torch.ones(len(blocks), dtype=torch.bool)

        extractor = Extractor()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            first_carrier = {"basis": np.eye(2), "whitening": np.eye(2), "feature_mean": np.zeros(2)}
            second_carrier = {"basis": np.eye(2), "whitening": np.eye(2), "feature_mean": np.array([1.0, 0.0])}
            first, _, _ = _response_features_with_progress(extractor, Tokenizer(), ["1 2 3"],
                first_carrier, 2, "cached raw", output, source_order=["p1"])
            second, _, _ = _response_features_with_progress(extractor, Tokenizer(), ["1 2 3"],
                second_carrier, 2, "cached raw", output, source_order=["p1"])
        self.assertEqual(extractor.calls, 1)
        self.assertFalse(np.allclose(first, second))

    def test_generation_pause_happens_after_atomic_checkpoint_and_resume_reuses_it(self):
        class Decoder:
            block_size = 32
            max_response_tokens = 512
            inference_batch_size = 1
            calls = 0

            def generate_batch(self, requests, beta, inference_batch_size=None):
                self.calls += len(requests)
                return [{"prompt_id": r["prompt_id"], "response": r["prompt"],
                    "generated_token_count": 1} for r in requests]

        decoder = Decoder()
        prompts = [{"prompt_id": "a", "prompt": "A"}, {"prompt_id": "b", "prompt": "B"}]
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"SPSR_STOP_AFTER_NEW_BATCHES": "1"}):
            with self.assertRaises(SPSRCheckpointedPause):
                _generate_population(decoder, prompts, Path(temp), {"test": 2}, 3, 0.0, batch_size=1)
            self.assertTrue((Path(temp) / "batch_00000.complete.json").is_file())
            with patch.dict("os.environ", {"SPSR_STOP_AFTER_NEW_BATCHES": ""}):
                _generate_population(decoder, prompts, Path(temp), {"test": 2}, 3, 0.0, batch_size=1)
        self.assertEqual(decoder.calls, 2)
    def test_inference_batch_halves_after_oom_and_retries_without_losing_order(self):
        seen_sizes = []

        def operation(chunk):
            seen_sizes.append(len(chunk))
            if len(chunk) > 8:
                raise RuntimeError("CUDA out of memory")
            return chunk

        values = list(range(32))
        self.assertEqual(_chunks_with_oom_fallback(values, 32, operation), values)
        self.assertEqual(seen_sizes[:3], [32, 16, 8])

    def test_population_batches_repeats_and_restores_prompt_repeat_order(self):
        class Decoder:
            block_size = 32
            max_response_tokens = 512
            microbatch = 32
            calls = []

            def generate_batch(self, requests, beta, inference_batch_size=None):
                self.calls.append((requests, inference_batch_size))
                return [{"prompt_id": request["prompt_id"], "prompt": request["prompt"],
                    "response": f"{request['prompt_id']}:{request['repeat_index']}",
                    "repeat_index": request["repeat_index"]} for request in requests]

        decoder = Decoder()
        prompts = [{"prompt_id": "a", "prompt": "A"}, {"prompt_id": "b", "prompt": "B"}]
        with tempfile.TemporaryDirectory() as temp:
            rows = _generate_population(decoder, prompts, Path(temp), {"test": 1}, 10, 0.0,
                repeats=4, batch_size=8)
        self.assertEqual(len(decoder.calls), 1)
        self.assertEqual(len(decoder.calls[0][0]), 8)
        self.assertEqual([item["response"] for item in rows[0]["references"]],
            ["a:0", "a:1", "a:2", "a:3"])
        self.assertEqual([item["response"] for item in rows[1]["references"]],
            ["b:0", "b:1", "b:2", "b:3"])

    def test_standalone_continuation_retokenizes_visible_text_only(self):
        from spsr.feature_extractor import MiddleLayerFeatureExtractor

        class Tokenizer:
            all_special_ids = [0, 2]

            def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
                self.decoded = list(tokens)
                return "visible text"

            def encode(self, text, add_special_tokens):
                self.encoded = (text, add_special_tokens)
                return [7, 8]

        extractor = object.__new__(MiddleLayerFeatureExtractor)
        extractor.tokenizer = Tokenizer()
        extractor.special_ids = {0, 2}
        extractor.model = type("Model", (), {"config": type("Config", (), {"hidden_size": 2})()})()
        extractor._hidden_pooled = lambda sequences, masks=None, return_device=False: (
            torch.tensor([[3.0, 4.0]] * len(sequences)), torch.ones(len(sequences), dtype=torch.bool))
        features, valid = extractor.standalone_continuation_features([[1]], [[0, 5, 2]], return_device=True)
        self.assertEqual(extractor.tokenizer.decoded, [5])
        self.assertEqual(extractor.tokenizer.encoded, ("visible text", False))
        self.assertTrue(torch.equal(features, torch.tensor([[3.0, 4.0]])))
        self.assertEqual(features.device.type, "cpu")
        self.assertEqual(valid.tolist(), [True])

    def test_batched_candidate_sampling_left_pads_and_returns_in_request_order(self):
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.seen_ids = None
                self.seen_mask = None
                self.output_scores = None

            def generate(self, input_ids, attention_mask, output_scores, **kwargs):
                self.seen_ids = input_ids.clone()
                self.seen_mask = attention_mask.clone()
                self.output_scores = output_scores
                continuation = torch.tensor([[5], [6]], device=input_ids.device)
                return type("Generated", (), {"sequences": torch.cat([input_ids, continuation], dim=1),
                    "scores": ()})()

        model = Model()
        candidates, logps = _sample_candidates_batch(model, Tokenizer(), [[11, 12], [13]],
            [4, 5], max_tokens=1, temperature=1.0, top_p=1.0, return_logps=False)
        self.assertEqual(candidates, [[5], [6]])
        self.assertEqual(logps, [None, None])
        self.assertEqual(model.seen_ids.tolist(), [[11, 12], [0, 13]])
        self.assertEqual(model.seen_mask.tolist(), [[1, 1], [0, 1]])
        self.assertFalse(model.output_scores)

    def test_student_batch_generation_preserves_prompt_order(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0
            all_special_ids = [0, 2]

            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return [int(messages[0]["content"])]

            def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
                return str(tokens[0]) if tokens else ""

            def encode(self, text, add_special_tokens):
                return [int(text)] if text else []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def generate(self, input_ids, attention_mask, **kwargs):
                values = input_ids[:, -1:] + 10
                return type("Generated", (), {"sequences": torch.cat([input_ids, values], dim=1),
                    "scores": ()})()

        prompts = [{"prompt_id": "a", "prompt": "1"}, {"prompt_id": "b", "prompt": "2"}]
        rows = generate_student_responses_batch(Model(), Tokenizer(), prompts, seed=17,
            max_tokens=1, inference_batch_size=2)
        self.assertEqual([row["prompt_id"] for row in rows], ["a", "b"])
        self.assertEqual([row["response"] for row in rows], ["11", "12"])

    def test_mean_pool_obeys_explicit_continuation_mask_and_empty_rows(self):
        hidden = torch.tensor([[[90.0, 90.0], [1.0, 3.0], [3.0, 5.0]],
                               [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]])
        mask = torch.tensor([[False, True, True], [False, False, False]])
        pooled, counts = mean_pool(hidden, mask)
        self.assertTrue(torch.allclose(pooled[0], torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.equal(pooled[1], torch.zeros(2)))
        self.assertEqual(counts.tolist(), [2, 0])

    def test_response_partition_keeps_nonempty_final_partial_block(self):
        self.assertEqual(partition_blocks(list(range(70)), block_size=32),
                         [list(range(32)), list(range(32, 64)), list(range(64, 70))])
        self.assertEqual(partition_blocks([], block_size=32), [])

    def test_stable_subspace_centers_views_within_group_and_whitens(self):
        rng = np.random.default_rng(4)
        group_shift = rng.normal(size=(5, 1, 6)) * 20
        stable_signal = rng.normal(size=(5, 8, 3))
        projection = rng.normal(size=(6, 3))
        view_a = group_shift + stable_signal @ projection.T + rng.normal(size=(5, 8, 6)) * 1e-3
        view_b = group_shift + stable_signal @ projection.T + rng.normal(size=(5, 8, 6)) * 1e-3
        result = fit_stable_subspace(view_a, view_b, dimension=3, epsilon=1e-8)
        self.assertEqual(result["basis"].shape, (6, 3))
        self.assertEqual(result["whitening"].shape, (3, 3))
        self.assertTrue(np.all(result["stable_eigenvalues"] > 0))
        self.assertLess(result["whitening_error_fro"], 1e-5)
        transformed = transform_features(view_b.reshape(-1, 6), result)
        self.assertEqual(transformed.shape, (40, 3))
        self.assertTrue(np.isfinite(transformed).all())

    def test_stable_subspace_fails_if_positive_rank_is_below_dimension(self):
        view = np.ones((4, 8, 5), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "FEWER_THAN_3_POSITIVE_EIGENVALUES"):
            fit_stable_subspace(view, view, dimension=3)

    def test_exact_rademacher_tail_matches_brute_force_and_includes_ties(self):
        delta = np.array([1.0, -2.0, 0.5, 0.25])
        key = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
        observed = float(key @ delta)
        sums = [float((np.asarray(signs) / 2.0) @ delta)
                for signs in itertools.product((-1.0, 1.0), repeat=4)]
        expected = sum(value >= observed - 1e-12 for value in sums) / len(sums)
        self.assertAlmostEqual(exact_rademacher_tail(delta, key), expected)
        self.assertEqual(exact_rademacher_tail(np.zeros(32), np.ones(32) / np.sqrt(32)), 1.0)
        self.assertGreaterEqual(exact_rademacher_tail(delta, key), 2.0 ** -32)

    def test_query_budgets_use_equal_response_means_and_disjoint_groups(self):
        key = np.array([1.0, -1.0, 1.0, -1.0]) / 2
        features = np.arange(160, dtype=np.float64).reshape(40, 4) / 100
        references = np.zeros_like(features)
        result = aggregate_query_groups(features, references, key, budgets=(10, 20), seed=11)
        self.assertEqual([item["independent_groups"] for item in result["summary"]], [4, 2])
        self.assertEqual(len([item for item in result["groups"] if item["Q"] == 20]), 2)
        self.assertEqual(len(result["groups"][0]["mean_shift"]), 4)

    def test_candidate_beta_zero_is_uniform_and_beta_calibration_hits_budget(self):
        rng = np.random.default_rng(7)
        self.assertTrue(np.allclose(candidate_probabilities(np.zeros(8), 0.0), np.full(8, 1 / 8)))
        self.assertIn(select_candidate(np.zeros(8), 0.0, rng), range(8))
        beta, trace = calibrate_beta(np.tile(np.linspace(-1, 1, 8), (20, 1)), target_kl=0.5)
        self.assertGreater(beta, 0)
        self.assertAlmostEqual(trace[-1]["mean_kl"], 0.5, places=6)

    def test_candidate_beta_calibration_fails_when_budget_is_unattainable(self):
        with self.assertRaisesRegex(ValueError, "BETA_KL_TARGET_UNATTAINABLE"):
            calibrate_beta(np.zeros((5, 8)), target_kl=0.5)

    def test_student_generation_stops_at_eos_and_reports_visible_text_roundtrip(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 2
            all_special_ids = [2]

            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return [1, 3]

            def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
                return "answer" if 5 in tokens else ""

            def encode(self, text, add_special_tokens):
                return [5] if text else []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def generate(self, input_ids, **kwargs):
                continuation = torch.tensor([[5, 2, 2]], dtype=torch.long, device=input_ids.device)
                sequences = torch.cat([input_ids, continuation], dim=1)
                scores = (torch.zeros((1, 8), device=input_ids.device),) * 2
                return type("Generated", (), {"sequences": sequences, "scores": scores})()

        row = generate_student_response(Model(), Tokenizer(), "prompt", "p1", 12, max_tokens=8)
        self.assertEqual(row["response"], "answer")
        self.assertEqual(row["generated_token_count"], 2)
        self.assertTrue(row["eos_terminated"])
        self.assertTrue(row["roundtrip_equal"])

    def test_chat_prompt_ids_accepts_transformers_mapping_output(self):
        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return {"input_ids": [[101, 202, 303]]}

        self.assertEqual(chat_prompt_ids(Tokenizer(), "hello"), [101, 202, 303])

    def test_candidate_sampling_returns_count_sequences_for_one_prompt(self):
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.received_batch_size = None

            def generate(self, input_ids, attention_mask, num_return_sequences, **kwargs):
                self.received_batch_size = input_ids.shape[0]
                rows = input_ids.repeat_interleave(num_return_sequences, dim=0)
                token = torch.full((len(rows), 1), 5, dtype=torch.long, device=rows.device)
                sequences = torch.cat([rows, token], dim=1)
                scores = (torch.zeros((len(rows), 8), device=rows.device),)
                return type("Generated", (), {"sequences": sequences, "scores": scores})()

        model = Model()
        candidates, _ = _sample_candidates(model, Tokenizer(), [1, 3], count=8,
            max_tokens=1, seed=17)
        self.assertEqual(model.received_batch_size, 1)
        self.assertEqual(len(candidates), 8)

    def test_response_scoring_retokenizes_text_and_includes_partial_blocks(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [int(piece) for piece in text.split()] if text else []

        class Extractor:
            def standalone_block_features(self, blocks):
                values = torch.tensor([[float(sum(block)), float(len(block))] for block in blocks])
                return values, torch.ones(len(blocks), dtype=torch.bool)

        carrier = {"basis": np.eye(2), "whitening": np.eye(2), "feature_mean": np.zeros(2)}
        features, empty, counts = response_features(Extractor(), Tokenizer(),
            ["1 2 3", ""], carrier, block_size=2)
        self.assertTrue(np.allclose(features[0], [3.0, 1.5]))
        self.assertTrue(np.allclose(features[1], [0.0, 0.0]))
        self.assertEqual(empty, [False, True])
        self.assertEqual(counts, [3, 0])


if __name__ == "__main__":
    unittest.main()
