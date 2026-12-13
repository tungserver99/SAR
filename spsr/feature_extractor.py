"""Mask-aware feature pooling and response block tokenization for SPSR."""

from __future__ import annotations

import sys
from typing import Sequence

import torch


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool the explicitly selected token positions; empty rows map to zero."""
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError("SPSR_POOL_SHAPE_MISMATCH")
    valid = mask.to(device=hidden.device, dtype=torch.bool)
    counts = valid.sum(dim=1)
    pooled = (hidden * valid.unsqueeze(-1).to(hidden.dtype)).sum(dim=1)
    pooled = pooled / counts.clamp_min(1).unsqueeze(-1).to(hidden.dtype)
    return pooled, counts


def partition_blocks(token_ids: Sequence[int], block_size: int = 32) -> list[list[int]]:
    """Split a retokenized response into full blocks and its final partial block."""
    if block_size < 1:
        raise ValueError("SPSR_BLOCK_SIZE_MUST_BE_POSITIVE")
    values = list(token_ids)
    return [values[start:start + block_size] for start in range(0, len(values), block_size)]


class MiddleLayerFeatureExtractor:
    """Extract one middle-layer activation without retaining other layer states."""

    def __init__(self, model, tokenizer, layer_index: int | None = None, microbatch: int = 8):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise ValueError("SPSR_UNSUPPORTED_MODEL_LAYER_LAYOUT")
        self.layer_index = len(layers) // 2 if layer_index is None else int(layer_index)
        if not 0 <= self.layer_index < len(layers):
            raise ValueError("SPSR_MIDDLE_LAYER_INDEX_OUT_OF_RANGE")
        self.layer = layers[self.layer_index]
        self.microbatch = max(1, int(microbatch))
        self.special_ids = set(getattr(tokenizer, "all_special_ids", ()))
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("SPSR_TOKENIZER_NEEDS_PAD_OR_EOS")

    @torch.inference_mode()
    def _hidden(self, sequences: list[list[int]]) -> list[torch.Tensor]:
        if not sequences:
            return []
        maximum = max(map(len, sequences))
        if maximum == 0:
            return [torch.zeros((0, self.model.config.hidden_size), dtype=torch.float32) for _ in sequences]
        output = []
        for start in range(0, len(sequences), self.microbatch):
            batch = sequences[start:start + self.microbatch]
            width = max(map(len, batch))
            ids = torch.full((len(batch), width), int(self.pad_id), device=self.device, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for index, tokens in enumerate(batch):
                if tokens:
                    ids[index, :len(tokens)] = torch.as_tensor(tokens, device=self.device, dtype=torch.long)
                    mask[index, :len(tokens)] = 1
            captured: list[torch.Tensor] = []

            class _StopAtFeatureLayer(Exception):
                pass

            def capture(_module, _inputs, layer_output):
                value = layer_output[0] if isinstance(layer_output, tuple) else layer_output
                captured.append(value.detach())
                raise _StopAtFeatureLayer

            hook = self.layer.register_forward_hook(capture)
            try:
                position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
                try:
                    self.model.model(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                                     use_cache=False, return_dict=True)
                except _StopAtFeatureLayer:
                    pass
            finally:
                hook.remove()
            if len(captured) != 1:
                raise RuntimeError("SPSR_MIDDLE_LAYER_CAPTURE_FAILED")
            for row, tokens in enumerate(batch):
                output.append(captured[0][row, :len(tokens)].float().cpu())
        return output

    @torch.inference_mode()
    def _hidden_pooled(self, sequences: list[list[int]], masks: list[list[bool]] | None = None,
                       return_device: bool = False
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        """Capture and pool middle-layer token states on-device, returning only row vectors."""
        if not sequences:
            return (torch.empty((0, self.model.config.hidden_size), device=self.device if return_device else "cpu"),
                    torch.empty((0,), dtype=torch.bool, device=self.device if return_device else "cpu"))
        if masks is None:
            masks = [[int(token) not in self.special_ids for token in row] for row in sequences]
        if len(masks) != len(sequences) or any(len(a) != len(b) for a, b in zip(sequences, masks)):
            raise ValueError("SPSR_FEATURE_MASK_SHAPE_MISMATCH")
        pooled_rows, pooled_batches, validity = [], [], []
        cursor = 0
        microbatch = self.microbatch
        while cursor < len(sequences):
            batch = sequences[cursor:cursor + microbatch]
            batch_masks = masks[cursor:cursor + microbatch]
            width = max((len(row) for row in batch), default=0)
            if width == 0:
                if return_device:
                    pooled_batches.append(torch.zeros((len(batch), self.model.config.hidden_size),
                        device=self.device, dtype=torch.float32))
                else:
                    pooled_rows.extend(torch.zeros((len(batch), self.model.config.hidden_size), dtype=torch.float32))
                validity.extend([False] * len(batch))
                cursor += len(batch)
                continue
            ids = torch.full((len(batch), width), int(self.pad_id), device=self.device, dtype=torch.long)
            attention = torch.zeros_like(ids)
            pool_mask = torch.zeros((len(batch), width), device=self.device, dtype=torch.bool)
            for index, (tokens, keep) in enumerate(zip(batch, batch_masks)):
                if tokens:
                    size = len(tokens)
                    ids[index, :size] = torch.as_tensor(tokens, device=self.device, dtype=torch.long)
                    attention[index, :size] = 1
                    pool_mask[index, :size] = torch.as_tensor(keep, device=self.device, dtype=torch.bool)
            captured: list[torch.Tensor] = []

            class _StopAtFeatureLayer(Exception):
                pass

            def capture(_module, _inputs, layer_output):
                value = layer_output[0] if isinstance(layer_output, tuple) else layer_output
                captured.append(value.detach())
                raise _StopAtFeatureLayer

            hook = self.layer.register_forward_hook(capture)
            try:
                position_ids = (attention.cumsum(-1) - 1).clamp_min(0)
                try:
                    self.model.model(input_ids=ids, attention_mask=attention, position_ids=position_ids,
                                     use_cache=False, return_dict=True)
                except _StopAtFeatureLayer:
                    pass
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or microbatch <= 1:
                    raise
                hook.remove()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                next_microbatch = max(1, microbatch // 2)
                print(f"[SAR] SPSR feature CUDA OOM: retrying feature batch at {next_microbatch} blocks (was {microbatch})",
                      file=sys.stderr, flush=True)
                microbatch = next_microbatch
                continue
            finally:
                if hook.id is not None:
                    hook.remove()
            if len(captured) != 1:
                raise RuntimeError("SPSR_MIDDLE_LAYER_CAPTURE_FAILED")
            states = captured[0].float()
            counts = pool_mask.sum(dim=1)
            sums = (states * pool_mask.unsqueeze(-1)).sum(dim=1)
            batch_pooled = sums / counts.clamp_min(1).unsqueeze(-1)
            if return_device:
                pooled_batches.append(batch_pooled.detach())
            else:
                pooled_rows.extend(batch_pooled.detach().cpu().unbind(0))
            validity.extend((counts > 0).detach().cpu().tolist())
            cursor += len(batch)
        pooled = torch.cat(pooled_batches, dim=0) if return_device else torch.stack(pooled_rows)
        valid = torch.as_tensor(validity, dtype=torch.bool, device=self.device if return_device else "cpu")
        return pooled, valid

    @torch.inference_mode()
    def standalone_continuation_features(self, prefixes: list[list[int]],
                                        continuations: list[list[int]],
                                        return_device: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute only the standalone continuation view used by marked candidate ranking."""
        if len(prefixes) != len(continuations):
            raise ValueError("SPSR_PAIRED_VIEW_COUNT_MISMATCH")
        sequences, masks = [], []
        for continuation in continuations:
            visible = [int(token) for token in continuation if int(token) not in self.special_ids]
            text = self.tokenizer.decode(visible, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            tokens = [int(token) for token in self.tokenizer.encode(text, add_special_tokens=False)]
            sequences.append(tokens)
            masks.append([int(token) not in self.special_ids for token in tokens])
        return self._hidden_pooled(sequences, masks, return_device=return_device)

    @torch.inference_mode()
    def continuation_views(self, prefixes: list[list[int]], continuations: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return prompt-conditioned and standalone pooled features for paired continuations."""
        if len(prefixes) != len(continuations):
            raise ValueError("SPSR_PAIRED_VIEW_COUNT_MISMATCH")
        conditioned, standalone, valid = [], [], []
        for prefix, continuation in zip(prefixes, continuations):
            visible = [int(t) for t in continuation if int(t) not in self.special_ids]
            text = self.tokenizer.decode(visible, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            standalone_ids = self.tokenizer.encode(text, add_special_tokens=False)
            conditioned.append([int(t) for t in prefix] + [int(t) for t in continuation])
            standalone.append([int(t) for t in standalone_ids])
            valid.append(bool(visible and standalone_ids))
        a_hidden = self._hidden(conditioned)
        b_hidden = self._hidden(standalone)
        pooled_a, pooled_b = [], []
        for prefix, continuation, standalone_tokens, a, b in zip(prefixes, continuations, standalone, a_hidden, b_hidden):
            a_mask = torch.tensor([int(t) not in self.special_ids for t in continuation], dtype=torch.bool)
            _, a_start = len(prefix), len(prefix)
            if a_start + len(continuation) > len(a):
                raise RuntimeError("SPSR_CONDITIONED_FEATURE_ALIGNMENT_FAILED")
            if a_mask.any():
                pooled_a.append(a[a_start:a_start + len(continuation)][a_mask].mean(dim=0))
            else:
                pooled_a.append(torch.zeros(self.model.config.hidden_size))
            b_mask = torch.tensor([int(t) not in self.special_ids for t in standalone_tokens], dtype=torch.bool)
            if b_mask.any():
                pooled_b.append(b[b_mask].mean(dim=0))
            else:
                pooled_b.append(torch.zeros(self.model.config.hidden_size))
        return torch.stack(pooled_a), torch.stack(pooled_b), torch.as_tensor(valid, dtype=torch.bool)

    @torch.inference_mode()
    def standalone_block_features(self, token_blocks: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [list(map(int, block)) for block in token_blocks]
        masks = [[int(token) not in self.special_ids for token in row] for row in rows]
        return self._hidden_pooled(rows, masks)
