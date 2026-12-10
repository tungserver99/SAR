"""Mask-aware feature pooling and response block tokenization for SPSR."""

from __future__ import annotations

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
        hidden = self._hidden([list(map(int, block)) for block in token_blocks])
        features, valid = [], []
        for tokens, states in zip(token_blocks, hidden):
            keep = torch.tensor([int(token) not in self.special_ids for token in tokens], dtype=torch.bool)
            if keep.any():
                features.append(states[keep].mean(0))
                valid.append(True)
            else:
                features.append(torch.zeros(self.model.config.hidden_size))
                valid.append(False)
        return torch.stack(features), torch.as_tensor(valid, dtype=torch.bool)
