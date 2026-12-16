"""Memory-safe Qwen3 training wrappers (baseline-fair AC + chunked cross-entropy)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def _apply_ac_to_qwen_layers(model, ac_mode: str) -> None:
    if ac_mode == "none":
        return
    from autoparallel._testing.models.llama3 import _apply_full_ac, _apply_op_sac

    layers = model.model.layers
    for i in range(len(layers)):
        if ac_mode == "full":
            layers[i] = _apply_full_ac(layers[i])
        elif ac_mode == "selective":
            layers[i] = _apply_op_sac(layers[i])
        else:
            raise ValueError(f"Unknown ac_mode: {ac_mode}")


class TrainingLossMemorySafe(torch.nn.Module):
    """Qwen3 causal-LM loss with optional layer AC and fixed-chunk cross-entropy.

    Mathematically equivalent to `TrainingLoss` (when no tokens are masked) while
    avoiding full `[B, S, vocab_size]` fp32 logits materialization. Works identically
    under AutoParallel (Loki Unified / Async Full Recompile) and 1D FSDP2.
    """

    def __init__(self, config, num_loss_chunks: int = 8, ac_mode: str = "selective"):
        super().__init__()
        self.model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        self.num_loss_chunks = int(num_loss_chunks)
        self.ac_mode = ac_mode
        _apply_ac_to_qwen_layers(self.model, ac_mode)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.model.model(tokens, use_cache=False, return_dict=False)[0]
        h = hidden[:, :-1, :]
        tgt = tokens[:, 1:]
        seq_m1 = h.shape[1]
        bsz = h.shape[0]
        n_chunks = self.num_loss_chunks
        if n_chunks <= 1:
            logits = self.model.lm_head(h)
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))

        chunk_sz = seq_m1 // n_chunks
        total_loss = None
        for idx in range(n_chunks):
            start = idx * chunk_sz
            end = seq_m1 if idx == n_chunks - 1 else (idx + 1) * chunk_sz
            logits_c = self.model.lm_head(h[:, start:end, :])
            loss_c = F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]).float(),
                tgt[:, start:end].reshape(-1),
                reduction="mean",
            )
            weighted = loss_c * ((end - start) / seq_m1)
            total_loss = weighted if total_loss is None else (total_loss + weighted)
        return total_loss
