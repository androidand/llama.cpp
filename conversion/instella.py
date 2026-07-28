from __future__ import annotations

import gguf

from .deepseek import DeepseekV2Model
from .base import ModelBase


@ModelBase.register("InstellaMoEForCausalLM")
class InstellaMoEModel(DeepseekV2Model):
    """AMD Instella-MoE (e.g. amd/Instella-MoE-16B-A3B-Think).

    Registered on the `architectures` entry, NOT on `model_type`: the checkpoints
    declare `model_type: "deepseek_v3"`, so keying off model_type would silently
    capture genuine DeepSeek-V3 models.

    The weights are a DeepSeek-V3 derivative and reuse that tensor layout wholesale
    (MLA with a null q_lora_rank, sigmoid/noaux_tc routing, pre-fused shared experts),
    so DeepseekV2Model does nearly all the work. Two additions:

      * `self_attn.gate_proj` -> `attn_gate` (gated MLA). The mapping already exists
        in tensor_mapping.py (added for afmoe), so it only needs to be in this arch's
        MODEL_TENSORS list.
      * a distinct GGUF architecture, because FarSkip changes the residual topology
        and must not be loaded by the deepseek2 graph.
    """

    model_arch = gguf.MODEL_ARCH.INSTELLA_MOE

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        hparams = self.hparams

        # FarSkip and gated attention are implied by the architecture rather than
        # stored as new GGUF keys, so refuse any checkpoint that does not match what
        # src/models/instella-moe.cpp implements instead of silently mis-converting.
        if not hparams.get("farskip", False):
            raise ValueError(
                "Instella-MoE checkpoint has farskip=False; the instella-moe graph "
                "always applies FarSkip. Convert as deepseek2 instead."
            )
        if not hparams.get("gated_attention", False):
            raise ValueError(
                "Instella-MoE checkpoint has gated_attention=False; the instella-moe "
                "graph always applies the attention gate."
            )
        # FarSkip must be active on every layer - the reference implementation allows
        # restricting it to a layer range, which the graph does not model.
        if hparams.get("farskip_start_idx", 0) != 0:
            raise ValueError("Instella-MoE: farskip_start_idx != 0 is not supported")
        if hparams.get("farskip_end_idx", 10000) < hparams["num_hidden_layers"] - 1:
            raise ValueError("Instella-MoE: partial-depth FarSkip is not supported")
        if hparams.get("attn_only_farskip", False) or hparams.get("mlp_only_farskip", False):
            raise ValueError(
                "Instella-MoE: attn_only_farskip / mlp_only_farskip variants are not "
                "supported (the graph implements the full two-stream form)"
            )

        # sigmoid scoring is written generically by TextModel from `scoring_func`,
        # but the graph treats a missing value as a hard error, so assert it here
        # where the failure is cheap and legible.
        if hparams.get("scoring_func") != "sigmoid":
            raise ValueError(
                f"Instella-MoE: expected scoring_func=sigmoid, got {hparams.get('scoring_func')!r}"
            )
