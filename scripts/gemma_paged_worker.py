"""vLLM 0.34.0 worker for the released Gemma 31B BF16 policy comparison."""

import json
from collections import Counter
from unittest.mock import patch

from vllm.model_executor.models import gemma4
from vllm.v1.worker.gpu_worker import Worker

from genealogy_artifacts.posttrain_decode_kernel import bf16_gemma_rms
from scripts.benchmark_gemma_paged_policy import pinned_rms_forward


class PinnedRMSNorm(gemma4.RMSNorm):
    forward = pinned_rms_forward


class Gemma31Worker(Worker):
    normalization = PinnedRMSNorm

    def load_model(self, *, load_dummy_weights=False):
        with patch.object(gemma4, "RMSNorm", self.normalization):
            super().load_model(load_dummy_weights=load_dummy_weights)
        modules = tuple(self.get_model().modules())
        norms = sum(isinstance(module, self.normalization) for module in modules)
        attention = Counter(
            f"{module.head_size}/{module.attn_backend.get_name()}"
            for module in modules
            if hasattr(module, "attn_backend") and hasattr(module, "head_size")
        )
        if norms < 60 or attention != {"256/TRITON_ATTN": 50, "512/TRITON_ATTN": 10}:
            raise ValueError(
                f"Unexpected Gemma 31B serving layers: {norms}, {attention}"
            )
        print(
            json.dumps(
                {
                    "event": "gemma31_serving_layers",
                    "normalizations": norms,
                    "normalization": self.normalization.__name__,
                    "attention": attention,
                }
            ),
            flush=True,
        )


class FusedRMSNorm(gemma4.RMSNorm):
    def forward(self, inputs):
        return bf16_gemma_rms(
            inputs, self.weight if self.has_weight else None, self.variance_epsilon
        )


class FusedGemma31Worker(Gemma31Worker):
    normalization = FusedRMSNorm
