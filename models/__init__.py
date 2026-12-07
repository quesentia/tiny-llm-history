"""Model registry for tiny-llm-history."""

from __future__ import annotations

from models.common import BaseLanguageModel, ModelConfig
from models.era1_gpt2 import MiniGPT2
from models.era2_llama import MiniLlama
from models.era3_moe import MiniMoE

MODEL_REGISTRY: dict[str, type[BaseLanguageModel]] = {
    "gpt2": MiniGPT2,
    "llama": MiniLlama,
    "moe": MiniMoE,
}


def build_model(name: str, config: ModelConfig) -> BaseLanguageModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model={name!r}; available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](config)
