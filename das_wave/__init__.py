"""Greedy self-speculation for depth-recurrent language models."""
from .decoder import generate
from .raven import RavenAdapter

__all__ = ["generate", "load_model", "MODELS", "RavenAdapter"]

MODELS = ("raven-tinyllama", "raven-llama", "raven-olmo", "huginn")


def load_model(model, checkpoint, device="cuda:0"):
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    return RavenAdapter(model, checkpoint, device=device)
