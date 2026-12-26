"""Blanc-Ai — a 10.04M-parameter language model trained from scratch.

Learning model: generated samples are still weak. See eval/RESULTS.md
in the repository for measured metrics. No expert claim is made.
"""
from .model import BlancAi, load_model

__all__ = ["BlancAi", "load_model"]
