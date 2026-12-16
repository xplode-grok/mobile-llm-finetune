"""Alignment stage (after SFT): GRPO with code-verifier rewards, or DPO on preference pairs.

R0 ships the interfaces and reward plumbing; the trainers land in R2.
"""
from .base import AlignConfig, AlignResult, Aligner
from .dpo import DPOAligner
from .grpo import GRPOAligner, verifier_reward

__all__ = ["AlignConfig", "AlignResult", "Aligner", "DPOAligner", "GRPOAligner", "verifier_reward"]
