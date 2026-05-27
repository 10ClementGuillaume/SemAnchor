"""Semantic assignment construction and diagnostics."""

from .frequency_packing import build_semantic_mapping, greedy_balance_assignment
from .table import SemanticAssignmentTable

__all__ = [
    "SemanticAssignmentTable",
    "build_semantic_mapping",
    "greedy_balance_assignment",
]
