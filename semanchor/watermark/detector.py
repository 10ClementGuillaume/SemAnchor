from __future__ import annotations


class SemAnchorDetectorAdapter:
    """Thin adapter documenting the extraction-time lookup interface."""

    def __init__(self, assignment_table):
        self.assignment_table = assignment_table

    def segment_for_token(self, token_id: int) -> int:
        return self.assignment_table[token_id]
