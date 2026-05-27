from __future__ import annotations


class SemAnchorGeneratorAdapter:
    """Thin adapter documenting the assignment-table replacement point."""

    def __init__(self, assignment_table):
        self.assignment_table = assignment_table

    def segment_for_token(self, token_id: int) -> int:
        return self.assignment_table[token_id]
