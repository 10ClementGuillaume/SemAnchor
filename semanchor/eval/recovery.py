from __future__ import annotations


def bit_accuracy(predicted: int, target: int, bit_width: int) -> float:
    if bit_width <= 0:
        raise ValueError("bit_width must be positive")
    mask = (1 << bit_width) - 1
    diff = (int(predicted) ^ int(target)) & mask
    return 1.0 - (diff.bit_count() / bit_width)


def summarize_payload_recovery(rows: list[dict], payload_bits: int) -> dict[str, float | int]:
    if not rows:
        return {"samples": 0, "match_rate": 0.0, "bit_accuracy": 0.0}
    matches = 0
    bit_sum = 0.0
    for row in rows:
        pred = int(row["decoded_payload"])
        target = int(row.get("target_payload", row.get("payload")))
        matches += int(pred == target)
        bit_sum += bit_accuracy(pred, target, payload_bits)
    return {
        "samples": len(rows),
        "match_rate": matches / len(rows),
        "bit_accuracy": bit_sum / len(rows),
    }
