# SemAnchor

SemAnchor is a two-stage multi-bit LLM watermarking method. It uses a semantic token-to-segment assignment table for payload embedding and extraction:

```text
token embeddings -> semantic atoms -> balanced segments -> multi-bit watermarking
```

The released code contains the full watermark flow with the SemAnchor map wired in by default, plus the map construction code.

## Setup

```bash
pip install -r requirements.txt
```

Model and dataset links are intentionally left as placeholders in `configs/semanchor.yaml`:

```text
[MODEL_LINK_PLACEHOLDER]
[OPENGEN_LINK_PLACEHOLDER]
```

## Dataset
  We use the open-generation dataset released by the authors of [ai-detection-paraphrases](https://github.com/martiansideofthemoon/ai-detection-paraphrases) [[Krishna et al., 2023](https://arxiv.org/abs/2303.13408)].
  Please follow the original repository instructions to obtain the dataset.


## Run SemAnchor Watermarking

Check the complete generation/extraction command without loading the model:

```bash
python scripts/run_watermark.py --dry-run
```

After filling model and data paths in `configs/semanchor.yaml`, run:

```bash
python scripts/run_watermark.py
```

The default configuration uses:

- method: RSBH multi-bit watermarking
- payload: 32 bits
- map: `artifacts/maps/semanchor_freq.pkl`
- ECC: `segments_num=4`, `gf_segments_num=6`, `segment_bit=8`
- watermark: `gamma=0.5`, `delta=6.0`, `ngram=1`

## Build the SemAnchor Map

Rebuild Stage 2 from released semantic atoms and token frequencies:

```bash
python scripts/build_map.py
```

The two construction stages are implemented in:

- `semanchor/assignment/semantic_atomization.py`
- `semanchor/assignment/frequency_packing.py`

## Implementation Notes

The watermarking engine in `semanchor/watermark/engine/` is adapted from the public implementation of *Provably Robust Multi-bit Watermarking for AI-generated Text* ([USENIX Security 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/qu-watermarking), [randomizedtree/segment-watermark](https://github.com/randomizedtree/segment-watermark)). SemAnchor builds on this engine and reorganizes it into a complete system with semantic assignment construction, packaged maps, workflow wrappers, and attack/evaluation utilities. The engine directory retains its original license file.

## Evaluate the Map

```bash
python scripts/evaluate_map.py
```

This reports segment mass balance and table lookup cost.

## Synonym Attack

```bash
python scripts/run_synonym_attack.py --config configs/synonym.yaml
```

This requires TextAttack and generated outputs as input.
