# SemAnchor

This repository contains code for **SemAnchor: Mitigating Synchronization Failure in Multi-bit LLM Watermarking via Semantic Segment Assignment**.

SemAnchor is a **semantic segment assignment method for multi-bit LLM watermarking**. It constructs a payload-independent assignment table offline in two stages:

1. **Semantic Anchoring** normalizes token embeddings, applies PCA, and groups tokens with MiniBatchKMeans.
2. **Frequency-Aware Packing** processes anchors in descending frequency mass and assigns each whole anchor to the lightest segment. Anchors are never split.

At `ngram=1`, the preceding token selects the watermark segment for the current position: `s_i = S_sem(x_{i-1})`. Online assignment uses an O(1) table lookup during embedding and extraction.

## Setup

```bash
pip install -r requirements.txt
```

Run commands from the repository root. Full generation requires a compatible causal LM, its tokenizer, and suitable GPU memory.

We use the open-generation dataset from [ai-detection-paraphrases](https://github.com/martiansideofthemoon/ai-detection-paraphrases) ([Krishna et al., 2023](https://arxiv.org/abs/2303.13408)). Follow its instructions to obtain the data.

**Before reproducing experiments, fill in and review the relevant `configs/*.yaml` files for your environment.** Configure `configs/semanchor.yaml` for watermarking and review `configs/build_map.yaml` before constructing a new map. Check model/data paths, output locations, and method parameters rather than running the configuration files unchanged.

## Run Watermarking

Fill every field in `configs/semanchor.yaml`; the release configuration intentionally contains no experiment defaults.

- Set `model.path` to a local model/tokenizer directory or Hugging Face model ID. `model.name` is a label, not a substitute for this path.
- Set prompt, map, and output paths. Relative local paths resolve from the repository root; choose a fresh output directory for a new run.
- Choose payload, ECC, watermark, sampling, and seed settings explicitly. Use `ngram: 1` and `batch_size: 1` for this engine. Set `payload.mode` to `random`, or use `fixed` with an additional `payload.value` field.
- Set `attack.synonym_rate: 0` for clean text and `output.do_eval: true` for extraction and decoding after generation.

```bash
python scripts/run_watermark.py --config configs/semanchor.yaml --dry-run
python scripts/run_watermark.py --config configs/semanchor.yaml
```

## Assignment Tables

The existing `artifacts/maps/semanchor_freq.pkl` contains assignments for all 32,000 tokens in the LLaMA-2 vocabulary across six segments (IDs 0 through 5). Select it explicitly and use a compatible LLaMA-2 tokenizer and ECC configuration: `gf_segments_num` is the coded segment count, `segments_num` is the information-symbol count, and `segment_bit` is the symbol width. The configured payload length must equal `segments_num * segment_bit`.

Stage 1 is available as `cluster_embeddings` in `semanchor/assignment/semantic_anchoring.py`. Supply the model's token embedding matrix in tokenizer-ID order; the defaults are PCA dimension 512 and 3,200 target anchors. Save and load its labels with `save_anchor_labels` and `load_anchor_labels`.

To run Stage 2 using the released anchor labels and frequency table:

```bash
python scripts/build_map.py --config configs/build_map.yaml
python scripts/evaluate_map.py --map artifacts/maps/semanchor_freq.pkl
```

The build writes a new table under `outputs/maps/`; it does not update the published map.

## Acknowledgments

We thank Qu et al. for releasing the segment-based multi-bit watermarking system accompanying *Provably Robust Multi-bit Watermarking for AI-generated Text* ([USENIX Security 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/qu-watermarking), [code](https://github.com/randomizedtree/segment-watermark)). Our watermark engine is adapted from this implementation. SemAnchor instantiates semantic assignment within this pipeline, retaining its coding, embedding, extraction, and decoding procedures.

## License

Original SemAnchor code is under MIT. The adapted engine and its bundled Reed-Solomon implementation retain their respective licenses; see `semanchor/watermark/engine/README.md` and the local license files.
