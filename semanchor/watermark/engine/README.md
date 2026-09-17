# Watermark Engine

This directory contains the segment-based multi-bit watermarking engine used by SemAnchor for generation, extraction, and RS-based payload decoding.

The engine is adapted from the public implementation of *Provably Robust Multi-bit Watermarking for AI-generated Text*:

- Paper: https://www.usenix.org/conference/usenixsecurity25/presentation/qu-watermarking
- Code: https://github.com/randomizedtree/segment-watermark

SemAnchor supplies semantic segment assignment while retaining the host pipeline's coding, embedding, extraction, and decoding procedures. With `ngram=1`, the previous token indexes the table for the current position. The workflow entrypoint passes the selected table and explicit model/tokenizer path to this engine.

The adapted engine retains its original `LICENSE`; the bundled Reed-Solomon implementation retains its own license and source notice under `generalizedReedSolomon/`. These components are not relicensed under the repository's MIT license.
