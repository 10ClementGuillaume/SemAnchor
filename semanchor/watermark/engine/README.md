# Watermark Engine

This directory contains the segment-based multi-bit watermarking engine used by SemAnchor for generation, extraction, and RS-based payload decoding.

The engine is adapted from the public implementation of *Provably Robust Multi-bit Watermarking for AI-generated Text*:

- Paper: https://www.usenix.org/system/files/usenixsecurity25-qu-watermarking.pdf
- Code: https://github.com/randomizedtree/segment-watermark

SemAnchor builds on this engine and packages it with semantic assignment construction, precomputed maps, workflow wrappers, and attack/evaluation utilities. The original license for the adapted engine code is retained in this directory.
