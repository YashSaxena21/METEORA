# Changelog

## 0.1.3

- Link to the Hugging Face checkpoint hub from the PyPI description and Project links.
- No changes to runtime behavior.

## 0.1.2

- Refresh the package documentation with author affiliations, a shorter quickstart, and the published ICML 2026 citation.
- No changes to runtime behavior.

## 0.1.1

- Fix the ECSE fallback to select the largest absolute second-order change in similarity gaps.
- Add a no-model-download quickstart, project artwork, and direct demo, API, and training links.
- Update package metadata for evidence selection, document reranking, and legal RAG.

## 0.1.0 — 2026-11-04

Initial package release as `meteora-rag`, imported as `meteora_rag`.

- Rationale-driven evidence selection with pairing, statistical elbow pooling,
  and neighboring chunk expansion.
- Reranker-compatible filtering with selection and verification diagnostics.
- Hugging Face rationale generation with optional verifier flag instructions.
- Model-independent verification and structured rejection decisions.
- DPO preference data preparation and optional Hugging Face training support.
- Text chunking, selection metrics, and the `meteora-rag` command-line interface.
- Optional dependencies for SentenceTransformers, generation, and training.
- CC BY 4.0 licensing, build validation, and GitHub Actions trusted publishing.
