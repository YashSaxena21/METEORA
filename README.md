# METEORA: Rank-free evidence selection for RAG

<p align="center">
  <img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/9ccc95b1a4a9ac099227e552ed66a409708c1dec/docs/assets/venues/icml.png" alt="International Conference on Machine Learning" width="168" height="62"><br>
  <a href="https://proceedings.mlr.press/v306/saxena26a.html"><strong>ICML 2026 proceedings paper</strong></a>
</p>

<p align="center">
  <a href="https://umbc.edu/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/umbc.png" alt="University of Maryland, Baltimore County" width="88" height="44"></a>
  &nbsp;
  <a href="https://www.osu.edu/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/ohio-state.png" alt="The Ohio State University" width="117" height="44"></a>
  &nbsp;
  <a href="https://www.ebayinc.com/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/ebay.png" alt="eBay Inc." width="70" height="44"></a>
</p>

[![PyPI version](https://img.shields.io/pypi/v/meteora-rag)](https://pypi.org/project/meteora-rag/)
[Try the interactive demo](https://yashsaxena21.github.io/METEORA-web/#demo)

**Select evidence for retrieval-augmented generation (RAG) without a fixed top-k cutoff.**
METEORA sits between your retriever and your answer model. Give it a question and
candidate passages. It uses short instructions called *rationales* to decide what
evidence to look for and how many passages to keep. You can inspect both the
instructions and the resulting selection. METEORA does not search your index or
generate the answer.

**In the ICML paper (Table 3):** Across six datasets, METEORA averaged **0.93
evidence recall**, compared with **0.82** for the strongest fixed-top-k baseline.
Each baseline's cutoff was set to METEORA's average chunk count for that dataset.
These results use the paper's model setup, not the lightweight example below.

## Quickstart

Requires Python 3.9 or later. This example needs no API key or model download.

```bash
python -m pip install meteora-rag
```

```python
from meteora_rag import HashingEncoder, MeteoraReranker

query = "Does the agreement restrict assignment?"
passages = [
    "Assignment requires prior written consent.",
    "Invoices are due within thirty days.",
    "Notices must be delivered to the addresses on file.",
]

selector = MeteoraReranker(HashingEncoder())
trace = selector.trace(
    query,
    passages,
    rationales=["Look for assignment restrictions and written consent requirements."],
)
print(trace.documents)
```

```text
('Assignment requires prior written consent.',)
```

The rationale tells the selector to look for consent requirements, not just
passages mentioning an agreement. `HashingEncoder` matches shared words; use
semantic embeddings for real documents.

## Use it in your pipeline

Pass your retriever's results to `MeteoraReranker`. It accepts strings and
document objects such as those with a `page_content` attribute. Pick the method
that gives you the output you need:

| I want to… | Call |
| --- | --- |
| Get the selected original documents for my answer model | `filter(query, documents, ...)` |
| See which rationales matched which passages, plus the cutoff and any verification decisions | `trace(query, documents, ...)` |
| Get selected passages with scores and ranks | `rerank(query, documents, ...)` |

The number of selected passages can vary by query. Set `top_k` only if you need
an upper limit; it is applied after selection and verification. If you supply
neither rationales nor a generator, the query itself acts as one rationale by
default.

### Choose models for your task

| Task | Install extra | Start here |
| --- | --- | --- |
| Match passages by meaning | `sentence-transformers` | [Use a semantic encoder](https://github.com/YashSaxena21/METEORA/blob/main/docs/api.md#encoders) |
| Generate rationales automatically | `hf` and `sentence-transformers` for this example | [Run the return-policy example](https://github.com/YashSaxena21/METEORA/blob/main/examples/return_policy.py) |
| Check selected evidence | `hf` for the included Hugging Face example | [Run the verification example](https://github.com/YashSaxena21/METEORA/blob/main/examples/verify_evidence.py) |
| Train a rationale generator with preference pairs | `training` | [Follow the DPO training guide](https://github.com/YashSaxena21/METEORA/blob/main/docs/training.md) |

For example, install both semantic embeddings and Hugging Face model support:

```bash
python -m pip install "meteora-rag[sentence-transformers,hf]"
```

The PyPI package does not bundle model weights. Download
[METEORA’s DPO-tuned rationale generator (Qwen2.5-7B)](https://huggingface.co/yashsaxena21/METEORA-Qwen2.5-7B-MAUD-DPO)
from Hugging Face or get the [checkpoint bundle on GitHub](https://github.com/YashSaxena21/METEORA/releases/tag/checkpoint-qwen25-7b-maud-dpo-v1).
Both include an evidence-selection quickstart; use `--base-only` to run without DPO. See the
[API reference](https://github.com/YashSaxena21/METEORA/blob/main/docs/api.md)
to plug in your own models or configure selection.

## How selection works

1. Match each rationale to its most similar passage.
2. Score all passages against the average rationale embedding. Use changes in
   those scores to choose an adaptive cutoff and combine that selection with
   the individual matches.
3. Optionally include neighboring chunks when the passages are from the same
   ordered document.
4. Optionally verify selected passages for relevance and check the rationales'
   rejection rules before sending evidence to the answer model. Verification
   is not independent fact-checking.

## Command line

Run `meteora-rag --help` to list commands. For example, prepare a text document
for selection by splitting it into chunks of up to 256 words, with a 25-word overlap:

```bash
meteora-rag chunk document.txt --chunk-size 256 --overlap 25 --output chunks.json
```

The [examples guide](https://github.com/YashSaxena21/METEORA/blob/main/examples/README.md)
shows how to use the resulting chunks and run the other commands.

## Citation

If you use METEORA in research, cite the published ICML 2026 paper:

```bibtex
@inproceedings{pmlr-v306-saxena26a,
  title = {Ranking Free {RAG}: Replacing Re-ranking with Selection in {RAG} for Sensitive Domains},
  author = {Saxena, Yash and Padia, Ankur and Chaudhary, Mandar and Gunaratna, Kalpa and Parthasarathy, Srinivasan and Gaur, Manas},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year = {2026},
  volume = {306},
  pages = {108017--108037},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v306/saxena26a.html}
}
```

## License

METEORA is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Third-party marks, models, and datasets retain their own terms. See
[attribution](https://github.com/YashSaxena21/METEORA/blob/main/ATTRIBUTION.md) and
[release notes](https://github.com/YashSaxena21/METEORA/blob/main/CHANGELOG.md).

<sub><em>Author affiliations as listed in the paper, not endorsements. The work is unrelated to the coauthor’s role at eBay.</em></sub>
