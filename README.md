# METEORA: Rank-free evidence selection for RAG

<p align="center">
  <a href="https://proceedings.mlr.press/v306/saxena26a.html"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/9ccc95b1a4a9ac099227e552ed66a409708c1dec/docs/assets/venues/icml.png" alt="International Conference on Machine Learning" width="168" height="62"></a><br>
  <a href="https://proceedings.mlr.press/v306/saxena26a.html"><strong>Published at ICML 2026</strong></a>
</p>

<p align="center">
  <a href="https://umbc.edu/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/umbc.png" alt="University of Maryland, Baltimore County" width="88" height="44"></a>
  &nbsp;
  <a href="https://www.osu.edu/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/ohio-state.png" alt="The Ohio State University" width="117" height="44"></a>
  &nbsp;
  <a href="https://www.ebayinc.com/"><img src="https://raw.githubusercontent.com/YashSaxena21/METEORA/5aed5a83b1664ca096b7964ba6c56f080f71578d/docs/assets/affiliations/ebay.png" alt="eBay Inc." width="70" height="44"></a>
</p>

[![PyPI version](https://img.shields.io/pypi/v/meteora-rag)](https://pypi.org/project/meteora-rag/)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/meteora-rag)](https://pypi.org/project/meteora-rag/)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-blue)](https://github.com/YashSaxena21/METEORA/blob/main/LICENSE)

[Project website](https://yashsaxena21.github.io/METEORA-web/) ·
[Interactive demo](https://yashsaxena21.github.io/METEORA-web/#demo) ·
[ICML 2026 paper](https://proceedings.mlr.press/v306/saxena26a.html) ·
[API reference](https://github.com/YashSaxena21/METEORA/blob/main/docs/api.md) ·
[DPO training guide](https://github.com/YashSaxena21/METEORA/blob/main/docs/training.md) ·
[Release notes](https://github.com/YashSaxena21/METEORA/blob/main/CHANGELOG.md)

**Choose which passages to send to your retrieval-augmented generation (RAG) model.**
METEORA takes a query and candidate passages from your existing retriever and
selects evidence without requiring a fixed top-k cutoff. It uses short search
instructions, called *rationales*, to specify what evidence to look for. You can
supply your own rationales or generate them with a language model. An optional
verifier can filter passages before you pass them to an answer model.

Use METEORA as an alternative to a fixed top-k reranker when you want to inspect
why passages were selected, such as in legal or policy RAG. The package does not
retrieve documents from your index or generate the final answer.

## Quickstart: select evidence without downloading a model

Requires Python 3.9 or later. The base package uses NumPy.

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
result = selector.trace(
    query,
    passages,
    rationales=["Look for assignment restrictions and written consent requirements."],
)
print(result.documents)
```

Expected output:

```text
('Assignment requires prior written consent.',)
```

The hashing encoder makes this example quick to run. For semantic matching,
use `SentenceTransformerEncoder` or supply your own embedding model.

## Use METEORA with your retrieval pipeline

Pass your retriever's results as strings, `Chunk` objects, dictionaries with
`text`, `content`, or `page_content`, or objects with a `page_content` or `text`
attribute.

| Method | Use it to |
| --- | --- |
| `filter(query, documents, ...)` | Pass the selected original documents to your answer model. |
| `trace(query, documents, ...)` | Inspect rationales, their matching passages, the adaptive cutoff, and any verifier decisions. |
| `rerank(query, documents, ...)` | Access selected passages with scores and ranks. |

Selection chooses its own cutoff. If you supply `top_k`, it caps the number of
results after selection and verification. It does not guarantee that many.
Without supplied rationales or a generator, the query itself serves as one
rationale by default, without a language-model call.

### Add model-backed components

| Extra | What it enables |
| --- | --- |
| `sentence-transformers` | Semantic embeddings for evidence selection. |
| `hf` | Hugging Face language models for rationale generation and verification. |
| `training` | Direct Preference Optimization (DPO) for training a rationale generator. |

```bash
python -m pip install "meteora-rag[sentence-transformers,hf]"
```

Start with the [return-policy example](https://github.com/YashSaxena21/METEORA/blob/main/examples/return_policy.py)
for a complete pipeline with semantic embeddings and rationale generation, or
try the [verification example](https://github.com/YashSaxena21/METEORA/blob/main/examples/verify_evidence.py).
Model-backed components load weights separately. The package does not ship a
preference-tuned METEORA checkpoint.

The [DPO training guide](https://github.com/YashSaxena21/METEORA/blob/main/docs/training.md)
shows how to prepare preferred and rejected rationale examples, train a model,
and load the result.

## How selection works

1. **Pair:** Match each rationale to its most similar passage.
2. **Pool:** Average the rationale embeddings, score candidate passages against
   that average, and choose a cutoff from changes in the scores.
3. **Expand (optional):** Include neighboring chunks for context when the input
   is an ordered document. Leave expansion off for unrelated passages.
4. **Verify (optional):** Check selected passages for relevance and violations
   of the rationale's rejection rules. Verification is not independent fact-checking.

The [API reference](https://github.com/YashSaxena21/METEORA/blob/main/docs/api.md)
covers configuration, input formats, outputs, and custom model integrations.

## Command line

Run `meteora-rag --help` for available commands. To split a document into chunks
of up to 256 words with a 25-word overlap:

```bash
meteora-rag chunk document.txt --chunk-size 256 --overlap 25 --output chunks.json
```

See the [examples](https://github.com/YashSaxena21/METEORA/blob/main/examples/README.md)
for selection, generation, verification, and training commands.

## License and citation

METEORA is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Third-party marks, models, and datasets are subject to their respective terms.
See [attribution details](https://github.com/YashSaxena21/METEORA/blob/main/ATTRIBUTION.md).

If you use METEORA in research, cite the [published ICML 2026 paper](https://proceedings.mlr.press/v306/saxena26a.html):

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

<sub><em>Author affiliations as listed in the paper, not endorsements. The work is unrelated to the coauthor’s role at eBay.</em></sub>
