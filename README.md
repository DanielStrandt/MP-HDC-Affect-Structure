# MP-HDC Affect & Structure

**Fast CPU search and four ways to compare text in a single 640-byte embedding.**

Build local search over a large English text collection, find near duplicates, or compare tone using the same stored record. MP-HDC runs offline on Windows x64 after setup and needs no GPU, PyTorch, or CUDA.

[Download the Windows model](https://github.com/DanielStrandt/MP-HDC-Affect-Structure/releases/latest) · [Explore the benchmark results](BENCHMARK.md) · [MIT License](LICENSE)

## One embedding, four ways to compare text

MP-HDC Affect & Structure builds on the learned semantic planes of [MP-HDC V4.5](https://github.com/DanielStrandt/MP-HDC). It adds lexical matching for retrieval and gives affect and local word order their own fields. A full record stores 32 quantized sentiment and emotion features alongside a 768-bit sketch of local text structure. The same record can support different scoring profiles as your application changes.

| If you want to… | Use |
| --- | --- |
| Compare meaning across different wording | **Semantic** similarity |
| Rank search results using meaning and term specificity | **Retrieval** |
| Compare sentiment and emotion signals | **Affect** similarity |
| Compare near duplicates using meaning and local word order | **Duplicate** similarity |

## How it performs

On a resident index of **522,931 Quora documents**, median single-threaded query-to-top-10 time was **15.69 ms** for exact MP-HDC search, compared with **27.17 ms** for Potion Base 8M and **47.26 ms** for Potion Base 32M. MP-HDC’s approximate progressive search took **9.88 ms**, with a 0.004-point decrease in nDCG@10 on the 0–100 scale. At one million documents, the raw embedding payload is **640 MB** before index overhead, about **69% smaller** than Potion Base 32M’s native FP32 payload. [Retrieval measurements](testing/retrieval_speed.csv)

MP-HDC led both Potion baselines on all eight semantic similarity tasks in the selected evaluation and on mean retrieval quality across seven corpora. Potion led on average across the three additional tasks and encoded documents faster. The historical suite has training or development exposure, so the results are most useful as a starting point for testing your own collection. [Benchmark protocol and results](BENCHMARK.md)

## Try it locally

Download and extract the Windows package from the [release page](https://github.com/DanielStrandt/MP-HDC-Affect-Structure/releases/latest). Open PowerShell in the extracted folder with **CPython 3.10** and the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) installed.

```powershell
python -m pip install -r requirements.txt
python mphdc.py --smoke
python demo.py
```

Try a query that uses different words from the matching document:

```python
from mphdc import Runtime

documents = [
    "Interest rates and fees for home loans",
    "How to train a dog to fetch",
]

with Runtime() as model:
    index = model.build_index(model.encode_retrieval(documents))
    matches = model.search("What does it cost to borrow for a mortgage?", index, k=1)
    print(documents[matches[0]])

    # Use full records when you want affect or duplicate similarity.
    reference = model.encode(["I'm thrilled we made it!"])
    tones = model.encode(["I'm glad it worked out.", "I'm furious it failed."])
    print(model.similarity(reference, tones, family="affect"))
```

## Choose the right mode

- **Repeated queries over an existing index:** use `encode_retrieval()` and `search()`. Search ranks exactly by default. Pass `candidates=500` to try approximate progressive ranking.
- **Affect or duplicate comparison:** use `encode()` and `similarity()` with the corresponding profile. These profiles need full records. Use the supplied scorers because the affect field stores ordered levels.
- **Deployment:** the packaged runtime targets Windows x64 and CPython 3.10. The model is English-oriented and uses bounded input prefixes. Chunk long documents before indexing.

The [benchmark runner and protocol](BENCHMARK.md) document the evaluation and its limits. The code, weights, and authored inference assets are released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party material.
