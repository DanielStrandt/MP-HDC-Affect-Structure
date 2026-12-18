# MP-HDC Affect & Structure

**Search half a million documents on one CPU thread. Get the top 10 in about 16 ms.**

If you're building search for a help center, a collection of support tickets, or a private document archive, MP-HDC is built for the part your users feel every time they type a query. It finds matches even when people use different words, and a million embeddings take **640 MB** before index overhead. Once installed, the model runs offline on Windows with no GPU.

[**Download the Windows model**](https://github.com/DanielStrandt/MP-HDC-Affect-Structure/releases/latest) · [Quick start](#try-it-on-your-own-text) · [MIT License](LICENSE)

## How it compares

Here's what happened when MP-HDC and two Model2Vec Potion baselines searched the same **522,931 Quora questions**. Each used one CPU thread and searched an index already in memory. The timings include encoding the query.

| | MP-HDC | Potion Base 8M | Potion Base 32M |
| --- | ---: | ---: | ---: |
| Exact search, median time to top 10 ↓ | **15.69 ms** | 27.17 ms | 47.26 ms |
| Raw embedding size per document ↓ | **640 B** | 1,024 B | 2,048 B |
| Raw embedding storage per million documents ↓ | **640 MB** | 1,024 MB | 2,048 MB |
| Quora search quality, nDCG@10 × 100 ↑ | 81.34 | 80.59 | **81.99** |

Compared with Potion Base 32M on this test, MP-HDC got results back **3× as fast** and used **about a third of the embedding storage**, with Quora ranking quality within **0.65 points** on a 100-point scale. The optional approximate search cut the median to **9.88 ms**, with a **0.004-point** change in Quora nDCG@10. [Timing data](testing/retrieval_speed.csv) · [Quality data](testing/quality_scores.csv)

**Choose it when people search the same collection more often than you rebuild it.** MP-HDC took longer to encode the collection than either Potion model in this run. On the broader selected evaluation it led both baselines on all eight semantic similarity tasks and on mean retrieval quality across seven corpora. Potion scored higher on average across the three additional tasks. The historical suite has training or development exposure. [Benchmark setup and limitations](BENCHMARK.md)

## Why Affect & Structure?

Imagine working through a support inbox. First you need to find tickets about the same issue. Then you might want to find similar reactions or flag likely duplicates. MP-HDC gives you four ways to score the same full embedding, so you can store it once and choose what counts as a match.

| What you're building | What MP-HDC gives you |
| --- | --- |
| **Search for answers** | The retrieval profile combines meaning with word and character matches. Try asking about the cost of a mortgage and finding an article titled *Interest rates and fees for home loans*. |
| **Group related text** | The semantic profile compares meaning across different wording. Use it to group similar questions or surface related articles. |
| **Find similar reactions** | The affect profile includes sentiment and emotion signals. In the runnable example below, *I'm thrilled we made it!* scores **0.54** against *I'm glad it worked out* and **0.15** against *I'm furious it failed*. |
| **Review possible duplicates** | The duplicate profile weighs local word order. *The buyer paid the seller* and *The seller paid the buyer* score **0.94** with semantic similarity and **0.82** with the duplicate profile. Use that score to rank pairs for review. |

The learned meaning representation comes from [MP-HDC V4.5](https://github.com/DanielStrandt/MP-HDC). This model adds lexical matching, 32 sentiment and emotion features, and a compact record of local word order within the 640-byte embedding.

## Try it on your own text

Extract the [Windows x64 download](https://github.com/DanielStrandt/MP-HDC-Affect-Structure/releases/latest). Open PowerShell in that folder with **CPython 3.10** and the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) installed.

```powershell
python -m pip install -r requirements.txt
python mphdc.py --smoke
python demo.py
```

Start with two entries, then swap in your own list and query.

```python
from mphdc import Runtime

documents = [
    "Interest rates and fees for home loans",
    "How to train a dog to fetch",
]

with Runtime() as model:
    index = model.build_index(model.encode_retrieval(documents))
    matches = model.search("What does it cost to borrow for a mortgage?", index, k=1)
    print(documents[matches[0]])  # Interest rates and fees for home loans

    reference = model.encode(["I'm thrilled we made it!"])
    reactions = model.encode(["I'm glad it worked out.", "I'm furious it failed."])
    print(model.similarity(reference, reactions, family="affect").round(2))  # [0.54 0.15]
```

Use `encode_retrieval()` when you just need search. Use `encode()` when you also want affect or duplicate scores. Search is exact by default. Pass `candidates=500` to try approximate ranking on your own index. The model is English-oriented and reads bounded input prefixes, so split long documents into passages before indexing.

The code, weights, and authored assets are available under the [MIT License](LICENSE). [Third-party notices](NOTICE)
