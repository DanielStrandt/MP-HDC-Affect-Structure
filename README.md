# MP-HDC V20 — inference-only distribution

This release is derived from the verified final V20 archive. It contains the actual optimized learned integer tables and FP32 heads, frozen lexical projections, original tokenizer, native Windows x64 kernel, and exact affect/structure rules. No training code, original PyTorch checkpoint, CUDA libraries, benchmark datasets or competitor models are required for inference.

## Install and run

Windows x64, CPython 3.10 (tested source environment). A compatible Microsoft Visual C++ Redistributable and CPU are required. Install the [supported Microsoft redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) if the runtime is not already installed. Extract the release ZIP and install the pinned inference dependencies into a clean environment:

```powershell
python -m pip install -r requirements.txt
python mphdc.py --smoke
python demo.py
```

The package is offline after dependencies are installed. It does not download weights or data. Do not install torch, transformers, MTEB, or datasets for inference. The included MP-HDC DLL is Windows x64 only; native source is provided, but other platforms have not been validated. Microsoft runtime DLLs are not bundled.

`python mphdc.py --verify` checks the release manifest; `python mphdc.py --smoke` also checks reference codes, scoring profiles, and native search. The GitHub release ZIP contains the complete model and can be used without cloning the repository. Its SHA-256 checksum is published alongside the ZIP.

## Python API

```python
from mphdc import Runtime

with Runtime() as model:
    documents = ["annual percentage rate and loan interest", "a dog chases a cat"]
    codes = model.encode_retrieval(documents)
    index = model.build_index(codes)
    print(model.search("interest on a loan", index, k=2))
    complete = model.encode(documents)
    print(complete.packed.shape)  # (2, 640), uint8
    print(model.similarity(complete, complete, family="semantic"))
    # Classifier-ready vectors; these are temporary float arrays, not stored codes.
    X = model.vectors(complete, family="affect")
```

Use `encode` for all intelligence fields; use `encode_retrieval` for speed (P5 is zero and cannot be used for affect or duplicate profiles). Query and document caps are 128/128 and 192/384 learned/lexical tokens, respectively. The default symmetric encoding uses document caps. `search(..., candidates=500)` uses approximate progressive retrieval; the default is exact. `save_codes` and `load_codes` preserve the model identifier and completeness metadata. Native search uses only P1-P4. Affect compares typed intensity values using L1 distance; duplicate uses the 768-bit structural field. Do not apply raw Hamming to the entire typed P5. Semantic profile: [1,2,0,0,0]. Retrieval: [1,2,2,1,0]. Affect: [1,2,0,0,2] after exact reconstruction. Duplicate: P1=1, P2=2, structure=0.5 (normalized separately).

## Provenance and evaluation

`final_scorecard.csv` contains the verified consolidated 21-task results, not a new independent full-suite run. The original V20 archive is the reproducibility backup, not part of this inference distribution. The output model ID and packed format are preserved. `parity_probes.json` contains synthetic authored probes and their expected archived output digests. FP32 bitwise equivalence may depend on NumPy/BLAS/platform; run the smoke test on the target host. The archive remains untouched.

The exact benchmark runner and its original results are included in the repository. See [BENCHMARK.md](BENCHMARK.md) for the environment, reproduction command, historical manifest, and limits of the selected-task evaluation. Benchmark dependencies are separate from the inference dependencies.

## License and third-party material

The author's code, model weights, and authored inference assets are released under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Dependencies installed with pip retain their own licenses; their collected notices are in `dependency_notices/`. VADER is pinned to 3.3.2 (MIT, C. J. Hutto and contributors). The Microsoft Visual C++ runtime is installed separately under Microsoft's terms. No competitor weights, raw datasets, or training caches are included in the inference ZIP.
