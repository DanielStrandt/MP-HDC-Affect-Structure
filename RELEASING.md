# Release procedure

The downloadable inference archive and checksum are produced by
`./build_release.ps1` in `dist/`. The `v20.0.0` release is published at
https://github.com/DanielStrandt/MP-HDC-Affect-Structure/releases/tag/v20.0.0.

1. Confirm that the copyright holder can license the learned weights, tokenizer,
   source code, and authored knowledge assets under MIT. The paper notes
   that a complete training manifest and exhaustive decontamination audit are
   unavailable; this is a research limitation, not a statement of rights.
2. Run `./build_release.ps1` and verify the checksum in `dist/SHA256SUMS.txt`.
   Use `-RefreshManifest` only after an intentional change to a packaged file.
3. In a clean Windows x64 Python 3.10 environment, install `requirements.txt`,
   then run `python -B mphdc.py --smoke` from the extracted ZIP. The repository
   workflow performs this check on GitHub Actions.
4. Commit the project files and tag the release version. The `.gitignore`
   excludes generated archives, caches, Microsoft runtime DLLs, and the article
   files being revised separately. The `.gitattributes` preserves exact file
   bytes so the release manifest also verifies after Git checkout.
5. Attach `dist/MP-HDC_V20_windows_x64.zip` and `dist/SHA256SUMS.txt` to the
   release. Use the text below for its release notes.

## Suggested release notes

MP-HDC Affect & Structure is a CPU embedding model for Windows x64. Its 640-byte
record supports semantic similarity, search, affect comparison, and near-duplicate
matching. The release includes the trained model, tokenizer, native kernel,
Python API, source, verification probes, and MIT license.

Download `MP-HDC_V20_windows_x64.zip`, extract it, install the dependencies in
`requirements.txt`, and run `python mphdc.py --smoke` before using `demo.py`.
Install the supported Microsoft Visual C++ Redistributable separately if needed.
The ZIP checksum is in `SHA256SUMS.txt`.

The selected 21-task evaluation and additional-task results are documented in
`BENCHMARK.md` and `testing/`. The benchmark runner is included in the repository.
The package supports Windows x64 and CPython 3.10; other platforms are not
validated. The model is English-oriented and uses bounded input prefixes.
