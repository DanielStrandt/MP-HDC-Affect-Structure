# Reproducing the published evaluation

The original evaluation report is in `testing/inference_benchmark_report.json`.
Its script SHA-256 is
`3059f7a7e4c4e163f2ad29d35ebedf7540ab35402133a9f6e67adab82390edc9`;
the included `benchmark_mphdc_inference.py` is that exact script. The report
was run against the distribution captured in `testing/evaluated_manifest.json`
(SHA-256 `6b045d6399a9dd103968ebff2a4efca6bd070f58fb26e1961bad8893b93b6e22`).
The current release manifest differs because the release adds licensing and
reproduction files and excludes Microsoft runtime binaries. The model weights,
tokenizer, native kernel, and inference implementation remain byte-for-byte
unchanged from the evaluated distribution.

The benchmark requires its own compatible environment, separate from the
inference requirements: Python 3.10, MTEB 1.36.22, Model2Vec 0.9.0, datasets
2.21.0, and the other exact versions recorded under `protocol.versions` in the
report. It downloads the two pinned Potion model revisions and public datasets
unless they are already cached. The runner stores outputs and caches outside
the model directory.

From the parent directory of this release folder, run:

```powershell
python .\MPHDC_INFERENCE\benchmark_mphdc_inference.py --model-dir .\MPHDC_INFERENCE
```

The runner checks the current release manifest before evaluating and creates
a new protocol ID because the manifest changed. It cannot resume the original
report under the original protocol ID. The original report remains an immutable
record of the evaluated distribution.

The original suite contains 21 selected tasks. Three of four added tasks
completed and favored the Potion baselines. TwitterURLCorpus failed for all
three models due to dataset metadata deserialization. The 24-task mean is a
selected-suite average, not an official full-MTEB leaderboard score. See the
report and the accompanying CSV files for task-level results and limitations.
