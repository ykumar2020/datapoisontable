# Data integrity controls for regression and retrieval

This package reproduces two defensive evaluations on public benchmarks. The protocols fix the source archives, partitions, matched seeds, treatment arms and primary endpoints. The release consists of the study source, protocol locks, independent result verifiers and executable synthetic tests.

## Synthetic checks

Use Python 3.12 for the dependency versions below. Run these commands from this directory. The fixture command uses temporary artificial inputs and runs without a GPU or a network request.

```bash
python -m pip install -r requirements.txt
python -B benchmark.py fixtures
```

With an existing numerical environment, the same command can check its compatibility before preparing data. PyTorch is needed for Bike Sharing training. Use a CUDA-enabled build suited to the host or a GPU-enabled Colab runtime. The run records the actual device and software versions. [Official PyTorch installation guidance](https://pytorch.org/get-started/locally/)

## Bike Sharing hourly regression

The experiment compares canonical humidity inputs, a simulated unit mismatch, range-based fallback and source-verified unit correction. It fits a linear regressor and a small MLP on five paired seeds. Training covers 2011 and development covers January to June 2012. The July to December 2012 reserve contributes only IDs and dates to the prepared outputs. The correction must restore exactly the clean feature tensor before the runner can reuse a clean fit. [Frozen Bike Sharing protocol](bike/PROTOCOL_LOCK.json)

```bash
python -B benchmark.py prepare bike --out artifacts/bike/inputs
python -B benchmark.py run bike --inputs artifacts/bike/inputs --out artifacts/bike/runs
python -B benchmark.py verify bike --inputs artifacts/bike/inputs --run artifacts/bike/runs/<run-id>
```

Replace `<run-id>` with the identifier printed by the training command. The verifier checks each seed receipt and prediction file, reconstructs the selected days and unit correction, recalculates held-out metrics, and writes `INDEPENDENT_VERIFICATION.json` in the run directory. Compatible reruns reuse sealed per-seed results.

Data attribution goes to Hadi Fanaee-T, Capital Bikeshare and the UCI Machine Learning Repository. UCI provides Bike Sharing under CC BY 4.0. [Official dataset record and attribution](https://doi.org/10.24432/C5W894) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## SciFact corpus recovery

The experiment compares a uniform verification queue against a source-manifest queue under an equal record-count budget. It ranks the original evidence-bearing development claims using fixed BM25 and TF-IDF cosine retrieval. Preparation reads only the corpus and development members from the source archive. Each recovered document must match the canonical source hash. The five paired schedules vary the missing documents and review order. Results describe corpus retrieval and use zero learned-model fits. [Frozen SciFact protocol](scifact/PROTOCOL_LOCK.json)

```bash
python -B benchmark.py prepare scifact --out artifacts/scifact/inputs
python -B benchmark.py run scifact --inputs artifacts/scifact/inputs --out artifacts/scifact/run
python -B benchmark.py verify scifact --inputs artifacts/scifact/inputs --run artifacts/scifact/run
```

The verifier rebuilds each planned index membership and verification queue, checks ranked-result identifiers and all sealed file hashes, and recalculates the metrics and contrasts. Its evidence covers the saved rankings, fixed source memberships and development claims. `INDEPENDENT_VERIFICATION.json` records the result.

SciFact comes from David Wadden and colleagues, *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020. The authors release the claims and evidence annotations under CC BY 4.0 and identify the abstract collection as part of the S2ORC database under ODC-By 1.0. Abstract authors and publication sources retain attribution. [Paper and source data](https://aclanthology.org/2020.emnlp-main.609/) · [Provider’s dataset licenses](https://github.com/allenai/scifact/blob/master/LICENSE.md)

## Exact source archives and outputs

The prepare commands validate SHA-256 against the protocol locks. To use a previously downloaded copy of the same official archive, pass `--archive /path/to/local-archive`. Keep generated inputs, predictions, rankings, and run receipts with your local run. The package license covers the project software. Dataset copies remain subject to their source terms. [MIT license](LICENSE)
