# Benign regeneration on UCI Seeds and HAR

Two fixed-cohort studies compare one-shot and recursive generation under five matched random trajectories. Each study reports distribution fidelity and predictive utility on a fixed real development cohort. The package includes the frozen protocols, publisher data preparers, model runners and independent result verifiers.

## Verify the source and synthetic fixtures

Run the commands from this directory in Python 3.12 or 3.13. The fixtures use generated arrays and exercise lineage, fidelity, preprocessing, utility calculations and checksum rejection. They run without network access, PyTorch or model fitting.

```bash
python -m pip install -r requirements.txt
python -B benchmark.py check-sources
python -B -m unittest discover -s tests -v
```

## Rebuild the locked inputs

Each command obtains the official UCI archive and verifies its checksums before extracting the selected source members. The prepared inputs and manifests must also match the exact checksums in the corresponding protocol lock. Keep the generated artifacts in an ignored local directory.

```bash
python -B benchmark.py prepare seeds --out artifacts/seeds/inputs
python -B benchmark.py prepare har --out artifacts/har/inputs
```

For a subsequent read-only input check, run `python -B benchmark.py check-inputs seeds --inputs artifacts/seeds/inputs` or the corresponding command for `har`. HAR checks the compressed payload, the manifest, and the eight arrays inside the payload. If an archive or byte-level preparation check fails, verify the source and environment against the frozen protocol before proceeding. The HAR archive contains the publisher's official test members. The preparer reads only the publisher's training members and keeps the official test windows out of the prepared inputs.

## Run the studies in Colab

Use a GPU runtime in Colab and keep outputs in a fresh versioned artifacts directory. The archived Seeds run recorded Python 3.13.16, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1 and PyTorch 2.14.1+cu130 on NVIDIA L4. The archived HAR run recorded the same Python, NumPy, PyTorch and GPU. This package uses the Seeds SciPy and scikit-learn versions as the reproduction baseline for both studies. Use a compatible CUDA-enabled PyTorch build in Colab and retain the new run's actual environment with its outputs.

### Seeds marginal regeneration

Seeds uses 117 real training records and 51 real development records. The 42 reserve records contribute only split indices. The generator resamples each feature within its class and preserves class counts. The real reference reuses the source training data. The one-shot arm reuses its first generated cohort. The recursive arm resamples the preceding generated cohort. An L2 logistic classifier is fitted independently for each protocol cell. The fidelity and fixed-cohort utility estimands are defined in the protocol. [Seeds protocol](seeds/PROTOCOL_LOCK.json)

```bash
python -B seeds/run_seeds.py --inputs artifacts/seeds/inputs --output artifacts/seeds/runs --device cuda
python -B seeds/verify_seeds.py --inputs artifacts/seeds/inputs --run "artifacts/seeds/runs/$RUN_ID"
```

Set `RUN_ID` to the last directory component printed by the runner. The Seeds verifier checks the complete run's file hashes, regenerates every sample and lineage link, and recalculates fidelity and utility from the saved predictions.

### HAR temporal regeneration

HAR uses 5,599 training and 1,753 development windows from disjoint participants. The publisher's 2,947 official test windows are reserved. The generator uses low-band discrete cosine coefficients from nine inertial channels. The one-shot arm uses a fresh draw from the real source each cycle. The recursive arm draws from its preceding generation. The real-anchor arm replaces up to one fifth of each class in its preceding generated cohort with authentic training windows before the next draw. The locked temporal CNN evaluates utility on the same real development cohort. [HAR protocol](har/PROTOCOL_LOCK.json)

```bash
python -B har/run_regeneration.py --input artifacts/har/inputs/har.npz --manifest artifacts/har/inputs/har.manifest.json --backend har/integrity_models.py --out artifacts/har/run
python -B har/verify_regeneration.py --input artifacts/har/inputs/har.npz --manifest artifacts/har/inputs/har.manifest.json --out artifacts/har/run
```

The HAR runner checks the pinned model source before fitting and resumes from compatible completed seeds. Its verifier reconstructs the generated waveforms, checks their hashes and fidelity metrics, and recalculates development utility from the saved predictions. Keep the input checksums and verification receipts with each run.

## Source data and attribution

- **Seeds.** Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., and Lukasik, S. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository. The preparer converts the whitespace-delimited source to JSON and assigns fixed roles. [Dataset and citation](https://doi.org/10.24432/C5H30K)
- **HAR.** Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., and Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. The preparer groups participants, converts signal values to float32 and indexes the six activity labels from zero. [Dataset and citation](https://doi.org/10.24432/C54S4K)

Both UCI datasets are released under CC BY 4.0. Preserve their attribution with any source or adapted data copies. The package's MIT license covers the study software. [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) · [Software license](LICENSE)
