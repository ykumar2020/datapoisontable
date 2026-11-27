# Cross-modality validation and clean references

**Completed development evidence.** Stage 1 reconciles 31 completed fits and 110,942 fit-by-development-example records. It covers the six original CIFAR-10 fits, four matched T4 extensions, three L4 VGG16 follow-up fits, and 18 tabular, text, and time-series fits. The same development examples recur across seeds. The record count therefore measures audit coverage rather than independent sample size.

## Research question

How stable is clean utility across training seeds on fixed development cohorts, and can the same split, artifact, and checkpoint verification practices be applied across modalities?

## Fixed image split and matched T4 fits

All 13 CIFAR-10 fits used the same stratified partition of the official 50,000-image training set. The partition has 45,000 training and 5,000 development IDs, with 500 development records per class, no overlap, and no missing training-set IDs. The training source loads the official training partition only. The official test partition was not evaluated. The verified split digest is stored in the authorized source-provenance record.

The three-epoch T4 cohort uses scratch initialization, batch size 128, AdamW at 0.001, native 32×32 inputs with fixed normalization and no augmentation, and the final epoch. VGG16 uses a CIFAR-adapted head. The four extension configurations match their original architecture settings except for the seed, adding seeds 153 and 154 to each backbone. Every extension prediction file matches the exact development ID and original label set. The extension progress log and its recorded config, split, result, and prediction hashes were also reconciled.

| Backbone | Seed | Origin | Correct / development total | Accuracy | Macro-F1 | Sum of training epoch seconds |
|---|---:|---|---:|---:|---:|---:|
| ResNet18 | 150 | Original | 3,453 / 5,000 | 69.06% | 0.686559 | 66.26 |
| ResNet18 | 151 | Original | 3,459 / 5,000 | 69.18% | 0.687402 | 62.08 |
| ResNet18 | 152 | Original | 3,423 / 5,000 | 68.46% | 0.683843 | 61.13 |
| ResNet18 | 153 | Extension | 3,553 / 5,000 | 71.06% | 0.706575 | 64.35 |
| ResNet18 | 154 | Extension | 3,453 / 5,000 | 69.06% | 0.686800 | 61.99 |
| VGG16 | 150 | Original | 500 / 5,000 | 10.00% | 0.018182 | 85.23 |
| VGG16 | 151 | Original | 3,310 / 5,000 | 66.20% | 0.655208 | 86.78 |
| VGG16 | 152 | Original | 3,174 / 5,000 | 63.48% | 0.620902 | 85.84 |
| VGG16 | 153 | Extension | 3,295 / 5,000 | 65.90% | 0.653869 | 83.91 |
| VGG16 | 154 | Extension | 3,165 / 5,000 | 63.30% | 0.634831 | 85.10 |

| T4 model | Seeds | Mean accuracy | Accuracy SD, percentage points | Mean macro-F1 | Macro-F1 SD |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 5 | 69.364% | 0.989 | 0.690236 | 0.009236 |
| VGG16 | 5 | 53.776% | 24.508 | 0.516598 | 0.278986 |

VGG16 seed 150 completed training but predicted deer for all 5,000 development examples. Its 500 correct classifications came from the 500 deer records. The fit remains in the mean and sample SD. The available final predictions and aggregate epoch losses do not establish when the single-class behavior arose or what caused it.

## Separate VGG16 follow-up

The follow-up repeated seeds 150–152 on an NVIDIA L4 with 12 epochs and AdamW at 0.0001. Each fit used the same development IDs and labels as the T4 cohort and predicted all ten classes. This is a separate setting because the learning rate, epoch budget, and hardware changed together.

| Seed | Correct / development total | Accuracy | Macro-F1 | Sum of training epoch seconds |
|---|---:|---:|---:|---:|
| 150 | 3,750 / 5,000 | 75.00% | 0.748804 | 199.78 |
| 151 | 3,658 / 5,000 | 73.16% | 0.734009 | 198.53 |
| 152 | 3,723 / 5,000 | 74.46% | 0.744603 | 198.68 |

Mean accuracy was 74.207% with sample SD 0.946 percentage points. Mean macro-F1 was 0.742472 with sample SD 0.007624. These observations do not isolate an effect of any one protocol change. The initial collapsed fit remains in the three-epoch evidence.

## Tabular, text, and time-series development references

Each benchmark has one deterministic reference and five neural fits using seeds 150–154. All 45,942 saved predictions were reconciled against the ordered frozen development IDs, the labels and quality fields, and the recorded fit metrics. The used members of all three source ZIPs independently matched their pinned digests.

| Benchmark | Unit | Training records | Development records | Untouched test or reserve |
|---|---|---:|---:|---|
| UCI Adult | Source record | 26,029 | 6,506 | Official adult.test was not opened |
| UCI SMS Spam Collection | Message | 3,097 | 1,031 | 1,031 reserved messages excluded from fits and scoring |
| UCI Synthetic Control Chart Time Series | Whole series | 360 | 120 | 120 reserved series excluded from fits and scoring |

The Adult manifest excludes 24 exact duplicate rows and two conflicting-label rows. The development cohort includes 6,016 complete-field rows and 490 rows with documented missing fields. The SMS manifest excludes 415 duplicate messages. These choices and the exact partition sizes are documented in the frozen manifests. The historical fungi rerun remains outside this stage because the original labels, precise split, and specimen or duplicate grouping were unavailable.

| Dataset and model | Correct count by seed or deterministic reference | Development total per fit | Mean accuracy | Accuracy SD, percentage points | Mean macro-F1 | Macro-F1 SD |
|---|---|---:|---:|---:|---:|---:|
| Adult logistic reference | 5,546 | 6,506 | 85.244% | — | 0.785425 | — |
| Adult MLP | 5,588, 5,598, 5,590, 5,605, 5,579 | 6,506 | 85.951% | 0.153 | 0.801147 | 0.001693 |
| SMS logistic reference | 1,005 | 1,031 | 97.478% | — | 0.936382 | — |
| SMS MLP | 1,013, 1,012, 1,015, 1,015, 1,011 | 1,031 | 98.274% | 0.174 | 0.959213 | 0.004351 |
| Synthetic Control 1-NN reference | 118 | 120 | 98.333% | — | 0.983323 | — |
| Synthetic Control 1D CNN | 119, 119, 119, 120, 119 | 120 | 99.333% | 0.373 | 0.993329 | 0.003729 |

Neural counts are ordered by seed 150–154. The SMS models use character-level TF-IDF features, and the Adult models use one-hot preprocessing. The reference has one fit per dataset, so reference variability is unavailable. SD denotes the sample standard deviation across neural training seeds on the same development cohort. It does not capture sampling uncertainty across corpora or comparisons across modalities. The series experiment uses whole chart series as its unit, and the findings do not establish performance on field sensor data.

Adult logistic reference accuracy was 5,104/6,016 on complete-field records and 442/490 on documented-missing records. Across five seeds, the Adult MLP matched 25,751/30,080 complete-field fit-by-example rows and 2,209/2,450 documented-missing fit-by-example rows. These are descriptive quality strata. They do not establish a causal missingness effect or a fairness outcome.

## Restore verification

Adult MLP run adult-mlp_onehot-3163f14d60b9bd2e38cd paused after epoch 1 on November 27, 2026 at 16:29:48 EST. It resumed from epoch 1 at 16:29:55 EST with the same logged checkpoint SHA-256. The resumed fit verified epochs 2–6 and recorded 5,588/6,506 correct. The pause and resume events, prediction digest, and final checkpoint digest were verified. The exercise shows successful restoration across the documented interruption and does not establish equivalence to an uninterrupted replicate.

## Claim-to-evidence record

| Claim | Evidence | Status |
|---|---|---|
| Fixed 45,000/5,000 image split and official test excluded | Split digests and training-only source | Verified |
| 10 matched T4 fits, including the single-class VGG16 outcome | Exact counts, output hashes, and verified model settings | Verified |
| Three VGG16 L4 fits, each with 12 completed epochs | Saved development, split and configuration records | Verified as a separate protocol |
| 18 other modality fits and 45,942 prediction rows | Frozen manifests, matching hashes, independently recomputed metrics | Verified |
| Adult epoch-1 pause and restore | Matching checkpoint digest in the event log and verified final artifacts | Verified |
| Which change caused the follow-up difference | Learning rate, epoch budget, and hardware changed jointly | Undetermined |

[Verified run rows](verified_runs.csv) · [Group means and SDs](verified_group_metrics.json) · Source checksums (authorized review storage)

Original CIFAR-10 runs (authorized review storage) · Matched T4 runs (authorized review storage) · VGG16 L4 follow-up runs (authorized review storage)

Cross-modality run package (authorized review storage) · Full cross-modality verification export (authorized review storage) · Adult restore run artifacts (authorized review storage)
