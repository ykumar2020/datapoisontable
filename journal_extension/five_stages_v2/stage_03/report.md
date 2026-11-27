# Stage 3 | Lifecycle auditing and defensive review

## Research question and scope

Which integrity checks flag reviewable records, and how much review workload do they create? We measured provenance, schema, identity, split, and label-consistency checks on six completed clean CIFAR-10 development fits. We also examined the historical defense archive as separate evidence. No independently adjudicated data-quality case set was supplied, so we measured alert volume and coverage. No cleaning, relabeling, new training, or paired remediation was performed at this stage.

## Provenance and ingest verification

Twenty-four Drive artifacts describe six fits with ResNet18 or CIFAR-adapted VGG16, training seeds 150–152, and three epochs on Tesla T4. The copied records are indexed by Drive file ID in the authorized source inventory. The auditor recomputed the six run IDs from configuration bytes under the canonical serialization, checked every expected configuration and output, and checked the training-source digest. All six split exports were byte-identical and were stored as one deduplicated evidence file. Its SHA-256 is the same in every run configuration.

| Ingest check | Verified result |
|---|---:|
| Unique official-training indices in the training subset | 45,000 |
| Unique official-training indices in the development subset | 5,000 |
| Duplicate indices within the two subsets | 0 |
| Overlapping or missing indices across the two subsets | 0 |
| Official training indices represented, from 0 through 49,999 | 50,000 |
| Prediction rows that matched the exact development index set | 30,000 across six fits |
| Index-level conflicts among the six recorded label exports | 0 of 5,000 |
| Pinned archival artifacts passing SHA-256 verification | 10 of 10 |

The archived runner source matches the digest in all six run configurations. Its only CIFAR-10 data constructor uses the official training partition with train=True. The official test partition was not evaluated. The audited split SHA-256 is 7724453b16db7ea9da8a66b11cdc415204a684f5a8b0f1a351dfb5eb3682fd47. The run configurations agree on dataset and label digest fields. This audit checked sample identities and the hashes of the exported files. It did not rehash image bytes or assess visual duplicates with distinct IDs. Label agreement across exports means that the same labels were consistently recorded; it does not establish their correctness.

![Ingest, review, training, and monitoring responsibilities](figures/lifecycle.png)

## Review workload and component ablations

All procedures used the same 5,000 development records and the same maximum queue size of 100. A prediction-based alert requires agreement on **one identical alternate class**. Ordering uses the number of agreeing votes, then ascending sample ID to make ties reproducible. The agreement checks are exploratory rules. They were not tuned or validated on independently adjudicated issues.

| Procedure | Agreement rule | Alerts | Alerts per 1,000 | Cases queued |
|---|---|---:|---:|---:|
| No review | None | 0 | 0.0 | 0 |
| Single-model baseline | ResNet18 seed 150 disagrees | 1,547 | 309.4 | 100 |
| ResNet18 component only | 3 of 3 agree | 309 | 61.8 | 100 |
| VGG16 component only | 3 of 3 agree | 65 | 13.0 | 65 |
| Both architectures | 6 of 6 agree | 15 | 3.0 | 15 |
| Post-hoc diagnostic excluding VGG16 seed 150 | 5 of 5 agree | 107 | 21.4 | 100 |

The full rule queued 5 bird, 4 horse, 3 cat, 2 dog and 1 frog development records. Five other classes had no alerts. Every class had 500 records. The seed-150 VGG16 fit predicted deer for all 5,000 examples, which forced every six-model alternative to be deer. Omitting that fit descriptively expands the queue. The contrast shows how a collapsed component can reduce apparent workload while restricting coverage. The six trained models share their data, so this vote is a correlated review heuristic and cannot be interpreted as six independent label checks.

| Data-quality endpoint | Evidence |
|---|---|
| Independently adjudicated quality cases | 0 available |
| True positives, false positives, true negatives and false negatives | Not estimable |
| Precision, recall and false alarms per 1,000 | Not estimable |
| Confirmed label changes and reviewed copies | 0 |
| Paired recovery in accuracy, macro-F1 and worst-group utility | Not measured |
| Semantic-feature or visual duplicate audit | No feature or image-byte comparison in this audit |

The executable exports [case-level screening outcomes](results/review_cases.csv.gz), [class coverage](results/review_groups.csv) and [simulated review queues](results/review_queue.csv). If an authorized reviewer later verifies a discrepancy against source evidence, the workflow requires recording the source ID and reviewer decision, making a versioned copy, and retaining the original unchanged. A future paired utility study would evaluate original and reviewed data with the same split, training seeds and architecture before evaluating on a held-out adjudicated set.

## Existing model utility and predictive confusion

The following are re-derived from saved predictions as a check on export integrity. They describe the existing clean development fits.

| Architecture | Seed | Correct / 5,000 | Macro-F1 | Lowest recorded class recall |
|---|---:|---:|---:|---|
| ResNet18 | 150 | 3,453 | 0.686559 | bird, 217/500 |
| ResNet18 | 151 | 3,459 | 0.687402 | cat, 183/500 |
| ResNet18 | 152 | 3,423 | 0.683843 | dog, 229/500 |
| CIFAR-adapted VGG16 | 150 | 500 | 0.018182 | Nine classes tied at 0/500 |
| CIFAR-adapted VGG16 | 151 | 3,310 | 0.655208 | cat, 148/500 |
| CIFAR-adapted VGG16 | 152 | 3,174 | 0.620902 | cat, 115/500 |

The [600 predictive confusion cells](results/prediction_confusion.csv) represent six 10-by-10 matrices. The collapsed VGG16 fit's entire confusion matrix is in the deer column. Its 500 correct records are the 500 recorded deer cases. Predictive confusion does not establish detector confusion against independently verified data faults.

## Audit scaling

We parsed and validated frozen prefixes of the recorded split manifest in Python 3.12.10 on Windows AMD64. Each size used 15 timed passes following the same set-membership checks. Peak allocated Python bytes came from a separate traced pass. Measurements exclude disk I/O for the split curve, operating-system memory, network, Colab execution and human review time.

| Manifest records | Median validation time (ms) | Peak traced Python allocation (MiB) |
|---:|---:|---:|
| 1,000 | 0.0935 | 0.108 |
| 5,000 | 0.5280 | 0.613 |
| 10,000 | 1.2624 | 1.453 |
| 25,000 | 4.2766 | 4.197 |
| 50,000 | 8.4366 | 6.662 |

The independent prediction validation pass, including local file reads and retaining all six validated datasets, took 58.4913 ms for 30,000 rows. A separate traced pass peaked at 4,977,388 bytes of Python allocations. These are measurements for this host and snapshot, not general performance expectations or reviewer time.

![Measured runtime and peak Python allocations by split-manifest size](figures/audit_scaling.png)

## Archived defense evidence

The separately reanalyzed historical defense table contains 30 dataset-defense rows. The audit checked 4,900 paired and 1,100 missing case slots across those rows. A case can recur across defenses. These counts are not independent sample counts. Representative archived comparisons follow.

| Archived dataset | Defense | Existing paired cases | Lower residual rate | Lower residual rate and clean rate at least baseline |
|---|---|---:|---:|---:|
| CIFAR-10 | FT | 192 | 151 | 54 |
| CIFAR-10 | FP | 192 | 162 | 52 |
| GTSRB | FT | 168 | 143 | 125 |
| GTSRB | FP | 168 | 151 | 119 |

These rows are from the existing archival aggregate. They are not results of a Stage 3 remediation and cannot supply an independently labeled audit denominator.

## Reproduction

The full audit script is included in the authorized review bundle. The public package includes the exported screening records and evaluator. To reproduce the figures, run python render_figures.py with Pillow. The validator checks the copied Drive artifact sizes and derived run IDs, recomputes reported correct counts and macro-F1, verifies the fixed split and historical hashes, measures validation costs, and regenerates the review outputs. The [machine-readable summary](results/summary.json) and [audit scale measurements](results/audit_scale.csv) are the sources for the values reported here.

## Adjudication and paired evaluation workflow

`evaluate_adjudication.py` uses `CASE_REVIEW_FORM.csv` for independent reviews of sampled flagged and unflagged records. It reports confusion by rule and sampling stratum, timed workload, unresolved cases, and source-supported correction proposals. `PAIRED_PREDICTION_FORM.csv` accepts Colab exports with shared evaluation IDs and labels and reports paired seed differences in accuracy, macro-F1 and lowest class recall. Detection and remediation estimates await documented adjudications and paired fits.
