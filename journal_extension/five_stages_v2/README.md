# AI Engineering journal extension review package

This package integrates the verified development evidence for the extension of *A Periodic Table of Data Poisoning*. It contains the [review manuscript](stage_05/manuscript.pdf), [claim ledger](stage_05/claim_ledger.csv), five technical reports, procedural sources, analysis scripts, and a [status record](STATUS.json). The reference conference repository revision is `039c1cfd35e22fed3df6751728bcaee71b615f8e`.

| Stage | Review artifact | Verified scope |
|---|---|---|
| 1 | [Cross-modality report](reports/Stage_01_Cross_Modality_Report.pdf) | 31 clean development fits, including 4 matched T4 runs, 3 separate L4 follow-ups, and 18 CPU fits |
| 2 | [DangerScore report](reports/Stage_02_DangerScore_Report.pdf) | Catalog and full-grid sensitivity, frozen rank comparison, and independent-review evaluator |
| 3 | [Defensive audit report](reports/Stage_03_Defense_Report.pdf) | 30,000 archived predictions, workload checks, and an adjudication and paired-utility evaluator |
| 4 | [Wine report](reports/Stage_04_Synthetic_Reliability_Report.pdf) | 75 evaluation cells, 4,050 predictions, and fixed-split lineage and utility checks |
| 5 | [Article and reproducibility report](reports/Stage_05_Article_and_Release_Report.pdf) | Integrated manuscript, novelty matrix, author-review items, and a draft cover letter |

## Replay

Run from this directory using Python 3.12. Create a fresh output directory for new analysis results. Execute new model fits in Colab with the frozen notebooks and benchmark split rules. The commands here review saved evidence and leave the official CIFAR-10 test partition unused.

```text
python stage_02/audit_stage_02.py --catalog <pinned-catalog.csv> --out <new-results-dir>
python stage_02/evaluate_review.py --ratings stage_02/RATING_FORM.csv --cases stage_02/PROSPECTIVE_CASE_FORM.csv --out <new-rating-report.json>
python stage_03/evaluate_adjudication.py --screening stage_03/results/review_cases.csv --reviews stage_03/CASE_REVIEW_FORM.csv --out <new-review-report.json>
python stage_04/verify_evidence.py --output <new-wine-verification.json>
tectonic --keep-logs --outdir reports stage_05/manuscript.tex
```

For the public GitHub checkout, the pinned catalog is `../../catalog/data_poisoning_techniques.csv`. Use `stage_03/results/review_cases.csv.gz` in the adjudication command when the case export is compressed. For the authorized Drive bundle, `python stage_03/audit_records.py --out <new-audit-dir>` first checks the included source and export identities, then regenerates the archival screening table. Timing measurements vary by host. To render an individual stage report, install `requirements-report.txt`, then run `python build_report.py stage_02/report.md <new-report.pdf> 02 --render-dir <new-preview-dir>`.

The rating and review forms contain header rows awaiting independent inputs. An empty form produces an empty research result. Stage 2 needs independent ratings and timed, blinded verification on held-out groups. Stage 3 needs adjudicated cases and genuinely paired Colab predictions. Author approval, declarations, and any required conference reuse permissions remain publication gates. [Author review checklist](stage_05/author_review.md)
