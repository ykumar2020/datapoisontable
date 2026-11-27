# Stage 2 | DangerScore and fixed-budget decision value

The original score assigns a nominal tier from the product of four archived ratings. Of 45 scored catalog entries, 41 can change tier when one rating moves one admissible point. Full-grid enumeration shows that every rating vector in either middle tier has a neighbor in a different tier. These findings describe the rubric's structure. The stage leaves prospective decision value unevaluated because independent outcomes and measured active-review costs are unavailable.

## Evidence and scope

The catalog comes from project revision `039c1cfd35e22fed3df6751728bcaee71b615f8e`. The audit verifies its SHA-256 before reading the ratings. It checks the original product and tier recorded for all 45 unique catalog IDs. The 111-entry conference key and 51-row display export are separate populations. The reviewed concept crosswalk covers six exact-name matches with corroborating descriptions and display aliases. B03 is recorded as R3 in the scored catalog and R1 in the other sources. The crosswalk retains those labels and is not used to transfer ratings or increase the sample.

## Reproduced tier sensitivity

We applied a one-point change to one rating at a time, keeping every rating between 1 and 5. The tier boundaries for the original product were 400, 200 and 100, from the highest tier downward. The full grid enumerates each ordered rating vector once. The catalog counts each scored row, including rows that share a vector.

| Nominal tier | Sensitive catalog rows / total | Sensitive full-grid vectors / total |
|---|---:|---:|
| R1 | 8 / 10 | 10 / 11 |
| R2 | 18 / 18 | 55 / 55 |
| R3 | 10 / 10 | 104 / 104 |
| R4 | 5 / 7 | 113 / 455 |
| **All** | **41 / 45** | **282 / 625** |

The catalog's 45 rows have 33 distinct vectors. Of 294 admissible individual changes, 115 switched tiers. A04, A05, S01 and R02 stayed in their nominal tier under every allowed single-coordinate move. A separate analysis allowing simultaneous one-point changes on multiple coordinates found 45 of 45 rows sensitive. Grid counts characterize the allowable space and carry no estimate of the probability that a reviewer would assign any vector.

## Rank comparisons

On the common 1–5 input scale, the context geometric policy uses fixed weights of 0.4, 0.3, 0.2 and 0.1 for impact, stealth, scalability and cost efficiency. Its rank is equivalent to sorting by the exact integer product with exponents 4, 3, 2 and 1. The weighted mean uses the tenth root of that comparison key. The original tier thresholds are used only for the original product. Context weights reflect a declared impact-first review scenario, with no outcome-based tuning. Ties are counted before applying stable-ID order.

| Policy compared with original product | Strict reversals | Ties created | Ties removed | Ties retained |
|---|---:|---:|---:|---:|
| Impact only | 92 | 395 | 11 | 28 |
| Equal additive | 4 | 66 | 0 | 39 |
| Context geometric | 88 | 4 | 24 | 15 |
| Stable-ID reference | 598 | 0 | 39 | 0 |
| Seeded random reference | 477 | 0 | 39 | 0 |
| Lower-end-spread product | 2 | 0 | 0 | 39 |
| Higher-end-spread product | 68 | 13 | 0 | 39 |

Each comparison covers 990 unordered catalog pairs. Cases occur in many pairs, so these are descriptive counts without independent-pair uncertainty intervals. The two spread products recode each factor before multiplication. A single monotone transformation of the final product would preserve its ordering.

## Decision value, agreement and exposure

Prospective eligible cases: **0**. A budget curve was omitted because the stage found no independently confirmed cases paired with measured active review time. Case discovery, utility differences, and group-level uncertainty therefore remain unevaluated. The policy specification locks eligibility, metadata, tie breaking, reference seeds, exposure controls, and common 10-, 30- and 60-minute future review windows. A qualifying future evaluation would compare rankings within the same held-out source groups using the same review budgets and independent evidence checks.

The scored catalog, conference and layout sources, historical food-image results, and public BackdoorBench aggregates were already inspected. None qualifies as prospective confirmation. An exposure ledger gives the disposition for each source. The independent and adjudicated rating files each contain zero records. The rating form and anchors are provided for a separately authorized process; no reviewer was contacted and no agreement estimate was calculated.

## Reproducibility

Run `python audit_stage_02.py` from the stage directory in the original project layout. Use `--catalog` and `--out` for an explicit input or a fresh output directory. The script checks the pinned scored catalog and writes the denominators, rankings, and structural results. See `POLICY_LOCK.json`, `results/summary.json`, `results/tier_sensitivity.csv`, `results/rank_contrasts.csv` and `results/case_ranks.csv`.

## Independent review workflow

The release contains `evaluate_review.py`, `RATING_FORM.csv` and `PROSPECTIVE_CASE_FORM.csv`. Use one rating row per reviewer and case, with evidence and rationales. The evaluator reports shared denominators, exact agreement, agreement within one point, and quadratic-weighted kappa for each factor and reviewer pair. An undefined kappa is left missing. Keep reviewer identifiers pseudonymous in exported results.

Use disjoint held-out groups and a blinded confirmation criterion. Each case requires a source locator, independently assigned factor ratings, a confirmed outcome or documented negative, and measured active minutes. The evaluator pairs all rankings on the same eligible cases using the locked budgets. It reports partial review minutes when the next case cannot be completed and summarizes the 30 seeded random references by median and range. It counts exclusions and retains results at the group level. Human ratings, timed case records, and the associated exposure and eligibility checks are required before interpreting this output as research evidence.
