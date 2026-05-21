# A Periodic Table of Data Poisoning

A risk-by-mechanism taxonomy of data poisoning attacks for machine learning, with executable experiments on food-safety image classifiers.

> **Paper:** *A Periodic Table of Data Poisoning* — submitted to IEEE ISAIA 2026

---

## Overview

This repository accompanies the paper. It provides:

| Component | Location | Description |
|-----------|----------|-------------|
| Technique catalog | `catalog/` | 46 attacks with risk scores, families, and primary citations |
| Taxonomy figure | `figures/periodic_table_data_poisoning.png` | Mendeleev-style risk-by-mechanism matrix |
| Attack experiments | `scripts/fungi_attack_comparison.py` | 16+ attacks across three food datasets |
| Reporting artifacts | `scripts/generate_reporting_artifacts.py` | Figures and tables used in the paper |
| Architecture comparison | `scripts/compare_model_architectures.py` | VGG16 vs. ResNet18 sensitivity analysis |
| LaTeX source | `docs/conference_101719_main_work.tex` | IEEE two-column conference paper |

---

## Taxonomy

The taxonomy organizes 46 attacks into a risk-by-mechanism matrix. Rows are risk tiers (R1 Extreme → R4 Low) scored by the formula:

```
DangerScore = Impact × Stealth × Scalability × CostEfficiency
```

Columns are nine mechanism families:

| Symbol | Family |
|--------|--------|
| A | Availability / label / optimization poisoning |
| T | Targeted clean-label poisoning |
| B | Backdoor poisoning |
| S | Web-scale / supply-chain poisoning |
| F | Federated / distributed poisoning |
| R | RAG / retrieval corpus poisoning |
| G | Generative model poisoning |
| P | Preference / RLHF poisoning |

![Periodic Table of Data Poisoning](figures/periodic_table_data_poisoning.png)

**Key conceptual distinction:**

- **Data poisoning** — corrupts training, fine-tuning, retrieval, feedback, or supply-chain data.
- **Evasion attacks** (FGSM, PGD, C&W, DeepFool, etc.) — operate at inference time. They are implemented here as *measurement baselines*, not as poisoning attacks, unless used to craft poisoned training samples.

---

## Setup

**Requirements:** Python 3.10+, PyTorch-compatible GPU optional (CPU runs work with small `--eval-samples`).

```bash
pip install -r requirements.txt
```

---

## Experiments

### Dataset layouts

**Fungi** (edible vs. poisonous mushrooms):
```
fungi/
  train/edible/  train/poisonous/
  val/edible/    val/poisonous/
```

**Fish freshness** (`__fish2/`): flat class-folder layout, safety-critical direction is non-fresh → accepted as fresh.

**Seafood** (`Datasets/`): 400-image benchmark; the runner deduplicates `working/` split copies automatically.

### Run commands

```bash
# Fungi
python scripts/fungi_attack_comparison.py \
  --dataset-root fungi --dataset-name fungi \
  --model vgg16 --image-size 160 \
  --epochs 2 --batch-size 8 --eval-samples 12 --zoo-samples 2 \
  --attack-scale 0.05 --seed 2027 \
  --no-freeze-features --poison-gradient-scope trainable

# Fish freshness
python scripts/fungi_attack_comparison.py \
  --dataset-root __fish2 --dataset-name fish \
  --source-class non-fresh2 --target-class fresh2 \
  --model vgg16 --image-size 160 \
  --epochs 2 --batch-size 4 --eval-samples 8 --zoo-samples 2 \
  --attack-scale 0.05 --seed 2027 \
  --no-freeze-features --poison-gradient-scope trainable

# Seafood benchmark
python scripts/fungi_attack_comparison.py \
  --dataset-root Datasets --dataset-name seafood \
  --source-class NonFresh --target-class Fresh \
  --model vgg16 --image-size 96 \
  --epochs 2 --batch-size 8 --eval-samples 12 --zoo-samples 2 \
  --trigger-size 12 --adversarial-patch-size 20 \
  --attack-scale 0.05 --seed 2027 \
  --no-freeze-features --poison-gradient-scope trainable

# Generate paper figures and tables
python scripts/generate_reporting_artifacts.py

# Architecture sensitivity (VGG16 vs. ResNet18)
python scripts/compare_model_architectures.py
```

---

## Results

Pre-computed results from the paper runs are in `results/`. Key files:

| File | Contents |
|------|----------|
| `results/fungi_attack_comparison.md` | Per-attack clean accuracy, ASR, perturbation norms — fungi |
| `results/fish_attack_comparison.md` | Same — fish freshness dataset |
| `results/seafood_attack_comparison.md` | Same — seafood benchmark |
| `results/attack_summary_statistics.md` | Cross-dataset aggregates |
| `results/model_architecture_comparison.md` | VGG16 vs. ResNet18 sensitivity |
| `results/periodic_table_entries.md` | Full scored catalog in table form |
| `results/citation_verification.md` | DOI / URL reachability audit |

Selected attack families on the seafood benchmark (VGG16, end-to-end fine-tuned):

| Attack | Category | Stage | ASR (cond.) |
|--------|----------|-------|-------------|
| PGD | Gradient evasion | Inference | — |
| BadNets | Backdoor | Training | see results/ |
| Witches' Brew | Clean-label gradient | Training | see results/ |
| Poison Frogs | Clean-label feature | Training | see results/ |
| PoisonedRAG | RAG corpus | Retrieval | conceptual |

> Conditional ASR = attack successes / correctly-classified source samples (Eq. 3 in paper). This removes baseline accuracy noise.

---

## Catalog

`catalog/data_poisoning_techniques.csv` contains 46 entries. Schema:

| Column | Description |
|--------|-------------|
| `id` | Unique attack ID (e.g., B06, R01) |
| `technique` | Attack name |
| `family` | Mechanism family |
| `domain` | Target ML domain |
| `goal` | Attacker objective |
| `attacker_access` | Required adversary capability |
| `impact`, `stealth`, `scalability`, `cost_efficiency` | 1–5 rubric scores |
| `danger_score` | Product of the four rubric scores |
| `risk_level` | R1 Extreme / R2 High / R3 Moderate / R4 Low |
| `primary_source` | DOI or arXiv URL |

---

## Repository structure

```
datapoisontable/
├── catalog/
│   └── data_poisoning_techniques.csv   # scored attack catalog
├── docs/
│   └── conference_101719_main_work.tex # IEEE paper LaTeX source
├── figures/                            # generated PNG/SVG figures
├── results/                            # pre-computed CSV / JSON / MD outputs
├── scripts/
│   ├── fungi_attack_comparison.py      # main experiment runner
│   ├── generate_reporting_artifacts.py # paper figures and tables
│   └── compare_model_architectures.py  # VGG16 vs. ResNet18 comparison
├── requirements.txt
└── LICENSE
```

Datasets (`fungi/`, `__fish2/`, `Datasets/`) and weight caches are excluded from git (see `.gitignore`).

---

## Citation

If you use the taxonomy or catalog, please cite:

```bibtex
@inproceedings{kumar2026periodictable,
  title     = {A Periodic Table of Data Poisoning},
  booktitle = {Proceedings of IEEE ISAIA 2026},
  year      = {2026},
  note      = {Paper 150}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
