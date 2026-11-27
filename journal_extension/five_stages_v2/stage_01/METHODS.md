# Stage 1 data and execution evidence

Protocol `stage_01_development_v1`. The source ZIP and its training member were read from the official UCI download and independently checksum-verified. The split manifests reproduced from those pinned bytes. No model was fitted in this local audit.

| Modality | Source and license | Train | Development | Reserve | Excluded |
|---|---|---:|---:|---:|---:|
| Tabular | [UCI Adult](https://doi.org/10.24432/C5XW20), CC BY 4.0 | 26,029 | 6,506 | Official adult.test ZIP member untouched | 24 duplicate rows, 2 conflicting labels |
| Text | [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84), CC BY 4.0 | 3,097 | 1,031 | 1,031 | 415 normalized duplicate rows |
| Time series | [UCI Synthetic Control Chart](https://doi.org/10.24432/C59G75), CC BY 4.0 | 360 | 120 | 120 | 0 |

| Dataset | Official archive SHA-256 | Training member SHA-256 | Frozen split CSV SHA-256 |
|---|---|---|---|
| Adult | 7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb | 5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d | cf119802388c1e854329f236d37a85a6043697f69325c82de75d6dd8273482be |
| SMS Spam | 1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3 | 7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d | 19d781fc406ebfd26a1b6b0068a1f768b502311eee3246d6691f184e67f555d7 |
| Synthetic Control | d9745bca7af9b198e3b52850d3fcb13b36fddf217550f169d34a924f711795c5 | bb716cde4ab0fb4bd512dd90ccc61bf77fc795266b87b786ed273d6ea3fb5a45 | 95bc6a15a70ea3f8203ce10b5f145938790ba4e72c3141043ca21b691dcdd6c8 |

The text benchmark uses SMS Spam because its distributor supplies an explicit license and original data file. It has near-template overlap and represents a small spam classification task. Groups are exact after Unicode, case and whitespace normalization. The time-series benchmark uses UCI's original licensed collection, also catalogued by UCR. The UCI source order supplies label semantics and its complete series are split as units, without windows or chronology claims. UCR's supplied train/test partition is a distinct benchmark setting and is not reused. Adult source fields include an explicit missing-value marker, which supports descriptive stratification. Observed stratum differences are associative. Exact duplicate grouping does not resolve all repeated entities or near duplicates, and documents no train-to-official-test overlap result because the official test member is unused.

The reference algorithms are deterministic logistic regression for Adult and SMS and Euclidean 1-nearest neighbor for Synthetic Control. The corresponding neural models use a compact one-hidden-layer MLP for Adult and SMS and one-dimensional convolution for whole series in Synthetic Control. Transform fitting uses only train. The run matrix contains three reference fits and fifteen neural fits at fixed seeds 150 through 154. CPU Colab is the planned resource for these small models. Final-epoch selection is fixed, and all outputs describe development utility. Sample SD across seeds conditions on fixed data, labels, split and settings. It does not measure population or cross-benchmark uncertainty.

CIFAR evidence and training use the separately verified original configuration. Preserve each seed-150 VGG16 result and compare five-seed estimates only after code, optimizer, preprocessing, split, runtime, and checkpoint checks. A new environment or incompatible pin remains a separate arm. No official CIFAR-10 test metrics are produced here. Historical fungi utility remains excluded pending source labels, split membership, group/deduplication and metric provenance.

`Stage_01_Colab.ipynb` embeds the same runner shipped as `train_stage_01.py`. Set the versioned Drive path if the actual project folder differs. The initial bounded cells leave a verified epoch-one checkpoint, reopen a compatible subprocess, and then finish the remaining cells. On an ordinary reconnect, run environment setup and the final train/verify cell. Never remove an active recorder lock without first confirming the previous writer exited. Preserve source archives containing original public SMS examples within authorized Drive, and publish only analysis artifacts that do not reproduce SMS content. Per-case results and predictions are committed separately. A run counts only when both hashes verify and the independent metric report agrees with its manifest.

The separate CIFAR matched-seed notebook derives run IDs for seeds 153 and 154 from all six archived configurations. It checks the original runner SHA-256 (5a541c1f0237f3f2e820f6aa3bfe9055486f5ef88273d087d92ae162b1dee57a) and the exact recorded runtime (Tesla T4, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130). These matched cells remain blocked on an incompatible runtime. The original run artifacts and reserved test split are unaffected.

Current local validation covers source pinning, actual split construction and executable notebook syntax. The Colab model runs, restore demonstration, result verification and evidence report remain pending until a live runtime completes them.
