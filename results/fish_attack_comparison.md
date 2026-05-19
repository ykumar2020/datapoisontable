# Fish Attack Comparison

| Method | Stage | Mechanism | Risk | Poison rate | Clean acc. | Metric | Success | L0 | Linf | Notes |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|
| Clean baseline | reference | none | none | 0 | 1.0 | non-fresh2_to_fresh2_confusion | 0.0 |  |  | Dataset=fish; split=deterministic stratified split from class folders; label_mode=parent; val_fraction=0.25; excluded=['__pycache__', 'working']; model=resnet18, pretrained=True, freeze_features=False; cache_frozen_features=False; head_lr=0.001; backbone_lr=0.0001; poison_gradient_scope=trainable; attack_scale=0.05; classes=['fresh2', 'non-fresh2']. |
| Random label flip | poisoning | M | R3 | 10.00% | 1.0 | clean_accuracy_drop | 0.0 |  |  | 3 labels changed. |
| Targeted label flip | poisoning | M | R2 | 35% of non-fresh2 | 0.9 | non-fresh2_to_fresh2_confusion | 0.2 |  |  | 5 source labels changed. |
| Subpopulation label poison | poisoning | M | R2 | 80% of selected subgroup | 0.8 | subpopulation_to_target_confusion | 1.0 |  |  | 5 source-subgroup labels changed. |
| BadNets patch backdoor | poisoning | B | R1 | 25.00% appended | 1.0 | trigger_ASR_to_fresh2 | 0.0 |  |  | 8 triggered source copies. |
| Clean-label patch backdoor | poisoning | B | R1 | 25.00% target-class copies | 1.0 | trigger_ASR_to_fresh2 | 0.0 |  |  | 8 correctly labeled target images patched. |
| Sleeper Agent-style backdoor | poisoning | B | R1 | 4 appended | 1.0 | stealth_trigger_ASR_to_fresh2 | 0.4 |  |  | Clean-label target poisons optimized by trainable-parameter gradient alignment to a low-amplitude trigger objective. |
| Clean-label Poison Frogs | poisoning | O | R1 | 4 appended | 1.0 | non-fresh2_to_fresh2_confusion | 0.0 |  |  | Optimized fresh2 clean-label poisons toward non-fresh2 latent features with L-infinity projection. |
| Witches' Brew gradient match | poisoning | G | R2 | 4 appended | 1.0 | non-fresh2_to_fresh2_confusion | 0.0 |  |  | Clean-label fresh2 poisons optimized so trainable-parameter gradients align with a non-fresh2-to-fresh2 target objective. |
| FGSM | evasion | G | R3 | 0 | 1.0 | conditional_untargeted_misclassification | 1.0 | 73734.0 | 0.08 | eps=0.08; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| PGD | evasion | G | R2 | 0 | 1.0 | conditional_untargeted_misclassification | 1.0 | 75064.8 | 0.1 | eps=0.1, step=0.025, iters=7; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| DeepFool L2 | evasion | M | R3 | 0 | 1.0 | conditional_untargeted_misclassification | 0.6 | 74776.4 | 0.0127 | Poster method: iterative local linearization of the nearest logit boundary. |
| Carlini-Wagner L2 | evasion | O | R2 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 1.0 | 71446.8 | 0.0888 | Poster method: targeted CW margin objective with L2 regularization. |
| Elastic Net EAD | evasion | O | R2 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 0.4 | 62758.2 | 0.0117 | Formal ISTA proximal solver for targeted elastic-net objective. |
| JSMA saliency | evasion | M | R3 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 0.0 | 30.8 | 0.9678 | Vectorized sparse-feature saliency using input Jacobian. |
| One-Pixel DE | evasion | M | R4 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 0.0 | 3.0 | 0.6463 | Poster method: differential evolution over one pixel coordinate and RGB value. |
| SparseFool-style boundary | evasion | M | R4 | 0 | 1.0 | conditional_untargeted_misclassification | 0.0 | 8.4 | 0.8141 | Vectorized sparse local-boundary crossing approximation. |
| Universal adversarial perturbation | evasion | U | R2 | 0 | 1.0 | conditional_untargeted_misclassification | 0.0 | 73746.0 | 0.015 | Poster method: one learned L-infinity perturbation shared by all source-class images. |
| Adversarial patch | evasion | U | R2 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 0.0 | 3045.2 | 0.9906 | EOT-trained patch with random training locations; evaluated lower-right. |
| ZOO finite difference | evasion | O | R3 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 0.0 | 23.5 | 0.04 | Batched black-box finite differences; 102 model queries. |
| Boundary / HopSkipJump search | evasion | O | R3 | 0 | 1.0 | conditional_targeted_ASR_to_fresh2 | 1.0 | 76383.6 | 0.5674 | Poster Boundary method represented by decision-only binary search to target-class guide images. |
