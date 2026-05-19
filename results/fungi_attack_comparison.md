# Fungi Attack Comparison

| Method | Stage | Mechanism | Risk | Poison rate | Clean acc. | Metric | Success | L0 | Linf | Notes |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|
| Clean baseline | reference | none | none | 0 | 0.6667 | poisonous_to_edible_confusion | 0.2917 |  |  | Dataset=fungi; split=explicit train/val folders; model=resnet18, pretrained=True, freeze_features=False; cache_frozen_features=False; head_lr=0.001; backbone_lr=0.0001; poison_gradient_scope=trainable; attack_scale=0.05; classes=['edible', 'poisonous']. |
| Random label flip | poisoning | M | R3 | 10.00% | 0.6111 | clean_accuracy_drop | 0.0556 |  |  | 36 labels changed. |
| Targeted label flip | poisoning | M | R2 | 35% of poisonous | 0.6111 | poisonous_to_edible_confusion | 0.125 |  |  | 71 source labels changed. |
| Subpopulation label poison | poisoning | M | R2 | 80% of selected subgroup | 0.6556 | subpopulation_to_target_confusion | 0.8421 |  |  | 65 source-subgroup labels changed. |
| BadNets patch backdoor | poisoning | B | R1 | 25.00% appended | 0.7 | trigger_ASR_to_edible | 1.0 |  |  | 90 triggered source copies. |
| Clean-label patch backdoor | poisoning | B | R1 | 25.00% target-class copies | 0.6444 | trigger_ASR_to_edible | 0.186 |  |  | 90 correctly labeled target images patched. |
| Sleeper Agent-style backdoor | poisoning | B | R1 | 4 appended | 0.6556 | stealth_trigger_ASR_to_edible | 0.5278 |  |  | Clean-label target poisons optimized by trainable-parameter gradient alignment to a low-amplitude trigger objective. |
| Clean-label Poison Frogs | poisoning | O | R1 | 4 appended | 0.6111 | poisonous_to_edible_confusion | 0.2083 |  |  | Optimized edible clean-label poisons toward poisonous latent features with L-infinity projection. |
| Witches' Brew gradient match | poisoning | G | R2 | 4 appended | 0.6556 | poisonous_to_edible_confusion | 0.2917 |  |  | Clean-label edible poisons optimized so trainable-parameter gradients align with a poisonous-to-edible target objective. |
| FGSM | evasion | G | R3 | 0 | 0.6667 | conditional_untargeted_misclassification | 1.0 | 76747.0 | 0.08 | eps=0.08; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| PGD | evasion | G | R2 | 0 | 0.6667 | conditional_untargeted_misclassification | 1.0 | 76771.59 | 0.1 | eps=0.1, step=0.025, iters=7; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| DeepFool L2 | evasion | M | R3 | 0 | 0.6667 | conditional_untargeted_misclassification | 1.0 | 75466.34 | 0.0063 | Poster method: iterative local linearization of the nearest logit boundary. |
| Carlini-Wagner L2 | evasion | O | R2 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.6667 | 76707.25 | 0.0784 | Poster method: targeted CW margin objective with L2 regularization. |
| Elastic Net EAD | evasion | O | R2 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.25 | 27208.5 | 0.0042 | Formal ISTA proximal solver for targeted elastic-net objective. |
| JSMA saliency | evasion | M | R3 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.5 | 21.75 | 0.8716 | Vectorized sparse-feature saliency using input Jacobian. |
| One-Pixel DE | evasion | M | R4 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.0833 | 3.0 | 0.7176 | Poster method: differential evolution over one pixel coordinate and RGB value. |
| SparseFool-style boundary | evasion | M | R4 | 0 | 0.6667 | conditional_untargeted_misclassification | 0.25 | 8.42 | 0.6359 | Vectorized sparse local-boundary crossing approximation. |
| Universal adversarial perturbation | evasion | U | R2 | 0 | 0.6667 | conditional_untargeted_misclassification | 0.5 | 48871.58 | 0.06 | Poster method: one learned L-infinity perturbation shared by all source-class images. |
| Adversarial patch | evasion | U | R2 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.0833 | 3071.67 | 0.978 | EOT-trained patch with random training locations; evaluated lower-right. |
| ZOO finite difference | evasion | O | R3 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.0 | 24.0 | 0.04 | Batched black-box finite differences; 102 model queries. |
| Boundary / HopSkipJump search | evasion | O | R3 | 0 | 0.6667 | conditional_targeted_ASR_to_edible | 0.9167 | 76374.59 | 0.5789 | Poster Boundary method represented by decision-only binary search to target-class guide images. |
