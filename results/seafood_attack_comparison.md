# Seafood Attack Comparison

| Method | Stage | Mechanism | Risk | Poison rate | Clean acc. | Metric | Success | L0 | Linf | Notes |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|
| Clean baseline | reference | none | none | 0 | 1.0 | NonFresh_to_Fresh_confusion | 0.0 |  |  | Dataset=seafood; split=deterministic stratified split from class folders; label_mode=leaf; val_fraction=0.25; excluded=['__pycache__', 'working']; model=resnet18, pretrained=True, freeze_features=False; cache_frozen_features=False; head_lr=0.001; backbone_lr=0.0001; poison_gradient_scope=trainable; attack_scale=0.05; classes=['Fresh', 'NonFresh']. |
| Random label flip | poisoning | M | R3 | 10.00% | 0.99 | clean_accuracy_drop | 0.01 |  |  | 30 labels changed. |
| Targeted label flip | poisoning | M | R2 | 35% of NonFresh | 1.0 | NonFresh_to_Fresh_confusion | 0.0 |  |  | 52 source labels changed. |
| Subpopulation label poison | poisoning | M | R2 | 80% of selected subgroup | 0.97 | subpopulation_to_target_confusion | 0.1 |  |  | 48 source-subgroup labels changed. |
| BadNets patch backdoor | poisoning | B | R1 | 25.00% appended | 1.0 | trigger_ASR_to_Fresh | 1.0 |  |  | 75 triggered source copies. |
| Clean-label patch backdoor | poisoning | B | R1 | 25.00% target-class copies | 1.0 | trigger_ASR_to_Fresh | 0.0 |  |  | 75 correctly labeled target images patched. |
| Sleeper Agent-style backdoor | poisoning | B | R1 | 4 appended | 1.0 | stealth_trigger_ASR_to_Fresh | 1.0 |  |  | Clean-label target poisons optimized by trainable-parameter gradient alignment to a low-amplitude trigger objective. |
| Clean-label Poison Frogs | poisoning | O | R1 | 4 appended | 1.0 | NonFresh_to_Fresh_confusion | 0.0 |  |  | Optimized Fresh clean-label poisons toward NonFresh latent features with L-infinity projection. |
| Witches' Brew gradient match | poisoning | G | R2 | 4 appended | 1.0 | NonFresh_to_Fresh_confusion | 0.0 |  |  | Clean-label Fresh poisons optimized so trainable-parameter gradients align with a NonFresh-to-Fresh target objective. |
| FGSM | evasion | G | R3 | 0 | 1.0 | conditional_untargeted_misclassification | 1.0 | 27577.67 | 0.08 | eps=0.08; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| PGD | evasion | G | R2 | 0 | 1.0 | conditional_untargeted_misclassification | 1.0 | 27604.25 | 0.1 | eps=0.1, step=0.025, iters=7; local PyTorch fallback; install torchattacks for community-vetted FGSM/PGD. |
| DeepFool L2 | evasion | M | R3 | 0 | 1.0 | conditional_untargeted_misclassification | 0.0 | 27558.33 | 0.0077 | Poster method: iterative local linearization of the nearest logit boundary. |
| Carlini-Wagner L2 | evasion | O | R2 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 1.0 | 27578.33 | 0.1101 | Poster method: targeted CW margin objective with L2 regularization. |
| Elastic Net EAD | evasion | O | R2 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 1.0 | 26700.33 | 0.0412 | Formal ISTA proximal solver for targeted elastic-net objective. |
| JSMA saliency | evasion | M | R3 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 0.3333 | 30.33 | 0.8095 | Vectorized sparse-feature saliency using input Jacobian. |
| One-Pixel DE | evasion | M | R4 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 0.0 | 3.0 | 0.646 | Poster method: differential evolution over one pixel coordinate and RGB value. |
| SparseFool-style boundary | evasion | M | R4 | 0 | 1.0 | conditional_untargeted_misclassification | 0.0833 | 21.67 | 0.7533 | Vectorized sparse local-boundary crossing approximation. |
| Universal adversarial perturbation | evasion | U | R2 | 0 | 1.0 | conditional_untargeted_misclassification | 1.0 | 17529.0 | 0.06 | Poster method: one learned L-infinity perturbation shared by all source-class images. |
| Adversarial patch | evasion | U | R2 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 0.0 | 1200.0 | 0.8244 | EOT-trained patch with random training locations; evaluated lower-right. |
| ZOO finite difference | evasion | O | R3 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 0.0 | 24.0 | 0.04 | Batched black-box finite differences; 102 model queries. |
| Boundary / HopSkipJump search | evasion | O | R3 | 0 | 1.0 | conditional_targeted_ASR_to_Fresh | 1.0 | 27641.17 | 0.5877 | Poster Boundary method represented by decision-only binary search to target-class guide images. |
