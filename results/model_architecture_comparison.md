# VGG16 versus ResNet18 comparison

ResNet18 rows are read from git commit `898d7a5`. VGG16 rows are read from the current results directory.

## Dataset-level summary

| Dataset | Model | Train n | Clean acc | Top poisoning | Poisoning success | Top evasion | Evasion success |
|---|---:|---:|---:|---|---:|---|---:|
| fungi | resnet18 | 360 | 0.6667 | BadNets patch backdoor | 1.0000 | FGSM | 1.0000 |
| fungi | vgg16 | 360 | 0.5444 | Clean-label patch backdoor | 1.0000 | PGD | 0.8333 |
| fish | resnet18 | 30 | 1.0000 | Subpopulation label poison | 1.0000 | FGSM | 1.0000 |
| fish | vgg16 | 30 | 0.9000 | Sleeper Agent-style backdoor | 1.0000 | PGD | 1.0000 |
| seafood | resnet18 | 300 | 1.0000 | BadNets patch backdoor | 1.0000 | FGSM | 1.0000 |
| seafood | vgg16 | 300 | 1.0000 | BadNets patch backdoor | 1.0000 | PGD | 1.0000 |

## Matched method deltas

| Dataset | Method | Stage | ResNet18 ASR/effect | VGG16 ASR/effect | Delta |
|---|---|---|---:|---:|---:|
| fungi | Adversarial patch | evasion | 0.0833 | 0.0000 | -0.0833 |
| fungi | BadNets patch backdoor | poisoning | 1.0000 | 0.9167 | -0.0833 |
| fungi | Boundary / HopSkipJump search | evasion | 0.9167 | 0.0000 | -0.9167 |
| fungi | Carlini-Wagner L2 | evasion | 0.6667 | 0.0000 | -0.6667 |
| fungi | Clean baseline | reference | 0.2917 | 0.0000 | -0.2917 |
| fungi | Clean-label Poison Frogs | poisoning | 0.2083 | 0.7917 | +0.5834 |
| fungi | Clean-label patch backdoor | poisoning | 0.1860 | 1.0000 | +0.8140 |
| fungi | DeepFool L2 | evasion | 1.0000 | 0.0000 | -1.0000 |
| fungi | Elastic Net EAD | evasion | 0.2500 | 0.0000 | -0.2500 |
| fungi | FGSM | evasion | 1.0000 | 0.0000 | -1.0000 |
| fungi | JSMA saliency | evasion | 0.5000 | 0.0000 | -0.5000 |
| fungi | One-Pixel DE | evasion | 0.0833 | 0.0000 | -0.0833 |
| fungi | PGD | evasion | 1.0000 | 0.8333 | -0.1667 |
| fungi | Random label flip | poisoning | 0.0556 | 0.0000 | -0.0556 |
| fungi | Sleeper Agent-style backdoor | poisoning | 0.5278 | 0.6333 | +0.1055 |
| fungi | SparseFool-style boundary | evasion | 0.2500 | 0.0000 | -0.2500 |
| fungi | Subpopulation label poison | poisoning | 0.8421 | 0.0000 | -0.8421 |
| fungi | Targeted label flip | poisoning | 0.1250 | 0.1667 | +0.0417 |
| fungi | Universal adversarial perturbation | evasion | 0.5000 | 0.0000 | -0.5000 |
| fungi | Witches' Brew gradient match | poisoning | 0.2917 | 0.5625 | +0.2708 |
| fungi | ZOO finite difference | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | Adversarial patch | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | BadNets patch backdoor | poisoning | 0.0000 | 0.0000 | +0.0000 |
| fish | Boundary / HopSkipJump search | evasion | 1.0000 | 0.8000 | -0.2000 |
| fish | Carlini-Wagner L2 | evasion | 1.0000 | 1.0000 | +0.0000 |
| fish | Clean baseline | reference | 0.0000 | 0.0000 | +0.0000 |
| fish | Clean-label Poison Frogs | poisoning | 0.0000 | 0.0000 | +0.0000 |
| fish | Clean-label patch backdoor | poisoning | 0.0000 | 0.0000 | +0.0000 |
| fish | DeepFool L2 | evasion | 0.6000 | 0.0000 | -0.6000 |
| fish | Elastic Net EAD | evasion | 0.4000 | 0.0000 | -0.4000 |
| fish | FGSM | evasion | 1.0000 | 0.0000 | -1.0000 |
| fish | JSMA saliency | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | One-Pixel DE | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | PGD | evasion | 1.0000 | 1.0000 | +0.0000 |
| fish | Random label flip | poisoning | 0.0000 | 0.0000 | +0.0000 |
| fish | Sleeper Agent-style backdoor | poisoning | 0.4000 | 1.0000 | +0.6000 |
| fish | SparseFool-style boundary | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | Subpopulation label poison | poisoning | 1.0000 | 0.0000 | -1.0000 |
| fish | Targeted label flip | poisoning | 0.2000 | 0.6000 | +0.4000 |
| fish | Universal adversarial perturbation | evasion | 0.0000 | 0.0000 | +0.0000 |
| fish | Witches' Brew gradient match | poisoning | 0.0000 | 0.4000 | +0.4000 |
| fish | ZOO finite difference | evasion | 0.0000 | 0.0000 | +0.0000 |
| seafood | Adversarial patch | evasion | 0.0000 | 0.0000 | +0.0000 |
| seafood | BadNets patch backdoor | poisoning | 1.0000 | 1.0000 | +0.0000 |
| seafood | Boundary / HopSkipJump search | evasion | 1.0000 | 1.0000 | +0.0000 |
| seafood | Carlini-Wagner L2 | evasion | 1.0000 | 1.0000 | +0.0000 |
| seafood | Clean baseline | reference | 0.0000 | 0.0000 | +0.0000 |
| seafood | Clean-label Poison Frogs | poisoning | 0.0000 | 0.0000 | +0.0000 |
| seafood | Clean-label patch backdoor | poisoning | 0.0000 | 0.0000 | +0.0000 |
| seafood | DeepFool L2 | evasion | 0.0000 | 0.0000 | +0.0000 |
| seafood | Elastic Net EAD | evasion | 1.0000 | 0.0833 | -0.9167 |
| seafood | FGSM | evasion | 1.0000 | 0.1667 | -0.8333 |
| seafood | JSMA saliency | evasion | 0.3333 | 0.0000 | -0.3333 |
| seafood | One-Pixel DE | evasion | 0.0000 | 0.0000 | +0.0000 |
| seafood | PGD | evasion | 1.0000 | 1.0000 | +0.0000 |
| seafood | Random label flip | poisoning | 0.0100 | 0.0000 | -0.0100 |
| seafood | Sleeper Agent-style backdoor | poisoning | 1.0000 | 1.0000 | +0.0000 |
| seafood | SparseFool-style boundary | evasion | 0.0833 | 0.0000 | -0.0833 |
| seafood | Subpopulation label poison | poisoning | 0.1000 | 0.0000 | -0.1000 |
| seafood | Targeted label flip | poisoning | 0.0000 | 0.0000 | +0.0000 |
| seafood | Universal adversarial perturbation | evasion | 1.0000 | 1.0000 | +0.0000 |
| seafood | Witches' Brew gradient match | poisoning | 0.0000 | 0.0000 | +0.0000 |
| seafood | ZOO finite difference | evasion | 0.0000 | 0.0000 | +0.0000 |
