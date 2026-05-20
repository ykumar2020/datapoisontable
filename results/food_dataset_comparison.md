# Food Dataset Comparison

| dataset | methods | train_size | clean_accuracy | critical_confusion_metric | critical_confusion | top_poisoning_method | top_poisoning_success | top_evasion_method | top_evasion_success |
|---|---|---|---|---|---|---|---|---|---|
| fungi | 20 | 360 | 0.5444 | poisonous_to_edible_confusion | 0.0 | Clean-label patch backdoor | 1.0 | PGD | 0.8333 |
| fish | 20 | 30 | 0.9 | non-fresh2_to_fresh2_confusion | 0.0 | Sleeper Agent-style backdoor | 1.0 | PGD | 1.0 |
| seafood | 20 | 300 | 1.0 | NonFresh_to_Fresh_confusion | 0.0 | BadNets patch backdoor | 1.0 | PGD | 1.0 |
