# EV purchase prediction

A machine-learning experiment series for the Kaggle Playground Series Season 6 Episode 9 binary classification task. The objective is to predict electric vehicle purchase probability, evaluated using ROC-AUC.

## Selected results

| Experiment | Local OOF / CV ROC-AUC | Public leaderboard ROC-AUC |
| --- | ---: | ---: |
| Logistic regression baseline | 0.938096 | — |
| XGBoost | 0.941857 | — |
| Three-model rank ensemble | 0.941988 | 0.941710 |
| Income-artifact LightGBM | 0.945511 | 0.945800 |

The best submitted result documented in the experiment log is **0.945800 public leaderboard ROC-AUC**. A subsequent income-and-commute artifact probe showed a small single-split gain but had not completed full five-fold validation.

## Methodology

- Stratified validation and out-of-fold prediction.
- Logistic regression, CatBoost, LightGBM and XGBoost.
- Feature engineering, rank blending and fold-isolated target encoding.
- Experiments with synthetic numerical repetition; these signals may be specific to the competition's data-generation process and should not be assumed to generalize to real consumer data.
- Negative results, including rejected source-data augmentation and target encoding experiments, are retained.

## Reproduce

Install the dependencies from `requirements.txt`, obtain competition data through Kaggle subject to its terms, and place the data in the locally ignored data directory. The numbered notebooks document the experiment sequence.

- [Experiment notebooks](./notebooks/)
- [Detailed experiment log and results](./docs/experiments.md)

## Status

Documented experimental snapshot, not a claim of a final competition rank or production model. The next recorded experiment is full cross-validation of the income-and-commute artifact features.
