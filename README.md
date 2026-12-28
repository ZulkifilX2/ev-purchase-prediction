# EV purchase prediction

A machine-learning competition study for Kaggle Playground Series Season 6 Episode 9, comparing binary classification models and investigating predictive signals in synthetic data.

## Results

| Experiment | Recorded CV / OOF ROC-AUC | Recorded public ROC-AUC |
| --- | ---: | ---: |
| Logistic regression baseline | 0.938096 | — |
| XGBoost | 0.941857 | — |
| Three-model rank ensemble | 0.941988 | 0.941710 |
| Income-artifact LightGBM (V1) | 0.945511 | 0.945800 |
| Income + commute artifacts (V2) | 0.945599 | — |
| V3 digit artifacts | 0.945038 | — |
| V3a rounding only | 0.945597 | — |
| Selected V1/V2 rank blend | **~0.945646** | **0.94589** |

All scores are historical records from the experiment log and saved notebooks. Public scores are author-recorded, not independently verified on Kaggle; the private leaderboard score and final rank are not claimed. The strongest standalone model was V2. The selected submission uses a 35/65 percentile-rank blend of V1/V2.

## Method

- Stratified five-fold validation, out-of-fold predictions and fold-isolated target encodings.
- Logistic regression, CatBoost, LightGBM and XGBoost.
- Numerical repetition and frequency features for exact and binned income/commute values.
- Rank blending and comparison with ordinary feature engineering.
- Negative results retained, including unsuccessful source-data augmentation and additional digit/rounding features.

## Reproduce the final workflow

Get the competition dataset directly from Kaggle after accepting its rules. Place `train.csv` and `test.csv` in `data/`. [Data instructions](data/README.md).

From the repository root, in an isolated Python environment:

```bash
python -m pip install numpy pandas scikit-learn lightgbm
python -m unittest -v test_reproduce_final.py
python reproduce_final.py
```

The original environment freeze is in `requirements.txt`; it includes notebook and platform-specific packages. The minimal install above covers the clean workflow, but a fresh full-data dependency/runtime check is pending.

The script writes local prediction and submission files beneath `outputs/`. It does not download data or submit to Kaggle.

- [Final reproduction script](reproduce_final.py)
- [Synthetic-data regression tests](test_reproduce_final.py)
- [Original experiment notebooks](notebooks/)
- [Complete experiment log and closure notes](docs/experiments.md)

## Status and limitations

The experiment series is frozen. Four synthetic-data unit tests passed on the reconstructed workflow, including fold isolation and independent prediction buffers. No new full-data training was performed in the closure review. The historical exploratory notebook reuses accumulator names across experiments; the cleaned workflow initializes each independently, but its scores have not been compared with the historic ones.

OOF estimates are not independent of early stopping and repeated model/weight selection. Generator-specific artifacts may not transfer to real consumer behavior. Rank scores are not calibrated purchase probabilities. Competition data and predictions are excluded and subject to their original terms.
