"""Clean reconstruction of V1/V2 from notebook 10, not a fresh benchmark."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

TARGET = "Will_Buy_EV"

def make_artifact_keys(df):
    keys = pd.DataFrame(
        index=df.index
    )

    income = df[
        "Annual_Income_USD"
    ]

    # Exact synthetic value
    keys["Income_Exact"] = (
        income
        .round(0)
        .astype("Int64")
        .astype(str)
    )

    # $50 bins
    keys["Income_Floor_50"] = (
        np.floor(income / 50) * 50
    ).astype("Int64").astype(str)

    # $250 bins
    keys["Income_Floor_250"] = (
        np.floor(income / 250) * 250
    ).astype("Int64").astype(str)

    # Slightly coarser comparison
    keys["Income_Floor_500"] = (
        np.floor(income / 500) * 500
    ).astype("Int64").astype(str)

    return keys


def build_smoothed_mapping(
    key,
    target,
    smoothing=50
):
    temp = pd.DataFrame({
        "key": key
            .astype(str)
            .to_numpy(),

        "target": target
            .to_numpy()
    })

    global_mean = target.mean()

    stats = (
        temp
        .groupby("key")["target"]
        .agg(["sum", "count"])
    )

    stats["encoding"] = (
        stats["sum"]
        + smoothing * global_mean
    ) / (
        stats["count"]
        + smoothing
    )

    return (
        stats["encoding"],
        global_mean
    )


def add_features(df):
    df = df.copy()

    # Numerical interactions
    df["Income_per_Car"] = (
        df["Annual_Income_USD"]
        / df["Number_of_Cars_Owned"].clip(lower=1)
    )

    df["Total_Charging_Stations"] = (
        df["Charging_Stations_Near_Home"]
        + df["Charging_Stations_Near_Work"]
    )

    df["Charging_Station_Difference"] = (
        df["Charging_Stations_Near_Home"]
        - df["Charging_Stations_Near_Work"]
    )

    df["Income_x_Concern"] = (
        df["Annual_Income_USD"]
        * df["Environmental_Concern_Level"]
    )

    df["Commute_x_Concern"] = (
        df["Daily_Commute_km"]
        * df["Environmental_Concern_Level"]
    )

    # Categorical interactions
    df["Subsidy_x_Concern"] = (
        df["Subsidy_Available"].astype(str)
        + "_"
        + df["Environmental_Concern_Level"].astype(str)
    )

    df["Subsidy_x_Anxiety"] = (
        df["Subsidy_Available"].astype(str)
        + "_"
        + df["Range_Anxiety_Level"].astype(str)
    )

    df["Concern_x_Anxiety"] = (
        df["Environmental_Concern_Level"].astype(str)
        + "_"
        + df["Range_Anxiety_Level"].astype(str)
    )

    income_band = pd.cut(
        df["Annual_Income_USD"],
        bins=[
            -np.inf,
            60000,
            80000,
            100000,
            120000,
            np.inf
        ],
        labels=[
            "Income_1",
            "Income_2",
            "Income_3",
            "Income_4",
            "Income_5"
        ]
    ).astype(str)

    df["Income_x_Subsidy"] = (
        income_band
        + "_"
        + df["Subsidy_Available"].astype(str)
    )

    df["HomeCharge_x_Subsidy"] = (
        df["Home_Charging_Possible"].astype(str)
        + "_"
        + df["Subsidy_Available"].astype(str)
    )

    commute_band = pd.cut(
        df["Daily_Commute_km"],
        bins=[
            -np.inf,
            20,
            40,
            60,
            np.inf
        ],
        labels=[
            "Short",
            "Medium",
            "Long",
            "VeryLong"
        ]
    ).astype(str)

    df["HomeCharge_x_Commute"] = (
        df["Home_Charging_Possible"].astype(str)
        + "_"
        + commute_band
    )

    return df


def make_artifact_keys_v2(df):
    keys = pd.DataFrame(index=df.index)

    income = df["Annual_Income_USD"]
    commute = df["Daily_Commute_km"]

    # -------------------------
    # Income artifacts
    # -------------------------
    keys["Income_Exact"] = (
        income
        .round(0)
        .astype("Int64")
        .astype(str)
    )

    keys["Income_Floor_50"] = (
        np.floor(income / 50) * 50
    ).astype("Int64").astype(str)

    keys["Income_Floor_250"] = (
        np.floor(income / 250) * 250
    ).astype("Int64").astype(str)

    keys["Income_Floor_500"] = (
        np.floor(income / 500) * 500
    ).astype("Int64").astype(str)

    # -------------------------
    # Commute artifacts
    # -------------------------

    # Original values have roughly 0.1 km precision
    keys["Commute_Exact"] = (
        (commute * 10)
        .round()
        .astype("Int64")
        .astype(str)
    )

    keys["Commute_Floor_1"] = (
        np.floor(commute)
    ).astype("Int64").astype(str)

    keys["Commute_Floor_5"] = (
        np.floor(commute / 5) * 5
    ).astype("Int64").astype(str)

    keys["Commute_Floor_10"] = (
        np.floor(commute / 10) * 10
    ).astype("Int64").astype(str)

    return keys

def create_artifact_features(
    train_df,
    valid_df,
    test_df,
    y_train,
    smoothing=50,
    n_splits=5,
    random_state=42,
    include_commute=True
):
    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    key_fn = make_artifact_keys_v2 if include_commute else make_artifact_keys
    train_keys = key_fn(train_df)
    valid_keys = key_fn(valid_df)
    test_keys = key_fn(test_df)

    train_te = pd.DataFrame(index=train_df.index)
    valid_te = pd.DataFrame(index=valid_df.index)
    test_te = pd.DataFrame(index=test_df.index)

    train_freq = pd.DataFrame(index=train_df.index)
    valid_freq = pd.DataFrame(index=valid_df.index)
    test_freq = pd.DataFrame(index=test_df.index)

    inner_cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    for col in train_keys.columns:

        # --------------------------------
        # Leak-free OOF target encoding
        # --------------------------------
        oof_values = np.zeros(len(train_df))

        for inner_train_idx, inner_valid_idx in inner_cv.split(
            train_df,
            y_train
        ):
            mapping, global_mean = build_smoothed_mapping(
                train_keys[col].iloc[inner_train_idx],
                y_train.iloc[inner_train_idx],
                smoothing=smoothing
            )

            oof_values[inner_valid_idx] = (
                train_keys[col]
                .iloc[inner_valid_idx]
                .astype(str)
                .map(mapping)
                .fillna(global_mean)
                .to_numpy()
            )

        train_te[f"TE_{col}"] = oof_values

        # Mapping learned ONLY from whole outer-training fold
        full_mapping, full_global_mean = build_smoothed_mapping(
            train_keys[col],
            y_train,
            smoothing=smoothing
        )

        valid_te[f"TE_{col}"] = (
            valid_keys[col]
            .astype(str)
            .map(full_mapping)
            .fillna(full_global_mean)
            .to_numpy()
        )

        test_te[f"TE_{col}"] = (
            test_keys[col]
            .astype(str)
            .map(full_mapping)
            .fillna(full_global_mean)
            .to_numpy()
        )

        # --------------------------------
        # Frequency encoding
        # --------------------------------
        counts = train_keys[col].value_counts()

        train_freq[f"FREQ_{col}"] = (
            train_keys[col]
            .map(counts)
            .fillna(0)
            .to_numpy()
        )

        valid_freq[f"FREQ_{col}"] = (
            valid_keys[col]
            .map(counts)
            .fillna(0)
            .to_numpy()
        )

        test_freq[f"FREQ_{col}"] = (
            test_keys[col]
            .map(counts)
            .fillna(0)
            .to_numpy()
        )

    return (
        train_te,
        valid_te,
        test_te,
        train_freq,
        valid_freq,
        test_freq
    )


def make_matrices(train, valid, test, y, fold, include_commute):
    enc = create_artifact_features(train, valid, test, y, random_state=42 + fold,
                                   include_commute=include_commute)
    parts = []
    for df, te, freq in zip((train, valid, test), enc[:3], enc[3:]):
        raw = add_features(df).drop(columns=["id", TARGET], errors="ignore").reset_index(drop=True)
        parts.append(pd.concat([raw, te, freq], axis=1))
    for col, dtype in parts[0].dtypes.items():
        if not (pd.api.types.is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype)):
            continue
        # Matches the original notebook's label-free category alignment.
        levels = pd.concat([x[col].astype(str) for x in parts], ignore_index=True).unique()
        for x in parts:
            x[col] = pd.Categorical(x[col].astype(str), categories=levels)
    return parts


def run_cv(train, test, y, include_commute, fit_predict):
    # Independent buffers for each experiment; repeated notebook state cannot leak in.
    oof = np.full(len(train), np.nan)
    test_pred = np.zeros(len(test))
    scores = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (ti, vi) in enumerate(folds.split(train, y), start=1):
        xt, xv, xs = make_matrices(train.iloc[ti], train.iloc[vi], test, y.iloc[ti],
                                   fold, include_commute)
        pv, ps = fit_predict(xt, xv, xs, y.iloc[ti].reset_index(drop=True),
                             y.iloc[vi].reset_index(drop=True), fold)
        if not (np.isfinite(pv).all() and np.isfinite(ps).all()):
            raise ValueError("Non-finite model predictions")
        oof[vi] = pv
        test_pred += ps / folds.n_splits
        scores.append(roc_auc_score(y.iloc[vi], pv))
        print(f"Fold {fold}: {scores[-1]:.6f}")
    if not np.isfinite(oof).all():
        raise ValueError("Missing OOF predictions")
    print(f"OOF AUC: {roc_auc_score(y, oof):.9f}")
    return oof, test_pred


def fit_lightgbm(xt, xv, xs, yt, yv, fold):
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    model = LGBMClassifier(objective="binary", n_estimators=3000, learning_rate=0.03,
                           num_leaves=31, max_depth=-1, min_child_samples=50,
                           subsample=0.9, colsample_bytree=0.9, reg_alpha=0.1,
                           reg_lambda=1.0, random_state=42 + fold, n_jobs=-1,
                           verbosity=-1)
    model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric="auc",
              callbacks=[early_stopping(150, first_metric_only=True), log_evaluation(0)])
    return model.predict_proba(xv)[:, 1], model.predict_proba(xs)[:, 1]


def rank_blend(v1, v2):
    if len(v1) != len(v2):
        raise ValueError("Prediction lengths differ")
    return (0.35 * pd.Series(v1).rank(pct=True) + 0.65 * pd.Series(v2).rank(pct=True)).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    y = train[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any() or not train["id"].is_unique or not test["id"].is_unique:
        raise ValueError("Invalid labels or duplicate IDs")
    y = y.astype(int)
    preds = args.output / "predictions"
    subs = args.output / "submissions"
    preds.mkdir(parents=True, exist_ok=True)
    subs.mkdir(parents=True, exist_ok=True)
    v1, t1 = run_cv(train, test, y, False, fit_lightgbm)
    v2, t2 = run_cv(train, test, y, True, fit_lightgbm)
    print(f"35/65 rank blend OOF AUC: {roc_auc_score(y, rank_blend(v1, v2)):.9f}")
    pd.DataFrame({"id": train["id"], "target": y, "v1_oof": v1, "v2_oof": v2}).to_csv(
        preds / "final_oof.csv", index=False)
    pd.DataFrame({"id": test["id"], "v1": t1, "v2": t2}).to_csv(
        preds / "final_test.csv", index=False)
    pd.DataFrame({"id": test["id"], TARGET: rank_blend(t1, t2)}).to_csv(
        subs / "final_rank_blend.csv", index=False)


if __name__ == "__main__":
    main()
