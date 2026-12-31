"""Expanding-window football results benchmark. No individual scores are exported."""

import json
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
TARGET = "Match1_missed_match_Result"
FEATURES = [f"Match{i}_before_injury_GD" for i in (1, 2, 3)]
COLUMNS = ["Season", TARGET, *FEATURES]


def evaluate(frame):
    observed = frame[TARGET].isin(["win", "draw", "lose"])
    data = frame.loc[observed, COLUMNS].copy()
    x = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = data[TARGET].eq("lose").astype(int)
    folds = []
    for season in sorted(data.Season.unique())[1:]:
        train = data.Season < season
        test = data.Season == season
        pipeline = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            LogisticRegression(max_iter=1000, solver="lbfgs"),
        )
        pipeline.fit(x[train], y[train])
        score = pipeline.predict_proba(x[test])[:, 1]
        baseline = [float(y[train].mean())] * int(test.sum())
        folds.append(
            dict(
                season=season,
                train=int(train.sum()),
                test=int(test.sum()),
                losses=int(y[test].sum()),
                auc=roc_auc_score(y[test], score),
                brier=brier_score_loss(y[test], score),
                baseline=brier_score_loss(y[test], baseline),
            )
        )
    n = sum(row["test"] for row in folds)
    return dict(
        rows=len(frame),
        excluded=int((~observed).sum()),
        evaluated=n,
        folds=folds,
        weighted={
            k: sum(row[k] * row["test"] for row in folds) / n
            for k in ("brier", "baseline")
        },
    )


def run():
    return evaluate(pd.read_csv(ROOT / "formcheck_data.csv", usecols=COLUMNS))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
