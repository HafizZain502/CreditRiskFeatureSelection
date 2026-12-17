"""Fair logistic baseline for the credit-card default label, with fold-local selection.

Educational study of a public dataset. It is not a lending decision system and
must not be used to approve, price or decline credit.

1. Reads default_of_credit_card_clients.csv with the second line as the header
   (the first line holds the X1..X23, Y codes) and validates the schema.
2. Drops the ID column (a row number with no predictive meaning).
3. Holds out a stratified 20% test set before anything is fitted.
4. Compares, on that untouched set: the base rate, logistic regression on all
   features, logistic regression with forward selection run *inside* each
   training fold, and the same without demographic fields (SEX, EDUCATION,
   MARRIAGE, AGE).
5. Reports precision-recall, ROC AUC, Brier score and a calibration table, and
   how often each feature is selected across five training folds.
6. Replays the original forward-selection and backward-elimination exercise.

Run:  python evaluate.py   (writes results/metrics.json, about 1-2 minutes)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_squared_error, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "default_of_credit_card_clients.csv"
TARGET = "default payment next month"
ID = "ID"
CATEGORICAL = ["EDUCATION", "MARRIAGE"]
DEMOGRAPHIC = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
EXPECTED = [ID, "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_STATUS + BILLS + PAYMENTS + [TARGET]
SEED = 42


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path, header=1)
    if list(df.columns) != EXPECTED:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if len(df) != 30000 or not df[ID].is_unique:
        raise ValueError("Expected 30,000 rows with unique IDs")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must be 0/1")
    return df


def features(df: pd.DataFrame, drop_demographic: bool = False) -> list[str]:
    cols = [c for c in df.columns if c not in (ID, TARGET)]
    return [c for c in cols if not (drop_demographic and c in DEMOGRAPHIC)]


def make_model(cols: list[str], select: bool) -> Pipeline:
    cat = [c for c in CATEGORICAL if c in cols]
    num = [c for c in cols if c not in cat]
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    steps = [("prep", prep)]
    if select:
        steps.append(("select", SequentialFeatureSelector(
            LogisticRegression(max_iter=1000), direction="forward",
            n_features_to_select="auto", tol=0.002, scoring="average_precision",
            cv=StratifiedKFold(3, shuffle=True, random_state=SEED))))
    steps.append(("model", LogisticRegression(max_iter=1000)))
    return Pipeline(steps)


def selected_names(model: Pipeline) -> list[str]:
    names = model.named_steps["prep"].get_feature_names_out()
    mask = model.named_steps["select"].get_support()
    return [n.split("__", 1)[1] for n, keep in zip(names, mask) if keep]


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    order = pd.qcut(p, bins, labels=False, duplicates="drop")
    frame = pd.DataFrame({"y": np.asarray(y), "p": p, "bin": order})
    g = frame.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
    return [{k: (float(v) if k != "n" else int(v)) for k, v in row.items()} for row in g.to_dict("records")]


def score(name: str, y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {"model": name, "n_test": int(len(y)), "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if np.ptp(p) > 0 else 0.5,
            "brier": float(brier_score_loss(y, p)),
            "precision_at_0_5": float(precision_score(y, pred, zero_division=0)),
            "recall_at_0_5": float(recall_score(y, pred))}


def held_out(df: pd.DataFrame) -> dict:
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    y_tr, y_te = train[TARGET], test[TARGET]
    prevalence = float(y_tr.mean())
    results = [score("Base rate (always predict training default share)", y_te,
                     np.full(len(y_te), prevalence))]
    curves, extra = {}, {}
    variants = [("Logistic, all 23 features", features(df), False),
                ("Logistic, forward selection inside training folds", features(df), True),
                ("Logistic, selection, no demographic fields", features(df, True), True)]
    for name, cols, select in variants:
        model = make_model(cols, select).fit(train[cols], y_tr)
        p = model.predict_proba(test[cols])[:, 1]
        results.append(score(name, y_te, p))
        if select:
            extra[name] = selected_names(model)
        if name.startswith("Logistic, forward selection inside"):
            prec, rec, _ = precision_recall_curve(y_te, p)
            step = max(1, len(rec) // 300)
            curves = {"precision": prec[::step].tolist(), "recall": rec[::step].tolist()}
            calib = calibration_table(y_te, p)
    return {"split": "80/20 stratified, random_state=42", "n_train": int(len(train)),
            "test_default_rate": float(y_te.mean()), "train_default_rate": prevalence,
            "results": results, "selected_features_final": extra,
            "pr_curve_selected_model": curves, "calibration_selected_model": calib}


def selection_stability(df: pd.DataFrame, folds: int = 5) -> dict:
    """How often each feature survives forward selection across training folds."""
    train, _ = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    cols = features(df)
    counts, sizes = Counter(), []
    for tr, _ in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(train, train[TARGET]):
        part = train.iloc[tr]
        chosen = selected_names(make_model(cols, True).fit(part[cols], part[TARGET]))
        sizes.append(len(chosen))
        counts.update(chosen)
    return {"folds": folds, "subset_sizes": sizes,
            "selection_frequency": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))}


def historical_replay(df: pd.DataFrame) -> dict:
    """Notebook cells 5-8, unchanged logic (linear models on a 0/1 label)."""
    X = df.drop(columns=[ID, TARGET])
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    selected, best = [], float("inf")
    while len(selected) < X.shape[1]:
        trial = []
        for f in [c for c in X.columns if c not in selected]:
            m = LinearRegression().fit(X_tr[selected + [f]], y_tr)
            trial.append((f, mean_squared_error(y_te, m.predict(X_te[selected + [f]]))))
        f, s = min(trial, key=lambda t: t[1])
        if s < best:
            selected.append(f)
            best = s
        else:
            break
    Xb = X.copy()
    while Xb.shape[1] > 1:
        pv = sm.OLS(y, Xb).fit().pvalues[1:]  # no constant was added, so this skips LIMIT_BAL
        if pv.max() > 0.05:
            Xb = Xb.drop(columns=[pv.idxmax()])
        else:
            break
    return {"forward_selection": selected, "backward_elimination_printed": list(Xb.columns[1:]),
            "note": ("Forward selection chose features by their MSE on the test rows, and backward "
                     "elimination fitted OLS without an intercept and never tested the first column. "
                     "Kept as the original statistical exercise.")}


def main() -> dict:
    df = load()
    out = {"dataset": {"rows": int(len(df)), "default_rate": float(df[TARGET].mean()),
                       "education_codes": {int(k): int(v) for k, v in df.EDUCATION.value_counts().sort_index().items()},
                       "marriage_codes": {int(k): int(v) for k, v in df.MARRIAGE.value_counts().sort_index().items()}},
           "held_out": held_out(df),
           "selection_stability": selection_stability(df),
           "historical_replay": historical_replay(df)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    for r in out["held_out"]["results"]:
        print(f"{r['model']:<52} AP {r['average_precision']:.3f}  AUC {r['roc_auc']:.3f}  "
              f"Brier {r['brier']:.4f}  P@0.5 {r['precision_at_0_5']:.3f}  R@0.5 {r['recall_at_0_5']:.3f}")
    print("Selected (final):", out["held_out"]["selected_features_final"])
    print("Stability:", out["selection_stability"])
    print("Calibration:", [(round(b["mean_predicted"], 3), round(b["observed"], 3))
                           for b in out["held_out"]["calibration_selected_model"]])
    print("Historical forward:", out["historical_replay"]["forward_selection"])
    print("Historical backward:", out["historical_replay"]["backward_elimination_printed"])
    return out


if __name__ == "__main__":
    main()
