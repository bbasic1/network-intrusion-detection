"""Model definitions: preprocessing + classifier for each model family.

Every model is a scikit-learn ``Pipeline(prep -> clf)`` so it can be saved with
joblib and explained later (SHAP) or used in the dashboard on raw feature tables.

Preprocessing differs by family:
- ``logreg`` / ``mlp``: numeric -> median impute -> arcsinh (signed log, tames the
  heavy-tailed byte/packet/rate features) -> standardise; categorical -> one-hot.
- ``rf`` / ``xgb``: numeric -> median impute; categorical -> ordinal codes.
  Trees do not need scaling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

SEED = 42

MODEL_NAMES = ["logreg", "rf", "xgb", "mlp"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "mlp": "MLP",
}


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) of a feature table."""
    cat_cols = [
        c
        for c in X.columns
        if isinstance(X[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(X[c])
        or pd.api.types.is_string_dtype(X[c])
        or pd.api.types.is_bool_dtype(X[c])
    ]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def _to_float32():
    # np.asarray with a dtype kwarg keeps the pipeline picklable without custom functions
    return FunctionTransformer(
        np.asarray, kw_args={"dtype": np.float32}, feature_names_out="one-to-one"
    )


def build_preprocessor(model_name: str, X: pd.DataFrame) -> Pipeline:
    num_cols, cat_cols = split_columns(X)

    if model_name in {"logreg", "mlp"}:
        num_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("arcsinh", FunctionTransformer(np.arcsinh, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
        cat_pipe = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.001,
            sparse_output=False,
            dtype=np.float32,
        )
    else:
        num_pipe = SimpleImputer(strategy="median")
        cat_pipe = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
            dtype=np.float32,
        )

    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    ct = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
    return Pipeline([("columns", ct), ("float32", _to_float32())])


def build_classifier(model_name: str, n_classes: int, n_jobs: int):
    """Default hyperparameters, chosen to train in minutes on a laptop sample."""
    binary = n_classes == 2

    if model_name == "logreg":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=SEED,
        )

    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=n_jobs,
            random_state=SEED,
        )

    if model_name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            objective="binary:logistic" if binary else "multi:softprob",
            eval_metric="logloss" if binary else "mlogloss",
            early_stopping_rounds=30,
            n_jobs=n_jobs,
            random_state=SEED,
        )

    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=8,
            random_state=SEED,
        )

    raise ValueError(f"Unknown model '{model_name}'. Expected one of {MODEL_NAMES}")


def balanced_sample_weight(y_enc: np.ndarray) -> np.ndarray:
    """Weights so that every class contributes equally to the loss (like class_weight='balanced')."""
    counts = np.bincount(y_enc)
    w = len(y_enc) / (len(counts) * np.maximum(counts, 1))
    return w[y_enc].astype(np.float32)


def fit_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_classes: int,
    n_jobs: int,
    class_weight: str = "balanced",
) -> Pipeline:
    """Fit preprocessing on train only, then the classifier. Returns a fitted Pipeline.

    y_train / y_val must already be integer-encoded (0..n_classes-1).
    XGBoost uses the validation set for early stopping; the others ignore it.
    """
    prep = build_preprocessor(model_name, X_train)
    Xtr = prep.fit_transform(X_train)
    clf = build_classifier(model_name, n_classes, n_jobs)

    sw = balanced_sample_weight(y_train) if class_weight == "balanced" else None

    if model_name == "xgb":
        Xva = prep.transform(X_val)
        sw_val = balanced_sample_weight(y_val) if sw is not None else None
        clf.fit(
            Xtr,
            y_train,
            sample_weight=sw,
            eval_set=[(Xva, y_val)],
            sample_weight_eval_set=[sw_val] if sw_val is not None else None,
            verbose=False,
        )
    else:
        clf.fit(Xtr, y_train, sample_weight=sw)

    return Pipeline([("prep", prep), ("clf", clf)])
