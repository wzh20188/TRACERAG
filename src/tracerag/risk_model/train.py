from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class BaselineBundle:
    name: str
    model: object


def build_query_only_model(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def build_score_only_model(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def _maybe_build_xgboost(random_state: int):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    return XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        reg_lambda=1.0,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
    )


def build_tier1_model(use_xgboost: bool, random_state: int, calibration_cv: int):
    base_estimator = None
    if use_xgboost:
        base_estimator = _maybe_build_xgboost(random_state)
    if base_estimator is None:
        base_estimator = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=6,
            max_iter=100,
            random_state=random_state,
        )
    return CalibratedClassifierCV(estimator=base_estimator, method="sigmoid", cv=calibration_cv)


def predict_positive_proba(model, features) -> np.ndarray:
    probabilities = model.predict_proba(features)
    if probabilities.ndim == 1:
        return probabilities
    return probabilities[:, 1]
