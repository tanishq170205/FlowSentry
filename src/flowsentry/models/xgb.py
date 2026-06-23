from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from flowsentry.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TABULAR_FEATURES


class XGBoostBranch:
    def __init__(self, seed: int = 42, n_estimators: int = 500, leaf_embedding_dim: int = 128) -> None:
        self.seed = seed
        self.leaf_embedding_dim = leaf_embedding_dim
        numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ])
        self.preprocessor = ColumnTransformer([
            ("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)
        ])
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=6, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, objective="binary:logistic", eval_metric="aucpr",
            random_state=seed, n_jobs=-1, tree_method="hist", early_stopping_rounds=30,
        )

    @staticmethod
    def _frame(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for column in TABULAR_FEATURES:
            if column not in result:
                result[column] = "unknown" if column in CATEGORICAL_FEATURES else 0.0
        return result[TABULAR_FEATURES]

    def fit(self, train: pd.DataFrame, y_train: np.ndarray, validation: pd.DataFrame, y_validation: np.ndarray) -> "XGBoostBranch":
        x_train = self.preprocessor.fit_transform(self._frame(train))
        x_validation = self.preprocessor.transform(self._frame(validation))
        positives = max(int(np.sum(y_train == 1)), 1)
        negatives = max(int(np.sum(y_train == 0)), 1)
        self.model.set_params(scale_pos_weight=negatives / positives)
        self.model.fit(x_train, y_train, eval_set=[(x_validation, y_validation)], verbose=False)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.preprocessor.transform(self._frame(frame)))[:, 1]

    def raw_leaf_indices(self, frame: pd.DataFrame) -> np.ndarray:
        leaves = self.model.apply(self.preprocessor.transform(self._frame(frame)))
        return leaves[:, None] if leaves.ndim == 1 else leaves

    def leaf_embeddings(self, frame: pd.DataFrame) -> np.ndarray:
        leaves = self.raw_leaf_indices(frame).astype(np.int64)
        encoded = np.zeros((len(leaves), self.leaf_embedding_dim), dtype=np.float32)
        for tree in range(leaves.shape[1]):
            buckets = (leaves[:, tree] * 1_000_003 + tree * 97) % self.leaf_embedding_dim
            signs = np.where(((leaves[:, tree] + tree) & 1) == 0, 1.0, -1.0)
            encoded[np.arange(len(leaves)), buckets] += signs
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        encoded = encoded / np.maximum(norms, 1.0)
        # Preserve the calibrated tree-margin alongside the hashed leaf path. This
        # lets the fusion MLP retain branch confidence while learning interactions.
        probabilities = self.predict_proba(frame)
        encoded[:, 0] = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1)) / 8.0
        return encoded

    def feature_names(self) -> list[str]:
        return list(self.preprocessor.get_feature_names_out())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostBranch":
        return joblib.load(path)
