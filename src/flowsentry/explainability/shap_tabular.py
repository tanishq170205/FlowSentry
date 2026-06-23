from __future__ import annotations

import numpy as np
import pandas as pd

from flowsentry.models.xgb import XGBoostBranch


class TabularExplainer:
    def __init__(self, branch: XGBoostBranch) -> None:
        import shap
        self.branch = branch
        self.explainer = shap.TreeExplainer(branch.model)

    def explain(self, frame: pd.DataFrame, top_k: int = 5) -> list[list[dict[str, float | str]]]:
        transformed = self.branch.preprocessor.transform(self.branch._frame(frame))
        values = self.explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[-1]
        names = self.branch.feature_names()
        results: list[list[dict[str, float | str]]] = []
        for row in np.asarray(values):
            indices = np.argsort(np.abs(row))[::-1][:top_k]
            results.append([{"feature": names[index], "shap_value": float(row[index])} for index in indices])
        return results

