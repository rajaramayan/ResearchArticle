"""Data profiling and experiments. Every number here is computed from the researcher's dataset."""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

SEED = 42
MAX_ROWS = 20_000
CLASSIFIERS = {
    "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=2000),
    "k-nearest neighbours": KNeighborsClassifier(),
    "Support vector machine": SVC(random_state=SEED),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
}
REGRESSORS = {
    "Mean baseline": DummyRegressor(),
    "Ridge regression": Ridge(),
    "k-nearest neighbours": KNeighborsRegressor(),
    "Support vector regression": SVR(),
    "Random forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
    "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
}


@dataclass
class Table:
    title: str
    columns: list[str]
    rows: list[list[Any]]


@dataclass
class Figure:
    title: str
    png: bytes


@dataclass
class Analysis:
    tables: list[Table] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def load_table(name: str, data: bytes) -> pd.DataFrame:
    try:
        if name.lower().endswith(".xlsx"):
            frame = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        else:
            separator = "\t" if name.lower().endswith(".tsv") else ","
            try:
                frame = pd.read_csv(io.BytesIO(data), sep=separator, encoding="utf-8-sig")
            except UnicodeDecodeError:
                frame = pd.read_csv(io.BytesIO(data), sep=separator, encoding="cp1252")
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        raise ValueError(f"The dataset could not be read: {exc}") from exc
    if frame.empty or not len(frame.columns):
        raise ValueError("The dataset has no rows.")
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("The dataset has duplicate column names.")
    return frame


def _clean(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    return value if isinstance(value, (int, str, type(None))) else str(value)


def profile(frame: pd.DataFrame) -> dict[str, Any]:
    columns = []
    for name in frame.columns:
        series = frame[name]
        info: dict[str, Any] = {"name": name, "type": str(series.dtype), "missing": int(series.isna().sum()),
                                "unique": int(series.nunique())}
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and series.notna().any():
            info |= {k: _clean(v) for k, v in {"mean": series.mean(), "std": series.std(), "min": series.min(),
                                               "median": series.median(), "max": series.max()}.items()}
        else:
            info["top_values"] = {str(k)[:60]: int(v) for k, v in series.value_counts().head(5).items()}
        columns.append(info)
    return {"rows": int(len(frame)), "columns": columns, "duplicates": int(frame.duplicated().sum()),
            "missing_cells": int(frame.isna().sum().sum())}


def _png(figure: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.select_dtypes("number").columns if frame[c].notna().any()]


def explore(frame: pd.DataFrame) -> Analysis:
    result = Analysis()
    info = profile(frame)
    result.tables.append(Table("Dataset overview", ["Property", "Value"], [
        ["Rows", info["rows"]], ["Columns", len(info["columns"])], ["Missing cells", info["missing_cells"]],
        ["Duplicate rows", info["duplicates"]]]))
    numeric = [c for c in info["columns"] if "mean" in c]
    if numeric:
        result.tables.append(Table("Descriptive statistics of numerical variables",
                                   ["Variable", "Mean", "SD", "Minimum", "Median", "Maximum", "Missing"],
                                   [[c["name"], c["mean"], c["std"], c["min"], c["median"], c["max"], c["missing"]]
                                    for c in numeric[:25]]))
        if len(numeric) > 25:
            result.notes.append(f"Descriptive statistics show the first 25 of {len(numeric)} numerical variables.")
        names = [c["name"] for c in numeric[:9]]
        rows = int(np.ceil(len(names) / 3))
        figure, axes = plt.subplots(rows, min(3, len(names)), figsize=(3.2 * min(3, len(names)), 2.4 * rows), squeeze=False)
        for axis, name in zip(axes.flat, names):
            axis.hist(frame[name].dropna(), bins=25, color="#2a6f97")
            axis.set_title(name[:30], fontsize=9)
        for axis in list(axes.flat)[len(names):]:
            axis.set_visible(False)
        figure.supylabel("Frequency", fontsize=9)
        figure.tight_layout()
        result.figures.append(Figure("Distribution of numerical variables", _png(figure)))
    names = [c["name"] for c in numeric if c["unique"] > 1][:15]
    if len(names) > 1:
        matrix = frame[names].corr()
        size = max(4.0, 0.55 * len(names) + 1.5)
        figure, axis = plt.subplots(figsize=(size, size * 0.85))
        picture = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_xticks(range(len(names)), [n[:18] for n in names], rotation=60, ha="right", fontsize=8)
        axis.set_yticks(range(len(names)), [n[:18] for n in names], fontsize=8)
        figure.colorbar(picture, label="Pearson correlation", shrink=0.8)
        result.figures.append(Figure("Correlation between numerical variables", _png(figure)))
    return result


def suggested_task(frame: pd.DataFrame, target: str) -> str:
    series = frame[target]
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 15:
        return "regression"
    return "classification"


def run_models(frame: pd.DataFrame, target: str, task: str, exclude: list[str] | None = None,
               models: list[str] | None = None, test_size: float = 0.2) -> Analysis:
    """Compare models with a held-out test set. The best model is chosen by cross-validation only."""
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not in the dataset.")
    if task not in {"classification", "regression"}:
        raise ValueError("Task must be classification or regression.")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("Test size must be between 0.1 and 0.5.")
    result = Analysis()
    before = len(frame)
    frame = frame.dropna(subset=[target]).drop_duplicates()
    if before != len(frame):
        result.notes.append(f"{before - len(frame)} rows were removed because they were duplicates or had no target value.")
    if len(frame) > MAX_ROWS:
        result.notes.append(f"A random sample of {MAX_ROWS} of {len(frame)} rows was used (seed {SEED}).")
        frame = frame.sample(MAX_ROWS, random_state=SEED)
    labels = frame[target]
    if task == "classification":
        labels = labels.astype(str)
        rare = labels.value_counts()[lambda c: c < 5].index
        if len(rare):
            keep = ~labels.isin(rare)
            result.notes.append(f"{len(rare)} classes with fewer than 5 rows were removed ({int((~keep).sum())} rows).")
            frame, labels = frame[keep], labels[keep]
        if labels.nunique() < 2:
            raise ValueError("Classification needs at least two classes with 5 or more rows.")
        if labels.nunique() > 50:
            raise ValueError("The target has more than 50 classes. Choose another target or use regression.")
    elif not pd.api.types.is_numeric_dtype(labels):
        raise ValueError("Regression needs a numerical target.")
    if len(frame) < 30:
        raise ValueError("At least 30 usable rows are needed to train and test models.")

    features = frame.drop(columns=[target, *[c for c in exclude or [] if c in frame.columns and c != target]])
    numeric = numeric_columns(features)
    other = features.columns.difference(numeric, sort=False)
    categorical = [c for c in other if 1 < features[c].nunique() <= 50]
    skipped = [c for c in other if c not in categorical]
    if skipped:
        result.notes.append("Excluded columns (constant or too many distinct values): " + ", ".join(skipped))
    if not numeric and not categorical:
        raise ValueError("No usable feature columns remain.")
    features = features[numeric + categorical].copy()
    for column in categorical:
        features[column] = features[column].astype(object).where(features[column].notna(), None).map(
            lambda v: v if v is None else str(v))
        features[column] = features[column].fillna("(missing)")
    prepare = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)])

    classify = task == "classification"
    x_train, x_test, y_train, y_test = train_test_split(features, labels, test_size=test_size, random_state=SEED,
                                                        stratify=labels if classify else None)
    available = CLASSIFIERS if classify else REGRESSORS
    baseline = next(iter(available))
    chosen = [baseline] + [m for m in available if m != baseline and (not models or m in models)]
    folds = min(5, int(y_train.value_counts().min())) if classify else 5
    splitter = (StratifiedKFold if classify else KFold)(max(folds, 2), shuffle=True, random_state=SEED)
    scoring = "f1_macro" if classify else "r2"
    scores, fitted, rows = {}, {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in chosen:
            pipeline = Pipeline([("prepare", clone(prepare)), ("model", clone(available[name]))])
            scores[name] = cross_val_score(pipeline, x_train, y_train, cv=splitter, scoring=scoring)
            fitted[name] = pipeline.fit(x_train, y_train)
            predicted = pipeline.predict(x_test)
            row = [name, scores[name].mean(), scores[name].std(ddof=1)]
            if classify:
                row += [accuracy_score(y_test, predicted), precision_score(y_test, predicted, average="macro", zero_division=0),
                        recall_score(y_test, predicted, average="macro", zero_division=0),
                        f1_score(y_test, predicted, average="macro", zero_division=0)]
                if labels.nunique() == 2:
                    row.append(_binary_auc(pipeline, x_test, y_test))
            else:
                row += [mean_absolute_error(y_test, predicted), float(np.sqrt(mean_squared_error(y_test, predicted))),
                        r2_score(y_test, predicted)]
            rows.append([_clean(v) for v in row])
    columns = ["Model", "CV macro F1 (mean)", "CV macro F1 (SD)", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"] \
        if classify else ["Model", "CV R² (mean)", "CV R² (SD)", "MAE", "RMSE", "R²"]
    if classify and labels.nunique() == 2:
        columns.append("ROC AUC")
    result.tables.append(Table("Experimental setup", ["Setting", "Value"], [
        ["Task", task], ["Target variable", target], ["Training rows", len(x_train)], ["Test rows", len(x_test)],
        ["Numerical features", len(numeric)], ["Categorical features", len(categorical)],
        ["Cross-validation folds", splitter.get_n_splits()], ["Random seed", SEED]]))
    result.tables.append(Table("Model performance (cross-validation on training data; other metrics on the held-out test set)",
                               columns, rows))
    best = max((n for n in chosen if n != baseline), key=lambda n: scores[n].mean(), default=baseline)
    result.notes.append(f"Best model by cross-validation: {best}.")
    comparison = [[f"{best} vs {name}", *_corrected_t(scores[best], scores[name], test_share=1 / splitter.get_n_splits())]
                  for name in chosen if name != best]
    result.tables.append(Table("Paired comparison of cross-validation scores (corrected resampled t-test, no multiple-comparison adjustment)",
                               ["Comparison", "Mean difference", "t", "p"], comparison))

    positions = np.arange(len(chosen))
    figure, axis = plt.subplots(figsize=(6.5, 0.45 * len(chosen) + 1.3))
    axis.barh(positions, [scores[n].mean() for n in chosen], xerr=[scores[n].std(ddof=1) for n in chosen],
              color="#2a6f97", ecolor="#444444", capsize=3)
    axis.set_yticks(positions, chosen, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel(("Macro F1" if classify else "R²") + ", cross-validation mean ± SD")
    result.figures.append(Figure("Cross-validation performance by model", _png(figure)))

    predicted = fitted[best].predict(x_test)
    if classify and labels.nunique() <= 15:
        names = sorted(labels.unique())
        matrix = confusion_matrix(y_test, predicted, labels=names)
        result.tables.append(Table(f"Confusion matrix of {best} on the test set", ["Actual \\ Predicted", *names],
                                   [[n, *map(int, r)] for n, r in zip(names, matrix)]))
        size = max(3.5, 0.55 * len(names) + 1.5)
        figure, axis = plt.subplots(figsize=(size, size))
        axis.imshow(matrix, cmap="Blues")
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9,
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        axis.set_xticks(range(len(names)), [n[:15] for n in names], rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(names)), [n[:15] for n in names], fontsize=8)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        result.figures.append(Figure(f"Confusion matrix of {best}", _png(figure)))
    elif not classify:
        figure, axis = plt.subplots(figsize=(4.5, 4.2))
        axis.scatter(y_test, predicted, s=14, alpha=0.6, color="#2a6f97")
        ends = [min(y_test.min(), predicted.min()), max(y_test.max(), predicted.max())]
        axis.plot(ends, ends, "--", color="#444444", linewidth=1)
        axis.set_xlabel(f"Observed {target}")
        axis.set_ylabel(f"Predicted {target}")
        result.figures.append(Figure(f"Observed and predicted values for {best}", _png(figure)))
    return result


def _binary_auc(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    if hasattr(pipeline, "decision_function"):
        values = pipeline.decision_function(x_test)
    else:
        values = pipeline.predict_proba(x_test)[:, 1]
    return float(roc_auc_score(y_test == pipeline.classes_[1], values))


def _corrected_t(a: np.ndarray, b: np.ndarray, test_share: float) -> list[Any]:
    """Nadeau and Bengio's correction: cross-validation folds share training data."""
    difference = a - b
    n, variance = len(difference), difference.var(ddof=1)
    if variance == 0:
        return [_clean(difference.mean()), None, None]
    t = difference.mean() / np.sqrt((1 / n + test_share / (1 - test_share)) * variance)
    p = float(2 * stats.t.sf(abs(t), n - 1))
    return [_clean(difference.mean()), _clean(t), "<0.001" if p < 0.001 else _clean(p)]
