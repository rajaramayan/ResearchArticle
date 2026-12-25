"""Concrete compressive strength: ML models, a deep neural network and a blended ensemble.

Every model is tested under two protocols:
  random   ordinary K-fold on rows, as in most published studies
  grouped  all ages of one mixture stay in the same fold, so test mixtures are always new
Tuning and blending weights use only the training part of each outer fold.
Run: python experiment.py     (needs scikit-learn, pandas, scipy, xgboost)
"""
import json, os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ParameterGrid, ShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

HERE = Path(__file__).parent
SEED, FOLDS, REPEATS, INNER = 42, 5, 3, 3
MIX = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg", "fine_agg"]
RAW = [*MIX, "age"]


def load():
    data = pd.read_csv(HERE / "concrete.csv").drop_duplicates().reset_index(drop=True)
    return data[RAW], data["strength"].to_numpy(), data.groupby(MIX).ngroup().to_numpy()


def features(X):
    """The eight inputs, the water-binder ratio and the logarithm of age."""
    return X.assign(water_binder=X.water / (X.cement + X.slag + X.fly_ash), log_age=np.log(X.age)).to_numpy(float)


def scaled(model):
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), model), transformer=StandardScaler())


def ann(**k):
    return scaled(MLPRegressor(activation="relu", solver="adam", learning_rate_init=2e-3, batch_size=64, max_iter=300, tol=0, n_iter_no_change=300, random_state=SEED, **k))


MODELS = {
    "Ridge regression": (lambda alpha: scaled(Ridge(alpha=alpha)), {"alpha": [0.1, 1, 10]}),
    "k-nearest neighbours": (lambda k: scaled(KNeighborsRegressor(k, weights="distance")), {"k": [3, 5, 9]}),
    "Support vector regression": (lambda C, gamma: scaled(SVR(C=C, gamma=gamma, epsilon=0.05)), {"C": [3, 10, 30], "gamma": [0.05, 0.1, 0.2]}),
    "Random forest": (lambda f, leaf: RandomForestRegressor(300, max_features=f, min_samples_leaf=leaf, random_state=SEED), {"f": [0.4, 0.7], "leaf": [1, 3]}),
    "Extra trees": (lambda f, leaf: ExtraTreesRegressor(300, max_features=f, min_samples_leaf=leaf, random_state=SEED), {"f": [0.6, 1.0], "leaf": [1, 3]}),
    "Gradient boosting": (lambda depth, n: GradientBoostingRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8, max_features=0.6, random_state=SEED),
                          {"depth": [3, 5], "n": [400, 800]}),
    "XGBoost": (lambda depth, n: XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2, n_jobs=1, random_state=SEED),
                {"depth": [3, 5], "n": [400, 800]}),
    "Shallow ANN": (lambda alpha: ann(hidden_layer_sizes=(64,), alpha=alpha), {"alpha": [0.01, 1.0]}),
    "Deep ANN": (lambda layers, alpha: ann(hidden_layer_sizes=layers, alpha=alpha), {"layers": [(128, 64, 32), (64, 64, 32, 16)], "alpha": [0.1, 1.0]}),
}
BASE = ["Support vector regression", "Random forest", "Extra trees", "Gradient boosting", "XGBoost", "Deep ANN"]
TREES = ["Random forest", "Extra trees", "Gradient boosting", "XGBoost"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def metrics(y, p):
    return {"R2": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), "RMSE": rmse(y, p), "MAE": float(np.mean(np.abs(y - p))), "MAPE": float(100 * np.mean(np.abs(y - p) / y))}


def weights(P, y):
    w = nnls(P, y)[0]
    return w / w.sum()


def outer_folds(protocol, X, y, g):
    for repeat in range(REPEATS):
        cv = KFold(FOLDS, shuffle=True, random_state=SEED + repeat) if protocol == "random" else GroupKFold(FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (train, test) in enumerate(cv.split(X, y, g)):
            yield repeat, fold, train, test


def run(protocol, repeat, fold, train, test):
    warnings.filterwarnings("ignore")
    X, y, g = load()
    F = features(X)
    grouped = protocol == "grouped"
    Xt, yt, gt = F[train], y[train], g[train]
    inner = list((GroupKFold(INNER, shuffle=True, random_state=SEED) if grouped else KFold(INNER, shuffle=True, random_state=SEED)).split(Xt, yt, gt))
    predictions, chosen, fitted, oof = {}, {}, {}, {}
    for name, (make, grid) in MODELS.items():
        best = None
        for params in ParameterGrid(grid):
            out = np.empty(len(yt))
            for a, b in inner:
                out[b] = make(**params).fit(Xt[a], yt[a]).predict(Xt[b])
            if best is None or rmse(yt, out) < best[0]:
                best = (rmse(yt, out), params, out)
        chosen[name], oof[name] = best[1], best[2]
        fitted[name] = make(**best[1]).fit(Xt, yt)
        predictions[name] = fitted[name].predict(F[test])
    # Blending: base models learn from 80% of the training data, the weights from the other 20%.
    splitter = GroupShuffleSplit(1, test_size=0.2, random_state=SEED) if grouped else ShuffleSplit(1, test_size=0.2, random_state=SEED)
    a, b = next(splitter.split(Xt, yt, gt))
    hold = {n: MODELS[n][0](**chosen[n]).fit(Xt[a], yt[a]).predict(Xt[b]) for n in BASE}
    used = {}
    for label, members, source, target in (
            ("Hybrid blending", BASE, hold, yt[b]), ("Blending without deep ANN", [n for n in BASE if n != "Deep ANN"], hold, yt[b]), ("Blending, trees only", TREES, hold, yt[b]),
            ("Stacking (out-of-fold weights)", BASE, oof, yt)):
        used[label] = weights(np.column_stack([source[n] for n in members]), target)
        predictions[label] = np.column_stack([predictions[n] for n in members]) @ used[label]
    predictions["Simple average"] = np.mean([predictions[n] for n in BASE], axis=0)
    importance = {}
    if grouped:
        rng, base = np.random.default_rng(SEED), rmse(y[test], predictions["Hybrid blending"])
        for column in RAW:
            rises = []
            for _ in range(5):
                shuffled = X.iloc[test].copy()
                shuffled[column] = rng.permutation(shuffled[column].to_numpy())
                S = features(shuffled)
                rises.append(rmse(y[test], np.column_stack([fitted[n].predict(S) for n in BASE]) @ used["Hybrid blending"]) - base)
            importance[column] = float(np.mean(rises))
    seen = np.isin(g[test], g[train])
    return {"protocol": protocol, "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test), "test": test.tolist(), "seen": seen.tolist(),
            "metrics": {n: metrics(y[test], p) for n, p in predictions.items()}, "params": chosen, "weights": dict(zip(BASE, used["Hybrid blending"].tolist())),
            "predictions": {n: p.tolist() for n, p in predictions.items()}, "importance": importance}


if __name__ == "__main__":
    X, y, g = load()
    tasks = [(p, *t) for p in ("random", "grouped") for t in outer_folds(p, X, y, g)]
    if "--quick" in sys.argv:
        tasks = tasks[-1:]
    start, results = time.time(), []
    with ProcessPoolExecutor(3) as pool:
        for job in as_completed([pool.submit(run, *t) for t in tasks]):
            results.append(job.result())
            r = results[-1]
            print(f"{time.time() - start:6.0f}s {len(results)}/{len(tasks)} {r['protocol']:8} RMSE", {n: round(v["RMSE"], 2) for n, v in r["metrics"].items()}, flush=True)
    results.sort(key=lambda r: (r["protocol"], r["repeat"], r["fold"]))
    (HERE / "results" / ("quick.json" if "--quick" in sys.argv else "folds.json")).write_text(json.dumps(results, default=str))
