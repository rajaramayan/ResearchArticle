"""Turns results/folds.json into tables.json and figures. Nothing is typed in by hand."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from experiment import BASE, HERE, MODELS, RAW, load, metrics, rmse

OUT = HERE / "results"
R = json.loads((OUT / "folds.json").read_text())
X, y, g = load()
ORDER = [*MODELS, "Simple average", "Blending, trees only", "Blending without deep ANN", "Hybrid blending", "Stacking (out-of-fold weights)"]
LABEL = dict(zip(RAW, ["Cement", "Slag", "Fly ash", "Water", "Superplasticizer", "Coarse aggregate", "Fine aggregate", "Age"]))
runs = {p: [r for r in R if r["protocol"] == p] for p in ("random", "grouped")}
assert all(len(v) == 15 for v in runs.values())
col = lambda p, n, k: np.array([r["metrics"][n][k] for r in runs[p]])  # noqa: E731
pm = lambda a, d=2: f"{a.mean():.{d}f} ± {a.std(ddof=1):.{d}f}"  # noqa: E731


def corrected_t(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test on paired fold errors."""
    d = a - b
    t = d.mean() / np.sqrt((1 / len(d) + n_test / n_train) * d.var(ddof=1))
    return d.mean(), t, 2 * stats.t.sf(abs(t), len(d) - 1)


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0
    for i, k in enumerate(order):
        top = max(top, min(1, (len(p) - i) * p[k])); out[k] = top
    return out


T = {}
data = X.assign(strength=y)
T["data"] = {"title": "Descriptive statistics of the 1,005 unique records", "columns": ["Variable", "Unit", "Mean", "SD", "Minimum", "Median", "Maximum"],
             "rows": [[LABEL.get(c, "Compressive strength"), "days" if c == "age" else "MPa" if c == "strength" else "kg/m³",
                       *(f"{v:.2f}" for v in (data[c].mean(), data[c].std(), data[c].min(), data[c].median(), data[c].max()))] for c in data]}
for p, name in (("random", "record-wise"), ("grouped", "mixture-grouped")):
    T[p] = {"title": f"Test performance with {name} cross-validation (mean ± SD of 15 folds)", "columns": ["Model", "R²", "RMSE (MPa)", "MAE (MPa)", "MAPE (%)"],
            "rows": [[n, pm(col(p, n, "R2"), 3), pm(col(p, n, "RMSE")), pm(col(p, n, "MAE")), pm(col(p, n, "MAPE"), 1)] for n in ORDER]}
T["gap"] = {"title": "RMSE under the two protocols and the increase for new mixtures", "columns": ["Model", "Record-wise (MPa)", "Mixture-grouped (MPa)", "Increase (MPa)", "Increase (%)"],
            "rows": [[n, f"{(a := col('random', n, 'RMSE').mean()):.2f}", f"{(b := col('grouped', n, 'RMSE').mean()):.2f}", f"{b - a:.2f}", f"{100 * (b / a - 1):.1f}"] for n in ORDER]}
tests = {}
for p in runs:
    size = np.mean([r["n_train"] for r in runs[p]]), np.mean([r["n_test"] for r in runs[p]])
    others = [n for n in ORDER if n != "Hybrid blending"]
    res = [corrected_t(col(p, n, "RMSE"), col(p, "Hybrid blending", "RMSE"), *size) for n in others]
    adj = holm(np.array([r[2] for r in res]))
    tests[p] = {n: (*r, q) for n, r, q in zip(others, res, adj)}
f = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"  # noqa: E731
T["tests"] = {"title": "RMSE of each model minus RMSE of hybrid blending (corrected resampled t-test, Holm-adjusted p)",
              "columns": ["Model", "Record-wise difference (MPa)", "p", "Mixture-grouped difference (MPa)", "p (grouped)"],
              "rows": [[n, f"{tests['random'][n][0]:.2f}", f(tests["random"][n][3]), f"{tests['grouped'][n][0]:.2f}", f(tests["grouped"][n][3])] for n in tests["random"]]}
W = {p: np.array([[r["weights"][n] for n in BASE] for r in runs[p]]) for p in runs}
T["weights"] = {"title": "Blending weights (mean ± SD of 15 folds)", "columns": ["Base model", "Record-wise", "Mixture-grouped", "Folds with a non-zero weight (grouped)"],
                "rows": [[n, pm(W["random"][:, i]), pm(W["grouped"][:, i]), f"{int((W['grouped'][:, i] > 1e-6).sum())} of 15"] for i, n in enumerate(BASE)]}
# Inside record-wise folds: rows whose mixture was also in the training data against rows whose mixture was new.
split = {}
for n in ("Extra trees", "XGBoost", "Deep ANN", "Hybrid blending"):
    parts = {True: [], False: []}
    for r in runs["random"]:
        e, s = y[r["test"]] - np.array(r["predictions"][n]), np.array(r["seen"])
        for k in parts:
            parts[k].append(np.sqrt(np.mean(e[s == k] ** 2)))
    split[n] = {k: np.array(v) for k, v in parts.items()}
share = np.array([np.mean(r["seen"]) for r in runs["random"]])
T["seen"] = {"title": "RMSE inside the record-wise test folds, by whether the mixture also occurred in the training data", "columns": ["Model", "Mixture seen in training (MPa)", "Mixture new (MPa)"],
             "rows": [[n, pm(v[True]), pm(v[False])] for n, v in split.items()]}
bins = [(0, 20), (20, 40), (40, 60), (60, 100)]
band_rows = []
for lo, hi in bins:
    mae, bias, n = [], [], 0
    for r in runs["grouped"]:
        t = y[r["test"]]; e = np.array(r["predictions"]["Hybrid blending"]) - t; k = (t >= lo) & (t < hi)
        mae += list(np.abs(e[k])); bias += list(e[k])
    band_rows.append([f"{lo}–{hi}" if hi < 100 else "60 and above", str(int(((y >= lo) & (y < hi)).sum())), f"{np.mean(mae):.2f}", f"{np.mean(bias):+.2f}"])
T["bands"] = {"title": "Errors of hybrid blending for new mixtures, by measured strength", "columns": ["Strength (MPa)", "Records", "MAE (MPa)", "Mean error, predicted − measured (MPa)"], "rows": band_rows}
params = {n: pd.Series([json.dumps(r["params"][n]) for r in runs["grouped"]]).value_counts().to_dict() for n in MODELS}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
BLUE, ORANGE = "#1f6f8b", "#d9822b"
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.4, 4.6)); pos = np.arange(len(ORDER))[::-1]
for p, c, dy, lab in (("random", ORANGE, .18, "Record-wise"), ("grouped", BLUE, -.18, "Mixture-grouped")):
    ax.barh(pos + dy, [col(p, n, "RMSE").mean() for n in ORDER], .34, xerr=[col(p, n, "RMSE").std(ddof=1) for n in ORDER], color=c, label=lab, error_kw={"lw": .8})
ax.set_yticks(pos, ORDER); ax.set_xlabel("RMSE (MPa), mean ± SD of 15 folds"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, 1.1), ncol=2); save(fig, "rmse")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), sharex=True, sharey=True)
for ax, p, title in zip(axes, runs, ("Record-wise", "Mixture-grouped")):
    first = [r for r in runs[p] if r["repeat"] == 0]
    m = np.concatenate([y[r["test"]] for r in first]); q = np.concatenate([r["predictions"]["Hybrid blending"] for r in first])
    ax.scatter(m, q, s=7, alpha=.45, color=BLUE if p == "grouped" else ORANGE, lw=0); ax.plot([0, 85], [0, 85], color="#444", lw=.8); ax.set_title(f"{title} (R² = {metrics(m, q)['R2']:.3f})", fontsize=9); ax.set_xlabel("Measured strength (MPa)")
axes[0].set_ylabel("Predicted strength (MPa)"); save(fig, "scatter")
imp = pd.DataFrame([r["importance"] for r in runs["grouped"]]); order = imp.mean().sort_values().index
fig, ax = plt.subplots(figsize=(6, 2.9)); ax.barh([LABEL[c] for c in order], imp[order].mean(), xerr=imp[order].std(), color=BLUE, error_kw={"lw": .8}); ax.set_xlabel("Increase in RMSE after shuffling the input (MPa)"); save(fig, "importance")

facts = {"mixtures": int(g.max() + 1), "rows": len(y), "seen_share_%": pm(100 * share, 1), "importance": {LABEL[c]: pm(imp[c]) for c in order[::-1]}, "params_grouped": params,
         "best_random": min(MODELS, key=lambda n: col("random", n, "RMSE").mean()), "best_grouped": min(MODELS, key=lambda n: col("grouped", n, "RMSE").mean()),
         "wins_grouped": {n: int(sum(col("grouped", "Hybrid blending", "RMSE") < col("grouped", n, "RMSE"))) for n in ORDER if n != "Hybrid blending"},
         "tests": {p: {n: [round(float(v), 4) for v in t] for n, t in d.items()} for p, d in tests.items()}}
(OUT / "tables.json").write_text(json.dumps({"tables": T, "facts": facts}, ensure_ascii=False, indent=1), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
for t in T.values():
    print("\n" + t["title"]); print(" | ".join(t["columns"])); [print(" | ".join(r)) for r in t["rows"]]
print(json.dumps(facts, ensure_ascii=False, indent=1))
