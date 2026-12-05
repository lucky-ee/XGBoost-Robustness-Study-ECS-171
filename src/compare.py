
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

from src.config import experiment_seeds
from src.data import prepare_dataset

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

MODEL_SEED = experiment_seeds[0]

METRICS = ["accuracy", "f1", "macro_f1", "precision", "recall",
           "specificity", "mcc", "average_precision", "roc_auc"]


def load_all():
    frames = []

    for path in sorted(RESULTS.glob("*/*/test.csv")):
        model, condition = path.parent.parent.name, path.parent.name

        df = pd.read_csv(path)
        df["model"] = model
        df["corruption_type"] = condition

        if "missing_rate" not in df:
            df["missing_rate"] = 0.0

        frames.append(df)

    if not frames:
        raise FileNotFoundError("No test results found under results/.")

    keep = ["model", "dataset", "corruption_type", "missing_rate",
            "seed", *METRICS]

    runs = pd.concat(frames, ignore_index=True)[keep]

    keys = ["model", "dataset", "corruption_type", "missing_rate", "seed"]

    if runs.duplicated(subset=keys).any():
        raise ValueError("Duplicate experimental runs found in saved results.")

    return runs


STYLES = {
    "xgboost":             dict(label="XGBoost", color="#2a78d6", marker="o", ls="-"),
    "xgboost_imputed":     dict(label="XGBoost (blanks filled in)", color="#2a78d6", marker="o", ls="--"),
    "random_forest":       dict(label="Random forest", color="#eb6834", marker="s", ls="-"),
    "neural_network":      dict(label="Neural network", color="#1baf7a", marker="^", ls="-"),
    "logistic_regression": dict(label="Logistic regression", color="#eda100", marker="D", ls="-"),
}

MODELS = ["xgboost", "random_forest", "neural_network", "logistic_regression"]

DATASETS = [("adult", "Adult"), ("ai4i", "AI4I")]

PANELS = [("mcar", "Random missing values"),
          ("mnar", "Value-dependent missing"),
          ("noise", "Measurement noise"),
          ("label_flip", "Label flips")]

INFERENCE_PANELS = [("mcar_test", "Missing values during inference")]

METRIC_NAMES = {
    "accuracy": "Accuracy",
    "f1": "F1",
    "macro_f1": "Macro F1",
    "precision": "Precision",
    "recall": "Recall\n(sensitivity)",
    "specificity": "Specificity",
    "mcc": "MCC",
    "average_precision": "Average\nprecision",
    "roc_auc": "ROC-AUC",
}

POSITIVE_RATE = {"adult": 2338 / 9769, "ai4i": 68 / 2000}



def test_split(dataset):
    data = prepare_dataset(dataset)
    return data["X_test"], data["y_test"]



def scores_and_threshold(saved, X):
    model = saved["model"]
    threshold = saved["threshold"]
    preprocessor = saved["preprocessor"]

    X_preprocessed = preprocessor.transform(X)
    scores = model.predict_proba(X_preprocessed)[:, 1]

    return scores, float(threshold)



def evaluate():
    roc_curves, pr_curves, matrices = {}, {}, {}

    for ds, _ in DATASETS:
        X_test, y_test = test_split(ds)

        for model in MODELS:
            path = ROOT / "models" / model / f"{ds}_clean.joblib"

            if not path.exists():
                print(f"Skipping {model} on {ds}: {path.relative_to(ROOT)} not found")
                continue

            saved = joblib.load(path)
            score, threshold = scores_and_threshold(saved, X_test)

            pred = (score >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

            roc_curves[(ds, model)] = roc_curve(y_test, score)
            pr_curves[(ds, model)] = precision_recall_curve(y_test, score)

            matrices[(ds, model)] = np.array([[tp, fp], [fn, tn]])

    return roc_curves, pr_curves, matrices



def plot(runs, out=RESULTS / "comparison_ap.png", panels=PANELS):
    stats = runs.groupby(
        ["model", "dataset", "corruption_type", "missing_rate"]
    )["average_precision"].agg(["mean", "std"]).reset_index()

    fig, axes = plt.subplots(len(DATASETS), len(panels),
                             figsize=(max(8, 4.75 * len(panels)), 8.5),
                             sharey="row", squeeze=False)

    for r, (ds, ds_name) in enumerate(DATASETS):
        for c, (kind, title) in enumerate(panels):
            ax = axes[r, c]

            lines = [(m, m, kind) for m in MODELS]

            if kind in ("mcar", "mnar", "mcar_test"):
                imputed_condition = {
                    "mcar": "mcar_imputed",
                    "mnar": "mnar_imputed",
                    "mcar_test": "mcar_imputed_test",
                }[kind]

                lines.insert(1, ("xgboost_imputed", "xgboost", imputed_condition))

            for style_key, model, condition in lines:
                curve = stats[
                    (stats.model == model) &
                    (stats.dataset == ds) &
                    (stats.corruption_type == condition) &
                    (stats.missing_rate > 0)
                ].sort_values("missing_rate")

                baseline_condition = "clean_imputed" if style_key == "xgboost_imputed" else "clean"

                baseline = stats[
                    (stats.model == model) &
                    (stats.dataset == ds) &
                    (stats.corruption_type == baseline_condition) &
                    (stats.missing_rate == 0)
                ]

                if curve.empty:
                    continue

                if baseline.empty:
                    raise ValueError(f"Missing {baseline_condition} baseline for {model} on {ds}")

                curve = pd.concat([baseline, curve], ignore_index=True)

                x = 100 * curve["missing_rate"].to_numpy()
                y = curve["mean"].to_numpy()
                std = curve["std"].to_numpy()

                s = STYLES[style_key]

                ax.plot(x, y, color=s["color"], marker=s["marker"],
                        ls=s["ls"], lw=2, ms=8, label=s["label"],
                        markeredgecolor="white", markeredgewidth=1.5)

                ax.fill_between(x, np.clip(y - std, 0, 1),
                                np.clip(y + std, 0, 1),
                                color=s["color"], alpha=0.12)

            ax.set_title(f"{ds_name}: {title}", fontsize=12, loc="left")
            ax.grid(axis="y", color="#e4e4e0", lw=1)
            ax.set_xticks([0, 10, 20, 30, 40])
            ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%"])
            ax.set_ylim(0, 1.02)
            ax.set_axisbelow(True)

            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)

            if c == 0:
                ax.set_ylabel("Test average precision")

            if r == len(DATASETS) - 1:
                ax.set_xlabel("Corruption rate")

    handles = {}

    for ax in axes.flat:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)

    fig.legend(handles.values(), handles.keys(),
               loc="upper center", ncol=min(5, len(handles)),
               frameon=False, fontsize=11)

    if panels == INFERENCE_PANELS:
        note = "Training, validation and test features contain random missing values."
    else:
        note = "Training and validation data are corrupted; test data remain unchanged."

    fig.text(0.5, 0.005, note + " Curves show mean ± 1 standard deviation across seeds.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out, dpi=300, bbox_inches="tight")

    print(f"Saved {out}")
    return fig



def plot_metrics(runs, corruption_type="clean", missing_rate=0.0,
                 out=RESULTS / "metrics_by_model.png"):
    sel = runs[
        (runs.corruption_type == corruption_type) &
        (runs.missing_rate == missing_rate)
    ]

    if sel.empty:
        raise ValueError(f"No results for {corruption_type} at rate {missing_rate}")

    stats = sel.groupby(["dataset", "model"])[METRICS].agg(["mean", "std"])
    models = [m for m in MODELS if m in sel.model.unique()]

    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(14, 10), sharey=True)

    x = np.arange(len(METRICS))
    width = 0.8 / len(models)

    min_score = min(0.0, (stats[("mcc", "mean")] -
                          stats[("mcc", "std")].fillna(0)).min())

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for i, model in enumerate(models):
            if (ds, model) not in stats.index:
                continue

            row = stats.loc[(ds, model)]

            means = [row[(m, "mean")] for m in METRICS]
            stds = [row[(m, "std")] for m in METRICS]

            pos = x - 0.4 + width * (i + 0.5)
            s = STYLES[model]

            ax.bar(pos, means, width * 0.92, yerr=stds,
                   color=s["color"], label=s["label"],
                   error_kw=dict(ecolor="#555555", lw=1, capsize=2))

            for p, v, sd in zip(pos, means, stds):
                sd = 0 if np.isnan(sd) else sd

                ax.text(p, v + sd + 0.012 if v >= 0 else v - sd - 0.012,
                        f"{v:.2f}", ha="center",
                        va="bottom" if v >= 0 else "top",
                        fontsize=8, color="#333333")

        rate = POSITIVE_RATE[ds]

        for metric, value in [("accuracy", 1 - rate), ("average_precision", rate)]:
            j = METRICS.index(metric)

            ax.hlines(value, j - 0.45, j + 0.45, colors="#333333",
                      linestyles="--", lw=1.4,
                      label="Reference baseline" if metric == "accuracy" else None)

        ax.set_xticks(x)
        ax.set_xticklabels([METRIC_NAMES[m] for m in METRICS])
        ax.set_ylim(min_score - 0.08 if min_score < 0 else 0, 1.12)
        ax.set_title(ds_name, fontsize=13, loc="left")
        ax.set_ylabel("Test score (mean ± 1 SD)")
        ax.grid(axis="y", color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    condition = "clean data" if corruption_type == "clean" else f"{missing_rate:.0%} {corruption_type}"
    test_description = "corrupted test set" if corruption_type.endswith("_test") else "untouched test set"

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, fontsize=11)

    fig.text(0.5, 0.005, f"Models trained on {condition}; evaluated on the {test_description}. "
             "Classification thresholds selected using validation F1.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=2.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")

    print(f"Saved {out}")
    return fig



def plot_roc(runs, curves, out=RESULTS / "roc_curves.png"):
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(8, 10))

    metrics = runs[
        (runs.corruption_type == "clean") &
        (runs.missing_rate == 0) &
        (runs.seed == MODEL_SEED)
    ]

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for model in MODELS:
            if (ds, model) not in curves:
                continue

            fpr, tpr, _ = curves[(ds, model)]

            row = metrics[
                (metrics.dataset == ds) &
                (metrics.model == model)
            ]

            if row.empty:
                continue

            auc = row.iloc[0]["roc_auc"]
            s = STYLES[model]

            ax.plot(fpr, tpr, color=s["color"], lw=2,
                    label=f"{s['label']} (AUC = {auc:.3f})")

        ax.plot([0, 1], [0, 1], ls="--", color="#555555",
                lw=1.2, label="Random guess (AUC = 0.5)")

        ax.set(xlim=(0, 1), ylim=(0, 1.01),
               title=ds_name,
               xlabel="False positive rate (1 - specificity)",
               ylabel="True positive rate (sensitivity)")

        ax.title.set_ha("left")
        ax.title.set_x(0)
        ax.grid(color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right", fontsize=10)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}).",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")

    print(f"Saved {out}")
    return fig



def plot_pr(runs, curves, out=RESULTS / "precision_recall_curves.png"):
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(8, 10))

    metrics = runs[
        (runs.corruption_type == "clean") &
        (runs.missing_rate == 0) &
        (runs.seed == MODEL_SEED)
    ]

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for model in MODELS:
            if (ds, model) not in curves:
                continue

            precision, recall, _ = curves[(ds, model)]

            row = metrics[
                (metrics.dataset == ds) &
                (metrics.model == model)
            ]

            if row.empty:
                continue

            ap = row.iloc[0]["average_precision"]
            s = STYLES[model]

            ax.step(recall, precision, where="post", color=s["color"],
                    lw=2, label=f"{s['label']} (AP = {ap:.3f})")

        rate = POSITIVE_RATE[ds]

        ax.axhline(rate, ls="--", color="#555555", lw=1.2,
                   label=f"Random ranking ({rate:.3f})")

        ax.set(xlim=(0, 1), ylim=(0, 1.01),
               title=ds_name, xlabel="Recall", ylabel="Precision")

        ax.title.set_ha("left")
        ax.title.set_x(0)
        ax.grid(color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower left", fontsize=10)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}).",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")

    print(f"Saved {out}")
    return fig



def plot_confusion(matrices, out=RESULTS / "confusion_matrices.png"):
    present = [m for m in MODELS
               if any((ds, m) in matrices for ds, _ in DATASETS)]

    if not present:
        raise ValueError("No confusion matrices found.")

    fig, axes = plt.subplots(len(DATASETS), len(present),
                             figsize=(3.6 * len(present), 7.2),
                             squeeze=False)

    positive = {"adult": "> $50K", "ai4i": "Failure"}

    for r, (ds, ds_name) in enumerate(DATASETS):
        for c, model in enumerate(present):
            ax = axes[r, c]

            if (ds, model) not in matrices:
                ax.axis("off")
                continue

            m = matrices[(ds, model)]

            totals = m.sum(axis=0, keepdims=True)
            normalized = np.divide(m, totals, out=np.zeros_like(m, dtype=float),
                                   where=totals != 0)

            ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)

            for i in range(2):
                for j in range(2):
                    share = normalized[i, j]

                    ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                            fontsize=12, color="white" if share > 0.6 else "#14213D")

            ticks = [positive[ds], "Other"]

            ax.set_xticks([0, 1], [f"Actual\n{t}" for t in ticks], fontsize=9)
            ax.set_yticks([0, 1], [f"Predicted\n{t}" for t in ticks], fontsize=9)
            ax.set_title(f"{ds_name}: {STYLES[model]['label']}", fontsize=11, loc="left")

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}). "
             "Rows = predicted, columns = actual. TP top left, TN bottom right. "
             "Shading represents the share of each actual class.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=300, bbox_inches="tight")

    print(f"Saved {out}")
    return fig



def main(show=False):
    RESULTS.mkdir(parents=True, exist_ok=True)

    runs = load_all()
    runs.to_csv(RESULTS / "all_test_results.csv", index=False)

    ap = runs.groupby(
        ["dataset", "corruption_type", "missing_rate", "model"]
    )["average_precision"].agg(["mean", "std"]).unstack("model").round(4)

    ap.to_csv(RESULTS / "comparison_ap.csv")

    figures = []

    figures.append(plot_metrics(runs))

    figures.append(plot(runs))

    figures.append(plot(runs, out=RESULTS / "comparison_inference_ap.png",
                        panels=INFERENCE_PANELS))

    roc_curves, pr_curves, matrices = evaluate()

    if roc_curves:
        figures.append(plot_roc(runs, roc_curves))

    if pr_curves:
        figures.append(plot_pr(runs, pr_curves))

    if matrices:
        figures.append(plot_confusion(matrices))

    pd.set_option("display.width", 200)
    print(ap.to_string())

    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)

    return runs


if __name__ == "__main__":
    main(show=True)