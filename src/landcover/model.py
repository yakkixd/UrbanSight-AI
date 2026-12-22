import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from landcover.features import BAND_NAMES, FEATURE_NAMES, build_features
from landcover.labels import BUILT_UP, CLASS_NAMES, IGNORE
from indices import sprawl_mask

NDVI_COL = FEATURE_NAMES.index("ndvi")
NDBI_COL = FEATURE_NAMES.index("ndbi")


def make_model(n_estimators=150, seed=42):
    # depth/leaf limits keep the saved model small enough to commit (GitHub's limit is 100 MB)
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def rule_predict_builtup(X):
    """The project's original heuristic: NDBI > 0.05 and NDVI < 0.3."""
    return sprawl_mask(X[:, NDVI_COL], X[:, NDBI_COL])


def _binary_scores(y_true_builtup, y_pred_builtup):
    p, r, f, _ = precision_recall_fscore_support(
        y_true_builtup, y_pred_builtup, average="binary", zero_division=0
    )
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def split_by_district(groups, test_size=0.25, seed=42):
    """Train/test indices where no district appears on both sides."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    dummy = np.zeros(len(groups))
    train_idx, test_idx = next(splitter.split(dummy, groups=groups))
    return train_idx, test_idx


def evaluate(model, X_test, y_test):
    n_classes = len(CLASS_NAMES)
    labels = list(range(n_classes))
    pred = model.predict(X_test)
    p, r, f, s = precision_recall_fscore_support(
        y_test, pred, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }
    present = [i for i in labels if s[i] > 0]
    macro_f1 = float(np.mean([f[i] for i in present])) if present else 0.0

    truth_b = y_test == BUILT_UP
    return {
        "overall_accuracy": float((pred == y_test).mean()),
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "builtup_vs_rest": {
            "random_forest": _binary_scores(truth_b, pred == BUILT_UP),
            "threshold_rule": _binary_scores(truth_b, rule_predict_builtup(X_test)),
        },
    }


def cross_validate_by_district(X, y, groups, folds=5, seed=42, n_estimators=100):
    """Macro-F1 per fold with whole districts held out each time."""
    n_groups = len(np.unique(groups))
    folds = min(folds, n_groups)
    if folds < 2:
        return {"folds": 0, "macro_f1_mean": None, "macro_f1_std": None}
    scores = []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = make_model(n_estimators=n_estimators, seed=seed).fit(X[tr], y[tr])
        scores.append(evaluate(m, X[te], y[te])["macro_f1"])
    return {
        "folds": folds,
        "macro_f1_mean": float(np.mean(scores)),
        "macro_f1_std": float(np.std(scores)),
    }


def train_and_evaluate(X, y, groups, test_size=0.25, seed=42, n_estimators=150, cv_folds=5):
    """Fit on some districts, report on districts the model has never seen."""
    keep = y != IGNORE
    X, y, groups = X[keep], y[keep], np.asarray(groups)[keep]
    if len(np.unique(groups)) < 4:
        raise ValueError("need samples from at least 4 districts for a district-level split")

    train_idx, test_idx = split_by_district(groups, test_size=test_size, seed=seed)
    model = make_model(n_estimators=n_estimators, seed=seed).fit(X[train_idx], y[train_idx])

    metrics = evaluate(model, X[test_idx], y[test_idx])
    metrics["cross_validation"] = cross_validate_by_district(
        X[train_idx], y[train_idx], groups[train_idx], folds=cv_folds, seed=seed
    )
    metrics["data"] = {
        "n_train_pixels": int(len(train_idx)),
        "n_test_pixels": int(len(test_idx)),
        "n_train_districts": int(len(np.unique(groups[train_idx]))),
        "n_test_districts": int(len(np.unique(groups[test_idx]))),
        "test_class_share": {
            name: float((y[test_idx] == i).mean()) for i, name in enumerate(CLASS_NAMES)
        },
    }
    metrics["feature_importance"] = {
        name: float(v) for name, v in zip(FEATURE_NAMES, model.feature_importances_)
    }
    return model, metrics


def save_model(model, path, metrics=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    summary = None
    if metrics:
        summary = {
            "macro_f1": metrics["macro_f1"],
            "overall_accuracy": metrics["overall_accuracy"],
            "builtup_vs_rest": metrics["builtup_vs_rest"],
        }
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "bands": BAND_NAMES,
            "class_names": CLASS_NAMES,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics_summary": summary,
        },
        path,
        compress=3,
    )


def load_model(path):
    return joblib.load(path) if path and os.path.exists(path) else None


def predict_classes(bundle, reflectance, valid_mask, chunk=500_000):
    """Class map (h, w) of int8 with -1 where the pixel is invalid."""
    feats = build_features(reflectance)
    h, w, f = feats.shape
    flat = feats.reshape(-1, f)
    ok = np.asarray(valid_mask, dtype=bool).reshape(-1) & np.isfinite(flat).all(axis=1)
    out = np.full(flat.shape[0], -1, dtype=np.int8)
    idx = np.nonzero(ok)[0]
    for start in range(0, idx.size, chunk):
        sel = idx[start : start + chunk]
        out[sel] = bundle["model"].predict(flat[sel]).astype(np.int8)
    return out.reshape(h, w)


def class_fractions(class_map):
    """Share of each class among valid pixels."""
    valid = class_map >= 0
    n = int(valid.sum())
    if n == 0:
        return {name: None for name in CLASS_NAMES}
    return {name: float((class_map == i).sum() / n) for i, name in enumerate(CLASS_NAMES)}


def write_report(metrics, out_dir):
    """metrics.json, metrics.md and confusion_matrix.png in `out_dir`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    d = metrics["data"]
    cv = metrics["cross_validation"]
    b = metrics["builtup_vs_rest"]
    lines = [
        "# Land-cover classifier results",
        "",
        "Labels: ESA WorldCover (model-derived, so scores show agreement with WorldCover, not field truth).",
        "Evaluation: whole districts held out; pixels sampled uniformly so class shares are realistic.",
        "",
        f"- Train: {d['n_train_pixels']:,} pixels from {d['n_train_districts']} districts",
        f"- Test: {d['n_test_pixels']:,} pixels from {d['n_test_districts']} unseen districts",
        f"- Overall accuracy: {metrics['overall_accuracy']:.3f}",
        f"- Macro F1: {metrics['macro_f1']:.3f}",
    ]
    if cv["macro_f1_mean"] is not None:
        lines.append(
            f"- District-grouped {cv['folds']}-fold CV macro F1: "
            f"{cv['macro_f1_mean']:.3f} +/- {cv['macro_f1_std']:.3f}"
        )
    lines += [
        "",
        "## Built-up vs everything else (test districts)",
        "",
        "| Method | Precision | Recall | F1 |",
        "| --- | --- | --- | --- |",
    ]
    for label, key in (("Threshold rule (NDBI>0.05 & NDVI<0.3)", "threshold_rule"), ("Random Forest", "random_forest")):
        s = b[key]
        lines.append(f"| {label} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
    lines += ["", "## Per class", "", "| Class | Precision | Recall | F1 | Support |", "| --- | --- | --- | --- | --- |"]
    for name, s in metrics["per_class"].items():
        lines.append(f"| {name} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['support']:,} |")
    with open(os.path.join(out_dir, "metrics.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    cm = np.array(metrics["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("WorldCover label")
    ax.set_title("Row-normalised confusion matrix (test districts)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
