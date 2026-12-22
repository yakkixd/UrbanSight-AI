"""District-level validation against ESA WorldCover.

    python src/validate.py --stats data/district_stats_v2.csv

Compares each method's built-up share per district with WorldCover's built-up share over the
same usable pixels, using rank (Spearman) and linear (Pearson) correlation plus mean absolute
error. Districts with a low `valid_fraction` are excluded.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from config import PIPELINE_STATS_PATH, REPORTS_DIR

METHODS = {
    "Threshold rule (sprawl_fraction)": "sprawl_fraction",
    "Random Forest (builtup_fraction_ml)": "builtup_fraction_ml",
}
REFERENCE = "wc_builtup_fraction"


def validate_district_stats(df, min_valid=0.6):
    """Agreement of each method with the WorldCover reference. Returns a dict."""
    if REFERENCE not in df.columns:
        raise ValueError(f"stats file has no `{REFERENCE}` column; run the pipeline with --worldcover")
    d = df.copy()
    if "status" in d.columns:
        d = d[d["status"] == "ok"]
    if "valid_fraction" in d.columns:
        d = d[pd.to_numeric(d["valid_fraction"], errors="coerce") >= min_valid]

    out = {"min_valid_fraction": min_valid, "methods": {}}
    for name, col in METHODS.items():
        if col not in d.columns:
            continue
        pair = d[[col, REFERENCE]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 5:
            out["methods"][name] = {"n_districts": int(len(pair)), "note": "too few districts"}
            continue
        sp = stats.spearmanr(pair[col], pair[REFERENCE])
        pe = stats.pearsonr(pair[col], pair[REFERENCE])
        out["methods"][name] = {
            "n_districts": int(len(pair)),
            "spearman": float(sp.statistic),
            "pearson": float(pe.statistic),
            "mean_abs_error": float(np.mean(np.abs(pair[col] - pair[REFERENCE]))),
        }
    return out


def write_validation_report(df, result, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    lines = [
        "# District-level validation vs ESA WorldCover",
        "",
        f"Districts with at least {result['min_valid_fraction']:.0%} usable pixels only.",
        "",
        "| Method | Districts | Spearman | Pearson | Mean abs. error |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, m in result["methods"].items():
        if "spearman" in m:
            lines.append(
                f"| {name} | {m['n_districts']} | {m['spearman']:.3f} | {m['pearson']:.3f} | {m['mean_abs_error']:.3f} |"
            )
        else:
            lines.append(f"| {name} | {m['n_districts']} | - | - | - |")
    with open(os.path.join(out_dir, "district_validation.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    cols = [(n, c) for n, c in METHODS.items() if c in df.columns]
    if cols:
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4.5), squeeze=False)
        for ax, (name, col) in zip(axes[0], cols):
            ax.scatter(df[REFERENCE], df[col], s=12, alpha=0.6)
            top = np.nanmax([df[REFERENCE].max(), df[col].max(), 0.01])
            ax.plot([0, top], [0, top], "k--", lw=1)
            ax.set_xlabel("WorldCover built-up share")
            ax.set_ylabel(name.split(" (")[0] + " share")
            ax.set_title(name)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "district_validation.png"), dpi=150)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stats", default=PIPELINE_STATS_PATH)
    p.add_argument("--min-valid", type=float, default=0.6)
    p.add_argument("--reports-dir", default=REPORTS_DIR)
    a = p.parse_args(argv)
    df = pd.read_csv(a.stats)
    result = validate_district_stats(df, a.min_valid)
    write_validation_report(df, result, a.reports_dir)
    for name, m in result["methods"].items():
        print(name, m)


if __name__ == "__main__":
    main()
