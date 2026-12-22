"""Train and evaluate the land-cover classifier.

    python src/train_landcover.py collect --boundaries data/district.shp
    python src/train_landcover.py train

`collect` downloads samples (needs internet); `train` fits on some districts, evaluates on
districts it has never seen, and writes reports/ and models/.
"""
import argparse
import os

import numpy as np

from config import MODEL_PATH, PROJECT_ROOT, REPORTS_DIR, get_shapefile_path

DEFAULT_SAMPLES = os.path.join(PROJECT_ROOT, "data", "landcover_samples.npz")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="download labelled pixel samples")
    c.add_argument("--boundaries", default=get_shapefile_path())
    c.add_argument("--out", default=DEFAULT_SAMPLES)
    c.add_argument("--districts", type=int, default=60)
    c.add_argument("--windows", type=int, default=3, help="windows per district")
    c.add_argument("--pixels", type=int, default=1500, help="pixels per window")
    c.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train", help="fit, evaluate on unseen districts, save model + report")
    t.add_argument("--samples", default=DEFAULT_SAMPLES)
    t.add_argument("--model-out", default=MODEL_PATH)
    t.add_argument("--reports-dir", default=REPORTS_DIR)
    t.add_argument("--trees", type=int, default=150)
    t.add_argument("--seed", type=int, default=42)

    a = p.parse_args(argv)

    if a.cmd == "collect":
        from landcover.collect import collect_training_data

        collect_training_data(
            a.boundaries, a.out, n_districts=a.districts, windows_per_district=a.windows,
            pixels_per_window=a.pixels, seed=a.seed,
        )
        return

    from landcover.model import save_model, train_and_evaluate, write_report

    data = np.load(a.samples, allow_pickle=False)
    model, metrics = train_and_evaluate(
        data["X"], data["y"], data["groups"], seed=a.seed, n_estimators=a.trees
    )
    write_report(metrics, a.reports_dir)
    save_model(model, a.model_out, metrics)
    b = metrics["builtup_vs_rest"]
    print(f"macro F1 {metrics['macro_f1']:.3f} | accuracy {metrics['overall_accuracy']:.3f}")
    print(f"built-up F1  rule {b['threshold_rule']['f1']:.3f}  vs  RF {b['random_forest']['f1']:.3f}")
    print("report ->", a.reports_dir, "| model ->", a.model_out)


if __name__ == "__main__":
    main()
