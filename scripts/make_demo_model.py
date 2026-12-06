"""Train a tiny model on synthetic data and export it, so the Kubernetes demo can run in CI.

This is NOT the model of the project: it only has the right shape (the real feature columns and
the real pipeline), so the API can be started and exercised without the Munich data. The real
model comes from `make experiments` and `make export-model`.

Usage: python scripts/make_demo_model.py [--out models]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from airbnb_ops.ml.columns import make_column_plan  # noqa: E402
from airbnb_ops.ml.pipeline import build_pipeline  # noqa: E402
from airbnb_ops.serving.bundle import ModelBundle, write_export  # noqa: E402
from ml_synthetic import make_feature_frame  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()

    frame = make_feature_frame()
    plan = make_column_plan(frame)
    pipeline = build_pipeline(plan, LogisticRegression(max_iter=2000))
    pipeline.fit(frame[list(plan.input_columns)], frame["high_demand_proxy"])

    import sklearn

    bundle = ModelBundle(
        pipeline=pipeline,
        source="export",
        model_uri="demo",
        run_id="demo0000000000000000000000000000",
        run_name="demo_synthetic_logistic",
        params={"threshold": "0.5"},
        tags={
            "dataset_version": "synthetic-demo",
            "leakage_status": "clean",
            "sklearn_version": sklearn.__version__,
            "note": "synthetic demo model, not the project model",
        },
        input_columns=list(plan.input_columns),
        excluded_constant_columns=list(plan.excluded_constant),
    )
    folder = write_export(bundle, args.out)
    print(f"Demo model exported to {folder}")


if __name__ == "__main__":
    main()
