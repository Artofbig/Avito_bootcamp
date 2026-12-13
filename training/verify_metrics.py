"""Recompute the reported metrics with the saved models and T−2 features."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, CatBoostRanker

from metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models/cb_200"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=ROOT / "artifacts/stage_d/features_2.parquet"
    )
    parser.add_argument("--labels", type=Path, default=ROOT / "training/kit/y2.parquet")
    args = parser.parse_args()
    truth = dict(pl.read_parquet(args.labels).iter_rows())
    columns = json.loads((MODELS / "features.json").read_text())
    clf = CatBoostClassifier().load_model(str(MODELS / "logloss.cbm"))
    ranker = CatBoostRanker().load_model(str(MODELS / "yeti.cbm"))
    assert clf.feature_names_ == ranker.feature_names_ == columns
    predictions = {name: {} for name in ("order", "logloss", "yeti", "ensemble")}
    table = pq.ParquetFile(args.features)
    # В stage_d все кандидаты одного запроса попадают в одну группу строк Parquet.
    for index in range(table.num_row_groups):
        frame = pl.from_arrow(table.read_row_group(index)).filter(pl.col("order") < 200)
        features = frame.select(columns).to_numpy()
        scores = frame.select("request_id", "i", "order").with_columns(
            pl.Series("logloss", clf.predict_proba(features, thread_count=2)[:, 1]),
            pl.Series("yeti", ranker.predict(features, thread_count=2)),
        )
        scores = scores.with_columns(
            ensemble=sum(
                1 / (15 + pl.col(name).rank("ordinal", descending=True).over("request_id"))
                for name in ("logloss", "yeti")
            )
        )
        for name, result in predictions.items():
            ordered = scores.sort(
                ["request_id", name, "i"], descending=[False, name != "order", False]
            )
            for request, items in ordered.group_by("request_id").agg("i").iter_rows():
                assert request not in result
                result[request] = items
    reference = pl.read_csv(ROOT / "results/ranking.csv")
    for name, result in predictions.items():
        assert set(result) == set(truth)
        metrics = evaluate(truth, result)
        metrics["pool_recall"] = metrics.pop("recall300")
        expected = reference.filter(pl.col("model") == name).row(0, named=True)
        print(
            name,
            "NDCG@10",
            round(metrics["ndcg10"], 8),
            "Recall@200",
            round(metrics["pool_recall"], 8),
        )
        for key, value in metrics.items():
            if not np.isclose(value, expected[key], rtol=0, atol=1e-10):
                raise ValueError(f"{name} {key}: {value} vs {expected[key]}")


if __name__ == "__main__":
    main()
