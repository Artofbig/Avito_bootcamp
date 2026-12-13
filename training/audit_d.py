"""Independent streaming checks for saved ranker data."""

from d_index import P, queries, pl, C, np, OUT
from metrics import evaluate
import pyarrow.parquet as pq
import json


def validate(day):
    path = P / f"features_{day}.parquet"
    f = pq.ParquetFile(path)
    cols = [c for c in f.schema_arrow.names if c not in ("request_id", "target", "i")]
    pred = {}
    truth = dict(pl.read_parquet(f"training/kit/y{day}.parquet").iter_rows())
    anchors = dict(queries(day).select("request_id", "anchor_item_id").iter_rows())
    assert set(anchors) == set(truth)
    lo = np.full(len(cols), np.inf)
    hi = -lo
    npos = 0
    for b in f.iter_batches(15000):
        a = pl.from_arrow(b)
        arr = a.select(cols).to_numpy()
        assert arr.dtype == np.float32 and np.isfinite(arr).all()
        lo = np.minimum(lo, arr.min(0))
        hi = np.maximum(hi, arr.max(0))
        assert (a["views24"] <= a["views168"]).all()
        assert (a["msg24"] <= a["msg7"]).all()
        assert (a["first_hours"] >= a["last_hours"]).all()
        assert a["repeat_prob"].is_between(0, 1).all()
        for r, i, o, v in a.select("request_id", "i", "order", "target").iter_rows():
            p = pred.setdefault(r, [])
            assert len(p) == o and v == int(i in truth[r]) and anchors[r] != i
            p.append(i)
            npos += v
    assert set(pred) == set(anchors)
    assert all(10 <= len(v) <= 300 and len(v) == len(set(v)) for v in pred.values())
    if day == 2:
        # Проверяю именно тот вариант, на котором обучены сохранённые модели.
        from d_features import SELECT

        win = SELECT
        assert pred == dict(
            pl.read_parquet(OUT / "bc/pools.parquet", columns=["request_id", win]).iter_rows()
        )
    report = dict(
        day=day,
        features=len(cols),
        queries=len(pred),
        rows=f.metadata.num_rows,
        positives=npos,
        groups_with_hit=sum(bool(set(truth[r]).intersection(v)) for r, v in pred.items()),
        constant=[k for k, x, y in zip(cols, lo, hi) if x == y],
    )
    for limit in [100, 200, 300]:
        report[f"recall{limit}"] = evaluate(truth, {r: v[:limit] for r, v in pred.items()})[
            "recall300"
        ]
    print(report, flush=True)
    return cols, report


if __name__ == "__main__":
    results = [validate(d) for d in [4, 3, 2]]
    assert results[0][0] == results[1][0] == results[2][0]
    (P / "schema.json").write_text(json.dumps(results[0][0], indent=2))
    (P / "audit.json").write_text(json.dumps([r for c, r in results], indent=2))
