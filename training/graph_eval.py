"""E12: compare rank fusion and history quotas. Source lists stay frozen."""

from graph_sources import NAMES, CACHE, pl, C, np
from recall_eval import load, mix, quota, evaluate

BASE = dict(neighbors=1, geo_cf=1, anchor_cf=0.35)
MIXES = {
    "visits": dict(session_cov=1, sknn=0.6, intent=1, view_msg=0.5),
    "walk": dict(rp3=1, bm25=1, wide=1),
    "all_graph": dict(**BASE, wide=1, bm25=0.6, rp3=0.45, intent=0.55, sknn=0.25, view_msg=0.25),
    "action": dict(neighbors=1, wide=1, intent=0.5, view_msg=0.6, view_fav=0.3),
    "wide_cf": dict(neighbors=1, wide=1, bm25=0.3, geo_cf=0.35),
}


def generate(x):
    h = x["history"]
    fallback = x["rrf"]
    yield "collab_50", x["old"]
    yield "collab_soft3.0", quota(h, mix(x, dict(BASE, history=3.0)), 7)
    for name in NAMES:
        yield name, x[name]
        yield "plus_" + name, quota(h, mix(x, dict(BASE, **{name: 1})) + fallback, 50)
    for name, weights in MIXES.items():
        rank = mix(x, weights)
        for n in [20, 35, 50, 65]:
            yield f"{name}_{n}", quota(h, rank + fallback, n)
        # Сохраняю несколько позиций для повторных просмотров.
        for strength in [1.5, 3.0]:
            order = mix(x, dict(weights, history=strength))
            yield f"{name}_soft{strength}", quota(h, order + fallback, 7)


def main():
    a, y = load()
    for file in ["graph", "best"]:
        x = pl.read_parquet(CACHE / f"{file}.parquet")
        if file == "best":
            x = x.rename({"items": "old"})
        a = a.join(x, on="request_id", validate="1:1")
    assert len(a) == len(y)
    parts = []
    for f in a.iter_slices(150):
        rows = [dict(generate(x)) for x in f.iter_rows(named=True)]
        parts.append(pl.DataFrame(rows, schema={k: pl.List(pl.Int32) for k in rows[0]}))
    pred = pl.concat(parts)
    keys = a["request_id"].to_list()
    report = []
    for name in pred.columns:
        p = dict(zip(keys, pred[name].to_list()))
        m = evaluate(y, p)
        report.append(
            dict(
                method=name,
                **{k: m[k] for k in ["recall10", "recall50", "recall100", "ndcg10", "coverage"]},
            )
        )
    r = pl.DataFrame(report).sort("recall100", descending=True)
    r.write_csv(CACHE / "graph_metrics.csv")
    winner = r["method"][0]
    best = pl.DataFrame({"request_id": keys, "items": pred[winner]})
    best.write_parquet(CACHE / "graph_best.parquet")
    print(r.head(8).rows(), flush=True)
    detail = []
    for q, old, new in zip(keys, a["old"].to_list(), best["items"].to_list()):
        t = set(y[q])
        prev = t.intersection(old)
        cur = t.intersection(new)
        detail.append((q, len(cur - prev), len(prev - cur), (len(cur) - len(prev)) / len(t)))
    pl.DataFrame(
        detail, schema=["request_id", "gain", "loss", "delta"], orient="row"
    ).write_parquet(CACHE / "graph_delta.parquet")


if __name__ == "__main__":
    main()
