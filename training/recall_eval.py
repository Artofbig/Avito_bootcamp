"""Compare cached top-100 lists on T-2 only."""

from recall_sources import SOURCES, ROOT, CACHE, pl, C, np
from collections import defaultdict
from metrics import evaluate


def load():
    a = pl.read_parquet(CACHE / "sources.parquet")
    for key, file in [
        ("history", "E4_history"),
        ("rrf", "E7_rrf"),
        ("E7b", "E7b_priority"),
        ("local", "E5_location"),
        ("personal", "E6_personal"),
    ]:
        a = a.join(
            pl.read_parquet(ROOT / f"{file}.parquet").select("request_id", C("items").alias(key)),
            on="request_id",
            validate="1:1",
        )
    y = pl.read_parquet(ROOT.parent / "labels2.parquet").filter(C("relevant").list.len() > 0)
    assert a.height == len(y) and a["request_id"].n_unique() == a.height
    return a.sort("request_id"), dict(y.iter_rows())


def mix(x, weights, k=15):
    score = defaultdict(float)
    for name, w in weights.items():
        for j, i in enumerate(x[name], 1):
            score[i] += w / (k + j)
    return sorted(score, key=score.get, reverse=True)


def quota(h, other, n):
    seq = list(dict.fromkeys(h[:n] + other + h[n:]))
    return seq[:100]


def experiments(x):
    h = x["history"]
    for n in [15, 30, 50, 100]:
        yield f"old_{n}", quota(h, x["rrf"], n)
    for key in SOURCES:
        yield "h_" + key, quota(h, x[key] + x["rrf"], 35)
    for tag, w in [
        ("activity", dict(pulse=1, contacts=1, personal=0.4)),
        ("collab", dict(neighbors=1, geo_cf=1, anchor_cf=0.35)),
        (
            "mixed",
            dict(geo_cf=1, neighbors=0.5, anchor_cf=0.3, pulse=0.6, contacts=0.65, personal=0.25),
        ),
        ("geo", dict(geo_cf=1, pulse=0.35, contacts=0.6)),
        ("cf", dict(geo_cf=1, neighbors=0.5, anchor_cf=0.3, pulse=0.25, contacts=0.3)),
    ]:
        pool = mix(x, w) + x["rrf"]
        for n in [15, 30, 50, 100]:
            yield f"{tag}_{n}", quota(h, pool, n)
        yield tag + "_weighted", mix(x, dict(w, history=2.5))[:100]


def main():
    a, truth = load()
    metrics = []

    def measure(key, p):
        m = evaluate(truth, p)
        metrics.append(
            dict(
                method=key,
                **{k: m[k] for k in ["recall10", "recall50", "recall100", "ndcg10", "coverage"]},
            )
        )

    for k in ["E7b", "history", *SOURCES]:
        measure(k, dict(a.select("request_id", k).iter_rows()))
    batches = []
    for frame in a.iter_slices(250):
        rows = defaultdict(list)
        for x in frame.iter_rows(named=True):
            for name, lst in experiments(x):
                rows[name].append(lst)
        batches.append(
            pl.DataFrame(
                {
                    "request_id": frame["request_id"],
                    **{k: pl.Series(v, dtype=pl.List(pl.Int32)) for k, v in rows.items()},
                }
            )
        )
    results = pl.concat(batches)
    for k in results.columns[1:]:
        measure(k, dict(results.select("request_id", k).iter_rows()))
    report = pl.DataFrame(metrics).sort("recall100", descending=True)
    report.write_csv(CACHE / "comparison.csv")
    print(report.select("method", "recall100", "ndcg10").head(12).rows())
    best = report["method"][0]
    source = results if best in results.columns else a
    source.select("request_id", C(best).alias("items")).write_parquet(CACHE / "best.parquet")


if __name__ == "__main__":
    main()
