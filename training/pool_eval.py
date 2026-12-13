"""Evaluate the candidate budget before the final ranker, up to 200 IDs."""

from collections import defaultdict

from graph_eval import MIXES, CACHE, load, evaluate, pl, np, C
from intent_features import DEST, queries
from recall_sources import ROOT


def data():
    x, y = load()
    for file in ("graph", "graph_best", "temporal"):
        z = pl.read_parquet(CACHE / f"{file}.parquet")
        if file == "graph_best":
            z = z.rename({"items": "base"})
        x = x.join(z, on="request_id", validate="1:1")
    s = pl.read_parquet(DEST / "scores.parquet")
    scores = s.group_by("request_id").agg(C(k).sort_by("i") for k in s.columns[2:] + ["i"])
    x = x.join(scores, on="request_id", how="left", validate="1:1")
    assert len(x) == len(y)
    return x, y


def paired(y, z, ref, trial, metric):
    users = dict(queries(2).select("request_id", "user_id").iter_rows())
    differences = defaultdict(float)
    for q, a, b in z.select("request_id", ref, trial).iter_rows():

        def val(ls):
            return evaluate({q: y[q]}, {q: ls})[metric]

        differences[users[q]] += val(b) - val(a)
    x = np.array(list(differences.values()))
    rng = np.random.default_rng(42)
    boot = np.concatenate(
        [rng.choice(x, size=(50, len(x))).sum(axis=1) / len(y) for _ in range(40)]
    )
    l, r = np.quantile(boot, [0.025, 0.975])
    return dict(
        reference=ref,
        trial=trial,
        metric=metric,
        delta=x.sum() / len(y),
        low=l,
        high=r,
        users=len(x),
    )


def popular(limit=200):
    q = pl.read_parquet(ROOT / "cohort.parquet").select(
        "request_id", "user_id", "anchor_item_id", c="microcat_id", r="region_id"
    )
    p = pl.read_parquet(ROOT / "profiles.parquet").filter(C("contact")).select("u", "i")
    banned = defaultdict(set)
    for u, i in p.iter_rows():
        banned[u].add(i)
    groups = defaultdict(list)
    for rid, u, anchor, c, r in q.iter_rows():
        groups[c, r].append((rid, u, anchor))
    out = {}
    for j in range(32):
        stats = pl.read_parquet(ROOT / f"group{j}.parquet", columns=["i", "c", "r", "decay"])
        for key, g in stats.partition_by(["c", "r"], as_dict=True).items():
            if key not in groups:
                continue
            items = g.sort(["decay", "i"], descending=[True, False])["i"].to_list()
            for rid, u, anchor in groups[key]:
                out[rid] = []
                for i in items:
                    if i != anchor and i not in banned[u]:
                        out[rid].append(i)
                        if len(out[rid]) == limit:
                            break
    return out


def gen(x, pop, ids, signals):
    h = x["history"]
    weights = dict(MIXES["all_graph"], history=3.0)
    scores = defaultdict(float)

    def add(src, w):
        for j, i in enumerate(x[src], 1):
            scores[i] += w / (15 + j)

    for k, w in weights.items():
        add(k, w)

    def fill(a):
        return list(dict.fromkeys(a + pop))[:200]

    old = fill(h[:7] + sorted(scores, key=scores.get, reverse=True))
    yield "old_pool", old
    add("live", 2)
    yield "live_pool", fill(h[:7] + sorted(scores, key=scores.get, reverse=True))
    prob = dict(zip(x["aid"] or [], x["proba"] or []))
    arr = np.fromiter(scores.keys(), dtype=np.int32)
    ix = np.searchsorted(ids, arr)
    assert np.array_equal(ids[ix], arr)
    age, trend, velocity, rate = signals[ix].T
    rrf = np.fromiter(scores.values(), dtype=float)
    p = np.array([prob.get(i, 0) for i in scores])
    prior = (trend * velocity) ** 0.25 * rate**0.20

    def order(w):
        return fill(arr[np.argsort(-w, kind="stable")].tolist())

    for tau in [24, 72, 168]:
        v = rrf * np.exp(-age / tau) * prior
        norm = v / (v.max(initial=0) + 1e-10)
        yield f"raw_{tau}", order(norm)
        for w in [7, 15, 30]:
            yield f"mix_{tau}_{w}", order(norm + w * p)
        if tau == 24:
            proposed = order(norm + 15 * p)
            yield "retain_old100", list(dict.fromkeys(old[:100] + proposed + old))[:200]
            yield "retain_new100", list(dict.fromkeys(proposed[:100] + old + proposed))[:200]
            yield "history_floor", order(norm + 15 * p + 0.02 * (p > 0))


def main():
    pop = popular()
    print("pop", len(pop), flush=True)
    a, y = data()
    z = (
        pl.read_parquet(DEST / "active_scores.parquet")
        .group_by("request_id")
        .agg(aid="i", proba="active_score")
    )
    a = a.join(z, on="request_id", how="left", validate="1:1")
    stats = pl.read_parquet(DEST / "activity2.parquet").sort("i")
    ids = stats["i"].to_numpy()
    signals = stats.select("hours", "burst", "velocity", "rate").to_numpy()
    chunks = []
    for f in a.iter_slices(100):
        rows = [dict(gen(x, pop[x["request_id"]], ids, signals)) for x in f.iter_rows(named=True)]
        chunks.append(pl.DataFrame(rows, schema={k: pl.List(pl.Int32) for k in rows[0]}))
    pred = pl.concat(chunks).with_columns(a["request_id"])
    del a, pop, chunks
    report = []
    for k in pred.columns[:-1]:
        assert pred[k].list.len().max() <= 200
        m = evaluate(y, dict(pred.select("request_id", k).iter_rows()))
        report.append(
            dict(
                method=k,
                recall100=m["recall100"],
                recall200=m["recall300"],
                ndcg10=m["ndcg10"],
                evaluated=m["evaluated"],
            )
        )
    r = pl.DataFrame(report)
    r.write_csv(DEST / "pool_metrics.csv")
    tests = []
    for metric in ("recall100", "recall200", "ndcg10"):
        winner = r.sort(metric, descending=True)["method"][0]
        print(metric, winner, flush=True)
        if winner != "old_pool":
            tests.append(
                paired(
                    y, pred, "old_pool", winner, "recall300" if metric == "recall200" else metric
                )
            )
            tests[-1]["metric"] = metric
    pl.DataFrame(tests).write_csv(DEST / "pool_paired.csv")
    pred.select(
        "request_id",
        "old_pool",
        "mix_24_15",
        *sorted(
            ({"mix_24_7", "mix_72_15", "mix_168_15"} | {t["trial"] for t in tests}) - {"mix_24_15"}
        ),
    ).write_parquet(DEST / "pools.parquet")


if __name__ == "__main__":
    main()
