"""Stage C. Frozen T-2 predictions, user-separated tuning and comparison."""

from stage_b import NAMES
from pool_eval import popular, ROOT, DEST, CACHE, pl, C, np
from pathlib import Path
from collections import defaultdict

OUT = Path("artifacts/bc")
OUT.mkdir(exist_ok=True)
REF = "mix_24_7"


def extend(a, b):
    return list(dict.fromkeys(a + b))[:300]


def variants(x, pop, only=None):
    base = x[REF]
    keep = x["mix_72_15"]
    for name in ["old_pool", REF, "mix_72_15", "mix_168_15"]:
        yield name, extend(x[name], pop)
    for name in NAMES + ["rp3", "live", "intent", "view_msg", "view_fav", "adjacent", "wide"]:
        yield "only_" + name, x[name]
    sources = NAMES + ["live", "view_msg", "view_fav", "adjacent"]
    sets = {k: [(k, 1.0)] for k in sources}
    sets.update(
        graph=[("wrp", 0.3), ("restart", 0.3), ("fresh_knn", 0.4)],
        recent=[("last_day", 0.4), ("fresh_knn", 0.4), ("contact_knn", 0.2)],
        local=[("local_knn", 0.5), ("last_day", 0.25), ("contact_knn", 0.25)],
    )
    # Первые десять позиций общие, поэтому варианты сравниваю по Recall, а не по NDCG@10.
    for offset in [30, 100]:
        prior = {i: 1 / (offset + j) for j, i in enumerate(base, 1)}
        for family, parts in sets.items():
            if only and not any(k.startswith(f"{family}_{offset}_") for k in only):
                continue
            if offset == 100 and family in sources:
                continue
            add = defaultdict(float)
            for k, scale in parts:
                for j, i in enumerate(x[k], 1):
                    add[i] += scale / (offset + j)
            for weight in [0.3, 1.0] if family in sources else [0.3, 1.0, 2.0]:
                score = prior.copy()
                for i, w in add.items():
                    score[i] = score.get(i, 0) + w * weight
                order = sorted(score, key=score.get, reverse=True)
                yield f"{family}_{offset}_{weight}", extend(keep[:10] + order, pop)
    yield "keep100", extend(keep[:100] + base, pop)
    yield "tail_walk", extend(keep[:100] + base, x["walk"] + pop)


disc = 1 / np.log2(np.arange(2, 12))


def metrics(items, y):
    ranks = [j for j, i in enumerate(items) if i in y]
    return [sum(j < k for j in ranks) / len(y) for k in (100, 200, 300)] + [
        sum(disc[j] for j in ranks if j < 10) / disc[: len(y)].sum()
    ]


def joined():
    a = pl.read_parquet(DEST / "pools.parquet")
    for f, cols in [
        ("graph", ["rp3", "intent", "view_msg", "view_fav", "wide"]),
        ("temporal", ["live", "adjacent"]),
        ("stage_b", NAMES),
    ]:
        a = a.join(
            pl.read_parquet(CACHE / (f + ".parquet"), columns=["request_id", *cols]),
            on="request_id",
            validate="1:1",
        )
    q = pl.read_parquet(ROOT / "cohort.parquet")
    a = a.join(q.select("request_id", "user_id"), on="request_id", validate="1:1").sort(
        "request_id"
    )
    y = {k: set(v) for k, v in pl.read_parquet(ROOT.parent / "labels2.parquet").iter_rows() if v}
    assert len(a) == len(q) == len(y) == 7337
    return a, y


def main():
    pop = popular(300)
    print("fallback ready", flush=True)
    a, y = joined()
    users, idx = np.unique(a["user_id"].to_numpy(), return_inverse=True)
    tune = np.random.default_rng(42).permutation(len(users))[idx] < len(users) // 2
    vals = defaultdict(list)
    for j, x in enumerate(a.iter_rows(named=True)):
        rid = x["request_id"]
        for k, ls in variants(x, pop[rid]):
            assert len(ls) == len(set(ls)) <= 300
            vals[k].append(metrics(ls, y[rid]))
        if j % 1500 == 0:
            print(j, flush=True)
    vals = {k: np.array(v) for k, v in vals.items()}
    keys = ["r100", "r200", "r300", "ndcg10"]
    report = []
    for k, v in vals.items():
        row = dict(model=k)
        for tag, mask in [("tune", tune), ("check", ~tune), ("full", np.ones(len(a), bool))]:
            row.update(zip([tag + "_" + s for s in keys], v[mask].mean(0)))
        report.append(row)
    report = pl.DataFrame(report).sort("tune_r200", descending=True)
    report.write_csv(OUT / "metrics.csv")
    win = report.filter(~C("model").str.starts_with("only_"))["model"][0]
    print("Selected by tune R200", win, flush=True)
    print(
        report.select(
            "model", "tune_r200", "check_r200", "full_r100", "full_r200", "full_r300", "full_ndcg10"
        ).head(8)
    )
    np.savez_compressed(OUT / "metrics.npz", tune=tune, uid=idx, **vals)
    save = list(dict.fromkeys([win, "restart_30_1.0", REF, "mix_72_15", "old_pool", "keep100"]))
    rows = []
    for x in a.iter_rows(named=True):
        rid = x["request_id"]
        row = {k: v for k, v in variants(x, pop[rid], save) if k in save}
        rows.append([rid, *[row[k] for k in save]])
    pred = pl.DataFrame(
        rows, schema={"request_id": pl.String, **{k: pl.List(pl.Int32) for k in save}}, orient="row"
    )
    pred.with_columns(pl.Series("tune", tune)).write_parquet(OUT / "pools.parquet")
    (OUT / "selected.txt").write_text(win)


if __name__ == "__main__":
    main()
