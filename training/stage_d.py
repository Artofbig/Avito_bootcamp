"""Build ranker tables in resumable shards. Run after d_index and d_history."""

import sys
from d_features import *
import gc
import pyarrow.parquet as pq
from metrics import evaluate
from graph_sources import CACHE
from intent_train import RETURNS, GAPS
import json


def cache2(q):
    dest = P / "cached"
    dest.mkdir(exist_ok=True)
    if (dest / "ready").exists():
        return
    for f in ["sources", "graph", "temporal", "stage_b", "pools"]:
        a = (
            pl.read_parquet(CACHE / (f + ".parquet"))
            if f != "pools"
            else pl.read_parquet(OUT / "bc/pools.parquet", columns=["request_id", SELECT])
        )
        a = a.join(q.select("request_id", "bucket"), on="request_id", validate="1:1")
        for (k,), z in a.partition_by("bucket", as_dict=True).items():
            z.drop("bucket").write_parquet(dest / f"{k}_{f}.parquet")
        del a, z
    (dest / "ready").touch()


def read_cache(k):
    pools = {}
    for f in ["sources", "graph", "temporal", "stage_b"]:
        for row in pl.read_parquet(P / "cached" / f"{k}_{f}.parquet").iter_rows(named=True):
            pools.setdefault(row.pop("request_id"), {}).update(row)
    return pools, dict(pl.read_parquet(P / "cached" / f"{k}_pools.parquet").iter_rows())


def part(day, k, q, h, y, file):
    T = -day * D
    probs = defaultdict(dict)
    for r, i, p in h.select("request_id", "i", "active_score").iter_rows():
        probs[r][i] = p
    h = h.drop("active_score")
    data = np.memmap(P / f"day{day}" / str(k), dtype=dtype, mode="r")
    assert data["t"].max() < T
    # На T−2 сохраняю порядок кандидатов из эксперимента. Для каждого дня обучения строю список заново.
    if day == 2:
        cached, exact = read_cache(k)
    frames = []
    for (c, r), qs in q.partition_by(["microcat_id", "region_id"], as_dict=True).items():
        a = pl.DataFrame(data[(data["c"] == c) & (data["r"] == r)]).sort("u", "t", "i", "e")
        g = Group(a, qs, day)
        pools = cached if day == 2 else generate(g)
        frames.extend(rows(g, pools, probs, exact if day == 2 else None))
        del g, pools, a
    del data
    x = pl.concat(frames).join(
        h, on=["request_id", "i"], how="left", validate="1:1", maintain_order="left"
    )
    assert x["request_id"].n_unique() == len(q)
    x = x.with_columns(pl.exclude("request_id", "i").cast(pl.Float32).fill_null(-1))
    # Пропущенные цели не добавляю вручную, иначе завысится Recall.
    target = np.fromiter(
        (i in y[r] for r, i in x.select("request_id", "i").iter_rows()), dtype="u1"
    )
    x.with_columns(pl.Series("target", target)).write_parquet(file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)


def run(day):
    root = P / f"day{day}"
    assert (root / "ready").exists()
    dest = P / f"parts{day}"
    dest.mkdir(exist_ok=True)
    q = queries(day).with_columns(
        bucket=(C("microcat_id").cast(pl.Int64) * 31 + C("region_id")) % B
    )
    assert (q["cutoff_us"] == -day * D * 1000000).all()
    if day == 2:
        cache2(q)
    y = {r: set(z) for r, z in pl.read_parquet(f"training/kit/y{day}.parquet").iter_rows()}
    h = pl.read_parquet(DEST / f"features{day}.parquet").select("request_id", "i", *RETURNS, *GAPS)
    h = h.join(
        pl.read_parquet(P / f"prob{day}.parquet"), on=["request_id", "i"], validate="1:1"
    ).join(q.select("request_id", "bucket"), on="request_id")
    hist = {k[0]: v.drop("bucket") for k, v in h.partition_by("bucket", as_dict=True).items()}
    del h
    parts = q.partition_by("bucket", as_dict=True)
    keys = sorted([k[0] for k in parts], key=lambda k: (root / str(k)).stat().st_size)
    for j, k in enumerate(keys):
        file = dest / f"{k}.parquet"
        if file.exists():
            continue
        part(day, k, parts[k,], hist.get(k, next(iter(hist.values())).clear()), y, file)
        if j % 20 == 0 or j > len(keys) - 8:
            print(day, j, len(keys), k, flush=True)
        if j % 10 == 0:
            gc.collect()
    merge(day, dest, keys, y)


def merge(day, dest, keys, y):
    files = [dest / f"{k}.parquet" for k in keys]
    output = P / f"features_{day}.parquet"
    pred = {}
    schema = pq.read_schema(files[0])
    with pq.ParquetWriter(str(output) + ".tmp", schema, compression="zstd") as w:
        for path in files:
            table = pq.read_table(path)
            w.write_table(table)
            z = pl.from_arrow(table)
            for r, ls in z.group_by("request_id").agg(C("i").sort_by("order")).iter_rows():
                assert r not in pred
                pred[r] = ls
    assert set(pred) == set(y)
    Path(str(output) + ".tmp").replace(output)
    print(day, len(pred), len(schema) - 3, evaluate(y, pred), flush=True)


if __name__ == "__main__":
    for d in map(int, sys.argv[1:] or [4, 3, 2]):
        run(d)
