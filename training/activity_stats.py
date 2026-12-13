"""Streaming item activity aggregates. Separate seven-day window per cutoff."""

from intent_features import DEST, OUT, D, N, dtype, pl, C, np
from graph_eval import MIXES, CACHE
from temporal_sources import NAMES


def ids_for(d):
    sources = [pl.read_parquet(DEST / f"features{d}.parquet", columns=["i"])]
    if d == 2:
        for path in [
            CACHE / "sources.parquet",
            CACHE / "graph.parquet",
            CACHE / "temporal.parquet",
            CACHE.parent / "E4_history.parquet",
            CACHE.parent / "E7_rrf.parquet",
        ]:
            x = pl.read_parquet(path)
            for k in x.columns:
                if k in MIXES["all_graph"] or k in NAMES or k == "items":
                    sources.append(x.select(i=k).explode("i").drop_nulls().unique())
    return pl.concat(sources).unique().sort("i").with_row_index("idx")


def main():
    days = [4, 3, 2]
    items = {d: ids_for(d) for d in days}
    cols = ["hours", "since_first", "v1", "v6", "v24", "v7d", "likes", "msg", "msg24", "users7d"]
    agg = {d: np.zeros((len(items[d]), len(cols)), dtype="f4") for d in days}
    for x in agg.values():
        x[:, 0] = 168
    print({d: len(items[d]) for d in days}, flush=True)
    for j in range(N):
        a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
        x = pl.DataFrame(a[(a["t"] >= -11 * D) & (a["t"] < -2 * D)]).select("u", "i", "t", "e")
        for d in days:
            z = x.filter(C("t").is_between(-(d + 7) * D, -d * D, closed="left")).join(
                items[d], on="i"
            )
            idx = z["idx"].to_numpy()
            age = (-d * D - z["t"].to_numpy()) / 3600.0
            assert np.all((age > 0) & (age <= 168))
            e = z["e"].to_numpy()
            v = e == 0
            b = agg[d]
            np.minimum.at(b[:, 0], idx, age)
            np.maximum.at(b[:, 1], idx, age)
            for k, mask in enumerate(
                [
                    v & (age <= 1),
                    v & (age <= 6),
                    v & (age <= 24),
                    v,
                    e == 1,
                    e == 2,
                    (e == 2) & (age <= 24),
                ],
                2,
            ):
                np.add.at(b[:, k], idx[mask], 1)
            # Суммировать уникальных покупателей можно, потому что каждый попадает ровно в одну часть.
            np.add.at(b[:, 9], z.unique(["u", "idx"])["idx"].to_numpy(), 1)
        if j % 32 == 0:
            print(j, flush=True)
    for d in days:
        z = items[d].select("i").hstack(pl.DataFrame(agg[d], schema=cols, orient="row"))
        z.with_columns(
            burst=(C("v6") + 2) / (C("v24") + 8),
            rate=(C("msg") + 1) / (C("users7d") + 20),
            velocity=(C("v24") + 2) / (C("v7d") + 14),
        ).write_parquet(DEST / f"activity{d}.parquet")


if __name__ == "__main__":
    main()
