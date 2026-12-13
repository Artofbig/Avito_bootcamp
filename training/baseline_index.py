"""Group item stats for bounded-memory retrieval and extract evaluation histories."""

from baseline_stats import ROOT, T, N, B, OUT, dtype, np, pl, C


def cohort():
    y = pl.read_parquet(OUT / "labels2.parquet").filter(C("relevant").list.len() > 0)
    return (
        pl.read_parquet(OUT / "queries2.parquet")
        .join(y.select("request_id"), on="request_id", how="semi")
        .sort("request_id")
        .with_row_index("qid")
    )


def profiles(q):
    users = q["user_id"].unique().to_numpy()
    parts = []
    for j in range(N):
        a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
        a = a[(a["t"] < T) & np.isin(a["u"], users[users % N == j], kind="sort")]
        p = pl.DataFrame(a)
        parts.append(
            p.group_by("u", "i").agg(
                (C("e") == 2).any().alias("contact"),
                (C("e") == 1).any().alias("fav"),
                (C("e") == 0).sum().alias("views"),
                C("t").max().alias("last"),
                C("l").sort_by("t", "l").last(),
            )
        )
    pl.concat(parts).write_parquet(ROOT / "profiles.parquet")


def index():
    import pyarrow.parquet as pq
    from contextlib import ExitStack

    with ExitStack() as stack:
        writers = {}
        for k in range(B):
            items = pl.read_parquet(ROOT / f"items{k}.parquet")
            for (bucket,), g in (
                items.with_columns((C("c").cast(pl.Int64) * 31 + C("r")).mod(32).alias("bucket"))
                .partition_by("bucket", as_dict=True)
                .items()
            ):
                tab = g.drop("bucket").to_arrow()
                if bucket not in writers:
                    writers[bucket] = stack.enter_context(
                        pq.ParquetWriter(ROOT / f"group{bucket}.parquet", tab.schema)
                    )
                writers[bucket].write_table(tab)


if __name__ == "__main__":
    q = cohort()
    q.write_parquet(ROOT / "cohort.parquet")
    profiles(q)
    index()
