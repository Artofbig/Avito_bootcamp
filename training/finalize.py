"""Keep one recent anchor per group. No future catalog in local features."""

from validation import *


def last(x):
    return x.sort("anchor_view_offset_us", "anchor_item_id").unique(
        ["user_id", "microcat_id", "region_id"], keep="last"
    )


def main():
    req = pl.read_parquet("data/requests_extra.parquet").select(u="user_id", i="anchor_item_id")
    stats = []
    targets = []
    for d in range(1, 5):
        x = last(pl.read_parquet(str(OUT / f"day{d}/*.parquet")))
        targets.append(x["relevant"].explode().drop_nulls().to_numpy())
        x.write_parquet(OUT / f"local{d}.parquet")
    ids = np.unique(np.concatenate(targets))
    first = np.zeros(len(ids) + 1, dtype="i4")
    ids = np.r_[ids, np.int32(2147483647)]
    delays = []
    gaps = []
    for j in range(N):
        a = pl.DataFrame(np.fromfile(OUT / f"{j}.bin", dtype=dtype)).sort("u", "t", "i")
        q = anchors(a, 0)
        m = q.join(req.filter(C("u") % N == j), on=KEY, how="semi")
        pred = q.sort("t", "i").unique(GROUP, keep="last")
        stats.append([m.n_unique(GROUP), pred.height, pred.join(m, on=KEY, how="semi").height])
        z = a["i"].to_numpy()
        ix = np.searchsorted(ids, z)
        mask = ids[ix] == z
        np.minimum.at(first, ix[mask], a["t"].to_numpy()[mask])
        g = a.select(C("t").diff().over("u").alias("gap")).drop_nulls()
        gaps.append(np.histogram(g["gap"], [0, 1, 10, 60, 300, 1801, 3601, 86401, np.inf])[0])
        b = (
            a.filter(C("e") != 0)
            .group_by(KEY)
            .agg(
                C("t").filter(C("e") == 2).min().alias("msg"),
                C("t").filter(C("e") == 1).min().alias("fav"),
            )
        )
        b = b.drop_nulls("msg").join(
            a.filter(C("e") == 0).group_by(KEY).agg(C("t").min().alias("view")), on=KEY, how="left"
        )
        delays.append(b.select([(C("msg") - C(k)).alias(k) for k in ["view", "fav"]]))
    pl.concat(delays).write_parquet(OUT / "delays.parquet")
    result = {"groups": np.sum(stats, axis=0).tolist(), "gaps": np.sum(gaps, axis=0).tolist()}
    for d in range(1, 5):
        x = pl.read_parquet(OUT / f"local{d}.parquet")
        r = x.select("request_id", "relevant").explode("relevant").drop_nulls()
        known = r.filter(pl.Series(first[np.searchsorted(ids, r["relevant"].to_numpy())] < -d * D))
        labels = known.group_by("request_id").agg(C("relevant").sort())
        info = x.select(
            "request_id",
            "seen",
            "favorite",
            "recent",
            "local",
            C("relevant").list.len().alias("all_targets"),
        )
        info.write_parquet(OUT / f"diagnostics{d}.parquet")
        q = x.drop("seen", "favorite", "recent", "local", "relevant")
        q.write_parquet(OUT / f"queries{d}.parquet")
        y = (
            q.select("request_id")
            .join(labels, on="request_id", how="left")
            .with_columns(C("relevant").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
        )
        y.write_parquet(OUT / f"labels{d}.parquet")
        # Для расчёта метрик оставляю запросы с хотя бы одной целью среди известных объявлений.
        if d in (4, 3, 2):
            kit = Path("training/kit")
            kit.mkdir(exist_ok=True)
            positive = y.filter(C("relevant").list.len() > 0)
            q.join(positive.select("request_id"), on="request_id", how="semi").write_parquet(
                kit / f"q{d}.parquet"
            )
            positive.write_parquet(kit / f"y{d}.parquet")
        result[str(d)] = [len(q), len(labels), len(known), len(r)]
    print(result)
    (OUT / "folds.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
