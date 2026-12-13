"""Times inside partitions are seconds relative to the common cutoff."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
from prepare import *
import polars as pl

C = pl.col
NA = -2147483648
KEY = ["u", "i"]
GROUP = ["u", "c", "r"]


def split(a, T):
    return a.filter(C("t") < T), a.filter((C("t") >= T) & (C("t") < T + D) & (C("e") == 2))


def anchors(p, T):
    return (
        p.filter((C("e") == 0) & (C("t") >= T - 21600) & (C("t") < T) & (C("r") != NA))
        .unique(KEY, keep="last")
        .select("u", "i", "t", "c", "r", "l")
    )


def fold(a, T):
    p, f = split(a, T)
    q = anchors(p, T)
    pairs = (
        p.filter(C("u").is_in(q["u"].unique().implode()))
        .group_by(KEY)
        .agg(
            (C("e") == 2).any().alias("contact"),
            (C("e") == 1).any().alias("fav"),
            (C("e") == 0).sum().alias("views"),
            C("t").filter(C("e") == 0).max().alias("last"),
        )
    )
    pairs = pairs.with_columns(C("last").rank("min", descending=True).over("u").alias("pos"))
    f = (
        f.unique(KEY, keep="first")
        .join(pairs, on=KEY, how="left")
        .filter(~C("contact").fill_null(False))
        .rename({"i": "target", "l": "loc"})
    )
    hits = (
        q.join(f.drop("t"), on=GROUP)
        .filter(C("i") != C("target"))
        .group_by(KEY)
        .agg(
            C("target").sort().alias("relevant"),
            (C("views") > 0).sum().alias("seen"),
            C("fav").sum().alias("favorite"),
            (C("l") == C("loc")).sum().alias("local"),
            (C("pos") <= 10).sum().alias("recent"),
        )
    )
    return (
        q.join(hits, on=KEY, how="left")
        .with_columns(
            C("relevant").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.concat_str([pl.lit(str(T)), C("u"), C("i")], separator="_").alias("request_id"),
            pl.lit(T * 1000000, dtype=pl.Int64).alias("cutoff_us"),
            (C("t").cast(pl.Int64) * 1000000).alias("anchor_view_offset_us"),
        )
        .drop("t")
        .rename(
            dict(u="user_id", i="anchor_item_id", c="microcat_id", r="region_id", l="location_id")
        )
    )


def main():
    req = pl.read_parquet("data/requests_extra.parquet").select(
        u="user_id", i="anchor_item_id", t=(C("anchor_view_offset_us") // 1000000).cast(pl.Int32)
    )
    ids = np.load(OUT / "ids.npy")

    def active(x):
        return ids[np.minimum(np.searchsorted(ids, x), len(ids) - 1)] == x

    parts = []
    for j in range(N):
        a = pl.DataFrame(np.fromfile(OUT / f"{j}.bin", dtype=dtype)).sort("u", "t", "i", "e")
        q = anchors(a, 0)
        r = req.filter(C("u") % N == j)
        m = q.join(r, on=["u", "i", "t"], how="semi")
        parts.append(
            [
                r.height,
                q.height,
                m.height,
                active(q["i"].to_numpy()).sum(),
                active(r["i"].to_numpy()).sum(),
            ]
        )
        for day in [4, 3, 2, 1]:
            x = fold(a, -day * D)
            path = OUT / f"day{day}"
            path.mkdir(exist_ok=True)
            x.write_parquet(path / f"{j}.parquet")
        if j % 16 == 0:
            print(j, parts[-1], flush=True)
    (OUT / "match.json").write_text(json.dumps(np.sum(parts, axis=0).tolist()))


if __name__ == "__main__":
    main()
