"""Audit graph lists and fusion, report paired differences on held-out users."""

from stage_c import *


def verify(file, cols):
    q = pl.read_parquet(ROOT / "cohort.parquet").select(
        "request_id", "user_id", "anchor_item_id", c="microcat_id", r="region_id"
    )
    a = q.join(
        pl.read_parquet(file, columns=["request_id", *cols]), on="request_id", validate="1:1"
    )
    assert len(a) == len(q)
    for k in cols:
        assert (
            not a[k].null_count()
            and a[k].list.len().max() <= 300
            and a[k].list.n_unique().equals(a[k].list.len())
        )
    banned = (
        pl.read_parquet(ROOT / "profiles.parquet").filter(C("contact")).select(user_id="u", i="i")
    )
    n = 0
    for j in range(32):
        z = (
            a.filter((C("c").cast(pl.Int64) * 31 + C("r")) % 32 == j)
            .select(
                "user_id", "anchor_item_id", "c", "r", pl.concat_list(cols).list.unique().alias("i")
            )
            .explode("i")
            .drop_nulls()
        )
        valid = pl.read_parquet(ROOT / f"group{j}.parquet", columns=["i", "c", "r"])
        assert z.filter(C("i") == C("anchor_item_id")).is_empty()
        assert z.join(valid, on=["c", "r", "i"], how="anti").is_empty()
        assert z.join(banned, on=["user_id", "i"], how="semi").is_empty()
        n += len(z)
    print(file, n, "unique request-item pairs checked", flush=True)


def main():
    verify(CACHE / "stage_b.parquet", NAMES)
    win = (OUT / "selected.txt").read_text()
    verify(OUT / "pools.parquet", [win])
    z = np.load(OUT / "metrics.npz")
    test = ~z["tune"]
    _, u = np.unique(z["uid"][test], return_inverse=True)
    count = np.bincount(u)
    print("check users and requests", len(count), len(u))
    rows = []
    for base in ["old_pool", REF, "mix_72_15"]:
        diff = (z[win] - z[base])[test]
        for j, k in enumerate(["r100", "r200", "r300", "ndcg10"]):
            rng = np.random.default_rng(42)
            sums = np.bincount(u, diff[:, j])
            draws = []
            for _ in range(20):
                b = rng.integers(len(count), size=(100, len(count)))
                draws.extend(sums[b].sum(1) / count[b].sum(1))
            lo, hi = np.quantile(draws, [0.025, 0.975])
            rows.append(
                dict(reference=base, winner=win, metric=k, delta=diff[:, j].mean(), low=lo, high=hi)
            )
    pl.DataFrame(rows).write_csv(OUT / "paired.csv")


if __name__ == "__main__":
    main()
