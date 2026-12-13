"""Create pre-cutoff repeat-interest features from the local user partitions."""

from validation import OUT, D, N, dtype, pl, C, np, Path

KIT = Path("training/kit")
DEST = OUT / "intent"
DEST.mkdir(exist_ok=True, parents=True)


def queries(d):
    return pl.read_parquet(KIT / f"q{d}.parquet")


def extract():
    users = pl.concat([queries(d).select("user_id") for d in (4, 3, 2)]).unique()
    parts = []
    for j in range(N):
        x = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
        ids = users.filter(C("user_id") % N == j)["user_id"].to_numpy()
        z = x[(x["t"] < -2 * D) & np.isin(x["u"], ids, kind="sort")]
        parts.append(pl.DataFrame(z))
        if j % 32 == 0:
            print(j, flush=True)
    data = pl.concat(parts).sort("u", "t", "i", "e")
    print(data.shape, flush=True)
    data.write_parquet(DEST / "events.parquet")


def build(d, requests=None, events=None, dest=DEST):
    T = -D * d
    q = (queries(d) if requests is None else requests).select(
        "request_id",
        u="user_id",
        anchor="anchor_item_id",
        c="microcat_id",
        r="region_id",
        location="location_id",
        ta=(C("anchor_view_offset_us") // 1000000).cast(pl.Int32),
    )
    a = (
        (pl.read_parquet(DEST / "events.parquet") if events is None else events)
        .filter(C("t") < T)
        .join(q.select("u").unique(), on="u", how="semi")
        .sort("u", "t", "i", "e")
    )
    assert a["t"].max() < T
    # Паузы считаю по всей истории. Если следующего события нет, длительность просмотра неизвестна.
    a = a.with_columns(
        gap=C("t").shift(-1).over("u") - C("t"),
        session=(C("t").diff().fill_null(1801) > 1800).cast(pl.Int32).cum_sum().over("u"),
        back=C("t").cum_count(reverse=True).over("u"),
    )
    a = a.with_columns(
        dwell=pl.when((C("e") == 0) & C("gap").is_between(1, 1800)).then(C("gap").clip(1, 180)),
        last_session=C("session").max().over("u") == C("session"),
    )
    p = a.group_by("u", "i").agg(
        C("c", "r", "l").last(),
        (C("e") == 2).any().alias("contact"),
        (C("e") == 1).sum().alias("fav"),
        (C("e") == 0).sum().alias("views"),
        C("t").max().alias("last"),
        C("t").min().alias("first"),
        C("dwell").max().alias("longest"),
        C("dwell").mean().alias("average"),
        C("dwell").last().alias("final_gap"),
        C("gap").last().is_null().alias("censored"),
        C("back").min().alias("position"),
        C("session").n_unique().alias("sessions"),
        C("last_session").sum().alias("in_last"),
        (C("t") >= T - 3600).sum().alias("h1"),
        (C("t") >= T - 21600).sum().alias("h6"),
        C("t").filter(C("e") == 1).max().alias("fav_time"),
    )
    x = (
        q.join(p, on=["u", "c", "r"])
        .filter((C("i") != C("anchor")) & ~C("contact"))
        .with_columns(
            age=(T - C("last")) / D,
            same=C("location") == C("l"),
            span=C("last") - C("first"),
            anchor_delta=C("last") - C("ta"),
            fav_age=T - C("fav_time"),
            size=pl.len().over("request_id"),
        )
        .with_columns(
            strength=(1 + C("views").cast(pl.Float64).log1p())
            * (1 + 3 * (C("fav") > 0).cast(pl.Float64))
            * (-C("age") / 3).exp(),
            gap_rank=C("longest").rank("average", descending=True).over("request_id"),
            rec_rank=C("last").rank("min", descending=True).over("request_id"),
        )
        .sort(["request_id", "strength", "i"], descending=[False, True, False])
        .with_columns(hist_rank=C("i").cum_count().over("request_id"))
    )
    if d == 2:
        # Беру только объявления, известные до среза.
        keep = (
            pl.read_parquet(OUT / "baseline2/E4_history.parquet")
            .select("request_id", i="items")
            .explode("i")
            .drop_nulls()
        )
        x = x.join(keep, on=["request_id", "i"], how="semi")
        print("history matched", len(x), "of", len(keep), flush=True)
    else:
        x = x.filter(C("hist_rank") <= 100)
    x.write_parquet(dest / f"features{d}.parquet")
    print("day", d, x.shape, flush=True)


if __name__ == "__main__":
    if not (DEST / "events.parquet").exists():
        extract()
    for d in (4, 3, 2):
        build(d)
