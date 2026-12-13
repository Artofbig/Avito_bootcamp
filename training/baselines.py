"""Candidate lists in descending order, using only pre-cutoff statistics."""

from baseline_stats import ROOT, T, D, np, pl, C
from collections import defaultdict

K = 100
NAMES = [
    "E0_random",
    "E1_pop",
    "E2_decay",
    "E3_trending",
    "E4_history",
    "E5_location",
    "E6_personal",
    "E7_rrf",
]


def fuse(lists, k=60, limit=K):
    scores = defaultdict(float)
    for items in lists:
        for rank, i in enumerate(items, 1):
            scores[int(i)] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]


def group_results(items, requests, hist):
    data = {c: items[c].to_numpy() for c in items.columns}
    ids = data["i"]
    loc = data["l"]
    decay = data["decay"]
    pop = data["pop"]
    trend = data["trend"]
    order = np.lexsort((ids, -decay))
    popular = np.lexsort((ids, -pop.astype("i8")))
    popular = popular[pop[popular] > 0]
    hot = np.lexsort((ids, -pop.astype("i8"), -trend))
    hot = hot[data["v6"][hot] > 0]
    places, locix = np.unique(loc, return_inverse=True)
    for row in requests:
        u = row["user_id"]
        s = slice(*np.searchsorted(hist["u"], [u, u + 1]))
        old = hist["i"][s]
        contact = hist["contact"][s]
        banned = set(old[contact].tolist()) | {row["anchor_item_id"]}
        weight = (
            (1 + np.log1p(hist["views"][s]))
            * (1 + 3 * hist["fav"][s])
            * np.exp((hist["last"][s] - T) / (3 * D))
        )
        pref = defaultdict(float)
        for l, w in zip(hist["l"][s], weight):
            pref[l] += w
        p = np.array([pref[l] for l in places])
        personal = decay * (1 + 4 * p[locix] / max(p.sum(), 1.0e-10))
        seen = np.searchsorted(ids, old)
        seen = np.minimum(seen, len(ids) - 1)
        seen = seen[ids[seen] == old]
        random = np.random.default_rng(42 + row["qid"]).permutation(len(ids))
        out = []

        def add(ix, score):
            allowed = []
            for j in ix:
                if int(ids[j]) not in banned:
                    allowed.append(j)
                    if len(allowed) == K:
                        break
            a = ids[allowed].tolist()
            b = score[allowed].tolist() if score is not None else list(range(len(a), 0, -1))
            out.append((a, b))

        add(random, None)
        add(popular, pop)
        add(order, decay)
        add(hot, trend)
        lookup = dict(zip(old, weight))
        rec = sorted(
            (int(ids[j]) for j in seen if int(ids[j]) not in banned), key=lambda i: (-lookup[i], i)
        )[:K]
        out.append((rec, [lookup[i] for i in rec]))
        add(order[loc[order] == row["location_id"]], decay)
        # При равных оценках порядок должен сохраняться между запусками.
        n = min(len(ids), K + len(banned))
        pool = np.flatnonzero(personal >= np.partition(personal, -n)[-n])
        add(pool[np.lexsort((ids[pool], -personal[pool]))], personal)
        pairs = fuse([a for a, _ in out[1:]])
        out.append(([i for i, _ in pairs], [v for _, v in pairs]))
        for a, b in out:
            assert len(a) == len(b) == len(set(a)) and not banned.intersection(a)
            assert all(x >= y for x, y in zip(b, b[1:]))
        yield row["request_id"], out


def main():
    q = pl.read_parquet(ROOT / "cohort.parquet")
    requests = defaultdict(list)
    for r in q.iter_rows(named=True):
        requests[r["microcat_id"], r["region_id"]].append(r)
    h = pl.read_parquet(ROOT / "profiles.parquet").sort("u", "i")
    hist = {c: h[c].to_numpy() for c in h.columns}
    batches = []
    for j in range(32):
        rows = []
        for key, g in (
            pl.read_parquet(ROOT / f"group{j}.parquet")
            .partition_by(["c", "r"], as_dict=True)
            .items()
        ):
            if key in requests:
                rows.extend(group_results(g.sort("i"), requests[key], hist))
        if rows:
            cols = {"request_id": [r for r, _ in rows]}
            for m, name in enumerate(NAMES):
                for i, suffix, tp in [(0, "", pl.Int32), (1, "_score", pl.Float32)]:
                    cols[name + suffix] = pl.Series([x[m][i] for _, x in rows], dtype=pl.List(tp))
            batches.append(pl.DataFrame(cols))
        if j % 4 == 0:
            print("bucket", j, flush=True)
    result = q.select("request_id").join(pl.concat(batches), on="request_id", how="left")
    assert result.height == q.height
    for name in NAMES:
        for key in [name, name + "_score"]:
            result = result.with_columns(C(key).fill_null(pl.lit([], dtype=result.schema[key])))
        result.select(
            "request_id", C(name).alias("items"), C(name + "_score").alias("scores")
        ).write_parquet(ROOT / f"{name}.parquet")


if __name__ == "__main__":
    main()
