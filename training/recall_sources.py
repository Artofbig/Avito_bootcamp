"""Training-free retrieval from recent interactions. Scores use no labels."""

from recall_index import CACHE, ROOT, T, D, event, np, pl, C
from scipy.sparse import csr_matrix
from collections import defaultdict

SOURCES = ["pulse", "contacts", "anchor_cf", "neighbors", "geo_cf", "blend"]


def top(scores, n=100):
    ix = np.flatnonzero(scores > 0)
    if len(ix) > n:
        v = scores[ix]
        ix = ix[v >= np.partition(v, -n)[-n]]
    return ix[np.argsort(-scores[ix], kind="stable")[:n]]


def sources(a, requests, profiles):
    users, u = np.unique(a["u"].to_numpy(), return_inverse=True)
    ids, first, i = np.unique(a["i"].to_numpy(), return_index=True, return_inverse=True)
    loc = a["l"].to_numpy()[first]
    age = (T - a["t"].to_numpy()) / D
    e = a["e"].to_numpy()

    def total(x):
        return np.bincount(i, weights=x, minlength=len(ids))

    pulse = total(np.exp(-age / 0.45) * np.choose(e, [1, 4, 12]))
    contacts = total(np.exp(-age / 2) * np.choose(e, [0, 1, 7]))
    w = np.exp(-age / 3) * np.choose(e, [1, 2, 3])
    mat = csr_matrix((w.astype("f4"), (u, i)), shape=(len(users), len(ids)))
    mat.data = np.minimum(np.sqrt(mat.data), 2)
    inv = mat.T.tocsr()
    norm = (3 + np.diff(mat.indptr)) ** 0.65
    idf = (5 + np.diff(inv.indptr)) ** (-0.45)

    def neighbors(seed, wt, user):
        sim = np.asarray(inv[seed].T @ wt).ravel() / norm
        sim[users == user] = 0
        idx = top(sim, 120)
        if not len(idx):
            return np.zeros(len(ids))
        return np.asarray(mat[idx].T @ (sim[idx] ** 1.4)).ravel()

    for q in requests:
        user = q["user_id"]
        anchor = q["anchor_item_id"]
        s = slice(*np.searchsorted(profiles["u"], [user, user + 1]))
        old = profiles["i"][s]
        pos = np.searchsorted(ids, old)
        valid = ids[pos.clip(max=len(ids) - 1)] == old
        blocked = np.r_[pos[valid & profiles["contact"][s]], np.flatnonzero(ids == anchor)]
        recent = np.flatnonzero(valid)
        recent = recent[np.argsort(-profiles["last"][s][recent], kind="stable")[:25]]
        seed = pos[recent]
        wt = np.exp((profiles["last"][s][recent] - T) / (2 * D)) * (
            1 + profiles["fav"][s][recent].astype(float)
        )
        wt[ids[seed] == anchor] += 1
        cf = neighbors(seed, wt * idf[seed], user)
        single = neighbors(np.flatnonzero(ids == anchor), np.ones((ids == anchor).sum()), user)
        geo = np.where(loc == q["location_id"], 3.0, 1.0)
        geo_cf = cf * geo
        blend = geo * (
            (cf / (cf.max() + 1e-8)) ** 0.7 + 0.25 * (pulse / (pulse.max() + 1e-8)) ** 0.65
        )
        out = []
        for score in [pulse * geo, contacts * geo, single, cf, geo_cf, blend]:
            score[blocked] = 0
            rank = top(score)
            out.append(ids[rank].tolist())
        yield [q["request_id"], *out]


def main(generator=sources, names=SOURCES, filename="sources.parquet"):
    q = pl.read_parquet(ROOT / "cohort.parquet")
    requests = defaultdict(list)
    for r in q.iter_rows(named=True):
        requests[r["microcat_id"], r["region_id"]].append(r)
    h = pl.read_parquet(ROOT / "profiles.parquet").sort("u", "i")
    profiles = {c: h[c].to_numpy() for c in h.columns}
    batches = []
    for j in range(32):
        items = pl.read_parquet(ROOT / f"group{j}.parquet", columns=["i", "c", "r", "l"])
        data = pl.DataFrame(np.fromfile(CACHE / f"events{j}.bin", dtype=event))
        a = data.join(items, on="i").sort("c", "r", "u", "i", "t", "e")
        del data, items
        rows = []
        for key, g in a.partition_by(["c", "r"], as_dict=True).items():
            if key in requests:
                rows.extend(generator(g, requests[key], profiles))
        if rows:
            batches.append(
                pl.DataFrame(
                    rows,
                    schema={"request_id": pl.String, **{k: pl.List(pl.Int32) for k in names}},
                    orient="row",
                )
            )
        del a, rows
        if j % 4 == 0:
            print(j, flush=True)
    result = q.select("request_id").join(pl.concat(batches), on="request_id", how="left")
    result.with_columns(C(names).fill_null(pl.lit([], dtype=pl.List(pl.Int32)))).write_parquet(
        CACHE / filename
    )


if __name__ == "__main__":
    main()
