"""Stage B. Time-weighted graph walks and multi-behaviour neighbors, T-2."""

from recall_sources import T, D, np, top, csr_matrix, main
from graph_sources import product

NAMES = ["walk", "wrp", "restart", "fresh_knn", "contact_knn", "local_knn", "last_day"]


def sources(a, requests, h, T=T):
    user, t, e = (a[k].to_numpy() for k in ["u", "t", "e"])
    assert t.max() < T
    ids, first, i = np.unique(a["i"].to_numpy(), return_index=True, return_inverse=True)
    loc = a["l"].to_numpy()[first]
    users, u = np.unique(user, return_inverse=True)
    n = len(ids)
    age = (T - t) / D

    def matrix(w):
        m = csr_matrix((w.astype("f4"), (u, i)), shape=(len(users), n))
        m.eliminate_zeros()
        m.data = np.minimum(np.sqrt(m.data), 3)
        return m

    m = matrix(np.exp(-age / 2) * np.choose(e, [1.0, 3.0, 5.0]))
    inv = m.T.tocsr()
    action = matrix(np.exp(-age / 1.5) * np.choose(e, [0.0, 1.0, 4.0]))
    day = matrix(np.exp(-age / 0.55) * (age <= 1) * np.choose(e, [1.0, 2.0, 4.0]))
    di = np.asarray(inv.sum(axis=1)).ravel().astype(float)
    du = np.asarray(m.sum(axis=1)).ravel().astype(float)
    freq = np.diff(inv.indptr)
    last = np.full(n, 11.0)
    np.minimum.at(last, i, age)
    fresh = np.exp(-last / 1.5)
    for q in requests:
        v = q["user_id"]
        anchor = q["anchor_item_id"]
        sl = slice(*np.searchsorted(h["u"], [v, v + 1]))
        old = h["i"][sl]
        pos = np.searchsorted(ids, old)
        valid = ids[pos.clip(max=n - 1)] == old
        blocked = np.r_[pos[valid & h["contact"][sl]], np.flatnonzero(ids == anchor)]
        recent = np.flatnonzero(valid)
        recent = recent[np.argsort(-h["last"][sl][recent], kind="stable")[:35]]
        seed = pos[recent]
        wt = np.exp((h["last"][sl][recent] - T) / (1.25 * D)) * (
            1 + h["fav"][sl][recent].astype(float)
        )
        wt[ids[seed] == anchor] += 0.35
        me = np.flatnonzero(users == v)
        geo = np.where(loc == q["location_id"], 2.0, 1.0)

        def hop(idx, w):
            r = product(inv, idx, w / di[idx])
            r[me] = 0
            near = top(r, 600)
            return product(m, near, r[near] / du[near])

        p = hop(seed, wt)
        ix = top(p, 100)
        second = hop(ix, p[ix])
        sim = product(inv, seed, wt / (freq[seed] + 3) ** 0.5) / (du + 2) ** 0.45
        sim[me] = 0
        near = top(sim, 300)
        weights = sim[near] ** 1.85
        cf = product(m, near, weights)
        scores = [
            p * geo,
            p * geo / (freq + 2) ** 0.38,
            (p + 0.65 * second) * geo,
            cf * fresh * geo,
            product(action, near, weights) * geo,
            cf * fresh * geo**2.5,
            product(day, near, weights) * geo,
        ]
        out = []
        for score in scores:
            score[blocked] = 0
            out.append(ids[top(score, 300)].tolist())
        yield [q["request_id"], *out]


if __name__ == "__main__":
    main(generator=sources, names=NAMES, filename="stage_b.parquet")
