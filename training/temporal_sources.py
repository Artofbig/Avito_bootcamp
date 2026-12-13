"""Additional CPU retrieval experiments on the existing T-2 cache."""

from graph_sources import product
from recall_sources import T, D, np, top, csr_matrix, main

NAMES = ["forward", "adjacent", "sharp", "live", "conversion", "residual"]


def sources(a, requests, h, T=T):
    a = a.sort("u", "t", "i", "e")
    user, t, e = (a[k].to_numpy() for k in ["u", "t", "e"])
    assert t.max() < T
    ids, first, i = np.unique(a["i"].to_numpy(), return_index=True, return_inverse=True)
    loc = a["l"].to_numpy()[first]
    users, u = np.unique(user, return_inverse=True)
    n = len(ids)
    age = (T - t) / D

    def total(w):
        return np.bincount(i, w, minlength=n)

    views = total((e == 0) * np.exp(-age / 3))
    actions = total(np.choose(e, [0.0, 1.0, 3.0]) * np.exp(-age / 3))
    trend = total((e == 0) * np.exp(-age / 0.25))
    last = np.full(n, 11.0)
    np.minimum.at(last, i, age)
    live = np.exp(-last / 0.85) * ((trend + 1) / (views + 6)) ** 0.45
    conversion = (actions + 1) / (views + 12)
    w = np.exp(-age / 2) * np.choose(e, [1.0, 2.0, 4.0])
    mat = csr_matrix((w.astype("f4"), (u, i)), shape=(len(users), n))
    mat.data = np.minimum(np.sqrt(mat.data), 2)
    inv = mat.T.tocsr()
    freq = np.diff(inv.indptr)
    norm = (np.diff(mat.indptr) + 5) ** 0.55
    # В конце каждого списка лежат самые свежие просмотры.
    at = np.flatnonzero(e == 0)
    at = at[np.lexsort((t[at], i[at]))]
    ends = np.r_[0, np.bincount(i[at], minlength=n).cumsum()]
    offsets = np.r_[-5:0, 1:11]
    for q in requests:
        v = q["user_id"]
        anchor = q["anchor_item_id"]
        sl = slice(*np.searchsorted(h["u"], [v, v + 1]))
        old = h["i"][sl]
        pos = np.searchsorted(ids, old)
        valid = ids[pos.clip(max=n - 1)] == old
        blocked = np.r_[pos[valid & h["contact"][sl]], np.flatnonzero(ids == anchor)]
        recent = np.flatnonzero(valid)
        recent = recent[np.argsort(-h["last"][sl][recent], kind="stable")[:20]]
        seed = pos[recent]
        wt = np.exp((h["last"][sl][recent] - T) / (1.5 * D)) * (
            1 + h["fav"][sl][recent].astype(float)
        )
        wt[ids[seed] == anchor] += 0.8
        wt /= (freq[seed] + 4) ** 0.38
        sim = product(inv, seed, wt) / norm
        sim[users == v] = 0
        near = top(sim, 400)
        cf = product(mat, near, sim[near] ** 1.55)
        sharp = product(mat, near[:80], sim[near[:80]] ** 3.5)
        geo = np.where(loc == q["location_id"], 1.65, 1.0)
        # Связываю просмотры одного покупателя с интервалом до 30 минут. Порядок важен.
        ends_q = ends[seed + 1]
        counts = np.minimum(ends_q - ends[seed], 240)
        ix = at[np.repeat(ends_q - counts.cumsum(), counts) + np.arange(counts.sum())]
        take = user[ix] != v
        src = ix[take]
        dst = src[:, None] + offsets
        ok = (dst >= 0) & (dst < len(t))
        dst = dst.clip(0, len(t) - 1)
        dt = t[dst] - t[src, None]
        ok &= (u[dst] == u[src, None]) & (i[dst] != i[src, None]) & (np.abs(dt) <= 1800)
        row, col = np.nonzero(ok)
        z = dst[row, col]
        mass = (
            np.repeat(wt, counts)[take][row]
            * np.exp(-age[z] / 3 - np.abs(dt[row, col]) / 800)
            * np.choose(e[z], [1.0, 2.0, 5.0])
            / np.sqrt(np.abs(offsets[col]))
        )
        forward = np.bincount(i[z], mass * (dt[row, col] > 0), minlength=n)
        adjacent = np.bincount(i[z], mass, minlength=n)
        scores = [
            forward,
            adjacent,
            sharp,
            cf * live * geo,
            cf * conversion**0.6 * geo,
            cf * geo / (freq + 10) ** 0.55,
        ]
        out = []
        for score in scores:
            score[blocked] = 0
            out.append(ids[top(score)].tolist())
        yield [q["request_id"], *out]


if __name__ == "__main__":
    main(generator=sources, names=NAMES, filename="temporal.parquet")
