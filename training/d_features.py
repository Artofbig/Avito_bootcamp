"""Point-in-time graph and candidate features. No labels in generation."""

from d_index import *
from collections import defaultdict
from scipy.sparse import csr_matrix
from stage_b import sources as walks, NAMES as WALK
from temporal_sources import sources as temporal, NAMES as TIME
from intent_features import DEST

from heuristics import Group, neighbors, graph, SOURCES, NAMES, WEIGHTS

SELECT = "restart_30_1.0"
CHANNELS = SOURCES + NAMES + TIME + WALK + ["history", "pop"]


def activity(g):
    dt = (g.T - g.t) / 3600
    v = g.e == 0

    def count(mask):
        return np.bincount(g.i[mask], minlength=len(g.ids))

    a = {f"views{k}": count(v & (dt <= k)) for k in (1, 6, 12, 24, 168)}
    last = np.full(len(g.ids), 1e4)
    first = np.zeros_like(last)
    np.minimum.at(last, g.i, dt)
    np.maximum.at(first, g.i, dt)
    msg = g.e == 2
    lm = np.full_like(first, 1e4)
    np.minimum.at(lm, g.i[msg], dt[msg])
    take = dt <= 168
    mat = csr_matrix(
        (np.ones(take.sum(), "f4"), (g.i[take], g.u[take])), shape=(len(g.ids), len(g.users))
    )
    mat.data[:] = 1
    users = np.diff(mat.indptr)
    m7 = count(msg & take)
    m1 = count(msg & (dt <= 24))
    a.update(
        first_hours=first,
        last_hours=last,
        msg_age=np.where(lm == 1e4, -1, lm),
        users7=users,
        msg7=m7,
        msg24=m1,
        fav7=count((g.e == 1) & take),
        burst=(a["views6"] + 2) / (a["views24"] + 8),
        velocity=(a["views24"] + 2) / (a["views168"] + 14),
        acceleration=(a["views6"] + 1) / (a["views12"] - a["views6"] + 1),
        rate=(m7 + 1) / (users + 20),
        contact_trend=(m1 + 1) / (m7 + 7),
        density=a["views168"] / (users + 1),
        popularity=g.pop,
        messages=g.m,
        favorites=g.f,
    )
    return a, mat


def links(mat, ix, g, j, anchor, old, last):
    # Исключаю самого покупателя, иначе два его просмотра уже создают связь между объявлениями.
    hist = old[np.argsort(-last, kind="stable")[:20]]
    at = np.searchsorted(g.ids, anchor)
    known = at < len(g.ids) and g.ids[at] == anchor
    seed = np.r_[at if known else 0, hist]
    src = mat[seed]
    dest = mat[ix]
    if g.known[j]:
        for m in [src, dest]:
            m.data[m.indices == g.qu[j]] = 0
            m.eliminate_zeros()
    if not known:
        src.data[: src.indptr[1]] = 0
    common = (src @ dest.T).toarray()
    a = np.asarray(src.sum(axis=1)).reshape(-1, 1)
    b = np.asarray(dest.sum(axis=1)).reshape(1, -1)
    cos = common / np.sqrt(np.maximum(a * b, 1))
    sim = cos[1:]
    valid = hist[:, None] != ix[None, :]
    sim *= valid
    w = np.exp(-np.arange(len(hist)) / 5)[:, None] * valid
    return dict(
        anchor_common=common[0],
        anchor_cos=cos[0],
        anchor_jaccard=common[0] / np.maximum(a[0] + b[0] - common[0], 1),
        hist_max=sim.max(axis=0, initial=0),
        hist_mean=sim.sum(0) / valid.sum(0).clip(min=1),
        hist_top3=np.sort(sim, axis=0)[-3:].sum(0) / valid.sum(0).clip(1, 3),
        hist_recent=(sim * w).sum(0) / w.sum(0).clip(min=1e-8),
        hist_links=(sim > 0).sum(0),
    )


def generate(g):
    q = g.q.to_dicts()
    p = (
        g.a.filter(C("u").is_in(g.q["user_id"].unique().implode()))
        .group_by("u", "i")
        .agg(
            (C("e") == 2).any().alias("contact"),
            (C("e") == 1).any().alias("fav"),
            C("t").max().alias("last"),
        )
        .sort("u", "i")
    )
    h = {k: p[k].to_numpy() for k in p.columns}
    recent = g.a.filter(C("t") >= g.T - 10 * D)
    pools = defaultdict(dict)
    if len(recent):
        for fn, names in [(neighbors, SOURCES), (graph, NAMES), (temporal, TIME), (walks, WALK)]:
            for r, *ls in fn(recent, q, h, g.T):
                pools[r].update(zip(names, ls, strict=True))
    return pools


def fusion(pool, g, stats, prob):
    sums = defaultdict(float)
    for k, w in dict(WEIGHTS, live=2.0).items():
        for j, i in enumerate(pool[k], 1):
            sums[i] += w / (15 + j)
    ids = np.array(list(sums), dtype="i4")
    ix = np.searchsorted(g.ids, ids)
    prior = (stats["burst"][ix] * stats["velocity"][ix]) ** 0.25 * stats["rate"][ix] ** 0.2
    p = np.array([prob.get(i, 0.0) for i in ids])

    def order(tau, w):
        v = (
            np.array(list(sums.values()))
            * prior
            * np.exp(-stats["last_hours"][ix].clip(max=168) / tau)
        )
        score = v / (v.max(initial=0) + 1e-10) + w * p
        return list(dict.fromkeys(ids[np.argsort(-score, kind="stable")].tolist() + pool["pop"]))[
            :200
        ]

    # Первые десять беру из mix_72_15. Дальше объединяю mix_24_7 и restart.
    a = order(24, 7)
    b = order(72, 15)
    score = {i: 1 / (30 + j) for j, i in enumerate(a, 1)}
    for j, i in enumerate(pool["restart"], 1):
        score[i] = score.get(i, 0) + 1 / (30 + j)
    return (
        list(dict.fromkeys(b[:10] + sorted(score, key=score.get, reverse=True) + pool["pop"]))[
            :300
        ],
        sums,
        score,
    )


def rows(g, pools, probs, exact=None):
    stats, mat = activity(g)
    for j, row in enumerate(g.q.iter_rows(named=True)):
        r = row["request_id"]
        anchor = row["anchor_item_id"]
        old, last, views, fav, msg = g.profile(j)
        strength = (1 + np.log1p(views)) * (1 + 3 * (fav > 0)) * np.exp((last - g.T) / (3 * D))
        pool = pools[r]
        for k in CHANNELS:
            pool.setdefault(k, [])
        good = (g.ids[old] != anchor) & (msg == 0)
        pool["history"] = g.ids[
            old[good][np.argsort(-strength[good], kind="stable")[:100]]
        ].tolist()
        pool["pop"] = g.ids[g.select(j, g.pop, 300)].tolist()
        prob = probs.get(r, {})
        ids, sums, score = fusion(pool, g, stats, prob)
        if exact is not None:
            ids = exact[r]
        ix = np.searchsorted(g.ids, ids)
        assert ids and len(set(ids)) == len(ids) <= 300 and np.array_equal(g.ids[ix], ids)
        assert anchor not in ids and not np.intersect1d(ix, old[msg > 0]).size
        loc = g.loc[ix]
        locs, cnt = np.unique(g.loc[old], return_counts=True)
        pref = dict(zip(locs, cnt))
        out = {k: v[ix] for k, v in stats.items()}
        out.update(
            order=np.arange(len(ids)),
            same_location=loc == row["location_id"],
            loc_share=np.array([pref.get(l, 0) for l in loc]) / max(len(old), 1),
            profile_size=np.full(len(ids), len(old)),
            contact_share=np.full(len(ids), (msg > 0).sum() / max(len(old), 1)),
            rrf=[sums.get(i, 0) for i in ids],
            fusion_score=[score.get(i, 0) for i in ids],
            repeat_prob=[prob.get(i, 0) for i in ids],
        )
        lookup = dict(zip(old, range(len(old))))
        for k, v in [
            ("ui_views", views),
            ("ui_fav", fav),
            ("ui_age", (g.T - last) / D),
            ("ui_score", strength),
        ]:
            out[k] = [v[lookup[i]] if i in lookup else -1 for i in ix]
        out.update(links(mat, ix, g, j, anchor, old, last))
        ranks = []
        for k in CHANNELS:
            rank = {i: z for z, i in enumerate(pool[k], 1)}
            z = np.array([rank.get(i, 999) for i in ids])
            out["rank_" + k] = z
            ranks.append(z)
        ranks = np.stack(ranks)
        out["total_sources"] = (ranks < 999).sum(0)
        out["best_rank"] = ranks.min(0)
        out["votes10"] = (ranks <= 10).sum(0)
        out["votes50"] = (ranks <= 50).sum(0)
        for k in ["rrf", "popularity", "fusion_score", "hist_max"]:
            z = np.array(out[k])
            out[k + "_rel"] = z / (z.max(initial=0) + 1e-9)
        yield pl.DataFrame(
            {
                "request_id": [r] * len(ids),
                "i": np.array(ids, "i4"),
                **{k: np.asarray(v, "f4") for k, v in out.items()},
            }
        )
