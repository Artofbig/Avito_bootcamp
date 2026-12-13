from prepare import *


def main():
    f = pq.ParquetFile("data/catalog.parquet")
    a = np.empty((4, f.metadata.num_rows), dtype="i4")
    n = 0
    nulls = dict.fromkeys(f.schema_arrow.names, 0)
    for b in f.iter_batches(200000):
        for j, v in enumerate(b.columns):
            nulls[b.schema.names[j]] += v.null_count
            a[j, n : n + len(b)] = pc.fill_null(v, -2147483648).to_numpy()
        n += len(b)
    a[0].sort()
    np.save(OUT / "ids", a[0])
    stats = dict(rows=n, duplicates=int((a[0, 1:] == a[0, :-1]).sum()), nulls=nulls)
    for j, key in enumerate(["categories", "locations", "regions"], 1):
        stats[key] = len(np.unique(a[j]))
    g = a[1].astype("i8") << 32
    g += a[3]
    del a
    g.sort()
    size = np.diff(np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, n])
    stats.update(
        groups=len(size),
        small=int((size <= 10).sum()),
        quantiles=np.quantile(size, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]).tolist(),
    )
    print(stats)
    (OUT / "catalog.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
