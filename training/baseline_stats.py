"""T-2 item aggregates. Two passes bound temporary disk usage."""

from tempfile import TemporaryDirectory
from contextlib import ExitStack
from validation import C, pl, OUT, D, N, np, dtype

T = -2 * D
ROOT = OUT / "baseline2"
B = 64
compact = np.dtype([(k, dtype[k]) for k in "itecrl"])


def stats(a):
    # При смене метаданных использую последние известные на дату среза.
    age = T - C("t")
    w = C("e").replace_strict({0: 1, 1: 3, 2: 6}, return_dtype=pl.Int32)
    return (
        a.filter(C("t") < T)
        .sort("t", "c", "r", "l")
        .group_by("i")
        .agg(
            C("c", "r", "l").last(),
            ((age <= D) & (C("e") == 0)).sum().alias("pop"),
            ((age <= D // 4) & (C("e") == 0)).sum().alias("v6"),
            (w * (-age.cast(pl.Float64) / D).exp()).sum().cast(pl.Float32).alias("decay"),
        )
        .with_columns(((C("v6") + 2) / (C("pop") / 4 + 2)).cast(pl.Float32).alias("trend"))
    )


def main():
    ROOT.mkdir(exist_ok=True)
    for start in [0, B // 2]:
        with TemporaryDirectory(dir=ROOT) as temp:
            with ExitStack() as stack:
                files = [stack.enter_context(open(f"{temp}/{j}", "wb")) for j in range(B // 2)]
                for j in range(N):
                    a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
                    mask = (a["t"] < T) & ((a["i"] % B) // (B // 2) == start // (B // 2))
                    z = a[list("itecrl")][mask].astype(compact)
                    ix = z["i"] % (B // 2)
                    cuts = np.cumsum(np.bincount(ix, minlength=B // 2))[:-1]
                    for h, x in zip(files, np.split(z[np.argsort(ix, kind="stable")], cuts)):
                        h.write(x.tobytes())
                print("partitioned", start, flush=True)
            for k in range(B // 2):
                data = pl.DataFrame(np.fromfile(f"{temp}/{k}", dtype=compact))
                stats(data).write_parquet(ROOT / f"items{start + k}.parquet")
                del data
                if k % 8 == 0:
                    print("bucket", start + k, flush=True)


if __name__ == "__main__":
    main()
