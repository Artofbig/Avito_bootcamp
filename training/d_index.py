from validation import OUT, D, N, dtype, pl, np, C, fold, Path
from finalize import last
from intent_features import queries
from contextlib import ExitStack

P = OUT / "stage_d"
P.mkdir(exist_ok=True)
B = 256


def split_items():
    path = P / "item"
    path.mkdir(exist_ok=True)
    if (path / "ready").exists():
        return
    with ExitStack() as stack:
        fs = [stack.enter_context((path / str(j)).open("wb")) for j in range(B)]
        for j in range(N):
            a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
            k = a["i"] % B
            for f, z in zip(
                fs,
                np.split(
                    a[np.argsort(k, kind="stable")], np.bincount(k, minlength=B).cumsum()[:-1]
                ),
            ):
                f.write(z.tobytes())
            if j % 32 == 0:
                print("split", j, flush=True)
    (path / "ready").touch()


def index(d):
    root = P / f"day{d}"
    root.mkdir(exist_ok=True)
    if (root / "ready").exists():
        return
    q = queries(d)
    T = -d * D
    groups = q.select(c="microcat_id", r="region_id").unique()
    # Разбиваю историю по объявлениям, чтобы обрабатывать её частями.
    with ExitStack() as stack:
        fs = [stack.enter_context((root / str(j)).open("wb")) for j in range(B)]
        for j in range(B):
            a = np.fromfile(P / "item" / str(j), dtype=dtype)
            a = pl.DataFrame(a[a["t"] < T])
            meta = (
                a.sort("t", "c", "r", "l")
                .unique("i", keep="last")
                .select("i", "c", "r", "l")
                .join(groups, on=["c", "r"], how="semi")
            )
            z = a.select("u", "i", "t", "e").join(meta, on="i").to_numpy(structured=True)
            assert z.dtype == dtype
            k = (z["c"].astype("i8") * 31 + z["r"]) % B
            for f, b in zip(
                fs,
                np.split(
                    z[np.argsort(k, kind="stable")], np.bincount(k, minlength=B).cumsum()[:-1]
                ),
            ):
                if len(b):
                    f.write(b.tobytes())
            if j % 64 == 0:
                print(d, j, flush=True)
    (root / "ready").touch()


if __name__ == "__main__":
    split_items()
    for d in [4, 3, 2]:
        index(d)
