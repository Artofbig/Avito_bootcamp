"""Partition ten days before T-2 by the same key as the baseline index."""

from contextlib import ExitStack
from baseline_stats import ROOT, OUT, T, D, dtype, N, np, pl, C

CACHE = ROOT / "recall"
event = np.dtype([(k, dtype[k]) for k in "uite"])


def main():
    CACHE.mkdir(exist_ok=True)
    q = pl.read_parquet(ROOT / "cohort.parquet")
    groups = q.select(c="microcat_id", r="region_id").unique()
    with ExitStack() as stack:
        files = [stack.enter_context((CACHE / f"events{j}.bin").open("wb")) for j in range(32)]
        for j in range(N):
            a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
            a = a[(a["t"] < T) & (a["t"] >= T - 10 * D)]
            p = pl.DataFrame(a).join(groups, on=["c", "r"], how="semi")
            z = p.select("u", "i", "t", "e").to_numpy(structured=True)
            assert z.dtype == event
            ix = (p["c"].to_numpy().astype("i8") * 31 + p["r"].to_numpy()) % 32
            for h, x in zip(
                files,
                np.split(
                    z[np.argsort(ix, kind="stable")], np.cumsum(np.bincount(ix, minlength=32))[:-1]
                ),
            ):
                h.write(x.tobytes())
            if j % 32 == 0:
                print(j, flush=True)


if __name__ == "__main__":
    main()
