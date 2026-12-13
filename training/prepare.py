"""Compact user partitions. Run from project root."""

from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import json

OUT = Path("artifacts")
D = 86400
N = 128
dtype = np.dtype(
    [("u", "i4"), ("i", "i4"), ("t", "i4"), ("e", "u1"), ("c", "i4"), ("r", "i4"), ("l", "i4")]
)
events = ["view", "favorite", "first_text_message"]


def prepare():
    OUT.mkdir(exist_ok=True)
    f = pq.ParquetFile("data/history.parquet")
    files = [open(OUT / f"{j}.bin", "wb") for j in range(N)]
    nulls = dict.fromkeys(f.schema_arrow.names, 0)
    daily = np.zeros((28, 3), dtype=int)
    import pyarrow as pa

    for k, b in enumerate(f.iter_batches(250000, use_threads=False)):
        a = np.empty(len(b), dtype=dtype)
        for key, col in zip(
            "uitecrl",
            [
                "user_id",
                "item_id",
                "event_time_offset_us",
                "event_type",
                "microcat_id",
                "region_id",
                "location_id",
            ],
        ):
            v = b.column(col)
            nulls[col] += v.null_count
            if key == "e":
                v = pc.index_in(v, value_set=pa.array(events, type=v.type))
                assert v.null_count == 0
            elif key == "t":
                v = v.to_numpy()
                assert not (v % 1000000).any()
                v = v // 1000000
            elif v.null_count:
                assert key in "crl", col
                v = pc.fill_null(v, -2147483648)
            a[key] = v
        daily += np.bincount((28 + a["t"] // D) * 3 + a["e"], minlength=84).reshape(28, 3)
        p = a["u"] % N
        order = np.argsort(p, kind="stable")
        for h, x in zip(files, np.split(a[order], np.cumsum(np.bincount(p, minlength=N))[:-1])):
            h.write(x.tobytes())
        if k % 50 == 0:
            print(k, flush=True)
    for h in files:
        h.close()
    (OUT / "history.json").write_text(json.dumps(dict(nulls=nulls, daily=daily.tolist())))


if __name__ == "__main__":
    prepare()
