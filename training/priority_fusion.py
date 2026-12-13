"""Additional T-2 experiment after reviewing E7. No holdout tuning."""

from baselines import NAMES, ROOT, pl, K
from metrics import evaluate


def priority(history, rrf):
    # После восьми объявлений из истории чередую два из RRF и одно из истории.
    seen = set()
    a, b = iter(history), iter(rrf)
    result = []

    def take(source, count):
        for i in source:
            if i not in seen:
                result.append(i)
                seen.add(i)
                count -= 1
                if count == 0:
                    break

    take(a, 8)
    while len(result) < K:
        n = len(result)
        take(b, 2)
        take(a, 1)
        if len(result) == n:
            break
    return result[:K]


def main():
    def read(name):
        return pl.read_parquet(ROOT / f"{name}.parquet").select(
            "request_id", pl.col("items").alias(name)
        )

    x = read(NAMES[4]).join(read(NAMES[7]), on="request_id")
    preds = {q: priority(h, r) for q, h, r in x.iter_rows()}
    out = pl.DataFrame(
        {"request_id": list(preds), "items": list(preds.values())},
        schema_overrides={"items": pl.List(pl.Int32)},
    )
    out.with_columns(
        pl.int_ranges(pl.col("items").list.len().cast(pl.Int32), 0, -1)
        .cast(pl.List(pl.Float32))
        .alias("scores")
    ).write_parquet(ROOT / "E7b_priority.parquet")


if __name__ == "__main__":
    main()
