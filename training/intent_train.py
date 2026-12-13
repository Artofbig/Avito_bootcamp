"""Train history scorers on earlier cutoffs only, CPU."""

from intent_features import DEST, KIT, pl, C, np
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = ["age", "views", "fav", "strength", "same", "hist_rank"]
GAPS = ["longest", "average", "final_gap", "gap_rank", "censored"]
RETURNS = [
    "span",
    "sessions",
    "in_last",
    "h1",
    "h6",
    "position",
    "rec_rank",
    "anchor_delta",
    "fav_age",
    "size",
]
FEATURES = {
    "basic": BASE,
    "gaps": BASE + GAPS,
    "returns": BASE + RETURNS,
    "full": BASE + RETURNS + GAPS,
}


def features(d):
    return pl.read_parquet(DEST / f"features{d}.parquet")


def train_frame(d):
    y = (
        pl.read_parquet(KIT / f"y{d}.parquet")
        .select("request_id", i="relevant")
        .explode("i")
        .drop_nulls()
    )
    return (
        features(d)
        .join(y.with_columns(target=pl.lit(1)), on=["request_id", "i"], how="left", validate="m:1")
        .with_columns(C("target").fill_null(0))
    )


def train():
    data = pl.concat([train_frame(4), train_frame(3)])
    val = features(2)
    print("training", data.shape, data["target"].sum(), flush=True)
    pred = val.select("request_id", "i")
    for name, cols in FEATURES.items():

        def X(z):
            return z.select(cols).cast(pl.Float32).to_numpy()

        model = HistGradientBoostingClassifier(
            max_iter=85,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            learning_rate=0.09,
            l2_regularization=2,
            early_stopping=False,
            random_state=42,
        )
        model.fit(X(data), data["target"].to_numpy())
        pred = pred.with_columns(pl.Series(name, model.predict_proba(X(val))[:, 1]))
        print(name, flush=True)
    pred.write_parquet(DEST / "scores.parquet")


if __name__ == "__main__":
    train()
