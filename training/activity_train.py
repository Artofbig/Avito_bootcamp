"""Add activity and smoothed contact rate to the history ranker."""

from intent_train import (
    train_frame,
    features,
    FEATURES,
    DEST,
    pl,
    C,
    np,
    HistGradientBoostingClassifier,
)


def enrich(x, d):
    activity = pl.read_parquet(DEST / f"activity{d}.parquet")
    return x.join(activity, on="i", validate="m:1", how="left", maintain_order="left")


def main():
    x = pl.concat([enrich(train_frame(d), d) for d in (4, 3)])
    z = enrich(features(2), 2)
    cols = FEATURES["full"] + pl.read_parquet(DEST / "activity2.parquet").columns[1:]

    def design(df):
        return df.select(cols).cast(pl.Float32).to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        learning_rate=0.09,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )
    model.fit(design(x), x["target"].to_numpy())
    prob = model.predict_proba(design(z))[:, 1]
    z.select("request_id", "i").with_columns(pl.Series("active_score", prob)).write_parquet(
        DEST / "active_scores.parquet"
    )


if __name__ == "__main__":
    main()
