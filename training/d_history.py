"""Auxiliary history probabilities, trained strictly before each cutoff."""

from d_index import *
from intent_features import build, DEST
from intent_train import FEATURES, train_frame, features, HistGradientBoostingClassifier


def earlier():
    if (P / "features5.parquet").exists():
        return
    rows = []
    events = []
    for j in range(32):
        a = np.fromfile(OUT / f"{j}.bin", dtype=dtype)
        # Так сокращаю выборку для разметки. В признаки будущие сообщения не попадают.
        buyers = np.unique(a["u"][(a["t"] >= -5 * D) & (a["t"] < -4 * D) & (a["e"] == 2)])
        x = pl.DataFrame(a[(a["t"] < -4 * D) & np.isin(a["u"], buyers, kind="sort")]).sort(
            "u", "t", "i", "e"
        )
        q = last(fold(x, -5 * D)).filter(C("relevant").list.len() > 0)
        rows.append(q)
        events.append(
            x.filter(C("t") < -5 * D).join(
                q.select("user_id").unique(), left_on="u", right_on="user_id", how="semi"
            )
        )
    q = pl.concat(rows)
    q.select("request_id", "relevant").write_parquet(P / "y5.parquet")
    build(5, q, pl.concat(events), P)


def main():
    earlier()
    y = pl.read_parquet(P / "y5.parquet").select("request_id", i="relevant").explode("i")
    train = (
        pl.read_parquet(P / "features5.parquet")
        .join(y.with_columns(target=pl.lit(1)), on=["request_id", "i"], how="left", validate="m:1")
        .with_columns(C("target").fill_null(0))
    )
    for day in [4, 3]:
        if day == 3:
            train = train_frame(4)
        val = features(day)

        def X(z):
            return z.select(FEATURES["full"]).cast(pl.Float32).to_numpy()

        model = HistGradientBoostingClassifier(
            max_iter=85,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            learning_rate=0.09,
            l2_regularization=2,
            early_stopping=False,
            random_state=42,
        )
        model.fit(X(train), train["target"].to_numpy())
        prob = model.predict_proba(X(val))[:, 1]
        print(day, len(train), train["target"].sum(), len(prob), flush=True)
        val.select("request_id", "i").with_columns(pl.Series("active_score", prob)).write_parquet(
            P / f"prob{day}.parquet"
        )
    pl.read_parquet(DEST / "active_scores.parquet").write_parquet(P / "prob2.parquet")


if __name__ == "__main__":
    main()
