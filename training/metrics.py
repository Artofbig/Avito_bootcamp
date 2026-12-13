"""Binary relevance, macro average. Missing predictions count as misses."""

from math import log2


def evaluate(labels, predictions, include_empty=False):
    totals = dict.fromkeys(
        ["ndcg10", "hit10", "recall10", "recall50", "recall100", "recall300"], 0.0
    )
    n = filled = positive = 0
    discounts = [1 / log2(i + 2) for i in range(10)]
    for q, items in labels.items():
        truth = set(items)
        rec = list(predictions.get(q, []))
        if len(set(rec)) != len(rec):
            raise ValueError(f"Duplicate predictions for {q}")
        filled += bool(rec)
        positive += bool(truth)
        if not truth and not include_empty:
            continue
        n += 1
        if not truth:
            continue
        hits = [i for i, x in enumerate(rec[:300]) if x in truth]
        totals["ndcg10"] += sum(discounts[i] for i in hits if i < 10) / sum(discounts[: len(truth)])
        totals["hit10"] += any(i < 10 for i in hits)
        for k in (10, 50, 100, 300):
            totals[f"recall{k}"] += sum(i < k for i in hits) / len(truth)
    return dict(
        {key: v / max(n, 1) for key, v in totals.items()},
        evaluated=n,
        positive=positive,
        coverage=filled / max(len(labels), 1),
    )


def by_segment(labels, predictions, segments):
    return {
        name: evaluate({q: labels[q] for q in keys}, predictions) for name, keys in segments.items()
    }
