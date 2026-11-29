"""Pure threshold fitting; no review text, labels, files or runtime activation."""


def threshold_candidates(rows):
    points = sorted({r['score'] for r in rows})
    return [points[0] - 1] + [(a + b) / 2 for a, b in zip(points, points[1:])] + [points[-1] + 1]


def fit(rows):
    """Conservative proposal only: never enable a gate from this result alone."""
    positives = [r for r in rows if r['relevance'] == 2]
    lows, highs = [], []
    for threshold in threshold_candidates(rows):
        rejected = [r for r in rows if r['score'] < threshold]
        accepted = [r for r in rows if r['score'] >= threshold]
        if (len(rejected) >= 5 and sum(r['relevance'] == 0 for r in rejected) / len(rejected) >= .9
                and not any(r['relevance'] == 2 for r in rejected)):
            lows.append(threshold)
        if len(accepted) >= 10 and sum(r['relevance'] == 2 for r in accepted) / len(accepted) >= .9:
            highs.append(threshold)
    return {'low': max(lows) if lows else None, 'high': min(highs) if highs else None,
            'sample_count': len(rows), 'full_relevant_count': len(positives),
            'fit_status': 'candidate_only' if lows and highs and max(lows) < min(highs) else 'no_supported_global_threshold',
            'selection_rule': 'low: >=5 rejected, >=90% grade0, no grade2 rejected; high: >=10 accepted, >=90% grade2'}
