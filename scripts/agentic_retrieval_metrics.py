"""Ranking metrics with a common judged pool; never overwrite old metrics."""
import math


def metrics(ranking, relevance, k=5):
    """relevance: complete judged-union mapping for ONE question (0/1/2).

    Refuse missing labels instead of silently treating unjudged docs as negatives.
    All compared methods must receive the same relevance mapping.
    """
    if len(set(ranking))!=len(ranking):raise ValueError('ranking must contain unique IDs')
    if any(x not in relevance for x in ranking[:k]):raise ValueError('unjudged returned document')
    if any(type(v) is not int or v not in (0,1,2) for v in relevance.values()):raise ValueError('grades must be 0/1/2')
    scores=[relevance[x] for x in ranking[:k]]
    def dcg(values):return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(values))
    ideal=dcg(sorted(relevance.values(),reverse=True)[:k])
    relevant=sum(v==2 for v in scores)
    known=sum(v==2 for v in relevance.values())
    return {'p_at_5':relevant/k,'hit_at_5':int(relevant>0),'ndcg_at_5':dcg(scores)/ideal if ideal else None,
            'judged_pool_recall_at_5':relevant/known if known else None,'judged_pool_size':len(relevance)}
