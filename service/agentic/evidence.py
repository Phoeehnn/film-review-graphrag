"""Task coverage checks, distinct from answer generation and rank scoring.

These conservative checks do not claim general semantic entailment. Unsupported
multi-clause requests are surfaced as uncertain rather than marked satisfied.
"""
import re
from dataclasses import dataclass, field

from .statistical_intent import needs_statistics, intent_text


@dataclass
class Requirements:
    count: int = 1
    statistics: bool = False
    comments: bool = True
    same_comment: bool = False
    facets: list[str] = field(default_factory=list)
    literal: str | None = None
    uncertain: bool = False
    monthly: bool = False
    causal_proof: bool = False


NUMBERS = dict(zip('一二两三四五六七八九十',(1,2,2,3,4,5,6,7,8,9,10)))
FACETS = {
    'plot_thin': (r'(?:剧情|情节|故事|剧本).{0,5}(?:单薄|薄弱)',
                  r'(?:剧情|情节|故事|剧本).{0,8}(?:单薄|薄弱)'),
    'acting_carries': (r'(?:演员|表演|演技|影帝|老戏骨).{0,10}(?:撑起|撑住|挽救|弥补)',
                       r'(?:演员|表演|演技|影帝|老戏骨|两个人).{0,12}(?:撑起|撑住|挽救|弥补)'),
    'plot_loose': (r'剧情.{0,5}(?:松散|拖沓)|叙事.{0,5}(?:松散|拖沓)',
                   r'(?:剧情|叙事|故事|节奏).{0,8}(?:松散|拖沓|拖拉|散乱)'),
    'acting_good': (r'演技.{0,5}(?:好|不错|出色)|演.{0,3}得.{0,3}(?:好|不错)|表演.{0,5}(?:好|出色)',
                    r'(?:演技|表演).{0,8}(?:好|不错|出色|精彩|自然|在线)|演得.{0,4}(?:好|不错)'),
}


def requests_comment_explanation(question):
    return bool(re.search(r'评论.{0,6}(?:解释|举例|例子)|(?:找|给|附|结合|列).{0,12}(?:评论|原文|影评)|为什么|原因',intent_text(question)))


def requirements(question, top_k):
    match = re.search(r'(?:找|给|列|至少|需要|提供|举).{0,5}?([0-9]+|[一二两三四五六七八九十])\s*条',question)
    count = (int(match[1]) if match[1].isdigit() else NUMBERS[match[1]]) if match else 1
    statistical = needs_statistics(question)
    comments = not statistical or requests_comment_explanation(question)
    same = bool(re.search(r'同时|既.{0,30}又|同一条|一条.{0,35}(?:并且|但是|但|却|不过|然而)',question))
    facets = [name for name,(query,_) in FACETS.items() if re.search(query,question)]
    literal = re.search(r'(?:原文包含|必须包含|逐字包含)[“「"]([^”」"]+)[”」"]',question)
    return Requirements(count=count,statistics=statistical,comments=comments,same_comment=same,
        facets=facets,literal=literal[1] if literal else None,
        uncertain=same and len(facets)<2 and not literal,monthly=bool(re.search(r'按月|每月|月度',question)),
        causal_proof=bool(re.search(r'证明|证实|确定',question) and re.search(r'导致|因果|造成',question)))


def facet_supported(name, text):
    for match in re.finditer(FACETS[name][1],text):
        context=text[max(0,match.start()-3):match.end()]
        if not re.search(r'不(?!错)|没|并非|谈不上|算不上',context):return True
    return False


def comment_supported(comment, req):
    text=comment.get('text','')
    if req.literal and req.literal not in text:return False
    if req.same_comment and req.facets:
        return all(facet_supported(f,text) for f in req.facets)
    return True


def assess(req, comments, scope, aggregates=(), graph_kind=None, check_stats=True):
    if req.causal_proof:
        return {'state':'UNSUPPORTED','missing':['causal_design'],'retry':False,'decision':'refused'}
    if check_stats and req.statistics and graph_kind=='failed':
        return {'state':'QUERY_ERROR','missing':['aggregate'],'retry':False,'decision':'partial'}
    if check_stats and req.statistics and not aggregates:
        return {'state':'UNSUPPORTED','missing':['aggregate'],'retry':False,'decision':'refused'}
    if check_stats and req.statistics and graph_kind=='empty':
        return {'state':'VALID_EMPTY','missing':[],'retry':False,'decision':'answered'}
    if check_stats and req.statistics:
        values=[];keys=[]
        def visit(value):
            if isinstance(value,dict):
                keys.extend(value)
                for v in value.values():visit(v)
            elif isinstance(value,list):
                for v in value:visit(v)
            elif isinstance(value,str):values.append(value)
        for e in aggregates:visit(e.data.get('rows',[]))
        missing=[]
        if any(e.data.get('truncated') for e in aggregates):missing.append('aggregate_row_limit')
        if len(scope.movies)>1 and any(not any(m in v for v in values) for m in scope.movies):missing.append('aggregate_movie_coverage')
        if req.monthly and not any(re.search(r'month|月份|年月|月度',k,re.I) for k in keys):missing.append('monthly_aggregation')
        if missing:return {'state':'RETRIEVAL_MISS','decision':'partial','retry':False,'missing':missing}
    if not req.comments:
        return {'state':'OK','missing':[],'retry':False,'decision':'answered'}
    unique={c['comment_id']:c for c in comments}
    valid=[c for c in unique.values() if comment_supported(c,req)]
    covered={c.get('movie') for c in valid}
    missing_movies=[m for m in scope.movies if not any(m in (name or '') for name in covered)]
    missing=[]
    if len(valid)<req.count:missing.append('comment_count')
    if missing_movies:missing.append('movie_coverage')
    if req.uncertain:missing.append('semantic_coverage_unverified')
    if missing:
        return {'state':'RETRIEVAL_MISS','missing':missing,'missing_movies':missing_movies,
                'required_count':req.count,'supported_count':len(valid),
                'retry':any(x!='semantic_coverage_unverified' for x in missing),
                'decision':'partial' if valid or aggregates else 'refused',
                'basis':'bounded_rules; no calibrated semantic entailment score'}
    return {'state':'OK','missing':[],'retry':False,'decision':'answered',
            'supported_count':len(valid),'basis':'scope/count/coverage; semantic relevance not probability-calibrated'}


def select_comments(ranked, req, scope, top_k):
    supported=[c for c in ranked if comment_supported(c,req)]
    selected=[]
    # Cover each requested movie before filling with remaining ranked evidence.
    for movie in scope.movies:
        match=next((c for c in supported if movie in (c.get('movie') or '') and c not in selected),None)
        if match is not None and len(selected)<top_k:selected.append(match)
    selected.extend(c for c in supported if c not in selected)
    return selected[:top_k]
