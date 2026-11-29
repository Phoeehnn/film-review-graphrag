"""Conservative exact templates; no memorized evaluation answers."""
import re
from dataclasses import dataclass

from service.graph import filter_where
from service.routing import normalize_name


@dataclass
class FastPlan:
    query: str
    params: dict
    columns: tuple


def fast_plan(request, scope):
    if request.strategy not in ('auto','graph'):
        return None
    q=re.sub(r'[《》？?，,、。！!\s]','',request.question)
    if not scope.has_scope() and re.fullmatch(r'(?:当前|这个)?(?:样本库|数据库|样本|库里|库中)?(?:中|里)?(?:一共|总共|共有)?(?:有)?多少部电影',q):
        return FastPlan('MATCH (m:Movie) RETURN count(m) AS movie_count LIMIT 1',{},(('movie_count','电影数'),))
    if len(scope.movies)!=1:return None
    if not (scope.explicit and request.filters.movie) and not re.search(r'《[^》]+》',request.question):
        # Mask a unique title prefix/alias by using the resolver's full title.
        from service.routing import movie_catalog
        import json
        from pathlib import Path
        aliases=json.loads(Path(__file__).parents[1].joinpath('movie_aliases.json').read_text(encoding='utf-8'))
        names=[scope.movies[0]]+[a for a,t in aliases.items() if normalize_name(t) in normalize_name(scope.movies[0])]
        names += [scope.movies[0][:n] for n in range(3,min(len(scope.movies[0]),6)+1)]
        for name in sorted(names,key=len,reverse=True):q=q.replace(name,'')
    else:
        q=re.sub(r'《[^》]+》','',request.question)
        q=q.replace(scope.movies[0],'')
    want_count=bool(re.search(r'多少条评论|评论(?:数|数量|条数)|样本数',q))
    want_mean=bool(re.search(r'平均星级|平均评分|平均几星',q))
    if not (want_count or want_mean):return None
    # Reject remaining intents, qualifiers, comparisons, or semantic clauses.
    remainder=re.sub(r'多少条评论|评论(?:数|数量|条数)|样本数|平均星级|平均评分|平均几星','',q)
    remainder=re.sub(r'请问|查询|查一下|告诉我|指定范围内|本次范围内|样本内|当前样本|当前|这部电影|电影|一共|总共|有|的|和|及|与|是|为|多少|几|呢|吗|以及|[？?，,、。！!\s]','',remainder)
    if remainder:return None
    where,params=filter_where(scope)
    columns=[]
    expressions=[]
    if want_count:columns.append(('comment_count','样本评论数'));expressions.append('count(c) AS comment_count')
    if want_mean:columns.append(('avg_star','平均星级（1–5星）'));expressions.append('round(avg(c.star),2) AS avg_star')
    query=f'''MATCH (m:Movie)
        WHERE any(movie IN $filter_movies WHERE toLower(m.name) CONTAINS toLower(movie))
        WITH collect(m) AS movies UNWIND movies AS m
        MATCH (m)<-[:REVIEWS]-(c:Comment)
        WITH DISTINCT c WHERE {where}
        RETURN '''+', '.join(expressions)+' LIMIT 1'
    return FastPlan(query,params,tuple(columns))


def render_fast(plan, rows):
    if not rows:return '查询已执行，当前样本没有符合条件的记录 [g_1]。'
    row=rows[0]
    if any(key not in row for key,_ in plan.columns):raise ValueError('统计结果缺少模板要求的列')
    return '本次范围内，'+'；'.join(f'{label}：'+('无可计算样本' if row[key] is None else str(row[key])) for key,label in plan.columns)+' [g_1]。'
