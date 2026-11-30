import asyncio
import time
from types import SimpleNamespace

import pytest

from service.agentic.config import AgenticSettings
from service.agentic.evidence import requirements
from service.agentic.graph import candidate_match, AgenticGraphStore
from service.agentic.scoped_retriever import AgenticRetriever
from service.agentic.retrieval import CommentPipeline
from service.agentic.budget import RequestBudget
from service.routing import ResolvedFilters


def settings(**kwargs):
    return AgenticSettings(_env_file=None,deepseek_api_key='synthetic-test',neo4j_password='synthetic-test',**kwargs)


class Ranker:
    def __init__(self):self.calls=[]
    async def rank(self,q,items):
        self.calls.append([c['comment_id'] for c in items])
        return [{**c,'rerank_score':1.0} for c in reversed(items)]


def pipeline(initial,extra,*,condition=None,config=None):
    data={c['comment_id']:c for c in initial+extra}
    hydrated=[];vector_calls=[];condition_calls=[]
    async def comments(ids):
        hydrated.extend(ids)
        return [dict(data[i]) for i in ids],{}
    async def liked(scope,k):return []
    async def vector(q,scope,k):
        vector_calls.append(k)
        return [{'comment_id':c['comment_id']} for c in (initial if k==20 else initial+extra)]
    async def conditions(scope,req,k):
        condition_calls.append(scope.params())
        return [{'comment_id':c['comment_id']} for c in extra],condition
    retriever=SimpleNamespace(vector=vector)
    if condition is not None:retriever.condition_candidates=conditions
    e=SimpleNamespace(settings=config or settings(),graph=SimpleNamespace(comments=comments,liked_candidates=liked),retriever=retriever)
    ranker=Ranker()
    return CommentPipeline(e,ranker),ranker,hydrated,vector_calls,condition_calls


def comment(cid,text='合成评论'):
    return {'comment_id':cid,'text':text,'movie':'电影甲'}


async def search(p,question,strategy='hybrid',*,allow_condition=False):
    trace=[]
    result=await p.search(question,ResolvedFilters(movies=['电影甲']),strategy,5,requirements(question,5),
        RequestBudget(time.monotonic()+90),trace,allow_condition=allow_condition)
    return result,trace


@pytest.mark.asyncio
async def test_repeated_candidates_scored_and_hydrated_once_with_stable_ties():
    p,r,hydrated,_,_=pipeline([comment('a')],[comment('b')])
    (selected,gate,_),trace=await search(p,'找两条评论')
    assert [c['comment_id'] for c in selected]==['a','b']
    assert r.calls==[['a'],['b']] and hydrated==['a','b']
    assert gate['state']=='OK'
    assert [t['reused_count'] for t in trace if t['stage']=='Rerank']==[0,1]
    await search(p,'找两条评论')
    assert r.calls==[['a'],['b'],['a'],['b']]  # no global cache


@pytest.mark.asyncio
async def test_conditions_recover_outside_vector_pool_and_preserve_scope():
    p,r,_,vc,cc=pipeline([comment('a','普通评价')],[comment('b','剧情单薄但演员撑起了电影')],
                        condition={'available':True,'exhaustive':True})
    (selected,gate,_),trace=await search(p,'找一条同一条里既说剧情单薄，又说演员撑起电影的评论')
    assert [c['comment_id'] for c in selected]==['b'] and gate['state']=='OK'
    assert r.calls==[['b']] and vc==[20]
    assert cc[0]['movies']==['电影甲']
    assert any(t.get('source')=='conditions' for t in trace)


@pytest.mark.asyncio
async def test_forced_vector_does_not_use_condition_channel_but_agent_can():
    for allow in (False,True):
        p,_,_,_,cc=pipeline([], [comment('b','包含特定词')],condition={'available':True,'exhaustive':True})
        await search(p,'找一条原文包含“特定词”的评论','vector',allow_condition=allow)
        assert bool(cc)==allow


@pytest.mark.asyncio
async def test_exhausted_condition_pool_stops_without_pointless_vector_retry():
    p,r,_,vc,_=pipeline([], [comment('b','特定词')],condition={'available':True,'exhaustive':True})
    (selected,gate,_),trace=await search(p,'找三条原文包含“特定词”的评论')
    assert len(selected)==1 and gate['decision']=='partial' and vc==[20]
    assert trace[-1]['stop_reason']=='condition_pool_exhausted'


@pytest.mark.asyncio
async def test_reflect_off_does_not_invoke_condition_complement():
    p,_,_,vc,cc=pipeline([], [comment('b','特定词')],condition={'available':True,'exhaustive':True},
                        config=settings(agentic_reflect_enabled=False))
    (selected,_,_),_=await search(p,'找一条原文包含“特定词”的评论')
    assert not selected and not cc and vc==[20]


@pytest.mark.asyncio
async def test_retry_rerank_timeout_preserves_verified_initial_evidence():
    p,r,_,_,_=pipeline([comment('a')],[comment('b')])
    original=r.rank
    async def fail_second(q,items):
        if items[0]['comment_id']=='b':raise TimeoutError()
        return await original(q,items)
    r.rank=fail_second
    (selected,gate,_),_=await search(p,'找两条评论')
    assert [c['comment_id'] for c in selected]==['a']
    assert gate['decision']=='partial' and gate['stop_reason']=='time_budget'


@pytest.mark.asyncio
async def test_initial_rerank_timeout_is_not_reported_as_no_matching_data():
    p,r,_,_,_=pipeline([comment('a')],[])
    async def fail(q,items):raise TimeoutError()
    r.rank=fail
    (selected,gate,_),_=await search(p,'找一条评论')
    assert not selected and gate['stop_reason']=='time_budget'


@pytest.mark.parametrize('scope,seed',[
    (ResolvedFilters(movies=['甲'],topics=['主题']), 'm:Movie'),
    (ResolvedFilters(topics=['主题'],sentiment='负面'),'t:Topic'),
    (ResolvedFilters(sentiment='负面'),'s:Sentiment'),
    (ResolvedFilters(emotion='愤怒'),'e:Emotion'),
    (ResolvedFilters(emotions=['愤怒','失望']),'e:Emotion')])
def test_scope_seed_is_entity_first(scope,seed):
    assert seed in candidate_match(scope)
    assert 'WITH DISTINCT c' in candidate_match(scope)


@pytest.mark.asyncio
async def test_condition_literal_is_parameterized_and_cap_not_claimed_exhaustive():
    captured=[]
    literal="x' RETURN 1 //"
    async def run(q,params):
        captured.append((q,params))
        return [dict(comment_id=f'c_{i}',text=literal) for i in range(41)]
    retriever=AgenticRetriever(settings(agentic_condition_scan_limit=40),SimpleNamespace(run=run),None)
    scope=ResolvedFilters(topics=['音乐'],sentiment='负面',date_from='2010-01-01',min_star=2)
    candidates,info=await retriever.condition_candidates(scope,requirements(f'找一条原文包含“{literal}”的评论',5))
    q,params=captured[0]
    assert literal not in q and params['required_literal']==literal
    assert all(s in q for s in ('$filter_topics','$filter_sentiment','$filter_date_from','$filter_min_star'))
    assert len(candidates)==40 and not info['exhaustive'] and params['scan_limit']==41


@pytest.mark.asyncio
async def test_condition_negation_rechecked_with_original_python_predicate():
    async def run(q,params):
        return [dict(comment_id='bad',text='演技并不好，剧情松散'),
                dict(comment_id='good',text='演技好，剧情松散')]
    r=AgenticRetriever(settings(),SimpleNamespace(run=run),None)
    req=requirements('找一条既说剧情松散，又说演技好的评论',5)
    items,info=await r.condition_candidates(ResolvedFilters(),req)
    assert [x['comment_id'] for x in items]==['good'] and info['exhaustive']
