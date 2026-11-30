import asyncio, json, sys
from types import SimpleNamespace
from service.agentic.config import AgenticSettings
from service.agentic.engine import AgenticEngine
from service.agentic.agent import AgenticAgentService, AgenticToolRegistry
from service.agentic.budget import request_budget
from service.schemas import AgentRequest, QueryRequest
import time

def completion(content='', calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content,tool_calls=calls))])
class FakeLLM:
    def __init__(self): self.calls=0
    async def complete(self,messages,usage,**kwargs):
        self.calls+=1
        if self.calls==1:
            call=SimpleNamespace(id='fixture_call',function=SimpleNamespace(name='search_comments',arguments=json.dumps({'query':'找两条《电影甲》的评论','top_k':2},ensure_ascii=False)))
            return completion(calls=[call])
        return completion('找到两条评论 [c_1] [c_3]。')
class FakeGraph:
    async def comments(self,ids):
        return [dict(comment_id=i,movie='电影甲',text='合成测试文本') for i in ids],{'nodes':[],'relationships':[]}
class FakeRetriever:
    def __init__(self): self.calls=[]
    async def vector(self,q,scope,limit):
        self.calls.append({'limit':limit,'movies':list(scope.movies)})
        ids=['c_1'] if len(self.calls)==1 else ['c_1','c_3']
        return [dict(comment_id=i,similarity=0.9) for i in ids]
class FakeRanker:
    model=True
    async def rank(self,q,items): return [dict(c,rerank_score=1.0) for c in items]
def build_engine():
    settings=AgenticSettings(_env_file=None,deepseek_api_key='synthetic-test-only',neo4j_password='synthetic-test-only')
    e=AgenticEngine(settings,graph=FakeGraph(),encoder=SimpleNamespace(model=True),retriever=FakeRetriever(),llm=FakeLLM(),reranker=FakeRanker())
    e.movies=['电影甲','电影乙'];e.startup_complete=True
    return e

import pytest
from service.schemas import Filters
from service.agentic.nlu import resolve_scope, ClarificationRequired

def test_recovered_agent_uses_final_coverage():
    e=build_engine()
    r=asyncio.run(AgenticAgentService(e).ask(AgentRequest(question='找两条《电影甲》的评论')))
    assert r.status=='ok'
    assert len(r.evidence)==2
    assert r.evidence_checks['agentic']['trace'][-1]['state']=='OK'
    assert r.evidence_checks['agentic']['final_tool_coverages'][0]['decision']=='answered'

def test_unrecovered_agent_stays_partial():
    e=build_engine()
    async def only_one(q,scope,limit):return [dict(comment_id='c_1',similarity=.9)]
    e.retriever.vector=only_one
    r=asyncio.run(AgenticAgentService(e).ask(AgentRequest(question='找两条《电影甲》的评论')))
    assert r.status=='partial'

@pytest.mark.parametrize('question,movie',[
 ('找《不在目录的虚构片名XYZ》的评论',None),
 ('对比《电影甲》和《不在目录的虚构片名XYZ》的评论',None),
 ('找《不在目录的虚构片名XYZ》的评论','电影甲')])
def test_unknown_title_tool_never_retrieves(question,movie):
    e=build_engine()
    async def invoke():
        with request_budget(e.settings,time.monotonic(),90):
            return await AgenticToolRegistry(e).execute('search_comments',{'query':question,'filters':{'movie':movie}},1)
    result=asyncio.run(invoke())
    assert not result['ok'] and result['error']['code']=='NEEDS_CLARIFICATION'
    assert not e.retriever.calls

def test_direct_unknown_title_and_known_scope():
    e=build_engine()
    r=asyncio.run(e.query(QueryRequest(question='找《不在目录的虚构片名XYZ》的评论',strategy='vector')))
    assert r.status=='cannot_answer' and not e.retriever.calls
    assert resolve_scope('找《电影甲》的评论',Filters(),e.movies,e.topics).movies==['电影甲']


def test_agent_paraphrase_cannot_drop_original_same_comment_conditions():
    e=build_engine()
    async def comments(ids):
        texts={'c_1':'剧情平庸，但演技不错','c_3':'剧情松散，但演技不错'}
        return [dict(comment_id=i,movie='电影甲',text=texts[i]) for i in ids],{'nodes':[],'relationships':[]}
    e.graph.comments=comments
    # FakeLLM searches only for two movie comments, dropping both conditions.
    r=asyncio.run(AgenticAgentService(e).ask(AgentRequest(
        question='找两条《电影甲》同一条里既说剧情松散，又说演技不错的评论')))
    assert r.status=='partial' and [x.id for x in r.evidence]==['c_3']
    assert 'c_1' not in r.answer
    coverage=r.evidence_checks['agentic']['original_comment_coverage']
    assert coverage['required_count']==2 and coverage['supported_count']==1 and not coverage['satisfied']


@pytest.mark.parametrize('tool_query,expected',[
    ('找一条评论','kept'),('找一条原文包含“不同词”的评论','conflict')])
def test_original_literal_retained_or_conflicting_tool_rejected(tool_query,expected):
    e=build_engine();seen=[]
    async def search(q,scope,strategy,k,req,*args,**kwargs):
        seen.append(req.literal)
        return [],{'decision':'refused'},[]
    e.comments_pipeline.search=search
    async def invoke():
        registry=AgenticToolRegistry(e,'找一条原文包含“指定词”的评论')
        with request_budget(e.settings,time.monotonic(),90):
            return await registry.execute('search_comments',{'query':tool_query},1)
    result=asyncio.run(invoke())
    if expected=='kept':assert result['ok'] and seen==['指定词']
    else:assert not seen and result['error']['code']=='CONDITION_CONFLICT'
