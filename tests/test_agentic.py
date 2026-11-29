import asyncio
import json
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from service.schemas import QueryRequest, AgentRequest, Evidence, Filters
from service.routing import ResolvedFilters
from service.cypher_repair import run_with_repair
from service.llm import Usage
from service.agentic.budget import RequestBudget, BudgetExceeded, CURRENT, request_budget
from service.agentic.config import AgenticSettings
from service.agentic.engine import AgenticEngine
from service.agentic.api import create_agentic_app
from service.agentic.agent import AgenticAgentService, AgenticToolRegistry
from service.agentic.evidence import requirements, assess, select_comments
from service.agentic.fast_path import fast_plan
from service.agentic.rerank import LocalReranker
from scripts.agentic_retrieval_metrics import metrics
from tests.test_service import FakeLLM, FakeGraph, completion, tool


def config(**kwargs):
    return AgenticSettings(_env_file=None,deepseek_api_key='test',neo4j_password='test',**kwargs)


class Ranker:
    model=True
    async def rank(self,q,items):
        return sorted([{**c,'rerank_score':float(c.get('quality',1))} for c in items],
                      key=lambda c:-c['rerank_score'])


class Graph(FakeGraph):
    def __init__(self,rows=None,comments=None):
        super().__init__(rows)
        self.data=comments or {
            'c_1':{'comment_id':'c_1','movie':'电影甲','text':'有希望的故事','quality':1},
            'c_2':{'comment_id':'c_2','movie':'电影乙','text':'演技出色，剧情松散','quality':2},
            'c_3':{'comment_id':'c_3','movie':'电影甲','text':'剧情松散但演技出色','quality':3}}
    async def comments(self,ids):
        return [dict(self.data[i]) for i in ids if i in self.data],{'nodes':[],'relationships':[]}
    async def ready(self):return {'ready':True}
    async def run(self,q,params=None):return self.rows


class Retriever:
    def __init__(self,responses=None):
        self.calls=[]
        self.responses=responses or [['c_1'],['c_1','c_3']]
    async def vector(self,q,scope,limit):
        self.calls.append((q,scope.params(),limit))
        response=self.responses[min(len(self.calls)-1,len(self.responses)-1)]
        if isinstance(response,Exception):raise response
        return [{'comment_id':i,'similarity':.9} for i in response]


class AnswerLLM(FakeLLM):
    async def stream(self,messages,usage):
        self.messages.append(messages);self.stream_calls+=1
        yield '两条评论都支持这个观点 [c_1] [c_3]。'


def engine(*,rows=None,comments=None,responses=None,**settings):
    e=AgenticEngine(config(**settings),graph=Graph(rows,comments),encoder=SimpleNamespace(model=True),
        retriever=Retriever(responses),llm=AnswerLLM(),reranker=Ranker())
    e.movies=['电影甲','电影乙'];e.startup_complete=True
    return e


@pytest.mark.asyncio
async def test_fast_path_uses_real_rows_without_any_llm():
    e=engine(rows=[{'comment_count':786,'avg_star':3.32}])
    r=await e.query(QueryRequest(question='《电影甲》有多少条评论，平均星级多少？'))
    assert r.status=='ok' and '786' in r.answer and '3.32' in r.answer
    assert r.execution_paths==['fast_graph'] and e.llm.messages==[]
    assert r.model_usage['calls']==0 and e.graph.generated_calls==1


def test_fast_template_rejects_complex_intents_and_forced_vector():
    scope=ResolvedFilters(movies=['电影甲'])
    assert fast_plan(QueryRequest(question='《电影甲》有多少条评论，为什么大家喜欢？'),scope) is None
    assert fast_plan(QueryRequest(question='《电影甲》平均星级',strategy='vector'),scope) is None
    assert fast_plan(QueryRequest(question='《电影甲》有多少条评论，正面占比呢'),scope) is None


@pytest.mark.asyncio
async def test_legal_empty_does_not_retrieve_or_rewrite():
    e=engine(rows=[],agentic_fast_path_enabled=False)
    r=await e.query(QueryRequest(question='哪些电影评论数超过一百万',strategy='hybrid'))
    assert r.status=='no_results' and r.evidence_checks['agentic']['gate']['state']=='VALID_EMPTY'
    assert e.retriever.calls==[] and len(r.cypher_attempts)<=1


@pytest.mark.asyncio
async def test_force_vector_statistics_refuses_without_graph_or_model():
    e=engine()
    r=await e.query(QueryRequest(question='多少部电影',strategy='vector'))
    assert r.status=='insufficient_evidence'
    assert e.graph.generated_calls==0 and not e.llm.messages and not e.retriever.calls


@pytest.mark.asyncio
async def test_rerank_recovers_candidate_below_top_five():
    comments={f'c_{i}':{'comment_id':f'c_{i}','text':'有希望','movie':'电影甲','quality':i} for i in range(1,21)}
    e=engine(comments=comments,responses=[list(comments)])
    r=await e.query(QueryRequest(question='找《电影甲》的评论',strategy='vector'))
    assert [x.id for x in r.evidence][:5]==['c_20','c_19','c_18','c_17','c_16']
    assert e.retriever.calls[0][2]==20


@pytest.mark.asyncio
async def test_reflect_recovers_count_and_does_not_relax_filters():
    e=engine()
    r=await e.query(QueryRequest(question='找两条《电影甲》的评论',strategy='vector'))
    assert len(r.evidence)==2
    assert [c[2] for c in e.retriever.calls]==[20,40]
    assert e.retriever.calls[0][1]==e.retriever.calls[1][1]
    assert r.evidence_checks['agentic']['budget']['corrections']==1


@pytest.mark.asyncio
async def test_reflect_off_preserves_initial_pool():
    e=engine(agentic_reflect_enabled=False)
    r=await e.query(QueryRequest(question='找两条《电影甲》的评论',strategy='vector'))
    assert len(e.retriever.calls)==1 and r.status=='partial'
    assert r.evidence_checks['agentic']['gate']['supported_count']==1


@pytest.mark.asyncio
async def test_missing_movie_retry_is_narrowed_and_preserves_both_movies():
    e=engine(responses=[['c_1'],['c_2']])
    r=await e.query(QueryRequest(question='找《电影甲》和《电影乙》的评论',strategy='vector',top_k=2))
    assert {x.data['movie'] for x in r.evidence}=={'电影甲','电影乙'}
    assert e.retriever.calls[1][1]['movies']==['电影乙']


@pytest.mark.asyncio
async def test_infrastructure_failure_does_not_consume_semantic_retry():
    e=engine(responses=[ConnectionError('database down')])
    r=await e.query(QueryRequest(question='找《电影甲》的评论',strategy='vector'))
    assert r.status=='error' and len(e.retriever.calls)==1
    assert r.evidence_checks['agentic']['budget']['corrections']==0


def test_same_comment_and_conditions_cannot_be_split_across_documents():
    req=requirements('找两条同时认为剧情松散但演技不错的评论',5)
    candidates=[{'comment_id':'c_1','text':'剧情松散','movie':'甲'},
                {'comment_id':'c_2','text':'演技不错','movie':'甲'},
                {'comment_id':'c_3','text':'剧情松散，演技不错','movie':'甲'},
                {'comment_id':'c_4','text':'剧情松散，演技不算好','movie':'甲'}]
    selected=select_comments(candidates,req,ResolvedFilters(),5)
    assert [c['comment_id'] for c in selected]==['c_3']
    gate=assess(req,selected,ResolvedFilters())
    assert gate['decision']=='partial' and gate['retry']


def test_unknown_semantic_conjunction_not_marked_verified():
    req=requirements('同时表达宿命与自由的评论',5)
    gate=assess(req,[{'comment_id':'c_1','text':'一般','movie':'甲'}],ResolvedFilters())
    assert gate['decision']=='partial' and 'semantic_coverage_unverified' in gate['missing']


@pytest.mark.asyncio
async def test_wrong_scope_is_fatal_not_silently_removed():
    e=engine(responses=[['c_2']])
    r=await e.query(QueryRequest(question='找《电影甲》的评论',strategy='vector'))
    assert r.status=='error' and e.llm.stream_calls==0


@pytest.mark.asyncio
async def test_sse_never_emits_unchecked_invalid_citation():
    e=engine(responses=[['c_1']])
    class BadAnswer(AnswerLLM):
        async def stream(self,messages,usage):yield '有依据 [c_999999]'
    e.llm=BadAnswer()
    events=[x async for x in e.events(QueryRequest(question='找《电影甲》的评论',strategy='vector'))]
    assert not any(x['event']=='delta' for x in events)
    assert events[0]['event']=='progress' and events[-1]['event']=='done'
    assert '[c_999999]' not in events[-1]['data']['answer']


def test_shared_budget_atomic_and_request_local():
    budget=RequestBudget(time.monotonic()+5,max_model_calls=2)
    def attempt(_):
        try:budget.reserve_model(1);return True
        except BudgetExceeded:return False
    with ThreadPoolExecutor(8) as pool:assert sum(pool.map(attempt,range(20)))==2
    with request_budget(config(),time.monotonic(),90) as outer:
        with request_budget(config(),time.monotonic(),120) as inner:
            assert outer is inner
    assert CURRENT.get() is None


@pytest.mark.asyncio
async def test_cypher_and_semantic_share_two_corrections():
    b=RequestBudget(time.monotonic()+5,max_corrections=2)
    b.reserve_correction('semantic_retrieval','first')
    class BrokenGraph:
        async def generated(self,*a,**kw):raise ValueError('syntax error')
    usage=Usage();usage.correction_budget=b
    with pytest.raises(BudgetExceeded):
        await run_with_repair(llm=FakeLLM(),graph=BrokenGraph(),messages=[],usage=usage,filters=Filters(),max_rewrites=2,trace=[],redact=str)
    assert b.corrections==2


@pytest.mark.asyncio
async def test_cpu_cancellation_keeps_worker_slot():
    import threading
    started=threading.Event();finish=threading.Event()
    r=LocalReranker(config())
    def work():started.set();finish.wait(3)
    task=asyncio.create_task(r._worker(work))
    while not started.is_set():await asyncio.sleep(.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert r.lock.locked()
    finish.set()
    for _ in range(100):
        if not r.lock.locked():break
        await asyncio.sleep(.005)
    assert not r.lock.locked()


@pytest.mark.asyncio
async def test_agent_search_uses_shared_reranker():
    e=engine(responses=[['c_1','c_3']])
    with request_budget(e.settings,time.monotonic(),120):
        outcome=await AgenticToolRegistry(e).execute('search_comments',{'query':'找电影甲的评论'},1)
    assert outcome['evidence'][0].id=='c_3'
    assert outcome['coverage']['state']=='OK'


@pytest.mark.asyncio
async def test_forced_agent_keeps_tool_call_path():
    e=engine()
    e.llm=FakeLLM(responses=[completion(tools=[tool('get_movie_overview','{"movie_name":"电影甲"}')]),completion('样本信息 [g_1]')])
    r=await AgenticAgentService(e).ask(AgentRequest(question='电影甲有多少条评论'))
    assert len(r.tool_calls)==1 and r.tool_calls[0]['tool']=='get_movie_overview'
    assert r.evidence_checks['agentic']['execution_mode']=='forced_agent'


def test_metrics_share_union_ideal_and_reject_unjudged():
    labels={'c_1':2,'c_2':2,'c_3':2,'c_4':0,'c_5':0}
    assert metrics(['c_1','c_4','c_5'],labels)['ndcg_at_5'] < metrics(['c_1','c_2','c_3'],labels)['ndcg_at_5']
    with pytest.raises(ValueError):metrics(['c_99'],labels)


def test_experiment_api_fast_path_and_sse(tmp_path):
    e=engine(rows=[{'comment_count':1,'avg_star':4.0}],session_dir=tmp_path)
    with TestClient(create_agentic_app(e,manage_lifecycle=False)) as client:
        from service.agentic import VERSION
        assert client.get('/health').json()['version']==VERSION
        response=client.post('/api/v1/query/stream',json={'question':'《电影甲》有多少条评论，平均星级多少'})
        assert response.status_code==200 and 'event: done' in response.text
        assert 'event: delta' not in response.text


@pytest.mark.asyncio
async def test_timeout_stops_retrieval_without_fallback():
    e=engine(query_timeout=.01)
    async def slow(*a):await asyncio.sleep(.2)
    e.retriever.vector=slow
    r=await e.query(QueryRequest(question='找电影甲的评论',strategy='vector'))
    assert r.status=='timeout'


def test_selected_subgraph_normalizes_actual_database_shapes():
    from service.agentic.retrieval import subgraph_for
    graph=subgraph_for([{'nodes':[{'_element_id':'n1','_labels':['Comment'],'comment_id':'c_1'},
                                 {'_element_id':'n2','_labels':['Movie'],'name':'甲'}],
                        'relationships':[{'_element_id':'r1','_type':'REVIEWS','source':'n1','target':'n2'}]}])
    assert {n['id'] for n in graph['nodes']}=={'n1','n2'}
    assert graph['relationships'][0]['source']=='n1'


def test_nlu_keeps_star_dates_separate_from_semantic_terms():
    from service.agentic.nlu import resolve_scope, ClarificationRequired
    s=resolve_scope('找至少3星、2020-01-01到2020-12-31的希望与自由评论',Filters(),['甲'],[])
    assert s.min_star==3 and s.max_star is None and s.date_from=='2020-01-01' and not s.topics
    with pytest.raises(ClarificationRequired):
        resolve_scope('至少3星的评论',Filters(min_star=5),['甲'],[])


def test_statistics_coverage_does_not_claim_two_movies_from_one_row():
    req=requirements('对比电影甲和电影乙的情绪指纹',5)
    ev=[Evidence(id='g_1',kind='aggregate',source='graph',data={'rows':[{'movie':'电影甲','count':1}]})]
    gate=assess(req,[],ResolvedFilters(movies=['电影甲','电影乙']),ev,'rows')
    assert gate['decision']=='partial' and not gate['retry']


@pytest.mark.asyncio
async def test_query_resets_context_even_when_caller_returns_on_done():
    e=engine(rows=[{'comment_count':1}])
    await e.query(QueryRequest(question='《电影甲》有多少条评论'))
    assert CURRENT.get() is None


def test_positive_rate_definition_does_not_claim_emotion_grouping():
    from service.agentic.statistics_checks import normalize_metric_metadata, check_metric_explanation
    meta=normalize_metric_metadata({'metric':'movie_rates_and_emotions','parameters':{}},
        [{'positive_count':3,'total':10}],ResolvedFilters(sentiment='正面'))
    assert meta['sentiment_source']=='star_derived' and meta['resolved_filters']['sentiment'] is None
    ev=[Evidence(id='g_1',kind='aggregate',source='graph',data=meta)]
    answer,issues=check_metric_explanation('正面评论占比30%，按预测情绪分组统计 [g_1]。',ev)
    assert issues and '按星级派生' in answer


def test_uncalibrated_logits_never_become_probability_refusals():
    from service.agentic.calibration import RelevancePolicy
    candidates=[{'comment_id':'c_1','rerank_score':-100}]
    chosen,meta=RelevancePolicy(config()).apply(candidates)
    assert chosen==candidates and not meta['calibrated']


def test_calibrated_policy_requires_provenance_and_distinguishes_gray(tmp_path):
    from service.agentic.calibration import RelevancePolicy
    path=tmp_path/'calibration.json'
    base={'model_revision':config().agentic_reranker_revision,'max_length':256,'score_domain':'raw_logit',
          'review_status':'reviewed','pair_count':60,'label_source':'test_fixture',
          'development_question_ids':['synthetic'],'low':-3,'high':1}
    path.write_text(json.dumps(base),encoding='utf-8')
    policy=RelevancePolicy(config(agentic_calibration_path=path))
    kept,meta=policy.apply([{'comment_id':'a','rerank_score':-4},{'comment_id':'b','rerank_score':0}])
    assert [c['comment_id'] for c in kept]==['b'] and meta['gray_ids']==['b']
    base['pair_count']=1;path.write_text(json.dumps(base),encoding='utf-8')
    with pytest.raises(ValueError):RelevancePolicy(config(agentic_calibration_path=path))
