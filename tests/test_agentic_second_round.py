import json
import time
import pytest

from tests.test_agentic import engine
from service.agentic.boundaries import unsupported_request
from service.agentic.nlu import resolve_scope,ClarificationRequired
from service.agentic.evidence import requirements,assess
from service.agentic.agent import AgenticAgentService
from service.schemas import QueryRequest,AgentRequest,Filters
from service.routing import ResolvedFilters
from service.agentic.calibration_fit import fit


@pytest.mark.parametrize('q',[
    '预测电影甲下周的豆瓣评分','电影甲今天新增了多少评论',
    '查询电影甲实时票房','所有科幻电影的平均星级是多少'])
async def test_unsupported_capabilities_stop_before_model_and_tools(q):
    e=engine()
    result=await e.query(QueryRequest(question=q))
    assert result.status=='cannot_answer' and result.model_usage['calls']==0
    assert not e.retriever.calls and not e.llm.messages
    agent=await AgenticAgentService(e).ask(AgentRequest(question=q))
    assert agent.status=='cannot_answer' and not agent.tool_calls


def test_review_mentioning_future_is_not_a_forecast_request():
    assert unsupported_request('找表达“明天的票房会更好”的评论') is None
    assert unsupported_request('找谈到票房的影评') is None


def test_ambiguous_title_clarifies_but_exact_chinese_title_is_kept():
    movies=['西游记之大圣归来','西游记女儿国','一条狗的使命 A Dog','一条狗的使命2 A Dog2']
    with pytest.raises(ClarificationRequired):resolve_scope('《西游记》平均星级',Filters(),movies,[])
    assert resolve_scope('《一条狗的使命》平均星级',Filters(),movies,[]).movies==['一条狗的使命 A Dog']


async def test_causal_claim_is_not_rescued_by_more_similar_comments():
    e=engine(responses=[['c_1']])
    result=await e.query(QueryRequest(question='找电影甲的评论，能否证明电影导致所有观众更乐观？',strategy='vector'))
    assert result.status=='insufficient_evidence'
    assert '不能证明' in result.answer and e.llm.stream_calls==0
    assert len(e.retriever.calls)==1
    assert result.evidence_checks['agentic']['gate']['missing']==['causal_design']


def test_threshold_fit_refuses_nonseparable_scores():
    rows=[{'score':float(i),'relevance':i%3} for i in range(80)]
    assert fit(rows)['fit_status']=='no_supported_global_threshold'


def test_threshold_fit_keeps_partial_separate_from_irrelevant():
    rows=[{'score':i,'relevance':0 if i<10 else 1 if i<20 else 2} for i in range(40)]
    result=fit(rows)
    assert result['fit_status']=='candidate_only'
    assert result['low']<12 and result['high']>15
