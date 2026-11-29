import pytest

from service.schemas import QueryRequest, Filters, Evidence
from service.routing import ResolvedFilters
from service.safety import sanitize_cypher
from service.agentic.statistics import monthly_plan, monthly_metadata, render_statistics
from service.agentic.evidence import requirements, assess
from service.agentic.fast_path import fast_plan
from tests.test_agentic import engine


@pytest.mark.asyncio
async def test_semantic_example_pronouns_do_not_require_movie_but_real_followup_does():
    e=engine()
    r=await e.query(QueryRequest(question='找几条说法相似的评论：“明知这部片子有缺点，我还是愿意给它五星”。'))
    assert r.evidence_checks['agentic']['gate']['decision']!='needs_clarification'
    assert e.retriever.calls
    r=await e.query(QueryRequest(question='它的平均星级是多少？'))
    assert r.evidence_checks['agentic']['gate']['decision']=='needs_clarification'


def test_monthly_denominator_retains_explicit_filters_and_separates_equal_months():
    scope=ResolvedFilters(movies=['电影甲','电影乙'],sentiment='正面',date_from='2018-01-01')
    request=QueryRequest(question='这两部电影每月正面占比是多少？')
    plan=monthly_plan(request,scope)
    assert 'filter_sentiment' not in plan.parameters
    assert plan.parameters['filter_movies']==['电影甲','电影乙']
    assert plan.parameters['filter_date_from']=='2018-01-01'
    assert sanitize_cypher(plan.query).endswith('LIMIT 50')
    assert monthly_plan(request.model_copy(update={'filters':Filters(sentiment='正面')}),scope).parameters['filter_sentiment']=='正面'
    rows=[dict(movie='电影甲',month=m,total=10,positive_count=2,positive_pct=20.,negative_count=3,negative_pct=30.,total_groups=2)
          for m in ('2018-01','2018-02')]
    meta=monthly_metadata(plan,rows,scope)
    assert len(meta['rate_facts'])==4 and {f['month'] for f in meta['rate_facts']}=={'2018-01','2018-02'}
    assert not meta['truncated']


@pytest.mark.asyncio
async def test_monthly_answer_contains_all_months_without_model_or_comment_search():
    rows=[dict(movie='电影甲',month=m,total=10,positive_count=2,positive_pct=20.,negative_count=3,negative_pct=30.,total_groups=2)
          for m in ('2018-01','2018-02')]
    e=engine(rows=rows)
    r=await e.query(QueryRequest(question='《电影甲》按月份的正面率变化趋势'))
    assert r.status=='ok' and all(m in r.answer for m in ('2018-01','2018-02'))
    assert not e.llm.messages and not e.retriever.calls
    assert r.evidence[0].data['metric']=='monthly_sentiment'


def test_monthly_row_cap_must_not_claim_complete_trend():
    scope=ResolvedFilters(movies=['电影甲'])
    req=QueryRequest(question='电影甲每月正面率')
    rows=[dict(movie='电影甲',month='2018-01',total=1,positive_count=1,positive_pct=100,negative_count=0,negative_pct=0,total_groups=51)]
    meta=monthly_metadata(monthly_plan(req,scope),rows,scope)
    gate=assess(requirements(req.question,5),[],scope,[Evidence(id='g_1',kind='aggregate',source='graph',data={**meta,'rows':rows})],'rows')
    assert gate['decision']=='partial' and 'aggregate_row_limit' in gate['missing']
    assert '不是完整趋势' in render_statistics(meta,rows)


@pytest.mark.asyncio
async def test_basic_information_does_not_require_comment_evidence():
    e=engine(rows=[{'name':'电影甲','total_reviews':10,'avg_star':4}])
    r=await e.query(QueryRequest(question='《电影甲》的基本信息？'))
    assert not e.retriever.calls
    assert 'comment_count' not in r.evidence_checks['agentic']['gate'].get('missing',[])


@pytest.mark.asyncio
async def test_reviewed_neutral_anger_uses_table_but_mixed_intent_keeps_comments():
    e=engine(rows=[{'movie':'电影甲','anger_count':1,'neutral_total':10,'anger_pct':10.}])
    r=await e.query(QueryRequest(question='哪些电影中性评分里隐藏着愤怒？'))
    assert r.status=='ok' and '中性评论中预测愤怒数' in r.answer
    assert not e.retriever.calls and not e.llm.messages
    e=engine(rows=[{'movie':'电影甲','anger_count':1,'neutral_total':10,'anger_pct':10.}])
    await e.query(QueryRequest(question='哪些电影中性评分里隐藏着愤怒？给几条评论解释原因',strategy='hybrid'))
    assert e.retriever.calls


@pytest.mark.asyncio
async def test_emotion_comparison_preserves_every_movie_and_all_seven_rows():
    emotions=['喜爱','感动','惊喜','中性','失望','愤怒','厌恶']
    rows=[dict(movie=m,emotion=emotion,total=70,emotion_count=10,emotion_pct=14.29,
               positive_count=35,negative_count=7,positive_pct=50.,negative_pct=10.)
          for m in ['电影甲','电影乙'] for emotion in emotions]
    e=engine(rows=rows)
    r=await e.query(QueryRequest(question='对比《电影甲》和《电影乙》的情绪指纹'))
    assert r.status=='ok' and not e.llm.messages
    assert r.answer.count('| 电影甲 |')==7 and r.answer.count('| 电影乙 |')==7
    assert '预测情绪' in r.answer


def test_movie_count_fast_path_remains_strict():
    assert fast_plan(QueryRequest(question='数据库中一共有多少部电影？'),ResolvedFilters())
    assert not fast_plan(QueryRequest(question='数据库中一共有多少部电影，哪部最好？'),ResolvedFilters())
    assert not fast_plan(QueryRequest(question='数据库中一共有多少部电影？',strategy='vector'),ResolvedFilters())
