import pytest

from service.agentic.evidence import requirements
from service.agentic.nlu import resolve_scope
from service.agentic.statistical_intent import statistical_kind
from service.agentic.statistics import distribution_plan
from service.routing import ResolvedFilters
from service.safety import sanitize_cypher
from service.schemas import QueryRequest, Filters
from tests.test_agentic import engine


@pytest.mark.parametrize('question,kind',[
    ('大家看《电影甲》主要是什么情绪？','emotions'),
    ('《电影甲》的负面情绪主要是哪些？','negative_emotions'),
    ('《电影甲》的观众主要讨论哪些话题？','topics'),
    ('哪些电影在喜剧主题下评价最好？','topic_movie_rating'),
    ('音乐相关主题下哪些电影最受欢迎？','topic_movie_count'),
    ('青春相关主题的评论集中在哪些电影？','topic_movie_count'),
    ('《电影乙》主要讨论哪些主题？','topics'),
])
def test_statistics_paraphrases_have_a_scoped_safe_plan(question,kind):
    request=QueryRequest(question=question)
    scope=ResolvedFilters(movies=['电影甲','电影乙'],topics=['某个主题'],date_to='2018-01-01',min_star=2)
    plan=distribution_plan(request,scope)
    assert statistical_kind(question)==kind and requirements(question,5).statistics
    assert not requirements(question,5).comments
    assert plan.parameters['filter_movies']==scope.movies
    assert plan.parameters['filter_topics']==scope.topics
    assert plan.parameters['filter_date_to']=='2018-01-01' and plan.parameters['filter_min_star']==2
    assert sanitize_cypher(plan.query)


@pytest.mark.parametrize('example',[
    '“主要是什么情绪，哪些电影评分最高”',
    '「音乐主题哪些电影最受欢迎」',
    '"大家主要讨论哪些话题"',
])
def test_quoted_retrieval_examples_do_not_become_statistics(example):
    req=requirements('找几条表达类似'+example+'的评论',5)
    assert not req.statistics and req.comments


@pytest.mark.asyncio
async def test_auto_statistics_and_forced_vector_never_silently_swap_routes():
    rows=[dict(movie='电影甲',emotion='感动',emotion_count=7,total=10,emotion_pct=70)]
    e=engine(rows=rows)
    result=await e.query(QueryRequest(question='《电影甲》主要是什么情绪？'))
    assert result.strategy=='graph' and result.status=='ok'
    assert '70' in result.answer and 'g_1' in result.answer
    assert not e.llm.messages and not e.retriever.calls
    e=engine(rows=rows)
    result=await e.query(QueryRequest(question='《电影甲》主要是什么情绪？',strategy='vector'))
    assert result.strategy=='vector' and result.status=='insufficient_evidence'
    assert e.graph.generated_calls==0 and not e.llm.messages


@pytest.mark.asyncio
async def test_statistics_with_explanation_still_retrieves_comment_evidence():
    e=engine(rows=[dict(movie='电影甲',emotion='感动',emotion_count=7,total=10,emotion_pct=70)])
    result=await e.query(QueryRequest(question='《电影甲》主要是什么情绪？给几条评论解释原因。'))
    assert result.strategy=='hybrid' and e.retriever.calls
    assert any(e.kind=='aggregate' for e in result.evidence)


def test_negative_emotion_is_not_negative_star_sentiment():
    req=QueryRequest(question='《电影甲》的负面情绪主要是哪些？',filters=Filters(sentiment='正面'))
    scope=resolve_scope(req.question,req.filters,['电影甲'],[])
    plan=distribution_plan(req,scope)
    assert plan.parameters['filter_sentiment']=='正面'
    assert plan.parameters['negative_emotions']==['失望','愤怒','厌恶']
    assert '低星' in plan.definition


@pytest.mark.asyncio
async def test_zero_denominator_and_zero_numerator_have_different_answers():
    q=QueryRequest(question='指定范围内正面评论占比是多少？',filters=Filters(movie='电影甲',date_to='2004-12-31'))
    for total,status,word in [(0,'no_results','不可计算'),(10,'ok','| 0.0 |')]:
        e=engine(rows=[dict(total=total,positive_count=0,negative_count=total,
                           positive_pct=None if total==0 else 0.0,negative_pct=None if total==0 else 100.0)])
        result=await e.query(q)
        assert result.status==status and word in result.answer
        assert not e.llm.messages and not e.retriever.calls
        if total:assert '不可计算' not in result.answer.split('\n\n')[0]
    scope=ResolvedFilters(movies=['电影甲'],sentiment='正面',date_to='2004-12-31')
    plan=distribution_plan(q,scope)
    assert 'filter_sentiment' not in plan.parameters
    explicit=q.model_copy(update={'filters':q.filters.model_copy(update={'sentiment':'正面'})})
    assert distribution_plan(explicit,scope).parameters['filter_sentiment']=='正面'


@pytest.mark.asyncio
async def test_unresolved_topic_ranking_asks_instead_of_ranking_entire_database():
    e=engine()
    result=await e.query(QueryRequest(question='哪些电影在未知主题下评价最好？'))
    assert result.evidence_checks['agentic']['decision']=='needs_clarification'
    assert e.graph.generated_calls==0


def test_emotion_examples_and_monthly_rates_keep_their_own_paths():
    assert not requirements('找几条负面情绪的评论',5).statistics
    request=QueryRequest(question='《电影甲》每月正面占比是多少？')
    assert distribution_plan(request,ResolvedFilters(movies=['电影甲'])) is None


@pytest.mark.asyncio
async def test_unknown_bare_movie_in_new_statistical_intents_cannot_expand_scope():
    for question in ('大家看不存在的校验片主要是什么情绪？','不存在的校验片的负面情绪主要是哪些？',
                     '不存在的校验片的观众主要讨论哪些话题？'):
        e=engine()
        result=await e.query(QueryRequest(question=question))
        assert result.evidence_checks['agentic']['decision']=='needs_clarification'
        assert e.graph.generated_calls==0 and not e.retriever.calls
