import pytest
from service.schemas import QueryRequest,Filters
from service.agentic.nlu import resolve_scope,ClarificationRequired
from tests.test_agentic import engine


@pytest.mark.asyncio
async def test_unknown_bare_movie_stops_before_graph_retrieval_or_llm():
    e=engine()
    r=await e.query(QueryRequest(question='战狼2的情绪分布是什么样的？'))
    assert r.status=='cannot_answer'
    assert '战狼2' in r.answer and '当前样本电影目录' in r.answer
    assert r.evidence_checks['agentic']['gate']['decision']=='needs_clarification'
    assert not r.cypher and not r.evidence
    assert e.graph.generated_calls==0 and not e.retriever.calls and not e.llm.messages


@pytest.mark.parametrize('question',['未知影片的情绪分布是什么？','请问未知影片的七类预测情绪指纹？'])
def test_guard_is_not_specific_to_benchmark_title(question):
    with pytest.raises(ClarificationRequired):resolve_scope(question,Filters(),['电影甲'],[])


def test_sequel_does_not_fall_back_to_first_film_and_known_movie_resolves():
    with pytest.raises(ClarificationRequired):resolve_scope('电影甲2的情绪分布？',Filters(),['电影甲'],[])
    s=resolve_scope('电影甲2的情绪分布？',Filters(),['电影甲','电影甲2 Film Two'],[])
    assert s.movies==['电影甲2 Film Two']


@pytest.mark.parametrize('question',['全库的情绪分布是什么？','正面评论的情绪分布？',
                                    '2018年样本的情绪分布？','找类似“未知电影的情绪分布很奇怪”的评论'])
def test_generic_cohorts_and_quoted_examples_are_not_unknown_movies(question):
    resolve_scope(question,Filters(),['电影甲'],[])


def test_alias_multi_movie_and_explicit_scope_remain_supported():
    movies=['肖申克的救赎 The Shawshank Redemption','西游记之大圣归来']
    assert resolve_scope('肖申克的情绪分布？',Filters(),movies,[]).movies==[movies[0]]
    assert len(resolve_scope('对比肖申克和大圣归来的情绪指纹',Filters(),movies,[]).movies)==2
    with pytest.raises(ClarificationRequired):
        resolve_scope('未知电影的情绪分布？',Filters(movie=movies[0]),movies,[])
    assert resolve_scope('它的情绪分布？',Filters(movie=movies[0]),movies,[]).movies==[movies[0]]
    assert resolve_scope('肖申克的情绪分布？',Filters(movie='肖申克'),movies,[]).movies==[movies[0]]
