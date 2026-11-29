import asyncio
import json
from pathlib import Path

import pytest
from service.agentic.budget import CURRENT
from tests.test_agentic import engine


@pytest.mark.asyncio
async def test_agentic_mcp_uses_shared_retrieval_with_isolated_budgets():
    pytest.importorskip('mcp')
    from mcp_agentic import create_server
    from mcp.client import Client
    e=engine(responses=[['c_1'],['c_1','c_3']])
    from unittest.mock import AsyncMock
    e.close=AsyncMock()
    server,_=create_server(e)
    async with Client(server) as client:
        names={t.name for t in (await client.list_tools()).tools}
        assert len(names)==6 and 'search_comments' in names
        for _ in range(2):
            result=await client.call_tool('search_comments',{'query':'找两条电影甲的评论','top_k':2})
            data=result.structured_content or json.loads(result.content[0].text)
            assert data['ok'] and data['rows']
            assert data['agentic']['budget']['tools']==1
            assert data['agentic']['budget']['model_calls']==0
            assert any(t['stage']=='Rerank' for t in data['agentic']['trace'])
            assert any(t['stage']=='Reflect' for t in data['agentic']['trace'])
            assert CURRENT.get() is None
        invalid=await client.call_tool('search_comments',{'query':'评论','top_k':99})
        data=invalid.structured_content or json.loads(invalid.content[0].text)
        assert not data['ok']


def test_release_compose_only_adds_isolated_api_and_ui():
    import yaml
    data=yaml.safe_load(Path('compose.agentic.yaml').read_text(encoding='utf-8'))
    assert set(data['services'])=={'api','ui'}
    api=data['services']['api']
    assert api['pull_policy']=='never' and api['environment']['AGENTIC_ALLOW_MODEL_CALLS'].endswith(':-false}')
    assert any(v.get('read_only') for v in api['volumes'] if isinstance(v,dict))
    assert data['services']['ui']['environment']['AGENTIC_REVIEW_ENABLED']=='false'


@pytest.mark.asyncio
async def test_movie_seed_preserves_all_filters_and_exact_ranking():
    from unittest.mock import AsyncMock
    from service.agentic.scoped_retriever import AgenticRetriever
    from service.agentic.config import AgenticSettings
    from service.routing import ResolvedFilters
    graph=AsyncMock();graph.run.return_value=[{'comment_id':'synthetic_1','similarity':.8}]
    encoder=AsyncMock();encoder.encode.return_value=[.1]*384
    scope=ResolvedFilters(movies=['电影甲','电影乙'],sentiment='正面',date_from='2020-01-01',min_star=3)
    result=await AgenticRetriever(AgenticSettings(_env_file=None),graph,encoder).vector('评论',scope,20)
    query,params=graph.run.call_args.args
    assert result[0]['comment_id']=='synthetic_1'
    assert 'WITH DISTINCT c' in query and 'vector.similarity.cosine' in query
    assert 'c.sentiment = $filter_sentiment' in query and 'c.star >= $filter_min_star' in query
    assert 'c.date >= $filter_date_from' in query and 'queryNodes' not in query
    assert params['filter_movies']==['电影甲','电影乙'] and params['limit']==20


def test_fast_path_keeps_filters_after_movie_seed():
    from service.agentic.fast_path import fast_plan
    from service.schemas import QueryRequest,Filters
    from service.routing import ResolvedFilters
    scope=ResolvedFilters(movies=['电影甲'],sentiment='正面',min_star=4)
    plan=fast_plan(QueryRequest(question='《电影甲》有多少条评论，平均星级多少？',filters=Filters(sentiment='正面',min_star=4)),scope)
    assert plan and 'MATCH (m:Movie)' in plan.query and 'WITH DISTINCT c' in plan.query
    assert 'c.sentiment = $filter_sentiment' in plan.query and 'c.star >= $filter_min_star' in plan.query
    assert 'count(c)' in plan.query and 'avg(c.star)' in plan.query
