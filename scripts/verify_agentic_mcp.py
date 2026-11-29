"""Exercise both MCP protocols with real local retrieval; no generative calls."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from mcp.client import Client
from mcp import StdioServerParameters


async def verify(target):
    async with Client(target,mode='legacy',read_timeout_seconds=900) as client:
        names={t.name for t in (await client.list_tools()).tools}
        assert names=={'get_movie_overview','get_movie_emotions','list_topics','search_movies_by_topic',
                       'get_top_movies_by_rating','search_comments'}
        results=[]
        for name,args in [('get_movie_overview',{'movie_name':'肖申克的救赎'}),
            ('search_comments',{'query':'找两条表达希望和自由的评论','top_k':2,
                                'filters':{'movie':'肖申克的救赎 The Shawshank Redemption'}})]:
            print(json.dumps({'tool_started':name}),flush=True)
            result=await client.call_tool(name,args)
            assert not result.is_error
            data=result.structured_content or json.loads(result.content[0].text)
            assert data['ok'] and data['rows'],(name,data.get('error'))
            assert data['agentic']['budget']['model_calls']==0
            if name=='search_comments':
                assert {t['stage'] for t in data['agentic']['trace']}>={'Retrieve','Rerank','Reflect'}
                assert all('肖申克' in r.get('movie','') for r in data['rows'])
            results.append({'tool':name,'row_count':len(data['rows']),
                            'stages':[t['stage'] for t in data['agentic']['trace']],
                            'model_calls':0,'tools':data['agentic']['budget']['tools']})
            print(json.dumps({'tool_completed':name,'rows':len(data['rows'])}),flush=True)
        return {'transport':'http' if isinstance(target,str) else 'stdio','tool_count':len(names),'checks':results,'passed':True}


def main():
    p=argparse.ArgumentParser();p.add_argument('--transport',choices=['stdio','http'],required=True)
    p.add_argument('--url',default='http://127.0.0.1:18081/mcp');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Do not overwrite a verification receipt')
    root=Path(__file__).resolve().parents[1]
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8','AGENTIC_ALLOW_MODEL_CALLS':'false'}
    target=a.url if a.transport=='http' else StdioServerParameters(command=sys.executable,
        args=['-m','mcp_agentic','--transport','stdio'],cwd=str(root),env=env)
    result=asyncio.run(verify(target));a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
