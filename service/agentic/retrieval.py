"""One shared comment pipeline used by direct QA and the Agent tool."""
from dataclasses import replace
import time

from service.engine import merge_subgraphs
from service.graph import collect_subgraph
from service.routing import comment_scope_violations, rrf
from .budget import BudgetExceeded, fingerprint
from .evidence import assess, select_comments
from .calibration import RelevancePolicy


def subgraph_for(comments):
    # Hydrated comments contain Neo4j _element_id/_labels dictionaries, not
    # already-normalized UI nodes. Only selected comments contribute subgraphs.
    return collect_subgraph(comments)


class CommentPipeline:
    def __init__(self, engine, reranker):
        self.engine,self.reranker=engine,reranker
        self.relevance=RelevancePolicy(engine.settings)

    async def _hydrate(self, chosen, scope):
        comments,_=await self.engine.graph.comments([c['comment_id'] for c in chosen])
        by_id={c['comment_id']:c for c in comments}
        hydrated=[]
        for rank,item in enumerate(chosen,1):
            comment=by_id.get(item['comment_id'])
            if comment is None:continue
            if comment_scope_violations(comment,scope):raise ValueError('评论证据未满足当前硬筛选，停止本次检索')
            hydrated.append({**item,**comment,'retrieval_rank':rank})
        return hydrated

    async def search(self, question, scope, strategy, top_k, req, budget, trace,
                     aggregates=(), graph_kind=None, graph_candidates=None):
        settings=self.engine.settings
        started=time.monotonic()
        channels={}
        if strategy=='graph':
            channels['graph']=graph_candidates or []
        else:
            if strategy=='hybrid' and scope.has_scope():
                channels['graph']=await self.engine.graph.liked_candidates(scope,20)
            channels['vector']=await self.engine.retriever.vector(question,scope,20)
        chosen=rrf(channels,20) if strategy=='hybrid' else list(next(iter(channels.values()),[]))[:20]
        pool=await self._hydrate(chosen,scope)
        trace.append({'stage':'Retrieve','source':strategy,'candidate_ids':[c['comment_id'] for c in pool],
                      'elapsed_seconds':round(time.monotonic()-started,4),'filters':scope.params()})
        for source in channels:
            budget.fingerprints.add(fingerprint(question,scope,source,20))
        history=[]
        while True:
            budget.check_time()
            started=time.monotonic()
            ranked=await self.reranker.rank(question,pool) if settings.agentic_rerank_enabled and pool else pool
            trace.append({'stage':'Rerank','enabled':settings.agentic_rerank_enabled,
                'candidate_ids':[c['comment_id'] for c in ranked],
                'scores':[c.get('rerank_score') for c in ranked],
                'elapsed_seconds':round(time.monotonic()-started,4)})
            eligible,relevance=self.relevance.apply(ranked)
            selected=select_comments(eligible,req,scope,top_k)
            gate=assess(req,selected,scope,aggregates,graph_kind)
            gate['relevance']=relevance
            if any(c['comment_id'] in relevance['gray_ids'] for c in selected) and gate['state']=='OK':
                gate.update(state='RETRIEVAL_MISS',decision='partial',missing=['relevance_uncertain'],retry=True)
            history.append(gate)
            trace.append({'stage':'Reflect',**gate})
            if not (settings.agentic_reflect_enabled and gate['retry'] and strategy in ('vector','hybrid')):break
            # Narrow a missing movie, never broaden original hard filters.
            # Otherwise enlarge the same-source pool once; no LLM rewrite.
            missing=gate.get('missing_movies',[])
            attempt_scope=replace(scope,movies=[missing[0]]) if missing and len(scope.movies)>1 else replace(scope)
            limit=settings.agentic_retry_candidates
            key=fingerprint(question,attempt_scope,'vector',limit)
            try:
                if not budget.reserve_correction('semantic_retrieval',key):
                    trace.append({'stage':'Reflect','stop_reason':'duplicate_retrieval'});break
            except BudgetExceeded:
                trace.append({'stage':'Reflect','stop_reason':'shared_correction_budget_exhausted'});break
            # Infrastructure errors propagate; they are not evidence insufficiency.
            extra=await self.engine.retriever.vector(question,attempt_scope,limit)
            additions=await self._hydrate(extra,scope)
            merged={c['comment_id']:c for c in pool}
            merged.update({c['comment_id']:c for c in additions if c['comment_id'] not in merged})
            pool=list(merged.values())
            trace.append({'stage':'Retrieve','correction':True,'source':'vector','fingerprint':key,
                          'filters':attempt_scope.params(),'candidate_ids':[c['comment_id'] for c in additions]})
        return selected,gate,history
