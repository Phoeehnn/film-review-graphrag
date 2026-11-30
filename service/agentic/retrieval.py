"""One shared comment pipeline used by direct QA and the Agent tool."""
from dataclasses import replace
import asyncio
import math
import time

from service.engine import merge_subgraphs
from service.graph import collect_subgraph
from service.routing import comment_scope_violations, rrf
from .budget import BudgetExceeded, fingerprint
from .evidence import assess, select_comments, comment_supported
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
                     aggregates=(), graph_kind=None, graph_candidates=None, *, allow_condition=False):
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
        # Cache only within this search: no cross-user, question or model reuse.
        score_cache={}
        selected=[]
        gate=assess(req,[],scope,aggregates,graph_kind)
        condition_attempted=False
        condition_exhausted=False

        async def bounded(operation):
            remaining=budget.deadline-time.monotonic()-settings.agentic_generation_reserve_seconds
            if remaining<=0:raise TimeoutError('检索阶段时间预算不足')
            async with asyncio.timeout(remaining):return await operation()

        def time_limited():
            final={**gate,'state':'RETRIEVAL_MISS','stop_reason':'time_budget',
                   'retry':False,'decision':'partial' if selected or aggregates else 'refused'}
            trace.append({'stage':'Reflect',**final})
            return selected,final,history+[final]

        while True:
            budget.check_time()
            started=time.monotonic()
            # Conditions are the SAME predicate select_comments applies later.
            # Do not spend cross-encoder work on comments guaranteed to be removed.
            candidates=[c for c in pool if comment_supported(c,req)]
            new=[c for c in candidates if (c['comment_id'],c['text']) not in score_cache]
            if settings.agentic_rerank_enabled:
                try:
                    scored=await bounded(lambda:self.reranker.rank(question,new)) if new else []
                except TimeoutError:return time_limited()
                expected={(c['comment_id'],c['text']) for c in new}
                if {(c['comment_id'],c['text']) for c in scored}!=expected or len(scored)!=len(new):
                    raise ValueError('重排结果与候选不一致')
                for c in scored:
                    score=float(c['rerank_score'])
                    if not math.isfinite(score):raise ValueError('重排分数无效')
                    score_cache[(c['comment_id'],c['text'])]=score
                ranked=[{**c,'rerank_score':score_cache[(c['comment_id'],c['text'])],
                         'pre_rerank_rank':i+1} for i,c in enumerate(candidates)]
                ranked.sort(key=lambda c:(-c['rerank_score'],c['pre_rerank_rank'],c['comment_id']))
            else:ranked=candidates
            trace.append({'stage':'Rerank','enabled':settings.agentic_rerank_enabled,
                'candidate_ids':[c['comment_id'] for c in ranked],
                'scores':[c.get('rerank_score') for c in ranked],
                'scored_count':len(new) if settings.agentic_rerank_enabled else 0,
                'reused_count':len(candidates)-len(new) if settings.agentic_rerank_enabled else 0,
                'excluded_by_conditions':len(pool)-len(candidates),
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
            if condition_exhausted:
                gate={**gate,'retry':False,'stop_reason':'condition_pool_exhausted'}
                trace.append({'stage':'Reflect','stop_reason':'condition_pool_exhausted',
                              'basis':'registered_rules_only; not_general_semantic_absence'})
                break
            # Narrow a missing movie, never broaden original hard filters.
            # Otherwise enlarge the same-source pool once; no LLM rewrite.
            missing=gate.get('missing_movies',[])
            attempt_scope=replace(scope,movies=[missing[0]]) if missing and len(scope.movies)>1 else replace(scope)
            limit=settings.agentic_retry_candidates
            use_conditions=(not condition_attempted and (strategy=='hybrid' or allow_condition)
                and settings.vector_backend=='neo4j' and (req.literal or (req.same_comment and req.facets))
                and callable(getattr(self.engine.retriever,'condition_candidates',None)))
            source='conditions' if use_conditions else 'vector'
            key=fingerprint(question,attempt_scope,source,limit)
            try:
                if not budget.reserve_correction('condition_retrieval' if use_conditions else 'semantic_retrieval',key):
                    trace.append({'stage':'Reflect','stop_reason':'duplicate_retrieval'});break
            except BudgetExceeded:
                trace.append({'stage':'Reflect','stop_reason':'shared_correction_budget_exhausted'});break
            # Infrastructure errors propagate; they are not evidence insufficiency.
            async def retrieve_more():
                info={}
                if use_conditions:
                    extra,info=await self.engine.retriever.condition_candidates(attempt_scope,req,limit)
                else:extra=await self.engine.retriever.vector(question,attempt_scope,limit)
                known={c['comment_id'] for c in pool}
                additions=await self._hydrate([c for c in extra if c['comment_id'] not in known],scope)
                return extra,additions,info
            try:extra,additions,info=await bounded(retrieve_more)
            except TimeoutError:return time_limited()
            condition_attempted=condition_attempted or bool(use_conditions)
            condition_exhausted=bool(use_conditions and info.get('exhaustive') and attempt_scope.params()==scope.params())
            merged={c['comment_id']:c for c in pool}
            merged.update({c['comment_id']:c for c in additions if c['comment_id'] not in merged})
            pool=list(merged.values())
            trace.append({'stage':'Retrieve','correction':True,'source':source,'fingerprint':key,
                          'filters':attempt_scope.params(),'candidate_ids':[c['comment_id'] for c in extra],
                          'new_candidate_ids':[c['comment_id'] for c in additions],'condition_search':info})
        return selected,gate,history
