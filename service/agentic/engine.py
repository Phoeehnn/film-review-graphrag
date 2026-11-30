"""Opt-in orchestration with bounded retrieval and checked answer delivery."""
import asyncio
import re
import time
from uuid import uuid4

from service.engine import Engine, answer_messages, merge_subgraphs, redact_error
from service.graph import collect_subgraph
from service.llm import Usage
from service.schemas import Evidence, QueryResult
from service.routing import resolve_filters, route
from service.topics import unsupported_scope_reason
from service.evidence_checks import validate_answer, confirmed_answer
from . import VERSION
from .budget import request_budget, BudgetExceeded
from .evidence import requirements, assess, requests_comment_explanation
from .fast_path import fast_plan, render_fast
from .rerank import LocalReranker
from .retrieval import CommentPipeline, subgraph_for
from .runtime import BudgetedLLM, OfflineEncoder, ModelCallsDisabled
from .nlu import resolve_scope, ClarificationRequired, unquoted_intent
from .statistics import monthly_plan, monthly_metadata, render_statistics, distribution_plan, distribution_metadata
from .statistical_intent import statistical_kind
from .statistics_checks import normalize_metric_metadata, check_metric_explanation
from .boundaries import unsupported_request
from .scoped_retriever import AgenticRetriever
from .graph import AgenticGraphStore


class AgenticEngine(Engine):
    def __init__(self, settings, *, reranker=None, **kwargs):
        if 'llm' not in kwargs:kwargs['llm']=BudgetedLLM(settings)
        if 'encoder' not in kwargs:kwargs['encoder']=OfflineEncoder(settings)
        if kwargs.get('graph') is None:kwargs['graph']=AgenticGraphStore(settings)
        super().__init__(settings,**kwargs)
        if 'retriever' not in kwargs:
            self.retriever=AgenticRetriever(settings,self.graph,self.encoder)
        self.reranker=reranker or LocalReranker(settings)
        self.comments_pipeline=CommentPipeline(self,self.reranker)

    async def ready(self):
        # Readiness must not itself contact a paid provider or auto-download.
        try:
            db=await self.graph.ready()
            return {'ready':bool(db['ready'] and self.startup_complete),'database':db,
                'model':{'ready':bool(self.settings.agentic_allow_model_calls and self.settings.deepseek_api_key),
                         'check':'configuration_only; no provider request'},
                'encoder':{'ready':self.encoder.model is not None},
                'agentic':{'version':VERSION,'rerank':self.settings.agentic_rerank_enabled,
                           'reranker_loaded':self.reranker.model is not None,
                           'model_calls_enabled':self.settings.agentic_allow_model_calls},
                'reason':self.startup_error}
        except Exception as exc:return {'ready':False,'reason':redact_error(exc,self.settings)}

    async def events(self, request, started=None, retry_budget=None):
        started=started if started is not None else time.monotonic()
        with request_budget(self.settings,started,self.settings.query_timeout) as budget:
            strategy,reason=route(request.question,request.strategy,self.movies)
            result=QueryResult(request_id=str(uuid4()),strategy=strategy,status='ok',service_version=VERSION,
                requested_strategy=request.strategy,routed_strategy=strategy)
            trace=[]
            usage=Usage();usage.correction_budget=budget;usage.retry_budget=budget.retries
            gate={'state':'EMPTY_UNVERIFIED','decision':'refused'}
            try:
                async with asyncio.timeout(max(.001,budget.deadline-time.monotonic())):
                    yield {'event':'progress','data':{'stage':'routing','reason':reason}}
                    unsupported=unsupported_request(request.question,request.filters)
                    trace.append({'stage':'Guardrails','scope_supported':not bool(unsupported)})
                    if unsupported:
                        result.status='cannot_answer';result.answer=unsupported
                        gate={'state':'UNSUPPORTED','decision':'refused'}
                    else:
                        scope=resolve_scope(request.question,request.filters,self.movies,self.topics)
                        req=requirements(request.question,request.top_k)
                        if request.strategy=='auto' and statistical_kind(request.question):
                            strategy=result.strategy=result.routed_strategy='hybrid' if req.comments else 'graph'
                            reason='总体情绪、主题分布或主题内电影排名：使用图谱统计'+('并补充评论解释' if req.comments else '')
                        if request.strategy=='auto' and len(scope.movies)>1 and not req.statistics and re.search(r'观点|看法|意见|评论|评价',request.question):
                            strategy=result.strategy=result.routed_strategy='hybrid'
                            reason='多电影评论观点比较：按各电影范围取证，不要求全库统计'
                        trace.append({'stage':'NLU','strategy':strategy,'reason':reason,'filters':scope.params(),
                                      'requirements':vars(req)})
                        # Unknown explicit titles or standalone pronouns are not guesses.
                        titles=re.findall(r'《([^》]+)》',request.question)
                        unknown=[t for t in titles if not resolve_scope('《'+t+'》',request.filters.model_copy(update={'movie':None}),self.movies,self.topics).movies]
                        ambiguous=not scope.movies and bool(re.search(r'它|这部|那部|前者|后者',unquoted_intent(request.question)))
                        if unknown or ambiguous:
                            result.status='cannot_answer'
                            result.answer='请提供样本库内可以唯一定位的电影名称，再继续查询。'
                            gate={'state':'EMPTY_UNVERIFIED','decision':'needs_clarification','unknown_titles':unknown}
                        else:
                            yield {'event':'progress','data':{'stage':'retrieval','filters':scope.params()}}
                            await self._answer(request,scope,req,strategy,result,usage,budget,trace)
                            gate=result.evidence_checks.pop('_gate')
            except ClarificationRequired as exc:
                result.status='cannot_answer';result.answer=str(exc)
                gate={'state':'EMPTY_UNVERIFIED','decision':'needs_clarification'}
            except BudgetExceeded:
                result.status='partial' if result.evidence else 'insufficient_evidence'
                result.answer='本次请求已达到预算上限，未继续调用。\n'+confirmed_answer(result.evidence)
                gate={'state':'RETRIEVAL_MISS','decision':'partial' if result.evidence else 'refused','reason':'budget_exhausted'}
            except ModelCallsDisabled:
                result.status='partial' if result.evidence else 'insufficient_evidence'
                result.answer='实验版尚未开启真实大模型调用。'+('\n'+confirmed_answer(result.evidence) if result.evidence else '可以先查询电影的样本评论数与平均星级。')
                result.warnings.append('保留已获取的本地证据；此结果不计入正式效果评测。')
                gate=result.evidence_checks.pop('_gate',{'state':'INFRA_ERROR'})
                gate={**gate,'decision':'partial' if result.evidence else 'refused','generation':'model_calls_disabled'}
            except TimeoutError:
                result.status='timeout';result.answer='本次处理达到总时限，已停止继续检索。'
                result.error={'code':'QUERY_TIMEOUT','message':'实验问答达到总时限'}
                gate={'state':'INFRA_ERROR','decision':'error'}
            except Exception as exc:
                result.status='error';result.answer='本次处理未完成，已保留证据。请稍后重试。'
                result.error={'code':type(exc).__name__,'message':redact_error(exc,self.settings)}
                gate={'state':'INFRA_ERROR','decision':'error'}
            trace.append({'stage':'Memory','mode':'handled_by_session_layer_or_stateless'})
            result.evidence_checks['agentic']={'version':VERSION,'trace':trace,'gate':gate,
                'decision':gate['decision'],'budget':budget.dump(),
                'answer_delivery':'validated_complete_answer'}
            result.elapsed_seconds=round(time.monotonic()-started,3)
            result.model_usage=usage.dump()
            yield {'event':'evidence','data':{'evidence':[e.model_dump() for e in result.evidence],
                'cypher':result.cypher,'subgraph':result.subgraph,'warnings':result.warnings}}
            # No unvalidated generated text is emitted. Existing UI renders done.
        # Reset ContextVar BEFORE the terminal event: callers often return on
        # done instead of requesting the generator's next item.
        yield {'event':'done','data':result.model_dump()}

    async def query(self, request, started=None):
        from contextlib import aclosing
        async with aclosing(self.events(request,started=started)) as events:
            async for event in events:
                if event['event']=='done':return QueryResult.model_validate(event['data'])
        raise RuntimeError('实验问答未返回最终结果')

    async def graph_evidence(self, request, usage, scope, timings, trace=None):
        plan=distribution_plan(request,scope)
        if plan:
            started=time.monotonic()
            try:
                safe,rows=await self.graph.generated(plan.query,params=plan.parameters)
            finally:timings['graph_query']=time.monotonic()-started
            return safe,rows,False,distribution_metadata(plan,rows,scope)
        plan=monthly_plan(request,scope)
        if plan:
            started=time.monotonic()
            try:
                safe,rows=await self.graph.generated(plan.query,params=plan.parameters)
            finally:timings['graph_query']=time.monotonic()-started
            return safe,rows,False,monthly_metadata(plan,rows,scope)
        return await super().graph_evidence(request,usage,scope,timings,trace)

    async def _answer(self, request, scope, req, strategy, result, usage, budget, trace):
        plan=fast_plan(request,scope) if self.settings.agentic_fast_path_enabled else None
        if plan:
            safe,rows=await self.graph.generated(plan.query,params=plan.params)
            result.cypher=[safe];result.execution_paths=['fast_graph']
            result.graph_result_kind='rows' if rows else 'empty'
            result.evidence=[Evidence(id='g_1',kind='aggregate',source='fast_graph',cypher=safe,
                data={'rows':rows,'resolved_filters':scope.params(),'scope':'当前历史样本内统计','empty_result':not bool(rows)})]
            result.answer=render_fast(plan,rows)
            result.evidence_checks['_gate']={'state':'OK' if rows else 'VALID_EMPTY','decision':'answered'}
            trace.extend([{'stage':'Retrieve','fast_path':True,'rows':len(rows)},
                          {'stage':'Rerank','skipped':'statistics_only'},
                          {'stage':'Reflect','state':'OK' if rows else 'VALID_EMPTY'},
                          {'stage':'Generate','mode':'deterministic','model_calls':0}])
            return
        rows=[];unanswerable=False;graph_candidates=[];metadata={}
        if strategy=='graph' or (strategy=='hybrid' and req.statistics):
            result.execution_paths.append('graph')
            safe,rows,unanswerable,metadata=await self.graph_evidence(request,usage,scope,result.stage_timings,result.cypher_attempts)
            metadata=normalize_metric_metadata(metadata,rows,scope)
            if metadata.get('method')=='reviewed_metric' and metadata.get('statistics_kind')=='aggregate':
                req.statistics=True
                req.comments=requests_comment_explanation(request.question)
                trace.append({'stage':'NLU','source':'reviewed_metric','requirements':vars(req).copy()})
            result.graph_result_kind='unsupported' if unanswerable else ('rows' if rows else 'empty')
            if safe:
                result.cypher.append(safe)
                result.evidence.append(Evidence(id='g_1',kind='aggregate',source='graph',cypher=safe,
                    data={'rows':rows,'empty_result':not bool(rows),'scope':'历史样本内查询结果','resolved_filters':scope.params(),**metadata}))
                result.subgraph=collect_subgraph(rows)
            def ids(value):
                if isinstance(value,dict):
                    if isinstance(value.get('comment_id'),str):graph_candidates.append({'comment_id':value['comment_id']})
                    for v in value.values():ids(v)
                elif isinstance(value,list):
                    for v in value:ids(v)
            ids(rows)
            if strategy=='hybrid' and rows and not scope.movies:
                # Carry a statistic-selected entity into comment retrieval. Do
                # not guess a film from model prose or hard-code a benchmark.
                detected=[]
                def movies(value):
                    if isinstance(value,dict):
                        for v in value.values():movies(v)
                    elif isinstance(value,list):
                        for v in value:movies(v)
                    elif isinstance(value,str) and value in self.movies and value not in detected:detected.append(value)
                movies(rows)
                if 0<len(detected)<=5:
                    scope.movies=detected
                    trace.append({'stage':'NLU','source':'executed_statistics','selected_movies':detected})
        if unanswerable and (strategy=='graph' or req.statistics):
            result.status='cannot_answer';result.answer='当前查询缺少能够支持该问题的统计依据。'
            result.evidence_checks['_gate']={'state':'UNSUPPORTED','decision':'refused'};return
        if req.statistics and not result.evidence:
            result.status='insufficient_evidence';result.answer='当前检索策略没有取得全样本统计依据，无法据少量评论计算数量或占比。'
            result.evidence_checks['_gate']={'state':'UNSUPPORTED','decision':'refused'};return
        if metadata.get('metric')=='scope_sentiment_rate' and rows and rows[0]['total']==0:
            result.status='no_results';result.answer=render_statistics(metadata,rows)
            result.evidence_checks['_gate']={'state':'VALID_EMPTY','decision':'answered','denominator':0}
            trace.append({'stage':'Generate','mode':'deterministic_statistics','model_calls':0})
            return
        if req.statistics and result.graph_result_kind=='empty':
            result.status='no_results';result.answer='查询已正常执行：当前样本中没有满足条件的记录 [g_1]。'
            result.evidence_checks['_gate']={'state':'VALID_EMPTY','decision':'answered'};return
        selected=[]
        if req.comments:
            if strategy in ('vector','hybrid'):result.execution_paths.append('vector')
            selected,gate,_=await self.comments_pipeline.search(request.question,scope,strategy,request.top_k,req,budget,trace,
                result.evidence,result.graph_result_kind,graph_candidates)
            for c in selected:
                result.evidence.append(Evidence(id=c['comment_id'],kind='comment',source=strategy,data=c,
                    score=c.get('rerank_score',c.get('rrf_score',c.get('similarity'))),ranks=c.get('ranks',{})))
            result.subgraph=merge_subgraphs(result.subgraph,subgraph_for(selected))
        else:gate=assess(req,[],scope,result.evidence,result.graph_result_kind)
        result.evidence_checks['_gate']=gate
        if 'causal_design' in gate.get('missing',[]):
            result.status='insufficient_evidence'
            result.answer='不能证明。现有证据是观众的评论表达，没有用于确定因果关系的研究设计，也不能代表所有观众；增加几条相似评论仍无法支持这个结论。'
            return
        if not result.evidence:
            result.status='insufficient_evidence'
            result.answer=('本次检索时间预算不足，尚未完成证据核验；请缩小筛选范围后重试。'
                if gate.get('stop_reason')=='time_budget' else
                '本次检索未找到足够支持问题的评论证据；这不表示整个数据库一定不存在相关评论。')
            return
        rendered=render_statistics(metadata,rows)
        if rendered and not req.comments:
            result.answer=rendered
            if gate['decision']!='answered':result.status='partial'
            trace.append({'stage':'Generate','mode':'deterministic_statistics','model_calls':0})
            return
        limitations=[]
        if gate.get('stop_reason')=='time_budget':
            limitations.append('本轮补检或重排达到时间预算，先展示已核对证据；不能据此断言全库没有其他结果。')
        if gate['decision']!='answered':
            limitations.append('证据覆盖不完整：'+','.join(gate.get('missing',[]))+'。只说明已确认部分，不能声称已满足所有条件。')
            result.status='partial'
        messages=answer_messages(request.question,strategy,result.evidence,limitations)
        parts=[]
        async for delta in self.llm.stream(messages,usage):parts.append(delta)
        answer,warnings,checks=validate_answer(request.question,strategy,''.join(parts),result.evidence)
        if checks.get('corrected_answer') and rendered:
            answer='回答中的部分字段未通过核对，以下保留完整的已核对统计；评论解释尚未确认。\n\n'+rendered
        answer,metric_issues=check_metric_explanation(answer,result.evidence)
        if metric_issues:
            checks.setdefault('issues',[]).extend(metric_issues)
            checks['corrected_answer']=True
            warnings.extend(issue['message'] for issue in metric_issues)
        result.answer=answer;result.warnings+=limitations+warnings
        result.evidence_checks.update(checks)
        if warnings:
            result.status='partial';gate['decision']='partial'
        trace.append({'stage':'Generate','allowed_evidence_ids':[e.id for e in result.evidence],
                      'validated':True,'corrected':checks.get('corrected_answer',False)})
