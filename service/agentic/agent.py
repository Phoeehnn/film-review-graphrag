import time
from service.agent import AgentService
from service.tools import ToolRegistry, validate_tool
from service.routing import resolve_filters
from service.schemas import Evidence
from service.topics import friendly_value, unsupported_scope_reason
from . import VERSION
from .budget import CURRENT, request_budget
from .evidence import requirements, comment_supported
from .retrieval import subgraph_for
from .nlu import resolve_scope, ClarificationRequired
from .boundaries import unsupported_request


class AgenticToolRegistry(ToolRegistry):
    def __init__(self,engine,required_question=None):
        super().__init__(engine)
        self.trace=[]
        self.final_coverages=[]
        self.original_requirements=requirements(required_question,20) if required_question else None

    async def execute(self,name,arguments,sequence):
        budget=CURRENT.get()
        budget.reserve_tool()
        parsed,error=validate_tool(name,arguments)
        if error or name!='search_comments':
            outcome=await super().execute(name,arguments,sequence)
            # Fixed tools normally omit zero-row evidence. Preserve a successful
            # empty query as explicit, scoped evidence for the Agent too.
            if outcome['ok'] and not outcome['rows'] and outcome['cypher']:
                evidence=Evidence(id=f'g_{sequence}',kind='aggregate',source=name,
                    cypher=outcome['cypher'][0],data={'rows':[],'empty_result':True,'scope':'已执行的历史样本查询'})
                outcome['evidence']=[evidence];outcome['evidence_ids']=[evidence.id]
            return outcome
        unsupported=unsupported_scope_reason(parsed.query,parsed.filters)
        if unsupported:
            return {'ok':False,'error':{'code':'UNSUPPORTED_SCOPE','message':unsupported},
                    'evidence':[],'cypher':[],'subgraph':{'nodes':[],'relationships':[]}}
        try:
            scope=resolve_scope(parsed.query,parsed.filters,self.engine.movies,self.engine.topics)
        except ClarificationRequired as exc:
            return {'ok':False,'error':{'code':'NEEDS_CLARIFICATION','message':str(exc)},
                    'evidence':[],'cypher':[],'subgraph':{'nodes':[],'relationships':[]}}
        req=requirements(parsed.query,parsed.top_k)
        original=self.original_requirements
        if original:
            # A model may paraphrase the search query, but cannot weaken the
            # user's explicit same-comment conditions or quoted literal.
            if original.literal and req.literal and original.literal!=req.literal:
                return {'ok':False,'error':{'code':'CONDITION_CONFLICT',
                        'message':'检索原文条件与用户要求不一致，请保留用户指定的原文条件。'},
                        'evidence':[],'cypher':[],'subgraph':{'nodes':[],'relationships':[]}}
            req.literal=original.literal or req.literal
            if original.same_comment:
                req.same_comment=True
                req.facets=list(dict.fromkeys([*original.facets,*req.facets]))
                req.uncertain=req.uncertain or original.uncertain
            self.trace.append({'stage':'Guardrails','original_comment_conditions':{
                'literal':original.literal,'same_comment':original.same_comment,'facets':original.facets}})
        comments,gate,_=await self.engine.comments_pipeline.search(parsed.query,scope,'vector',parsed.top_k,
            req,budget,self.trace,allow_condition=True)
        self.final_coverages.append({'sequence':sequence,**gate})
        evidence=[Evidence(id=c['comment_id'],kind='comment',source='agent_comment_search',data=c,
                  score=c.get('rerank_score',c.get('similarity'))) for c in comments]
        return {'ok':True,'rows':[{'evidence_id':e.id,**friendly_value({k:v for k,v in e.data.items()
                if k not in ('nodes','relationships')})} for e in evidence],
                'evidence':evidence,'evidence_ids':[e.id for e in evidence],'cypher':[],
                'subgraph':subgraph_for(comments),'coverage':gate,
                'scope_note':'coverage标记不足时只能陈述已确认部分，不得声称满足全部条件'}


class AgenticAgentService(AgentService):
    async def ask(self,request,started=None):
        started=started if started is not None else time.monotonic()
        unsupported=unsupported_request(request.question)
        if unsupported:
            from uuid import uuid4
            from service.schemas import QueryResult
            from service.llm import Usage
            return QueryResult(request_id=str(uuid4()),strategy='agent',status='cannot_answer',answer=unsupported,
                service_version=VERSION,model_usage=Usage().dump(),
                evidence_checks={'agentic':{'decision':'refused','gate':{'state':'UNSUPPORTED'},
                    'trace':[{'stage':'Guardrails','scope_supported':False}]}})
        # Registry traces are per request, including concurrent calls.
        registry=AgenticToolRegistry(self.engine,request.question)
        worker=AgentService(self.engine,registry=registry)
        with request_budget(self.engine.settings,started,self.engine.settings.agent_timeout) as budget:
            result=await worker.ask(request,started=started)
            result.service_version=VERSION
            result.evidence_checks['agentic']={'trace':registry.trace,'final_tool_coverages':registry.final_coverages,'budget':budget.dump(),
                'execution_mode':'forced_agent','rerank_shared_with_direct':True}
            if result.error and result.error.get('code')=='BudgetExceeded':
                result.status='partial'
                result.answer='本次请求预算已用尽。已确认内容如下：\n'+self.confirmed(result)
            if result.status=='ok' and any(t.get('decision') in ('partial','refused') for t in registry.final_coverages):
                result.status='partial'
                result.warnings.append('工具检索仍有证据覆盖不足项，答案只供核对已确认部分。')
            original=registry.original_requirements
            if original.literal or (original.same_comment and original.facets):
                comments=[e for e in result.evidence if e.kind=='comment']
                supported=[e for e in comments if comment_supported(e.data,original)]
                covered=len({e.id for e in supported})>=original.count and len(supported)==len(comments)
                result.evidence_checks['agentic']['original_comment_coverage']={
                    'required_count':original.count,'supported_count':len({e.id for e in supported}),
                    'satisfied':covered,'basis':'bounded_rules; not general semantic entailment'}
                if not covered and result.status in ('ok','partial','no_results','insufficient_evidence'):
                    result.status='partial' if supported else 'insufficient_evidence'
                    result.answer='现有证据尚未满足原问题要求的全部评论条件。已核对的相关评论如下：\n'
                    result.answer+='\n'.join(f'[{e.id}] {e.data.get("text", "")}' for e in supported) or '暂无符合已识别条件的评论证据。'
                    result.warnings.append('已按原问题复核评论数量与明确条件，不能用改写后的较宽条件宣称完成。')
            return result
