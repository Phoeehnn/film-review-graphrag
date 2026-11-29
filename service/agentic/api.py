"""Run separately on 18020; no database writes or paid readiness probes."""
import time
from contextlib import asynccontextmanager

from service.api import create_app
from service.conversation import ConversationService
from . import VERSION
from .agent import AgenticAgentService
from .budget import request_budget
from .config import AgenticSettings, ROOT
from .engine import AgenticEngine


class AgenticConversationService(ConversationService):
    async def events(self,identifier,request,started=None):
        started=started if started is not None else time.monotonic()
        with request_budget(self.settings,started,self.settings.query_timeout) as budget:
            async for event in super().events(identifier,request,started):
                if event['event']=='done':
                    data=event['data'];data['service_version']=VERSION
                    data.setdefault('evidence_checks',{}).setdefault('agentic',{})['budget']=budget.dump()
                    final=event
                else:yield event
        yield final


def create_agentic_app(engine=None,manage_lifecycle=True):
    engine=engine or AgenticEngine(AgenticSettings(cache_enabled=False,rate_limit_enabled=False))
    app=create_app(engine,manage_lifecycle=manage_lifecycle)
    original_lifespan=app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(app):
        async with original_lifespan(app):
            app.state.agent=AgenticAgentService(engine)
            app.state.conversation=AgenticConversationService(engine,app.state.session_store)
            yield
    app.router.lifespan_context=lifespan
    app.version=VERSION
    app.title='影评知图 · Agentic GraphRAG 独立实验服务'
    # Replace just the experiment app's health route. Production factory unchanged.
    app.router.routes=[route for route in app.router.routes if getattr(route,'path',None)!='/health']
    @app.get('/health')
    async def health():
        return {'status':'alive','service':'filmreview-agentic','version':VERSION,
                'model_calls_enabled':engine.settings.agentic_allow_model_calls,
                'existing_service_unchanged':True}
    return app


app=create_agentic_app()
