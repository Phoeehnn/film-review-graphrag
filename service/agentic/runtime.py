import json
from service.llm import LLM
from service.retrieval import Encoder
from .budget import CURRENT
from .config import local_d_path


class ModelCallsDisabled(RuntimeError):
    pass


class BudgetedLLM(LLM):
    def _bind(self, messages, usage, kwargs):
        if not self.settings.agentic_allow_model_calls:
            raise ModelCallsDisabled('实验版真实模型调用尚未开启；当前可使用本地检索与简单统计')
        if budget := CURRENT.get():
            budget.check_time()
            usage.request_budget = budget
            usage.correction_budget = budget
            usage.retry_budget = budget.retries
            # Conservative byte upper bound, not the provider's billed usage.
            usage.token_reservation = len(json.dumps(messages,ensure_ascii=False).encode('utf-8')) + kwargs.get('max_tokens',self.settings.generation_max_tokens)

    async def complete(self, messages, usage, **kwargs):
        self._bind(messages,usage,kwargs)
        return await super().complete(messages,usage,**kwargs)

    async def stream(self, messages, usage):
        self._bind(messages,usage,{})
        async for delta in super().stream(messages,usage):yield delta


class OfflineEncoder(Encoder):
    def _load(self):
        from sentence_transformers import SentenceTransformer
        path=local_d_path(self.settings.agentic_embedding_path)
        manifest=json.loads((path/'local-source.json').read_text(encoding='utf-8'))
        if manifest['revision']!=self.settings.embedding_revision:
            raise ValueError('本地 SBERT revision 与已有评论向量不一致')
        model=SentenceTransformer(str(path),
                                  device='cpu',local_files_only=True,trust_remote_code=False)
        if model.get_embedding_dimension()!=384:raise ValueError('查询编码器维度必须为384')
        return model
