"""Offline CPU reranking. Cancellation never releases a still-running worker."""
import asyncio
import json
import math
from functools import partial

from .config import local_d_path


class LocalReranker:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.lock = asyncio.Lock()

    def _load(self):
        from sentence_transformers import CrossEncoder
        import torch
        path = local_d_path(self.settings.agentic_reranker_path)
        manifest_path = path/'download-manifest.json'
        if not manifest_path.exists():
            raise FileNotFoundError('本地重排模型未就绪，请先完成获准的模型下载')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['revision'] != self.settings.agentic_reranker_revision:
            raise ValueError('重排模型 revision 与本次配置不一致')
        torch.set_num_threads(self.settings.agentic_reranker_threads)
        self.model = CrossEncoder(str(path), device='cpu', local_files_only=True,
            trust_remote_code=False, max_length=self.settings.agentic_reranker_max_length,
            activation_fn=torch.nn.Identity())

    def _predict(self, question, candidates):
        if self.model is None:
            self._load()
        pairs = [(question,c['text']) for c in candidates]
        scores = self.model.predict(pairs,batch_size=self.settings.agentic_reranker_batch,
                                    show_progress_bar=False)
        scores = [float(s) for s in scores]
        if len(scores)!=len(candidates) or not all(math.isfinite(s) for s in scores):
            raise ValueError('重排模型返回无效分数')
        return scores

    async def _worker(self, function):
        await self.lock.acquire()
        task = asyncio.create_task(asyncio.to_thread(function))
        # A cancelled request cannot stop PyTorch's CPU thread. Keep the slot
        # until that thread really exits, and consume exceptions after cancel.
        def finish(done):
            self.lock.release()
            if not done.cancelled():done.exception()
        task.add_done_callback(finish)
        return await asyncio.shield(task)

    async def load(self):
        if self.model is None:
            await self._worker(self._load)

    async def rank(self, question, candidates):
        if not candidates:return []
        scores = await self._worker(partial(self._predict,question,candidates))
        scored = [{**c,'rerank_score':s,'pre_rerank_rank':i+1}
                  for i,(c,s) in enumerate(zip(candidates,scores))]
        return sorted(scored,key=lambda c:(-c['rerank_score'],c['pre_rerank_rank'],c['comment_id']))
