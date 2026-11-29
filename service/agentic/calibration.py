"""Only reviewed development thresholds may gate raw reranker logits."""
import json
import math
from .config import local_d_path


class RelevancePolicy:
    def __init__(self,settings):
        self.low=self.high=None
        path=settings.agentic_calibration_path
        if path is None:return
        data=json.loads(local_d_path(path).read_text(encoding='utf-8'))
        if (data.get('model_revision')!=settings.agentic_reranker_revision or
            data.get('max_length')!=settings.agentic_reranker_max_length or
            data.get('score_domain')!='raw_logit' or data.get('review_status')!='reviewed' or
            data.get('pair_count',0)<50 or not data.get('label_source') or not data.get('development_question_ids')):
            raise ValueError('低相关门禁需要与当前模型匹配且已复核的至少50对开发集校准记录')
        low,high=data.get('low'),data.get('high')
        if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in (low,high)) or low>=high:
            raise ValueError('校准阈值无效')
        self.low,self.high=low,high

    def apply(self,ranked):
        if self.low is None:
            return ranked,{'calibrated':False,'note':'仅重排；不以未校准分数拒答','gray_ids':[],'rejected_ids':[]}
        if any(c.get('rerank_score') is None for c in ranked):
            raise ValueError('已开启相关性门禁但未提供重排分数')
        accepted=[c for c in ranked if c['rerank_score']>=self.low]
        return accepted,{'calibrated':True,'low':self.low,'high':self.high,
            'gray_ids':[c['comment_id'] for c in accepted if c['rerank_score']<self.high],
            'rejected_ids':[c['comment_id'] for c in ranked if c['rerank_score']<self.low]}
