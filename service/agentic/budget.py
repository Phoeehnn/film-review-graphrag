"""Request-local shared reservations; no global mutable request counters."""
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock

from service.llm import RetryBudget


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RequestBudget:
    deadline: float
    max_model_calls: int = 5
    max_tools: int = 10
    max_corrections: int = 2
    max_reserved_tokens: int = 64000
    model_calls: int = 0
    tools: int = 0
    corrections: int = 0
    reserved_tokens: int = 0
    retries: RetryBudget = field(default_factory=RetryBudget)
    actions: list = field(default_factory=list)
    fingerprints: set = field(default_factory=set)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def check_time(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('请求总时限已到，未发起新的操作')

    def reserve_model(self, tokens=0):
        with self._lock:
            self.check_time()
            if self.model_calls >= self.max_model_calls or self.reserved_tokens + tokens > self.max_reserved_tokens:
                raise BudgetExceeded('请求模型次数或预留 token 预算已用尽')
            self.model_calls += 1
            self.reserved_tokens += tokens

    def reserve_tool(self):
        with self._lock:
            self.check_time()
            if self.tools >= self.max_tools:
                raise BudgetExceeded('请求工具预算已用尽')
            self.tools += 1

    def reserve_correction(self, kind, fingerprint=None):
        with self._lock:
            self.check_time()
            if fingerprint and fingerprint in self.fingerprints:
                return False
            if self.corrections >= self.max_corrections:
                raise BudgetExceeded('查询重写与补检的共享预算已用尽')
            self.corrections += 1
            if fingerprint:
                self.fingerprints.add(fingerprint)
            self.actions.append({'kind':kind, 'fingerprint':fingerprint})
            return True

    def dump(self):
        return {k:getattr(self,k) for k in ('model_calls','tools','corrections','reserved_tokens','actions')}


CURRENT = ContextVar('agentic_request_budget', default=None)


@contextmanager
def request_budget(settings, started, timeout):
    existing = CURRENT.get()
    budget = existing or RequestBudget(started+timeout,
        max_model_calls=settings.agentic_max_model_calls,
        max_tools=settings.max_agent_tools,
        max_corrections=settings.agentic_max_corrections,
        max_reserved_tokens=settings.agentic_token_reservation)
    token = CURRENT.set(budget)
    try:
        yield budget
    finally:
        CURRENT.reset(token)


def fingerprint(question, scope, source, limit):
    body = json.dumps([question,scope.params(),source,limit],ensure_ascii=False,sort_keys=True)
    return sha256(body.encode('utf-8')).hexdigest()
