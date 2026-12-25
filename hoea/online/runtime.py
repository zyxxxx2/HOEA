"""Deterministic, sequential runtime for problem contract 43/44.

Costs use Decimal contract units. This is an interface guard, not an OS sandbox:
backend adapters must not give a policy direct access to their private store.
"""
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Callable


def amount(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError('cost must be finite and nonnegative')
    return result


class ContractError(RuntimeError):
    pass


class Unaffordable(ContractError):
    pass


class BudgetLedger:
    def __init__(self, budget):
        self.budget = amount(budget)
        self.spent = Decimal(0)
        self.pending = {}
        self.used_ids = set()
        self.events = []
        self.valid = True

    @property
    def available(self):
        return self.budget - self.spent - sum(self.pending.values(), Decimal(0))

    def reserve(self, action_id, upper_bound):
        if not self.valid:
            raise ContractError('invalid ledger')
        if action_id in self.used_ids:
            raise ContractError('action ID reused')
        upper = amount(upper_bound)
        if upper > self.available:
            raise Unaffordable(action_id)
        self.used_ids.add(action_id)
        self.pending[action_id] = upper
        self.events.append(dict(event='reserve', action=action_id, upper=str(upper)))

    def settle(self, action_id, actual):
        actual = amount(actual)
        if action_id not in self.pending:
            raise ContractError('unknown or already settled action')
        upper = self.pending.pop(action_id)
        self.spent += actual  # Never clip an actual overspend to the quote.
        self.events.append(dict(event='settle', action=action_id, actual=str(actual),
                                released=str(max(Decimal(0), upper-actual))))
        if actual > upper:
            self.valid = False
            raise ContractError('receipt exceeded quote; run invalid')


class Phase(Enum):
    NEW = 'new'
    ROUTED = 'routed'
    READY = 'ready'
    FINAL = 'final'
    DONE = 'done'


@dataclass(frozen=True)
class Sentence:
    sid: str
    rank: int
    text: str
    tokens: int


@dataclass
class QueryGuard:
    qid: str
    question: str
    phase: Phase = Phase.NEW
    enhance: bool = False
    k_attempted: int = 0
    k_valid: int = 0
    final_calls: int = 0
    candidates: list = field(default_factory=lambda: [()])
    failure: str = ''
    stop_reason: str = ''
    analysis: dict = field(default_factory=dict)
    _store: dict = field(default_factory=dict, repr=False)

    def require(self, *phases):
        if self.phase not in phases:
            raise ContractError('illegal action in '+self.phase.value)

    def route(self, predictor: Callable):
        self.require(Phase.NEW)
        # No metadata, original text store, labels, or future queries provided.
        self.enhance = bool(predictor(self.question))
        self.phase = Phase.ROUTED if self.enhance else Phase.FINAL
        if not self.enhance:
            self.stop_reason = 'entry_direct'

    def install_retrieval(self, sentences):
        self.require(Phase.ROUTED)
        items = tuple(sentences)
        if len({s.sid for s in items}) != len(items):
            raise ContractError('duplicate sentence IDs')
        if any(s.rank < 1 or s.tokens < 1 for s in items):
            raise ContractError('invalid rank/token length')
        self._store = {s.sid: s for s in items}
        self.phase = Phase.READY

    def metadata(self):
        self.require(Phase.READY, Phase.FINAL)
        return tuple(dict(sid=s.sid, rank=s.rank, tokens=s.tokens)
                     for s in self._store.values())

    def raw_select(self, ids):
        self.require(Phase.READY)
        self._validate_ids(ids, self._store)
        self.candidates.append(tuple(ids))

    @staticmethod
    def _validate_ids(ids, allowed):
        if len(set(ids)) != len(ids) or any(i not in allowed for i in ids):
            raise ContractError('invalid source IDs')

    def begin_batch(self, end_rank, old_ids):
        self.require(Phase.READY)
        if not self.k_valid < end_rank <= max((s.rank for s in self._store.values()), default=0):
            raise ContractError('batch must extend prefix')
        self._validate_ids(old_ids, {i for i,s in self._store.items() if s.rank <= self.k_valid})
        ids = tuple(old_ids)+tuple(i for i,s in self._store.items()
                                  if self.k_valid < s.rank <= end_rank)
        return ids  # Body materialization only after reservation, in runner.

    def accept_analysis(self, end_rank, input_ids, selected, gaps):
        self.require(Phase.READY)
        self._validate_ids(selected, input_ids)
        self.k_valid = end_rank
        self.candidates.append(tuple(selected))
        self.analysis = dict(scope=tuple(input_ids), selected=tuple(selected), gaps=tuple(gaps))

    def stop(self, reason, failure=''):
        self.require(Phase.ROUTED, Phase.READY)
        self.stop_reason, self.failure = reason, failure
        self.phase = Phase.FINAL

    def generate_once(self, callback, prompt):
        self.require(Phase.FINAL)
        self.final_calls += 1
        self.phase = Phase.DONE  # Even technical failure cannot authorize retry.
        return callback(prompt)


@dataclass(frozen=True)
class Batch:
    end_rank: int
    upper: object
    actual: object
    selected: tuple = ()
    old_ids: tuple = ()
    gaps: tuple = ()
    failure: str = ''
    max_input_tokens: int = 10000


@dataclass(frozen=True)
class Scenario:
    qid: str
    enhance: bool = True
    sentences: tuple = ()
    startup_upper: object = 10
    startup_actual: object = 10
    retrieval_failure: bool = False
    raw_ids: tuple = ()
    batches: tuple = ()
    qa_failure: bool = False
    context_window: int = 10000


def simulate(scenario, ledger):
    """Scripted decisions/receipts, real guards/ledger. Not a quality estimator.

    Mock prompt cost is sum(sentence.tokens); it is NOT production tokenization.
    Batch input limit counts mock sentence tokens, without prompt overhead.
    """
    s = scenario
    q = QueryGuard(s.qid, 'synthetic query')
    trace = []
    q.route(lambda query: s.enhance)
    if q.phase == Phase.ROUTED:
        action = s.qid+':retrieve'
        try:
            ledger.reserve(action, s.startup_upper)
        except Unaffordable:
            q.stop('startup_unaffordable')
        else:
            ledger.settle(action, s.startup_actual)
            if s.retrieval_failure:
                q.stop('retrieval_failure', 'retrieval_failure')
            else:
                q.install_retrieval(s.sentences)
    if q.phase == Phase.READY:
        q.raw_select(s.raw_ids)
    for n, batch in enumerate(s.batches):
        if q.phase != Phase.READY:
            break
        ids = q.begin_batch(batch.end_rank, batch.old_ids)
        if sum(q._store[i].tokens for i in ids) > batch.max_input_tokens:
            q.stop('input_infeasible', 'input_infeasible')
            break
        action = s.qid+':joint:'+str(n)
        try:
            ledger.reserve(action, batch.upper)
        except Unaffordable:
            q.stop('joint_unaffordable')
            break
        q.k_attempted = batch.end_rank
        trace.append(dict(action=action, input_ids=ids, end_rank=batch.end_rank))
        ledger.settle(action, batch.actual)
        if batch.failure:
            q.stop('joint_failure', batch.failure)
            break
        try:
            q.accept_analysis(batch.end_rank, ids, batch.selected, batch.gaps)
        except ContractError as exc:
            q.stop('joint_failure', str(exc))
            break
    if q.phase == Phase.READY:
        q.stop('policy_empirical')
    # Deterministic mock preference: latest feasible candidate, empty as fallback.
    selected = ()
    for ids in reversed(q.candidates):
        tokens = sum(q._store[i].tokens for i in ids)
        if tokens <= ledger.available and tokens <= s.context_window:
            selected = ids
            break
    cost = sum(q._store[i].tokens for i in selected)
    action = s.qid+':final_input'
    ledger.reserve(action, cost)
    prompt = '\n'.join(q._store[i].text for i in selected)
    answer = q.generate_once(lambda _: None if s.qa_failure else 'mock answer', prompt)
    # Mock assumes full input charged even if QA fails; real adapter needs receipt.
    ledger.settle(action, cost)
    return dict(qid=q.qid, selected=selected, prompt=prompt, k_valid=q.k_valid,
                k_attempted=q.k_attempted, used_rank=max((q._store[i].rank for i in selected), default=0),
                final_calls=q.final_calls, answer=answer, qa_status='technical_failure' if s.qa_failure else 'success',
                failure=q.failure, stop_reason=q.stop_reason, trace=trace,
                available=str(ledger.available), scoring_status='not_scored')
