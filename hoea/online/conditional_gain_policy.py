"""139 query-only admission and paid-prefix control, with one shared ledger.

Forecasts select actions; Charge.quote alone authorizes their execution. Offline
target construction and cached replay use the same acquisition/fallback code.
No model, QA, labels or future stream are passed into the decision functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Callable, Mapping, Optional, Tuple

from .runtime import BudgetLedger, ContractError, Unaffordable, amount

VERSION = 'conditional-gain-policy-139-v1'
DEPTHS = (2, 4, 6, 8, 10)


def finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('nonfinite ' + name)
    return value


@dataclass(frozen=True)
class Context:
    ids: tuple
    prompt_hash: str
    evidence_fee: float
    feasible: bool = True

    def __post_init__(self):
        ids = tuple(str(s) for s in self.ids)
        if len(set(ids)) != len(ids) or not self.prompt_hash:
            raise ValueError('duplicate source or missing prompt hash')
        amount(self.evidence_fee)
        if not ids and float(self.evidence_fee) != 0:
            raise ValueError('empty context must cost zero')
        object.__setattr__(self, 'ids', ids)


EMPTY = Context((), 'direct', 0.)


@dataclass(frozen=True)
class Charge:
    quote: float
    actual: float
    failed: bool = False
    usage_known: bool = True

    def __post_init__(self):
        amount(self.quote)
        amount(self.actual)


@dataclass(frozen=True)
class PaidStep:
    depth: int
    charge: Charge
    context: Context

    def __post_init__(self):
        if self.depth not in DEPTHS:
            raise ValueError('unsupported checkpoint')


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    gain: float
    net_value: float
    expected_delta_cost: float
    used_prior: bool = False


def effective_gain(gain, prior_gain):
    if math.isfinite(float(gain)):
        return float(gain), False
    if prior_gain is None:
        raise ValueError('unknown gain requires a frozen prior')
    return finite(prior_gain, 'prior gain'), True


def entry_decision(gain, expected_cost, price, available, startup_quote,
                   prior_gain=None):
    """Only query-based forecasts and startup quote; no candidate processing fee."""
    g, prior = effective_gain(gain, prior_gain)
    c, lam = finite(expected_cost, 'expected cost'), finite(price, 'price')
    if c < 0 or lam < 0:
        raise ValueError('negative entry cost/price')
    a, quote = amount(available), amount(startup_quote)
    value = g-lam*c
    if quote > a:
        return Decision('DIRECT', 'startup_unaffordable', g, value, c, prior)
    return Decision('START_READ2' if value > 0 else 'DIRECT',
                    'mean_fallback' if prior else 'policy_empirical', g, value, c, prior)


def continue_decision(gain, expected_future_cost, price, available,
                      next_quote, current_evidence_fee, prior_gain=None):
    """future cost is processing+next context; subtract current unspent context."""
    g, prior = effective_gain(gain, prior_gain)
    future = finite(expected_future_cost, 'expected future cost')
    lam = finite(price, 'price')
    if future < 0 or lam < 0:
        raise ValueError('negative future cost/price')
    a, quote, current = amount(available), amount(next_quote), amount(current_evidence_fee)
    delta = future-float(current)  # Can be negative. This is not a ledger refund.
    value = g-lam*delta
    if current > a:
        return Decision('STOP', 'current_context_unaffordable', g, value, delta, prior)
    if quote+current > a:
        return Decision('STOP', 'protect_current_context', g, value, delta, prior)
    return Decision('READ_NEXT2' if value > 0 else 'STOP',
                    'mean_fallback' if prior else 'policy_empirical', g, value, delta, prior)


class UnknownUsage(ContractError):
    """An executed operation with no receipt makes the run incomplete."""


def pay(ledger, action_id, charge):
    """False means action was never executed; failed executions still settle."""
    try:
        ledger.reserve(action_id, charge.quote)
    except Unaffordable:
        return False
    if not charge.usage_known:
        # Keep reservation and do not manufacture a zero-cost settlement.
        raise UnknownUsage('unknown usage: ' + action_id)
    ledger.settle(action_id, charge.actual)
    return True


def latest_affordable(contexts, available):
    for context in reversed(tuple(contexts)):
        if context.feasible and amount(context.evidence_fee) <= amount(available):
            return context
    return EMPTY


@dataclass(frozen=True)
class Acquisition:
    context: Context
    attempted_depth: int
    valid_depth: int
    stop_reason: str
    success: bool


def acquire_entry(ledger, prefix, startup, step):
    if step.depth != 2:
        raise ValueError('entry must read rank prefix 2')
    if not pay(ledger, prefix+':startup', startup):
        return Acquisition(EMPTY, 0, 0, 'startup_unaffordable', False)
    if startup.failed:
        return Acquisition(EMPTY, 0, 0, 'retrieval_failure', False)
    if not pay(ledger, prefix+':read2', step.charge):
        return Acquisition(EMPTY, 0, 0, 'processing_unaffordable', False)
    if step.charge.failed:
        return Acquisition(EMPTY, 2, 0, 'processing_failure', False)
    context = latest_affordable((step.context,), ledger.available)
    if context is EMPTY:
        reason = 'input_infeasible' if not step.context.feasible else 'context_unaffordable'
        return Acquisition(EMPTY, 2, 2, reason, False)
    return Acquisition(context, 2, 2, '', True)


def acquire_next(ledger, prefix, current, current_depth, step):
    if step.depth != current_depth+2 or current_depth not in DEPTHS[:-1]:
        raise ValueError('next action must advance exactly two ranks')
    if amount(step.charge.quote)+amount(current.evidence_fee) > ledger.available:
        return Acquisition(current, current_depth, current_depth, 'protect_current_context', False)
    if not pay(ledger, prefix+':read'+str(step.depth), step.charge):
        return Acquisition(current, current_depth, current_depth, 'processing_unaffordable', False)
    if step.charge.failed:
        return Acquisition(current, step.depth, current_depth, 'processing_failure', False)
    selected = latest_affordable((current, step.context), ledger.available)
    if selected != step.context or not step.context.feasible:
        reason = 'input_infeasible' if not step.context.feasible else 'context_unaffordable'
        return Acquisition(selected, step.depth, step.depth, reason, False)
    return Acquisition(selected, step.depth, step.depth, '', True)


def finalize_context(ledger, prefix, context):
    context = latest_affordable((context,), ledger.available)
    if context.ids:
        fee = context.evidence_fee
        if not pay(ledger, prefix+':evidence', Charge(fee, fee)):
            raise ContractError('final context affordability changed')
    return context


@dataclass(frozen=True)
class TargetOutcome:
    gain: float
    delta_cost: float
    future_cost: float
    final_context: Context
    spent: float
    stop_reason: str
    attempted_depth: int
    valid_depth: int
    events: tuple


def quality(value):
    value = finite(value, 'quality')
    if not 0 <= value <= 1:
        raise ValueError('quality outside [0,1]')
    return value


def simulate_entry_target(available, startup, step, base_f1, next_f1,
                          base_em=0., next_em=0.):
    """Offline only. Exact empty/S2 outcomes, including sunk startup/processing."""
    base_f1, next_f1 = quality(base_f1), quality(next_f1)
    quality(base_em); quality(next_em)
    ledger = BudgetLedger(available)
    result = acquire_entry(ledger, 'target', startup, step)
    context = finalize_context(ledger, 'target', result.context)
    y = next_f1-base_f1 if context.ids else 0.
    return TargetOutcome(y, float(ledger.spent), float(ledger.spent), context,
                         float(ledger.spent), result.stop_reason, result.attempted_depth,
                         result.valid_depth, tuple(ledger.events))


def simulate_continue_target(available, current, step, current_f1, next_f1,
                             current_em=0., next_em=0., current_depth=None):
    """Offline only. Labels bind exact old/new context, never inherit new QA."""
    current_f1, next_f1 = quality(current_f1), quality(next_f1)
    quality(current_em); quality(next_em)
    if not current.feasible or amount(current.evidence_fee) > amount(available):
        raise ValueError('continuation target requires a payable current STOP')
    depth = step.depth-2 if current_depth is None else current_depth
    ledger = BudgetLedger(available)
    result = acquire_next(ledger, 'target', current, depth, step)
    context = finalize_context(ledger, 'target', result.context)
    # Full prompt hashes are checked by preparer. Empty/old fallback uses current QA.
    changed = result.success and context.prompt_hash == step.context.prompt_hash
    y = next_f1-current_f1 if changed else 0.
    delta = float(ledger.spent)-float(current.evidence_fee)
    return TargetOutcome(y, delta, float(ledger.spent), context, float(ledger.spent),
                         result.stop_reason, result.attempted_depth, result.valid_depth,
                         tuple(ledger.events))


@dataclass(frozen=True)
class BudgetView:
    budget: float
    spent: float
    available: float


@dataclass(frozen=True)
class PublicState:
    qid: str
    k_valid: int
    available: float
    spent: float
    budget: float
    current_context: Context
    next_quote: Optional[float]


@dataclass(frozen=True)
class Forecast:
    gain: float
    future_cost: float
    prior_gain: Optional[float] = None
    model_id: str = 'unspecified'


@dataclass(frozen=True)
class ReplayScenario:
    """Private cached outcomes. Never pass this object to a policy callback."""
    qid: str
    startup: Charge
    steps: tuple
    utility_by_prompt: Mapping
    base_f1: float = 0.
    base_em: float = 0.
    entry_actual_cost: Optional[float] = None

    def __post_init__(self):
        depths = tuple(s.depth for s in self.steps)
        if not self.qid or depths != DEPTHS[:len(depths)] or not depths:
            raise ValueError('requires ordered, nonempty checkpoint prefix')
        quality(self.base_f1); quality(self.base_em)
        if self.entry_actual_cost is not None:
            amount(self.entry_actual_cost)
        for step in self.steps:
            if step.context.prompt_hash not in self.utility_by_prompt:
                raise ValueError('missing exact-context QA outcome')
            f1, em = self.utility_by_prompt[step.context.prompt_hash]
            quality(f1); quality(em)


def replay_stream(scenarios, budget, estimate_callback, price_policy):
    """Diagnostic cache replay; zero actual QA calls, one logical finalization/query.

    Processing Charge includes the actual vector update and next-head invocation
    defined by the prepared tariff. Thus current-head costs are already sunk.
    No callback receives len(stream), future queries, usage receipts or QA labels.
    """
    ledger, rows = BudgetLedger(budget), []
    if not ledger.budget:
        # Prices may still be well-defined for a zero-budget direct stream.
        pass
    seen = set()
    for scenario in scenarios:  # Do not materialize the unknown future stream.
        if scenario.qid in seen:
            raise ValueError('duplicate query in stream')
        seen.add(scenario.qid)
        before = ledger.spent
        current, k, attempted, decisions, reason = EMPTY, 0, 0, [], ''

        def forecast_state(next_quote):
            view = PublicState(scenario.qid, k, float(ledger.available),
                               float(ledger.spent), float(ledger.budget), current, next_quote)
            forecast = estimate_callback(view)
            if not isinstance(forecast, Forecast):
                raise TypeError('callback must return Forecast')
            lam = price_policy(BudgetView(float(ledger.budget), float(ledger.spent),
                                         float(ledger.available)))
            return forecast, lam

        try:
            pred, lam = forecast_state(None)  # No actual first-batch quote at ENTRY.
            decision = entry_decision(pred.gain, pred.future_cost, lam,
                                      ledger.available, scenario.startup.quote, pred.prior_gain)
            decisions.append(dict(action=decision.action, reason=decision.reason,
                                  gain=decision.gain, lambda_value=lam,
                                  expected_delta_cost=decision.expected_delta_cost,
                                  net_value=decision.net_value, model_id=pred.model_id))
            if decision.action == 'START_READ2':
                result = acquire_entry(ledger, scenario.qid, scenario.startup, scenario.steps[0])
                current, k, attempted, reason = (result.context, result.valid_depth,
                                                  result.attempted_depth, result.stop_reason)
                if result.success:
                    for step in scenario.steps[1:]:
                        pred, lam = forecast_state(step.charge.quote)
                        decision = continue_decision(pred.gain, pred.future_cost, lam,
                                                     ledger.available, step.charge.quote,
                                                     current.evidence_fee, pred.prior_gain)
                        decisions.append(dict(action=decision.action, reason=decision.reason,
                                              gain=decision.gain, lambda_value=lam,
                                              expected_delta_cost=decision.expected_delta_cost,
                                              net_value=decision.net_value, model_id=pred.model_id))
                        if decision.action == 'STOP':
                            reason = decision.reason
                            break
                        result = acquire_next(ledger, scenario.qid, current, k, step)
                        current, k, attempted, reason = (result.context, result.valid_depth,
                                                          result.attempted_depth, result.stop_reason)
                        if not result.success:
                            break
                    if not reason:
                        reason = 'no_new_candidates'
            else:
                reason = decision.reason
            current = finalize_context(ledger, scenario.qid, current)
        except (UnknownUsage, ContractError) as exc:
            return dict(status='incomplete' if isinstance(exc, UnknownUsage) else 'invalid',
                        failure=str(exc), spent=float(ledger.spent),
                        reserved=float(ledger.budget-ledger.spent-ledger.available),
                        available=float(ledger.available), rows=rows, events=ledger.events,
                        actual_qa_calls=0)
        f1, em = (scenario.utility_by_prompt[current.prompt_hash] if current.ids
                  else (scenario.base_f1, scenario.base_em))
        rows.append(dict(qid=scenario.qid, f1=f1, em=em, spent=float(ledger.spent-before),
                         entry_actual_cost=scenario.entry_actual_cost,
                         final_sentence_ids=list(current.ids), prompt_hash=current.prompt_hash,
                         k_valid=k, k_attempted=attempted, stop_reason=reason,
                         logical_finalization_count=1, actual_qa_calls=0, decisions=decisions))
    if ledger.pending or not ledger.valid:
        raise ContractError('incomplete ledger')
    n = len(rows)
    return dict(status='complete', scope='cached_diagnostic_replay', rows=rows,
                f1=sum(r['f1'] for r in rows)/n if n else None,
                em=sum(r['em'] for r in rows)/n if n else None,
                spent=float(ledger.spent), reserved=0., available=float(ledger.available),
                entry_actual_cost=(sum(r['entry_actual_cost'] for r in rows)
                                   if all(r['entry_actual_cost'] is not None for r in rows) else None),
                entry_cost_complete=all(r['entry_actual_cost'] is not None for r in rows),
                entry_actual_cost_known_subtotal=sum(r['entry_actual_cost'] for r in rows
                                                     if r['entry_actual_cost'] is not None),
                actual_qa_calls=0, events=ledger.events)


def budget_clock(view, lam_low, lam_high, scale=1.):
    low, high, s = (finite(v, 'clock parameter') for v in (lam_low, lam_high, scale))
    if not 0 < low <= high or s <= 0:
        raise ValueError('invalid clock parameters')
    z = min(1., max(0., view.spent/view.budget)) if view.budget else 1.
    return s*low*(high/low)**z
