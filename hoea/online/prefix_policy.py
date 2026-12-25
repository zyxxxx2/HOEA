"""143 query-only entry tables and one-pass execution on the shared ledger."""
from __future__ import annotations
from dataclasses import dataclass
from dataclasses import asdict
import bisect
import math
import numpy as np
from .runtime import BudgetLedger, ContractError, Unaffordable, amount
from .conditional_gain_policy import UnknownUsage
from .prefix_menu import finite, fingerprint
from .prefix_gain import choose_prefix

BALANCE_MULTIPLIERS = (0., .1, .25, .5, .75, 1., 1.5, 2., 4., 8., 16.)


def policy_binding(gain,allowed=None,fixed_m=None):
    if allowed is None and fixed_m is None:
        return gain.sha256
    return fingerprint([gain.sha256,sorted(allowed) if allowed is not None else None,fixed_m])


@dataclass(frozen=True)
class Clock:
    lower: float
    upper: float
    scale: float = 1.
    enabled: bool = True

    def __post_init__(self):
        if self.enabled and not 0 < self.lower <= self.upper:
            raise ValueError('invalid price range')
        if finite(self.scale, True) == 0:
            raise ValueError('positive clock scale required')

    def price(self, ledger):
        if not self.enabled:
            return 0.
        z = float(ledger.spent/ledger.budget) if ledger.budget else 0.
        lo,hi=self.scale*self.lower,self.scale*self.upper
        return min(hi,max(lo,lo*math.exp(math.log(self.upper/self.lower)*z)))

    def grid(self):
        if not self.enabled:
            return (0.,)
        lo, hi = self.lower*self.scale, self.upper*self.scale
        values=[lo*math.exp(math.log(hi/lo)*i/32) for i in range(33)]
        values[0],values[-1]=lo,hi
        return tuple(sorted({0.,*values}))


def bracket(grid, value, logarithmic=False):
    if not grid or value < grid[0] or value > grid[-1]:
        raise ValueError('out of interpolation domain')
    j = bisect.bisect_left(grid, value)
    if j < len(grid) and grid[j] == value:
        return j, j, 0.
    i = j-1
    transform = math.log if logarithmic else float
    t = (transform(value)-transform(grid[i]))/(transform(grid[j])-transform(grid[i]))
    return i, j, t


@dataclass(frozen=True)
class EntryCalibrationArtifact:
    prices: tuple
    balances: tuple
    gains: tuple
    costs: tuple
    n_queries: int
    saturation: float
    policy_sha256: str
    cost_sha256: str

    def __post_init__(self):
        if not self.prices or self.prices[0] != 0 or not self.balances or self.balances[0] != 0:
            raise ValueError('zero price/balance slice required')
        for axis in (self.prices, self.balances):
            if list(axis) != sorted(set(axis)) or any(not math.isfinite(x) or x < 0 for x in axis):
                raise ValueError('invalid table grid')
        shape = len(self.prices), len(self.balances)
        g, c = np.asarray(self.gains), np.asarray(self.costs)
        if g.shape != shape or c.shape != shape or not np.isfinite(g).all() or not np.isfinite(c).all() or (c < 0).any():
            raise ValueError('missing/nonfinite entry cell')
        if self.n_queries < 1 or self.saturation not in self.balances or not self.policy_sha256 or not self.cost_sha256:
            raise ValueError('missing table provenance/saturation')

    def validate_clock(self, clock):
        required = clock.grid()
        if required[-1] > self.prices[-1] or (clock.enabled and required[1] < self.prices[1]):
            raise ValueError('entry grid does not cover frozen clock')

    def lookup(self, price, balance):
        finite(price, True); finite(balance, True)
        balance = min(balance, self.saturation)
        ai, aj, at = bracket(self.balances, balance)
        if price == 0:
            pi, pj, pt = 0, 0, 0.
        else:
            i, j, pt = bracket(self.prices[1:], price, True)
            pi, pj = i+1, j+1
        def interp(matrix):
            left = (1-at)*matrix[pi][ai]+at*matrix[pi][aj]
            right = (1-at)*matrix[pj][ai]+at*matrix[pj][aj]
            return (1-pt)*left+pt*right
        return interp(self.gains), interp(self.costs)

    def decide(self, price, available, startup_quote):
        if startup_quote > available:
            return False, 'startup_unaffordable', 0.
        try:
            g, c = self.lookup(price, available-startup_quote)
        except ValueError:
            return False, 'entry_calibration_out_of_domain', 0.
        v = g-price*(startup_quote+c)
        return v > 0, 'entry_positive' if v > 0 else 'entry_nonpositive', v

    def to_dict(self):
        return dict(prices=list(self.prices), balances=list(self.balances),
                    gains=[list(r) for r in self.gains], costs=[list(r) for r in self.costs],
                    n_queries=self.n_queries, saturation=self.saturation,
                    policy_sha256=self.policy_sha256, cost_sha256=self.cost_sha256)

    @classmethod
    def from_dict(cls, r):
        expected={'prices','balances','gains','costs','n_queries','saturation','policy_sha256','cost_sha256'}
        if set(r) != expected:
            raise ValueError('unexpected/missing entry fields')
        return cls(tuple(r['prices']), tuple(r['balances']), tuple(map(tuple,r['gains'])),
                   tuple(map(tuple,r['costs'])), r['n_queries'], r['saturation'],
                   r['policy_sha256'], r['cost_sha256'])


@dataclass(frozen=True)
class Receipt:
    actual: float
    failed: bool = False
    usage_known: bool = True

    def __post_init__(self):
        finite(self.actual, True)


def settle(ledger, action, receipt):
    if not receipt.usage_known:
        raise UnknownUsage('unknown usage: '+action)
    ledger.settle(action, receipt.actual)


class PrefixPolicy:
    """Backend calls happen only after corresponding reservations.

    The backend has no QA labels. Cached replay and native backends implement
    the same startup/quote/analyze/answer methods; no stream length is provided.
    """
    def __init__(self, gain, clock, entry=None, *, allowed=None, fixed_m=None, always=False,
                 diagnostic_entry_override=False):
        self.gain, self.clock, self.entry = gain, clock, entry
        self.allowed, self.fixed_m, self.always = allowed, fixed_m, always
        self.finalized = set()
        self.diagnostic_entry_override=diagnostic_entry_override
        if entry:
            if entry.policy_sha256 != policy_binding(gain,allowed,fixed_m) and not diagnostic_entry_override:
                raise ValueError('entry/gain policy binding mismatch')
            entry.validate_clock(clock)

    def run_query(self, question, startup_quote, backend, ledger, instance_id,
                  force_start=False, price_override=None,compact=False):
        if instance_id in self.finalized:
            raise ContractError('query instance finalized twice')
        if self.entry and self.entry.cost_sha256!=backend.tariff.sha256:
            raise ValueError('entry calibration cost contract mismatch')
        price = self.clock.price(ledger) if price_override is None else finite(price_override, True)
        start_spent = ledger.spent
        reason, net, start = 'clock_disabled', 0., False
        if force_start or self.always:
            start, reason = True, 'forced_start'
        elif self.clock.enabled and self.entry:
            start, reason, net = self.entry.decide(price, float(ledger.available), startup_quote)
        elif self.clock.enabled and self.entry is None:
            reason = 'direct_reference'
        view, chosen, diagnostics = None, None, {}
        processing = 0.
        if start:
            try:
                ledger.reserve(instance_id+':startup', startup_quote)
            except Unaffordable:
                reason = 'startup_unaffordable'
            else:
                startup = backend.startup(question)
                settle(ledger, instance_id+':startup', startup)
                if startup.failed:
                    reason = 'retrieval_failure'
                else:
                    quote = backend.processing_quote(self.gain)
                    try:
                        ledger.reserve(instance_id+':processing', quote)
                    except Unaffordable:
                        reason = 'processing_unaffordable'
                    else:
                        view, receipt = backend.analyze(self.gain)
                        if not receipt.usage_known:
                            settle(ledger, instance_id+':processing', receipt)
                        if receipt.failed:
                            processing = receipt.actual
                            settle(ledger, instance_id+':processing', receipt)
                            reason = 'processing_failure'
                        else:
                            gains, diagnostics = backend.predict(self.gain, view)
                            overhead = backend.head_actual(self.gain, view)
                            processing = receipt.actual+overhead
                            settle(ledger, instance_id+':processing', Receipt(processing))
                            chosen = choose_prefix(view, gains, price, ledger.available,
                                                   self.allowed, self.fixed_m)
                            reason = 'selected' if chosen.m else 'paid_empty'
        if chosen is None:
            chosen = backend.direct_context(question)
        action = instance_id+':evidence'
        ledger.reserve(action, chosen.evidence_fee)
        ledger.settle(action, chosen.evidence_fee)
        # Mark closed before dispatch, including failed/unknown final QA.
        self.finalized.add(instance_id)
        answer = backend.answer(chosen)
        if compact:
            return dict(m=chosen.m,spent_delta=float(ledger.spent-start_spent),
                        logical_finalizations=1,actual_qa_calls=backend.actual_qa_calls)
        return dict(instance_id=instance_id, m=chosen.m, ids=list(chosen.ids),
                    prompt_hash=chosen.prompt_hash, input_ids=list(chosen.input_ids),
                    price=price, entry_net=net, stop_reason=reason,
                    processing_fee=processing, evidence_fee=chosen.evidence_fee,
                    spent_delta=float(ledger.spent-start_spent), spent=float(ledger.spent),
                    available=float(ledger.available), reserved=str(sum(ledger.pending.values(), amount(0))),
                    diagnostics=diagnostics, logical_finalizations=1,
                    actual_qa_calls=backend.actual_qa_calls, answer=answer)


class CachedPrefixBackend:
    """Only paid inputs and cost receipts. QA labels stay in offline evaluator."""
    def __init__(self, view, lengths, startup, tariff, marker_dim, *, score_receipt=None,
                 startup_receipt=None, precomputed=None,cost_cache=None):
        self.view, self.lengths, self.tariff = view, tuple(lengths), tariff
        if len(self.lengths) != len(view.sentences):
            raise ValueError('pair/source count mismatch')
        self.startup_fee, self.marker_dim = startup, marker_dim
        self.score_receipt = score_receipt
        self.startup_receipt = startup_receipt or Receipt(startup)
        self.precomputed = precomputed
        self.actual_qa_calls = 0
        self.started = False
        self.cost_cache={} if cost_cache is None else cost_cache

    def startup(self, question):
        self.started = True
        return self.startup_receipt

    def processing_quote(self, gain):
        if not self.started:
            raise ContractError('metadata opened before START')
        key=(self.tariff.sha256,gain.sha256,'quote')
        if key not in self.cost_cache:
            self.cost_cache[key]=self.tariff.quote(self.lengths,self.marker_dim,gain.variant,gain.alpha)
        return self.cost_cache[key]

    def analyze(self, gain):
        if not self.started:
            raise ContractError('body opened before START')
        key=(self.tariff.sha256,'score')
        if key not in self.cost_cache:self.cost_cache[key]=self.tariff.scoring_fee(self.lengths)
        return self.view, self.score_receipt or Receipt(self.cost_cache[key])

    def predict(self, gain, view):
        if self.precomputed is not None:
            return self.precomputed() if callable(self.precomputed) else self.precomputed
        return gain.predict(view)

    def head_actual(self, gain, view):
        key=(self.tariff.sha256,gain.sha256,'head')
        if key in self.cost_cache:return self.cost_cache[key]
        n_heads = sum(c.feasible and c.m in gain.prior.means for c in view.contexts[1:])
        if not n_heads:
            return 0.
        fee=self.tariff.head_fee(len(self.lengths), self.marker_dim, n_heads, gain.variant, gain.alpha)
        self.cost_cache[key]=fee
        return fee

    def direct_context(self, question):
        return self.view.contexts[0]

    def answer(self, context):
        return None  # Offline labels are joined only after policy.run_query returns.
