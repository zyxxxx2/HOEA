"""187 shared-budget replay. Policy inputs exclude labels and future semantics.

The backend is an interface guard over cached receipts, not physical model
execution. Compilation of counterfactuals belongs only to offline training.
"""
from dataclasses import dataclass
import math
import numpy as np
from . import adaptive_depth_diagnostic as ad
from .prefix_policy import bracket, EntryCalibrationArtifact
from .prefix_menu import fingerprint, REFERENCE
from .runtime import amount, BudgetLedger

METHODS = ('C_fixed6', 'K_mean', 'K_shallow')
BETAS = (.1, .2, .4, .8, 1.)
ALLOWANCES = (0., .1, .25, .5, 1., 2., 4., 8., 16., 512.)
ENTRY_ALLOWANCES = (0., .1, .25, .5, .75, 1., 1.5, 2., 4., 8., 16., 400.)


@dataclass(frozen=True)
class Grid:
    prices: tuple
    balances: tuple

    def __post_init__(self):
        for axis in (self.prices, self.balances):
            if (len(axis) < 2 or axis[0] != 0 or list(axis) != sorted(set(axis))
                    or not all(math.isfinite(x) and x >= 0 for x in axis)):
                raise ValueError('invalid continuation grid')

    def cells(self, price, allowance):
        if not math.isfinite(price) or not math.isfinite(float(allowance)):
            raise ValueError('nonfinite continuation state')
        if price == 0:
            pi, pj, pt = 0, 0, 0.
        else:
            i, j, pt = bracket(self.prices[1:], price, True)
            pi, pj = i+1, j+1
        ai, aj, at = bracket(self.balances, float(allowance))
        result = {}
        for p, wp in ((pi, 1-pt), (pj, pt)):
            for a, wa in ((ai, 1-at), (aj, at)):
                if wp*wa > 0:
                    cell = p*len(self.balances)+a
                    result[cell] = result.get(cell, 0.)+wp*wa
        return tuple(sorted(result.items()))

    def states(self):
        return [dict(price=p, allowance=a) for p in self.prices for a in self.balances]

    def to_dict(self):
        return dict(prices=list(self.prices), balances=list(self.balances))


def make_grid(clock, cref):
    old = ad.grid(clock, cref)
    prices = tuple(sorted({0., clock['scale']*clock['lower'],
                           clock['scale']*clock['upper'], *[s['price'] for s in old]}))
    return Grid(prices, tuple(cref*a for a in ALLOWANCES))


def controller_flops(rich, empty, n, corners):
    if corners not in (1, 2, 4):
        raise ValueError('unexpected interpolation corner count')
    # Four affine models per corner, then four weighted accumulations.
    return (8 + 8*(corners-1) +
            (corners*4*(4*ad.DIM+1)+(2*n*64 if empty else 0) if rich else 0))


def increment_quote(base, destination):
    # Full quotes contain all projected markers, regardless of how many final
    # prefixes turn out window-valid. This subtraction uses paid old work only.
    if destination.n < base.n:
        raise ValueError('nonincremental pool')
    value = destination.quote-base.score-base.projection
    if value < 0:
        raise ValueError('negative incremental quote')
    return value


def increment_actual(base, destination):
    reuse = base.projection if destination.projection > 0 else amount(0)
    value = destination.processing-base.score-reuse
    if value < 0 or value > increment_quote(base, destination):
        raise ValueError('incremental receipt exceeds public quote')
    return value


def training_outcomes(paid, price, allowance, rich, corners=1):
    """Offline counterfactuals only; not called by the stream controller."""
    base = paid[2]
    first = ad.forced(base, 2, price, allowance)
    outcomes = [first]*len(ad.ACTIONS)
    mask = np.zeros(len(ad.ACTIONS), bool); mask[0] = True
    if not first.ready:
        return outcomes, mask, 0
    remaining = amount(allowance)-base.startup-base.processing
    flops = controller_flops(rich, first.m == 0, base.n, corners)
    fee = amount(flops/REFERENCE)
    if fee > remaining:
        return outcomes, mask, 0
    spent = base.startup+base.processing+fee
    remaining -= fee
    c = ad.prefix(base, price, remaining)
    outcomes[0] = ad.Outcome(2, c[0], spent+c[1], True, 'stop2')
    for j, k in enumerate(ad.ACTIONS[1:], 1):
        dst = paid[k]
        if increment_quote(base, dst) > remaining:
            continue
        actual = increment_actual(base, dst)
        c = ad.prefix(dst, price, remaining-actual)
        outcomes[j] = ad.Outcome(k, c[0], spent+actual+c[1], True, 'expanded')
        mask[j] = True
    return outcomes, mask, flops


class Router:
    def __init__(self, grid, saved):
        self.grid, self.saved = grid, saved
        self.alpha = float(saved['alpha'])
        self.means = np.asarray(saved['means'], float)
        self.support = np.asarray(saved['counts'], int) > 0
        self.mean = np.asarray(saved['mean'], float)
        self.mean_support = np.asarray(saved['mean_supported'], bool)
        self.centers = np.asarray(saved['centers'], float)
        self.scales = np.asarray(saved['scales'], float)
        self.weights = np.asarray(saved['weights'], float)
        self.biases = np.asarray(saved['biases'], float)
        s = len(grid.prices)*len(grid.balances)
        if (self.means.shape != (s, 4) or self.mean.shape != (s, 5)
                or self.weights.shape != (s, 4, ad.DIM)
                or self.centers.shape != self.weights.shape
                or self.scales.shape != self.weights.shape
                or self.support.shape != (s, 4) or self.mean_support.shape != (s, 5)
                or self.biases.shape != (s, 4) or (self.scales <= 0).any()
                or not 0 <= self.alpha <= 1):
            raise ValueError('bad continuous router schema')
        if not all(np.isfinite(a).all() for a in (self.means, self.mean,
                self.centers, self.scales, self.weights, self.biases)):
            raise ValueError('nonfinite router')
        self.sha256 = fingerprint(dict(grid=grid.to_dict(), model=saved))

    def rich(self, method):
        return method == 'K_shallow' and self.alpha > 0

    def predict(self, cells, features, method, mask):
        rich = self.rich(method)
        estimates = np.zeros(5); support = np.ones(5, bool)
        for cell, weight in cells:
            if rich:
                x = np.asarray(features, float)
                if x.shape != (ad.DIM,) or not np.isfinite(x).all():
                    raise ValueError('bad paid feature input')
                correction = np.einsum('ij,ij->i',
                    (x-self.centers[cell])/self.scales[cell], self.weights[cell])
                value = np.r_[0., self.means[cell]+self.alpha*(correction+self.biases[cell])]
                support[1:] &= self.support[cell]
            else:
                value = self.mean[cell]
                support &= self.mean_support[cell]
            estimates += weight*value
        valid = np.asarray(mask, bool) & support
        valid[0] = True
        maximum = np.max(estimates[valid])
        choice = next(i for i in range(5) if valid[i] and estimates[i] >= maximum-ad.EPS)
        return choice, estimates, valid


class ReplayBackend:
    """No quality, gold, source, group or question-bank metadata in this object.

    Only lengths/architecture quotes are accessible until payment. Private
    cache contents can only be revealed after the associated reservation.
    """
    def __init__(self, paid, features):
        self._paid, self._features = paid, features
        self.startup = paid[2].startup
        self.revealed = []
        if any(p.startup != self.startup for p in paid.values()):
            raise ValueError('startup differs across depths')

    def quote(self, k, incremental=False):
        if not self.revealed and incremental:
            raise ValueError('increment quote before probe')
        return increment_quote(self._paid[2], self._paid[k]) if incremental else self._paid[k].quote

    def reveal(self, k, ledger, action, incremental=False):
        quote = self.quote(k, incremental)
        if action not in ledger.pending or ledger.pending[action] != quote:
            raise ValueError('unreserved semantic reveal')
        expected = [2] if incremental else []
        if self.revealed != expected:
            raise ValueError('repeated or out-of-order analysis')
        paid = self._paid[k]
        actual = increment_actual(self._paid[2], paid) if incremental else paid.processing
        ledger.settle(action, actual)
        self.revealed.append(k)
        return paid

    def features(self, m):
        if self.revealed != [2]:
            raise ValueError('feature access before paid probe or after expansion')
        return self._features[m]


def policy_binding(method, heads, router, tariff_sha):
    return fingerprint(dict(protocol=187, method=method, cost=tariff_sha,
        heads={str(k):h.sha256 for k,h in heads.items()},
        router=None if method == 'C_fixed6' else router.sha256,
        contract='187-incremental-bilinear-v1'))


def execute(method, backend, ledger, price, router=None, entry=None,
            policy_sha=None, cost_sha=None, token='q'):
    """One arriving query; no iterable/length/quality/source reaches this API."""
    if method not in METHODS:
        raise ValueError('unknown policy')
    if not math.isfinite(price) or price < 0:
        raise ValueError('bad query price')
    if entry and (entry.policy_sha256 != policy_sha or entry.cost_sha256 != cost_sha):
        raise ValueError('entry policy/cost binding mismatch')
    if entry and ledger.budget > amount(entry.balances[-1]):
        raise ValueError('budget exceeds declared entry coverage; no saturation extrapolation')
    before = ledger.spent; allowance = ledger.available
    event_start = len(ledger.events)
    trace = dict(price=price, k=0, m=0, started=False, controller_flops=0,
                 controller_corners=0, logical_finalizations=1)
    def pay(name, quote, actual):
        aid = token+':'+name
        ledger.reserve(aid, quote); ledger.settle(aid, actual)
    def finish(paid=None):
        if paid is not None:
            c = ad.prefix(paid, price, ledger.available)
            trace['m'] = c[0]
            pay('evidence', c[1], c[1])
        if not ledger.valid or ledger.pending or ledger.spent > ledger.budget:
            raise ValueError('invalid/unsettled shared ledger')
        trace.update(spent_delta=str(ledger.spent-before), spent=str(ledger.spent),
                     available=str(ledger.available), before=str(before),
                     revealed=list(backend.revealed), events=ledger.events[event_start:])
        return trace
    if backend.startup > allowance:
        trace['reason'] = 'startup_unaffordable'; return finish()
    if entry:
        start, reason, value = entry.decide(price, float(allowance), float(backend.startup))
        trace.update(entry_value=value, reason=reason)
        if not start:
            return finish()
    pay('startup', backend.startup, backend.startup); trace['started'] = True
    k = 6 if method == 'C_fixed6' else 2
    quote = backend.quote(k)
    if quote > ledger.available:
        trace['reason'] = 'processing_unaffordable'; return finish()
    aid = token+':process'+str(k)
    ledger.reserve(aid, quote)
    paid = backend.reveal(k, ledger, aid)
    trace['k'] = k
    if method == 'C_fixed6':
        trace['reason'] = 'fixed6'; return finish(paid)
    if router is None:
        raise ValueError('missing router')
    cells = router.grid.cells(price, allowance)
    probe_m = ad.prefix(paid, price, ledger.available)[0]
    rich = router.rich(method)
    flops = controller_flops(rich, probe_m == 0, paid.n, len(cells))
    fee = amount(flops/REFERENCE)
    if fee > ledger.available:
        trace['reason'] = 'controller_unaffordable'; return finish(paid)
    pay('controller', fee, fee)
    trace.update(controller_flops=flops, controller_corners=len(cells), probe_m=probe_m)
    mask = np.ones(5, bool)
    for j, destination in enumerate(ad.ACTIONS[1:], 1):
        mask[j] = backend.quote(destination, True) <= ledger.available
    features = backend.features(probe_m) if rich else None
    action, predicted, supported = router.predict(cells, features, method, mask)
    trace.update(action=action, predicted=predicted.tolist(), feasible=supported.tolist(),
                 cells=[list(c) for c in cells])
    if action:
        k = ad.ACTIONS[action]
        aid = token+':expand'+str(k)
        ledger.reserve(aid, backend.quote(k, True))
        paid = backend.reveal(k, ledger, aid, True)
        trace['k'] = k
    trace['reason'] = 'expanded' if action else 'stop2'
    return finish(paid)


def training_panel(queries, labels, states):
    n, s = len(queries), len(states)
    result = dict(x=np.zeros((n,s,ad.DIM)))
    for tag in ('mean', 'rich'):
        result[tag+'_y'] = np.zeros((n,s,5))
        result[tag+'_mask'] = np.zeros((n,s,5), bool)
    for i, query in enumerate(queries):
        paid, features = query
        for si, state in enumerate(states):
            p, a = state['price'], state['allowance']
            first = ad.forced(paid[2], 2, p, a)
            if first.ready:
                result['x'][i,si] = features[first.m]
            for tag in ('mean','rich'):
                outcomes, mask, _ = training_outcomes(paid, p, a, tag == 'rich')
                utility = np.asarray([labels[i][o.k][o.m]-p*float(o.cost) for o in outcomes])
                result[tag+'_y'][i,si] = utility-utility[0]
                result[tag+'_mask'][i,si] = mask
    return result


def fit_router(panel, indices, selection, grid):
    # eta/alpha were already selected by 185 without the relevant outer groups.
    model = ad.fit_models(panel['x'], panel['rich_y'], panel['rich_mask'],
                          indices, etas=(selection['eta'],))
    mean = ad.mean_model(panel['mean_y'], panel['mean_mask'], indices)
    saved = dict(eta=selection['eta'], alpha=selection['alpha'],
        **{k:model[k].tolist() for k in ('means','counts','centers','scales')},
        weights=model['weights'][0].tolist(), biases=model['biases'][0].tolist(),
        mean=mean['means'].tolist(), mean_supported=mean['supported'].tolist())
    return Router(grid, saved)


def calibrate(queries, labels, routers, grid, clock, cref, bindings, cost_sha):
    """OOF forced-policy outcomes -> query-only tables. Labels are offline only."""
    prices = clock.grid()
    balances = tuple(cref*a for a in ENTRY_ALLOWANCES)
    shape = (len(queries),len(prices),len(balances))
    arrays = {}; tables = {}
    for method in METHODS:
        gains = np.zeros(shape); costs = np.zeros(shape)
        ks = np.zeros(shape, np.int16); ms = np.zeros(shape, np.int16)
        for i, (paid, features) in enumerate(queries):
            for pi, price in enumerate(prices):
                for ai, balance in enumerate(balances):
                    ledger = BudgetLedger(amount(balance)+paid[2].startup)
                    trace = execute(method, ReplayBackend(paid, features), ledger,
                        price, routers[i], token='cal')
                    k, m = trace['k'],trace['m']
                    gains[i,pi,ai] = labels[i][k or 2][m]-labels[i][2][0]
                    costs[i,pi,ai] = float(ledger.spent-paid[2].startup)
                    if costs[i,pi,ai] < 0:
                        raise ValueError('startup simulation invalid')
                    ks[i,pi,ai], ms[i,pi,ai] = k,m
        table = EntryCalibrationArtifact(prices, balances,
            tuple(map(tuple,gains.mean(axis=0).tolist())),
            tuple(map(tuple,costs.mean(axis=0).tolist())), len(queries), balances[-1],
            bindings[method], cost_sha)
        table.validate_clock(clock); tables[method] = table
        for key, value in dict(gains=gains, costs=costs, k=ks, m=ms).items():
            arrays[method+'_'+key] = value
    return tables, arrays
