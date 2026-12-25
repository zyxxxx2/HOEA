"""Online HOEA policies for costed, cached evidence replay."""
from .online import frozen_c_depth_stream as stream
from .online.runtime import BudgetLedger, amount
from .online.prefix_menu import REFERENCE
from .online.prefix_policy import Clock

class ClampedGrid:
    """Grid whose `cells` sees min(allowance, balances[-1]); everything else delegates."""
    def __init__(self, grid):
        self._g = grid
        self.max_balance = float(grid.balances[-1])

    def cells(self, price, allowance):
        return self._g.cells(price, min(float(allowance), self.max_balance))

    def __getattr__(self, name):
        return getattr(self._g, name)

class ClampedRouter:
    """Router view clamping the balance used for state lookups/features; probe/family/cref/... delegate unchanged."""
    def __init__(self, router):
        self._r = router
        self.grid = ClampedGrid(router.grid)

    def predict(self, price, allowance, incremental, features, mask):
        return self._r.predict(price, min(float(allowance), self.grid.max_balance), incremental, features, mask)

    def __getattr__(self, name):
        return getattr(self._r, name)

def select(paid, price, ledger, backend, token, trace, gains):
    k = trace['k']
    if not backend.read or backend.read[-1] != k:
        raise ValueError('Unpaid access')
    empty = next(c for c in paid.choices if c[0] == 0)
    options = [c for c in paid.choices if c[0] > 0 and c[0] & (c[0]-1) == 0]
    if not options:
        return empty
    ops = 1344 * len(options)
    fee = amount(ops / REFERENCE)
    if fee > ledger.available:
        trace['reason'] = 'head_unaffordable'
        return empty
    action = token + ':e5_head'
    ledger.reserve(action, fee)
    ledger.settle(action, fee)
    trace['extra_ops'] = ops
    feasible = [c for c in options if c[1] <= ledger.available]
    def rank(c):
        m, _, cost, _ = c
        value = float(gains[k][m]) - price * cost if m else 0.
        return value, -cost, -m
    return max([empty, *feasible], key=rank)


class Policy:
    """One instance owns one stream. Supply exactly one of depth or router."""
    def __init__(self, budget, clock, *, depth=None, router=None):
        if (depth is None) == (router is None):
            raise ValueError('Choose a fixed depth or a fitted ridge1 router')
        self.method = 'ridge1' if router is not None else f'fixed{depth}'
        _, self.probe = stream.specification(self.method)
        if router is not None and (router.probe != 1 or router.family != 'ridge'):
            raise ValueError('Expected a ridge router with probe 1')
        self.router = ClampedRouter(router) if router is not None else None
        self.clock = clock
        self.ledger = BudgetLedger(budget)
        self.position = 0

    def step(self, record, gains):
        """Replay one arrival. gains[k][m] holds sparse-head predictions."""
        backend = stream.backend(record, self.probe)
        price = self.clock.price(self.ledger)
        def finalize(*args):
            return select(*args, gains)
        self.position += 1
        return stream.execute(self.method, backend, self.ledger, price, self.router,
                              token=str(self.position), finalizer=finalize)
