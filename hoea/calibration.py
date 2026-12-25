"""Offline fitting and calibration. Never supply QA labels to Policy.step."""
import math
import numpy as np
from .online.prefix_policy import Clock
from .online.frozen_c_depth_learning import DEPTHS

EXT_FACTORS = tuple(2.**e for e in range(-5, 5))

def ext_static_clocks(config):
    base = config['scale']*math.sqrt(config['lower']*config['upper'])
    return {a: Clock(base*a, base*a) for a in EXT_FACTORS}

def ext_curves(config):
    """10 static + 45 rising pairs + original dynamic clock = 56 candidates."""
    static = ext_static_clocks(config); base = static[1.].lower; out = {}
    for i, a in enumerate(EXT_FACTORS):
        for b in EXT_FACTORS[i:]:
            key = 'static_a%g' % a if a == b else 'dynamic_a%g_to%g' % (a, b)
            clock = Clock(static[a].lower, static[b].lower)
            out[key] = dict(key=key, kind='static' if a == b else 'dynamic', a_start=a, a_end=b,
                clock=clock.__dict__, log_rise=math.log(clock.upper/clock.lower))
    old = Clock(**config)
    out['dynamic_original'] = dict(key='dynamic_original', kind='dynamic',
        a_start=old.lower*old.scale/base, a_end=old.upper*old.scale/base,
        clock=old.__dict__, log_rise=math.log(old.upper/old.lower))
    return out

def ridge(x,y,g):
    weight = 1./np.bincount(g)[g]
    weight /= weight.sum()
    mu = np.dot(weight,x)
    sd = np.maximum(np.sqrt(np.dot(weight,(x-mu)**2)),1e-3)
    z = np.column_stack(((x-mu)/sd,np.ones(len(g))))
    gram = np.dot(z.T,weight[:,None]*z)
    gram.flat[::len(gram)+1] += 0.1
    gram[-1,-1] -= 0.1
    coef = np.linalg.solve(gram,np.dot(z.T,y*weight))
    if not np.isfinite(coef).all(): raise ValueError('Ridge failed')
    return np.vstack([mu,sd,coef[:-1],np.full_like(mu,coef[-1])])

def apply(x,w):
    return np.dot((x-w[0])/w[1],w[2])+w[3,0]


def calibrate(config, evaluate, *, dynamic):
    """evaluate(depth, clock) returns one (mean F1, mean TE) pair per Cal order.
    A depth of None requests the dynamic router. Reset the ledger per order.
    """
    candidates = []
    for spec in ext_curves(config).values():
        for depth in ([None] if dynamic else DEPTHS):
            clock = Clock(**spec['clock'])
            rows = np.asarray(evaluate(depth, clock), dtype=float)
            if rows.ndim != 2 or rows.shape[1] != 2 or not len(rows) or not np.isfinite(rows).all():
                raise ValueError('Expected complete finite calibration results')
            scores = rows[:, 0]
            utility = scores.mean() - .5 * scores.std()
            rank = (-round(utility, 12), rows[:, 1].mean(), spec['kind'] != 'static',
                    spec['log_rise'], -spec['a_start'], spec['key'], depth or 0)
            candidates.append((rank, depth, clock))
    rank, depth, clock = min(candidates, key=lambda item: item[0])
    return dict(depth=depth, clock=clock, key=rank[5])
