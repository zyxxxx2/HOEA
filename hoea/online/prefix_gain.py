"""143 weighted ridge residuals. Training labels never belong to predict()."""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
import math
import numpy as np
from .prefix_menu import SCHEMAS, finite, fingerprint, prefix_features
from .runtime import amount
from .prefix_data import GROUP_DEFINITION

ETA_GRID = (.01, .1, 1., 10., 100.)
ALPHA_GRID = (0., .25, .5, .75, 1.)


@dataclass(frozen=True)
class PrefixPrior:
    means: dict
    counts: dict
    pool: float
    tau: float = 20.

    def __post_init__(self):
        if set(self.means) != set(self.counts) or self.tau < 0:
            raise ValueError('prior support mismatch')
        finite(self.pool)
        for m in self.means:
            if int(m) < 1 or self.counts[m] < 1:
                raise ValueError('invalid prior support')
            finite(self.means[m])
        object.__setattr__(self,'means',MappingProxyType(dict(self.means)))
        object.__setattr__(self,'counts',MappingProxyType(dict(self.counts)))

    @classmethod
    def fit(cls, labels, tau=20.):
        """labels: one mapping m->gain per query; caller supplies training only."""
        buckets, pools = {}, []
        for label in labels:
            if label:
                pools.append(float(np.mean(list(label.values()))))
            for m, g in label.items():
                if int(m) < 1 or not -1 <= finite(g) <= 1:
                    raise ValueError('invalid gain label')
                buckets.setdefault(int(m), []).append(float(g))
        pool = float(np.mean(pools)) if pools else 0.
        means = {m: (sum(gs)+tau*pool)/(len(gs)+tau) for m, gs in buckets.items()}
        return cls(means, {m: len(gs) for m, gs in buckets.items()}, pool, float(tau))

    def value(self, m):
        if m == 0:
            return 0., False
        if m in self.means:
            return self.means[m], False
        if not self.means:
            return 0., True
        nearest = min(self.means, key=lambda j: (abs(j-m), j))
        return self.means[nearest], True

    def to_dict(self):
        return dict(means={str(k): v for k, v in self.means.items()},
                    counts={str(k): v for k, v in self.counts.items()}, pool=self.pool, tau=self.tau)

    @classmethod
    def from_dict(cls, row):
        return cls({int(k): v for k, v in row['means'].items()},
                   {int(k): v for k, v in row['counts'].items()}, row['pool'], row['tau'])


@dataclass(frozen=True)
class WeightedScaler:
    mean: tuple
    scale: tuple

    @classmethod
    def fit(cls, x, weights):
        x, w = np.asarray(x, float), np.asarray(weights, float)
        if x.ndim != 2 or len(x) != len(w) or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError('invalid weighted design')
        w = w/w.sum()
        mean = np.einsum('i,ij->j', w, x)
        diff = x-mean
        var = np.einsum('i,ij,ij->j', w, diff, diff)
        scale = np.sqrt(var)
        scale[scale == 0] = 1.
        return cls(tuple(mean), tuple(scale))

    def transform(self, x):
        x = np.asarray(x, float)
        if x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('feature dimension/nonfinite mismatch')
        return (x-np.asarray(self.mean))/np.asarray(self.scale)


@dataclass(frozen=True)
class PrefixGainArtifact:
    variant: str
    schema: str
    prior: PrefixPrior
    scaler: WeightedScaler
    weights: tuple
    bias: float
    alpha: float
    eta: float
    training_qids: tuple
    training_groups: tuple
    projection_sha256: str = ''
    k_fixed: int = 6
    group_definition: str = GROUP_DEFINITION

    def __post_init__(self):
        if self.group_definition != GROUP_DEFINITION:
            raise ValueError('gain artifact uses another split/group protocol')
        schema, dim = SCHEMAS[self.variant]
        if self.schema != schema or len(self.weights) != dim or len(self.scaler.mean) != dim or len(self.scaler.scale) != dim:
            raise ValueError('feature schema mismatch (old 336 is not boundary-336)')
        if not 0 <= finite(self.alpha) <= 1 or finite(self.eta) <= 0:
            raise ValueError('invalid alpha/eta')
        if not all(math.isfinite(v) for v in (*self.weights, self.bias, *self.scaler.mean, *self.scaler.scale)) or any(v <= 0 for v in self.scaler.scale):
            raise ValueError('invalid model numbers')
        if self.k_fixed not in (2,4,6,10):
            raise ValueError('unsupported fixed-depth artifact')

    @classmethod
    def fit(cls, rows, variant='C', eta=.1, alpha=1., tau=20.):
        """rows contain qid/group/view/gains, exclusively the training partition."""
        if not rows or len({r['qid'] for r in rows}) != len(rows):
            raise ValueError('empty/duplicate training query')
        if any(r.get('group_definition', GROUP_DEFINITION) != GROUP_DEFINITION for r in rows):
            raise ValueError('mixed/old group definitions in training')
        schema, dim = SCHEMAS[variant]
        prior = PrefixPrior.fit([r['gains'] for r in rows], tau)
        x, y, weights = [], [], []
        if variant != 'A':
            for r in rows:
                fs = r.get('features', {}).get(variant)
                if fs is None:
                    fs = prefix_features(r['view'], variant)
                if set(fs) != set(r['gains']):
                    raise ValueError('feature/label support mismatch')
                for m in sorted(fs):
                    x.append(fs[m]); y.append(r['gains'][m]-prior.value(m)[0])
                    weights.append(1/len(fs))
        if x:
            scaler = WeightedScaler.fit(x, weights)
            z = scaler.transform(x)
            w = np.asarray(weights, float); w /= w.sum()
            y = np.asarray(y, float)
            # Weighted centering leaves intercept unregularized.
            zm = np.einsum('i,ij->j', w, z)
            ym = float(np.einsum('i,i->', w, y))
            zc, yc = z-zm, y-ym
            gram = np.einsum('i,ij,ik->jk', w, zc, zc)
            gram.flat[::dim+1] += float(eta)
            rhs = np.einsum('i,ij,i->j', w, zc, yc)
            theta = np.linalg.solve(gram, rhs)
            bias = ym-float(np.einsum('i,i->', zm, theta))
        else:
            scaler = WeightedScaler((0.,)*dim, (1.,)*dim)
            theta, bias = np.zeros(dim), 0.
        projections={r['view'].projection_sha256 for r in rows}
        depths={r['view'].k_fixed for r in rows}
        if len(depths)!=1:
            raise ValueError('cannot pool depths into a fixed-k head')
        if len(projections)!=1:
            raise ValueError('mixed projection artifacts in training')
        return cls(variant, schema, prior, scaler, tuple(theta), bias,
                   0. if variant == 'A' else alpha, eta,
                   tuple(r['qid'] for r in rows), tuple(sorted({r['group'] for r in rows})),next(iter(projections)),next(iter(depths)))

    def predict(self, view, features=None):
        if view.k_fixed!=self.k_fixed:
            raise ValueError('fixed-k gain artifact used at another depth')
        if self.alpha and self.variant in ('C','D') and view.projection_sha256!=self.projection_sha256:
            raise ValueError('paid markers use another projection artifact')
        gains, diagnostics = {0: 0.}, {}
        supported = [c.m for c in view.contexts[1:] if c.feasible and c.m in self.prior.means]
        if self.alpha and supported:
            features = prefix_features(view, self.variant) if features is None else features
        for c in view.contexts[1:]:
            if not c.feasible:
                continue
            mu, unseen = self.prior.value(c.m)
            raw, reason = 0., 'unseen_m_fallback' if unseen else 'prior_only'
            if self.alpha and not unseen:
                try:
                    z = self.scaler.transform(features[c.m])
                    raw = float(np.einsum('i,i->', z, self.weights))+self.bias
                    if not math.isfinite(raw):
                        raise ValueError('nonfinite residual')
                    reason = 'residual'
                except (ValueError, FloatingPointError):
                    raw, reason = 0., 'nonfinite_prediction_prior_fallback'
            gains[c.m] = float(np.clip(mu+self.alpha*raw, -1., 1.))
            diagnostics[c.m] = dict(prior=mu, raw_residual=raw, alpha=self.alpha, reason=reason)
        return gains, diagnostics

    def to_dict(self):
        return dict(variant=self.variant, schema=self.schema, prior=self.prior.to_dict(),
                    scaler=dict(mean=list(self.scaler.mean), scale=list(self.scaler.scale)),
                    weights=list(self.weights), bias=self.bias, alpha=self.alpha, eta=self.eta,
                    training_qids=list(self.training_qids), training_groups=list(self.training_groups),projection_sha256=self.projection_sha256,k_fixed=self.k_fixed,
                    group_definition=self.group_definition)

    @classmethod
    def from_dict(cls, row):
        expected = {'variant','schema','prior','scaler','weights','bias','alpha','eta','training_qids','training_groups','projection_sha256','k_fixed','group_definition'}
        if set(row) != expected:
            raise ValueError('unexpected/missing gain artifact fields')
        return cls(row['variant'], row['schema'], PrefixPrior.from_dict(row['prior']),
                   WeightedScaler(tuple(row['scaler']['mean']), tuple(row['scaler']['scale'])),
                   tuple(row['weights']), row['bias'], row['alpha'], row['eta'],
                   tuple(row['training_qids']), tuple(row['training_groups']),row['projection_sha256'],row['k_fixed'],row['group_definition'])

    @cached_property
    def sha256(self):
        return fingerprint(self.to_dict())


def choose_prefix(view, gains, price, available, allowed=None, fixed_m=None):
    finite(price, True); finite(available, True)
    candidates = []
    for c in view.contexts:
        if not c.feasible or amount(c.evidence_fee) > amount(available) or (allowed is not None and c.m not in allowed):
            continue
        if fixed_m is not None and c.m > min(fixed_m, len(view.sentences)):
            continue
        g = 0. if c.m == 0 or fixed_m is not None else finite(gains[c.m])
        candidates.append((g-price*c.evidence_fee, -c.evidence_fee, -c.m, c))
    if fixed_m is not None:
        return max(candidates, key=lambda v: v[3].m)[3] if candidates else view.contexts[0]
    return max(candidates, key=lambda v: v[:3])[3] if candidates else view.contexts[0]
