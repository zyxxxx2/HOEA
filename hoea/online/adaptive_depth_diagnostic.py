"""185 local diagnostics. Labels stay outside paid decisions and features.

This is a fixed-price, per-query allowance experiment, not a shared-stream
executor. Existing C heads and all exact prompt labels remain unchanged.
"""
from dataclasses import dataclass
from decimal import Decimal
import math
import numpy as np
from .prefix_menu import REFERENCE, prefix_features, fingerprint
from .prefix_gain import ETA_GRID, ALPHA_GRID
from .prefix_training import head_actual
from .runtime import amount

DEPTHS = (1, 2, 4, 6, 8, 10)
ACTIONS = (2, 4, 6, 8, 10)
PRICE_FACTORS = (.25, .5, 1., 2., 4.)
ALLOWANCES = (.1, .25, .5, 1., 2., 4.)
EPS = 1e-12
MIN_SUPPORT = 20
DIM = 272


@dataclass(frozen=True)
class PaidDepth:
    """No answers, F1, groups, dataset identity, or future-depth features."""
    startup: Decimal
    quote: Decimal
    processing: Decimal
    score: Decimal
    projection: Decimal
    choices: tuple  # m, Decimal evidence fee, float evidence fee, predicted gain
    n: int
    input_dim: int


@dataclass(frozen=True)
class Outcome:
    k: int
    m: int
    cost: Decimal
    ready: bool
    reason: str


def compile_paid(row, head, tariff):
    gains, _ = head.predict(row['view'])
    choices = tuple((c.m, amount(c.evidence_fee), c.evidence_fee, gains[c.m])
                    for c in row['view'].contexts if c.feasible)
    score = tariff.scoring_fee(row['pair_lengths'])
    head_fee = head_actual(row, head, tariff)
    projection = 2*len(row['pair_lengths'])*row['marker_dim']*64/REFERENCE
    if head.alpha == 0 or head_fee == 0:
        projection = 0.
    paid = PaidDepth(amount(row['startup_fee']),
        amount(tariff.quote(row['pair_lengths'], row['marker_dim'], 'C', head.alpha)),
        amount(score+head_fee), amount(score), amount(projection), choices,
        len(row['pair_lengths']), row['marker_dim'])
    if paid.processing > paid.quote:
        raise ValueError('processing exceeds quote')
    return paid


def prefix(paid, price, available):
    feasible = [c for c in paid.choices if c[1] <= available]
    if not feasible:
        raise ValueError('missing free empty context')
    return max(feasible, key=lambda c: (c[3]-price*c[2], -c[2], -c[0]))


def forced(paid, k, price, allowance):
    available = amount(allowance)
    if paid.startup > available:
        return Outcome(k, 0, amount(0), False, 'startup_unaffordable')
    available -= paid.startup
    if paid.quote > available:
        return Outcome(k, 0, paid.startup, False, 'processing_unaffordable')
    available -= paid.processing
    c = prefix(paid, price, available)
    return Outcome(k, c[0], paid.startup+paid.processing+c[1], True,
                   'selected' if c[0] else 'paid_empty')


def controller_flops(rich, empty, n):
    # Existing C has already projected the paid markers and formed all prefixes.
    # 4 action comparisons; rich: standardize272 plus four affine predictions.
    return 8 + (4*2*DIM + 4*(2*DIM+1) + (2*n*64 if empty else 0) if rich else 0)


def continuation(paid_by_k, price, allowance, rich):
    """Quote/settle one probe, one controller, and at most one expansion.

    Only paid choices at the chosen terminal depth are used. This offline
    routine materializes counterfactual receipts, not free online previews.
    """
    base = paid_by_k[2]
    first = forced(base, 2, price, allowance)
    outcomes = [first]*len(ACTIONS)
    mask = np.zeros(len(ACTIONS), bool); mask[0] = True
    if not first.ready:
        return outcomes, mask, 0
    remaining = amount(allowance)-base.startup-base.processing
    flops = controller_flops(rich, first.m == 0, base.n)
    fee = amount(flops/REFERENCE)
    if fee > remaining:
        return outcomes, mask, 0
    spent = base.startup+base.processing+fee
    remaining -= fee
    c = prefix(base, price, remaining)
    outcomes[0] = Outcome(2, c[0], spent+c[1], True, 'stop2')
    for ai, k in enumerate(ACTIONS[1:], 1):
        dst = paid_by_k[k]
        if dst.n < base.n or dst.score < base.score:
            raise ValueError('nonincremental candidate pool')
        # Reuse old projected markers, but recompute the terminal C head.
        reuse = base.projection if dst.projection > 0 else amount(0)
        actual = dst.processing-base.score-reuse
        quote = dst.quote-base.score-reuse
        if actual < 0 or actual > quote:
            raise ValueError('invalid incremental processing contract')
        if quote > remaining:
            continue
        c = prefix(dst, price, remaining-actual)
        outcomes[ai] = Outcome(k, c[0], spent+actual+c[1], True, 'expanded')
        mask[ai] = True
    if any(o.cost > amount(allowance) for o, valid in zip(outcomes, mask) if valid):
        raise ValueError('allowance overspent')
    return outcomes, mask, flops


def empty_features(view):
    ss = sorted(view.sentences, key=lambda s: -s.score)
    n = len(ss)
    if n == 0:
        raise ValueError('empty paid pool')
    vectors = np.asarray([s.vector for s in ss], float)
    scores = np.asarray([s.score for s in ss], float)
    mean = vectors.mean(axis=0)
    stats = np.asarray([math.log1p(n), 0., 0., 0.,
        math.log1p(view.contexts[0].baseline_tokens), scores.mean(), scores.std(),
        0., 0., 0., scores[0], 0., 0., 0., 0., 0.])
    return np.concatenate((mean, np.zeros(64), mean, np.zeros(64), stats))


def paid_features(view):
    result = prefix_features(view, 'C')
    result[0] = empty_features(view)
    if any(len(x) != DIM or not np.isfinite(x).all() for x in result.values()):
        raise ValueError('bad shallow feature schema')
    return result


def grid(clock, cref):
    center = math.sqrt(clock['lower']*clock['upper'])
    return [dict(price_factor=p, allowance_factor=a, price=center*p,
                 allowance=cref*a) for p in PRICE_FACTORS for a in ALLOWANCES]


def best_actions(predicted, mask):
    predicted = np.asarray(predicted, float)
    if predicted.shape != mask.shape or not np.all(mask[..., 0]):
        raise ValueError('bad routing prediction/mask')
    score = np.where(mask, predicted, -np.inf)
    maximum = np.max(score, axis=-1, keepdims=True)
    # STOP then shallower K within the frozen numerical tie tolerance.
    return np.argmax(score >= maximum-EPS, axis=-1)


def select_values(values, actions):
    return np.take_along_axis(values, np.asarray(actions)[..., None], axis=-1)[..., 0]


def fit_models(x, labels, mask, indices, etas=ETA_GRID):
    """Per-cell/action ridge; no labels or evaluation moments in prediction.

    Multiple eta fits share a dual eigendecomposition. Inputs are only the paid
    K2 feature vector; source/group/query IDs are never predictor inputs.
    """
    x = np.asarray(x, float); labels = np.asarray(labels, float)
    n, cells, dim = x.shape
    if labels.shape != (n, cells, len(ACTIONS)) or dim != DIM:
        raise ValueError('training shape mismatch')
    shape = (cells, len(ACTIONS)-1)
    means = np.zeros(shape); counts = np.zeros(shape, int)
    centers = np.zeros((*shape, dim)); scales = np.ones((*shape, dim))
    weights = np.zeros((len(etas), *shape, dim))
    biases = np.zeros((len(etas), *shape))
    ids = np.asarray(indices, int)
    for s in range(cells):
        for j in range(1, len(ACTIONS)):
            train = ids[mask[ids, s, j]]
            count = len(train); counts[s, j-1] = count
            if not count:
                continue
            y = labels[train, s, j]
            means[s, j-1] = y.mean()
            if count < MIN_SUPPORT:
                continue
            a = x[train, s]
            center = a.mean(axis=0); scale = a.std(axis=0); scale[scale == 0] = 1.
            z = (a-center)/scale
            centered = y-y.mean()
            eigenvalues, u = np.linalg.eigh(np.einsum('ij,kj->ik', z, z)/count)
            uy = np.einsum('ij,i->j', u, centered)
            for ei, eta in enumerate(etas):
                fitted = np.einsum('ij,j->i', u, uy/(count*(np.maximum(eigenvalues, 0.)+eta)))
                theta = np.einsum('ij,i->j', z, fitted)
                weights[ei, s, j-1] = theta
                biases[ei, s, j-1] = -float(np.einsum('j,j->', z.mean(axis=0), theta))
            centers[s, j-1] = center; scales[s, j-1] = scale
    if not all(np.isfinite(v).all() for v in (means,centers,scales,weights,biases)):
        raise ValueError('nonfinite fitted depth head')
    return dict(means=means, counts=counts, centers=centers, scales=scales,
                weights=weights, biases=biases, etas=np.asarray(etas))


def mean_model(labels, mask, indices):
    y = np.asarray(labels); ids = np.asarray(indices, int)
    means = np.zeros(y.shape[1:]); supported = np.zeros(y.shape[1:], bool)
    supported[:, 0] = True
    for s in range(y.shape[1]):
        for j in range(1, y.shape[2]):
            chosen = ids[mask[ids, s, j]]
            if len(chosen):
                means[s, j] = y[chosen, s, j].mean(); supported[s, j] = True
    return dict(means=means, supported=supported)


def predict_mean(model, mask):
    return best_actions(np.broadcast_to(model['means'], mask.shape),
                        mask & model['supported'][None, ...])


def predict_ridge(model, x, mask, eta_index, alpha):
    if not 0 < alpha <= 1:
        raise ValueError('alpha0 uses the exact cheaper mean branch')
    z = (x[:, :, None, :]-model['centers'][None, ...])/model['scales'][None, ...]
    correction = np.einsum('nsjd,sjd->nsj', z, model['weights'][eta_index])
    correction += model['biases'][eta_index][None, ...]
    estimates = np.zeros(mask.shape)
    estimates[..., 1:] = model['means'][None, ...]+alpha*correction
    supported = np.ones(mask.shape[1:], bool)
    supported[..., 1:] = model['counts'] > 0
    return best_actions(estimates, mask & supported[None, ...])


def candidate_choices(model, mean, panel, indices):
    indices = np.asarray(indices, int)
    out = []
    base = predict_mean(mean, panel['mean_mask'][indices])
    for ei, eta in enumerate(ETA_GRID):
        for alpha in ALPHA_GRID:
            action = base if alpha == 0 else predict_ridge(model, panel['x'][indices],
                panel['rich_mask'][indices], ei, alpha)
            out.append((eta, alpha, action))
    return out


def candidate_losses(candidates, panel, indices):
    scores = []
    ceilings = [np.max(np.where(panel[tag+'_mask'][indices],
                panel[tag+'_utility'][indices], -np.inf), axis=-1)
                for tag in ('mean', 'rich')]
    oracle = np.maximum(*ceilings)
    for eta, alpha, action in candidates:
        tag = 'mean' if alpha == 0 else 'rich'
        utility = panel[tag+'_utility'][indices]
        regret = oracle-select_values(utility, action)
        scores.append(dict(eta=eta, alpha=alpha, regret=float(regret.mean())))
    return scores


def choose_hyper(scores):
    best = min(s['regret'] for s in scores)
    return min((s for s in scores if s['regret'] <= best+EPS),
               key=lambda s: (s['alpha'], -s['eta']))


def selected_actions(model, mean, panel, indices, selection):
    ids = np.asarray(indices, int)
    if selection['alpha'] == 0:
        return predict_mean(mean, panel['mean_mask'][ids])
    ei = ETA_GRID.index(selection['eta'])
    return predict_ridge(model, panel['x'][ids], panel['rich_mask'][ids], ei, selection['alpha'])


def export_model(model, mean, selection):
    ei = ETA_GRID.index(selection['eta'])
    return dict(eta=selection['eta'], alpha=selection['alpha'],
                means=model['means'].tolist(), counts=model['counts'].tolist(),
                centers=model['centers'].tolist(), scales=model['scales'].tolist(),
                weights=model['weights'][ei].tolist(), biases=model['biases'][ei].tolist(),
                mean=mean['means'].tolist(), mean_supported=mean['supported'].tolist())


def restore_model(saved):
    model = {k: np.asarray(saved[k]) for k in
             ('means', 'counts', 'centers', 'scales', 'weights', 'biases')}
    model['weights'] = model['weights'][None, ...]
    model['biases'] = model['biases'][None, ...]
    mean = dict(means=np.asarray(saved['mean']), supported=np.asarray(saved['mean_supported'], bool))
    return model, mean


def bootstrap_interval(values, groups, seed=185, repeats=2000):
    """Query-averaged values, resampling entire support-sentence groups."""
    values = np.asarray(values, float)
    keys = sorted(set(groups)); lookup = {g: i for i, g in enumerate(keys)}
    count = np.zeros(len(keys)); sums = np.zeros(len(keys))
    for value, group in zip(values, groups):
        count[lookup[group]] += 1; sums[lookup[group]] += value
    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=repeats)
    means = np.einsum('ij,j->i',multiplicity,sums)/np.einsum('ij,j->i',multiplicity,count)
    lo, hi = np.quantile(means, (.025, .975))
    return dict(mean=float(values.mean()), lower=float(lo), upper=float(hi),
                queries=len(values), groups=len(keys), repeats=repeats,
                conditional_on_fitted_predictions=True)


def model_fingerprint(saved):
    return fingerprint(saved)
