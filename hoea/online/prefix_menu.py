"""143: source-bound integer prefixes, query-conditioned features and cost quotes.

No labels, future stream or dataset identity enter these interfaces.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from functools import cached_property
import hashlib
import json
import math
from types import SimpleNamespace
import numpy as np
from .accounting import messages
from .runtime import ContractError
from .conditional_gain_head import make_projection

REFERENCE = 13924040832
SCHEMAS = {'A': ('prefix-mean-v1', 0), 'B': ('prefix-stats-v1-16', 16),
           'C': ('prefix-paid-v1-272', 272), 'D': ('prefix-boundary-v1-336', 336)}
STATS = ('log_n', 'fraction', 'log_m', 'log_fee', 'log_direct_tokens',
         'pool_mean', 'pool_std', 'selected_mean', 'selected_std', 'last_score',
         'next_score', 'score_gap', 'log_documents', 'max_rank_over_k',
         'unselected_empty', 'm_is_one')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def finite(value, nonnegative=False):
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError('nonfinite/negative numeric input')
    return value


@dataclass(frozen=True)
class PrefixSentence:
    sid: str
    rank: int
    doc_id: str
    text: str
    score: float
    vector: tuple = ()  # already projected, 64 dimensions; raw vectors kept in receipts

    def __post_init__(self):
        if not self.sid or not self.doc_id or type(self.rank) is not int or self.rank < 1:
            raise ValueError('invalid source identity/rank')
        finite(self.score)
        if self.vector and (len(self.vector) != 64 or not all(math.isfinite(v) for v in self.vector)):
            raise ValueError('expected finite projected sentence vector of dimension 64')


@dataclass(frozen=True)
class PrefixContext:
    m: int
    ids: tuple
    input_ids: tuple
    prompt_hash: str
    evidence_fee: float
    baseline_tokens: int
    feasible: bool
    reason: str = ''

    def __post_init__(self):
        if type(self.m) is not int or self.m < 0 or len(self.ids) != self.m:
            raise ValueError('prefix count/source mismatch')
        if len(set(self.ids)) != len(self.ids) or not self.input_ids or not self.prompt_hash:
            raise ValueError('missing prompt/duplicate IDs')
        finite(self.evidence_fee, True)
        if self.m == 0 and (self.evidence_fee != 0 or not self.feasible):
            raise ValueError('direct must be feasible and have zero evidence fee')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, row):
        row = dict(row)
        row['ids'], row['input_ids'] = tuple(row['ids']), tuple(row['input_ids'])
        return cls(**row)


@dataclass(frozen=True)
class PrefixPaidView:
    k_fixed: int
    sentences: tuple
    contexts: tuple
    projection_sha256: str = 'unbound-test-only'

    def __post_init__(self):
        if self.k_fixed not in (2, 4, 6, 10):
            raise ValueError('unsupported frozen k')
        if len({s.sid for s in self.sentences}) != len(self.sentences):
            raise ValueError('duplicate source IDs')
        if any(s.rank > self.k_fixed for s in self.sentences):
            raise ValueError('unprocessed future chunk in paid view')
        if [c.m for c in self.contexts] != list(range(len(self.sentences)+1)):
            raise ValueError('must retain every integer prefix including infeasible ones')
        ranks = sorted(range(len(self.sentences)), key=lambda i: (-self.sentences[i].score, i))
        for c in self.contexts:
            expected = tuple(self.sentences[i].sid for i in sorted(ranks[:c.m]))
            if c.ids != expected:
                raise ValueError('prefix differs from stable select_top/source ordering')

    def to_dict(self):
        return dict(k_fixed=self.k_fixed, projection_sha256=self.projection_sha256, sentences=[asdict(s) for s in self.sentences],
                    contexts=[c.to_dict() for c in self.contexts])

    @classmethod
    def from_dict(cls, row):
        return cls(row['k_fixed'], tuple(PrefixSentence(**dict(s, vector=tuple(s['vector'])))
                   for s in row['sentences']), tuple(PrefixContext.from_dict(c) for c in row['contexts']),row['projection_sha256'])


def build_menu(question, sentences, assembler, k_fixed=6, projection_sha256='unbound-test-only'):
    """Build all exact prompts. An overflow never becomes a direct QA label."""
    sentences = tuple(sentences)
    store = {s.sid: SimpleNamespace(text=s.text) for s in sentences}
    ranked = sorted(range(len(sentences)), key=lambda i: (-sentences[i].score, i))
    contexts = []
    # Direct overflow is a protocol failure, not an enhancement fallback.
    base = assembler.build(question, (), store)
    for m in range(len(sentences)+1):
        ids = tuple(sentences[i].sid for i in sorted(ranked[:m]))
        try:
            p = assembler.build(question, ids, store)
            c = PrefixContext(m, ids, tuple(p.input_ids), p.sha256, p.evidence_tokens,
                              p.baseline_tokens, True)
        except ContractError as exc:
            if 'prompt exceeds input/output window' not in str(exc):
                raise
            text, tokens = assembler.encode_messages(messages(question, [store[i].text for i in ids]))
            delta = len(tokens)-base.baseline_tokens
            if delta < 0:
                raise ContractError('negative evidence delta')
            c = PrefixContext(m, ids, tuple(tokens), hashlib.sha256(text.encode()).hexdigest(),
                              delta, base.baseline_tokens, False, 'input_window')
        contexts.append(c)
    return PrefixPaidView(k_fixed, sentences, tuple(contexts),projection_sha256)


def project_markers(vectors, projection):
    raw = np.asarray(vectors, dtype=float)
    if raw.size == 0:
        return np.empty((0, 64))
    if raw.ndim != 2 or raw.shape[1] != projection.input_dim or not np.isfinite(raw).all():
        raise ValueError('raw marker/projection mismatch')
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    normalized = raw/np.where(norms > 0, norms, 1.)
    return np.einsum('ni,ij->nj', normalized, np.asarray(projection.matrix))


def prefix_features(view, variant='C'):
    """One prefix-sum pass; result includes only window-valid nonempty prefixes."""
    if variant not in ('B', 'C', 'D'):
        raise ValueError('unknown feature variant')
    n = len(view.sentences)
    if n == 0:
        return {}
    order = sorted(range(n), key=lambda i: (-view.sentences[i].score, i))
    ss = [view.sentences[i] for i in order]
    scores = np.asarray([s.score for s in ss], dtype=float)
    pool_mean,pool_std=float(scores.mean()),float(scores.std())
    sums = np.r_[0., np.cumsum(scores)]
    squares = np.r_[0., np.cumsum(scores*scores)]
    if variant != 'B':
        if any(len(s.vector) != 64 for s in ss):
            raise ValueError('semantic head requires paid projected markers')
        vectors = np.asarray([s.vector for s in ss], dtype=float)
        vs = np.vstack([np.zeros(64), np.cumsum(vectors, axis=0)])
    docs, max_rank, result = set(), 0, {}
    for m in range(1, n+1):
        docs.add(ss[m-1].doc_id)
        max_rank = max(max_rank, ss[m-1].rank)
        c = view.contexts[m]
        if not c.feasible:
            continue
        mean = sums[m]/m
        std = math.sqrt(max(0., squares[m]/m-mean*mean))
        last, nxt = scores[m-1], scores[m] if m < n else 0.
        stats = np.asarray([math.log1p(n), m/n, math.log1p(m), math.log1p(c.evidence_fee),
            math.log1p(c.baseline_tokens), pool_mean, pool_std,
            mean, std, last, nxt, last-nxt if m < n else 0., math.log1p(len(docs)),
            max_rank/view.k_fixed, float(m == n), float(m == 1)])
        if variant == 'B':
            x = stats
        else:
            common = [vs[n]/n, vs[m]/m, (vs[n]-vs[m])/(n-m) if m < n else np.zeros(64)]
            if variant == 'C':
                tail = [(vs[m]-vs[max(0, m-2)])/min(2, m)]
            else:
                tail = [vectors[m-1], vectors[m] if m < n else np.zeros(64)]
            x = np.concatenate(common+tail+[stats])
        if len(x) != SCHEMAS[variant][1] or not np.isfinite(x).all():
            raise ValueError('invalid feature schema')
        result[m] = x
    return result


def exact_cache_key(qid, context, generation_fingerprint):
    return fingerprint([str(qid), list(context.ids), list(context.input_ids), generation_fingerprint])


@dataclass(frozen=True)
class PrefixTariff:
    """Independent XLM-R matrix/attention formula, not a physical latency bound.

    A separate GPU probe must validate both model identity and input domain
    before formal collection. Never reuse the old truncated-320 cost polynomial.
    """
    hidden_size: int
    intermediate_size: int
    layers: int
    min_length: int
    max_length: int
    validation_sha256: str
    model_fingerprint: str
    reference: int = REFERENCE
    synthetic: bool = False

    def __post_init__(self):
        if min(self.hidden_size, self.intermediate_size, self.layers, self.min_length) < 1:
            raise ValueError('invalid architecture/domain')
        if self.max_length < self.min_length or self.reference != REFERENCE:
            raise ValueError('invalid fee reference/domain')
        if not self.model_fingerprint or (not self.synthetic and not self.validation_sha256):
            raise ValueError('independent probe validation required')

    def pair_flops(self, length):
        if type(length) is not int or not self.min_length <= length <= self.max_length:
            raise ValueError('pair length outside validated domain; no truncation')
        h, f, l, n = self.hidden_size, self.intermediate_size, self.layers, length
        return l*(8*n*h*h+4*n*h*f+4*n*n*h)+2*h*h+2*h

    @cached_property
    def sha256(self):
        return fingerprint(asdict(self))

    def scoring_fee(self, lengths):
        return sum(self.pair_flops(n) for n in lengths)/self.reference

    def head_fee(self, n, input_dim, n_heads, variant, alpha):
        if alpha == 0 or variant == 'A':
            return 0.
        if variant not in SCHEMAS or not 0 <= n_heads <= n:
            raise ValueError('invalid head batch')
        projection = 2*n*input_dim*64 if variant in ('C', 'D') else 0
        return (projection+2*n_heads*SCHEMAS[variant][1])/self.reference

    def quote(self, lengths, input_dim, variant, alpha):
        lengths = tuple(lengths)
        return self.scoring_fee(lengths)+self.head_fee(len(lengths), input_dim, len(lengths), variant, alpha)
