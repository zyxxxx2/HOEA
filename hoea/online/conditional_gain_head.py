"""Frozen-feature conditional gain and cost heads from protocol 139.

This module intentionally has no torch/transformers dependency. Runtime views are
small immutable allowlists; offline labels belong in the fitting API, never in
those views.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Iterable, Mapping, Sequence

SCHEMA_VERSION = 1
ENTRY_SCHEMA = "entry-v1-65"
ENTRY_BUDGET_SCHEMA = "entry-budget-v1-66"
CONTINUE_SCHEMA = "continue-v1-336"
PROJECTION_DIM = 64


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError("conditional gain heads require numpy for numeric operations") from exc
    return np


def _finite_tuple(values, name: str) -> tuple[float, ...]:
    out = tuple(float(x) for x in values)
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{name} contains a non-finite value")
    return out


@dataclass(frozen=True)
class EntryView:
    """Only query-only, pre-start information usable by an entry head."""
    query_vector: tuple[float, ...]
    query_token_count: int
    available: float
    budget_fraction: float
    query_only_startup_quote: float
    artifact_id: str

    def __post_init__(self):
        object.__setattr__(self, "query_vector", _finite_tuple(self.query_vector, "query_vector"))
        if not self.query_vector or self.query_token_count < 0:
            raise ValueError("entry query vector and token count are invalid")
        for name in ("available", "budget_fraction", "query_only_startup_quote"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.available < 0 or self.query_only_startup_quote < 0:
            raise ValueError("entry available budget and startup quote must be nonnegative")
        if not 0.0 <= self.budget_fraction <= 1.0:
            raise ValueError("budget_fraction must be within [0, 1]")
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is required")


@dataclass(frozen=True)
class ContinueView:
    """Current paid-prefix information; it has no future or offline-label fields."""
    query_vector: tuple[float, ...]
    paid_sentence_vectors: tuple[tuple[float, ...], ...]
    paid_sentence_scores: tuple[float, ...]
    paid_sentence_ids: tuple[str, ...]
    paid_sentence_ranks: tuple[int, ...]
    selected_ids: tuple[str, ...]
    previous_selected_ids: tuple[str, ...]
    latest_batch_ids: tuple[str, ...]
    k_valid: int
    current_evidence_fee: float
    next_processing_quote: float
    query_token_count: int
    available: float
    artifact_id: str

    def __post_init__(self):
        object.__setattr__(self, "query_vector", _finite_tuple(self.query_vector, "query_vector"))
        vectors = tuple(_finite_tuple(v, "paid sentence vector") for v in self.paid_sentence_vectors)
        object.__setattr__(self, "paid_sentence_vectors", vectors)
        for name in ("paid_sentence_scores",):
            object.__setattr__(self, name, _finite_tuple(getattr(self, name), name))
        for name in ("paid_sentence_ids", "selected_ids", "previous_selected_ids", "latest_batch_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "paid_sentence_ranks", tuple(int(x) for x in self.paid_sentence_ranks))
        n = len(self.paid_sentence_ids)
        if not self.query_vector or len(vectors) != n or len(self.paid_sentence_scores) != n or len(self.paid_sentence_ranks) != n:
            raise ValueError("paid sentence vectors, scores, IDs, and ranks must align")
        if len(set(self.paid_sentence_ids)) != n:
            raise ValueError("paid_sentence_ids must be unique")
        known = set(self.paid_sentence_ids)
        for name in ("selected_ids", "previous_selected_ids", "latest_batch_ids"):
            ids = getattr(self, name)
            if len(set(ids)) != len(ids) or not set(ids) <= known:
                raise ValueError(f"{name} must be unique IDs in the paid prefix")
        if vectors and len({len(v) for v in vectors}) != 1:
            raise ValueError("all paid sentence vectors must share one encoder dimension")
        if self.k_valid not in (2, 4, 6, 8) or self.query_token_count < 0:
            raise ValueError("k_valid must be a nonterminal protocol checkpoint and query_token_count nonnegative")
        ranks = self.paid_sentence_ranks
        if any(rank < 1 or rank > self.k_valid for rank in ranks):
            raise ValueError("paid sentence ranks must be within [1, k_valid]")
        if any(a > b for a, b in zip(ranks, ranks[1:])):
            raise ValueError("paid sentence ranks must be nondecreasing")
        if len(self.selected_ids) > 8:
            raise ValueError("selected_ids cannot exceed frozen top8")
        rank_by_id = dict(zip(self.paid_sentence_ids, ranks))
        if any(rank_by_id[sid] > self.k_valid - 2 for sid in self.previous_selected_ids):
            raise ValueError("previous_selected_ids must come from rank <= k_valid-2")
        if any(not self.k_valid - 2 < rank_by_id[sid] <= self.k_valid for sid in self.latest_batch_ids):
            raise ValueError("latest_batch_ids must come from the latest (k-2, k] batch")
        for name in ("current_evidence_fee", "next_processing_quote", "available"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if min(self.current_evidence_fee, self.next_processing_quote, self.available) < 0:
            raise ValueError("fees, quotes, and available budget must be nonnegative")
        if not self.artifact_id:
            raise ValueError("artifact_id is required")


@dataclass(frozen=True)
class GainEstimate:
    mean_gain: float
    expected_future_cost: float
    prior_gain: float
    residual: float
    model_id: str
    feature_schema_id: str
    status: str = "ok"
    fallback_reason: str | None = None

    def __post_init__(self):
        for name in ("mean_gain", "expected_future_cost", "prior_gain", "residual"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class ProjectionArtifact:
    input_dim: int
    seed: int
    matrix: tuple[tuple[float, ...], ...]
    sha256: str
    projection_dim: int = PROJECTION_DIM

    def __post_init__(self):
        if self.input_dim <= 0 or self.projection_dim != PROJECTION_DIM:
            raise ValueError("projection dimensions do not match protocol")
        frozen_matrix = tuple(tuple(float(v) for v in row) for row in self.matrix)
        object.__setattr__(self, "matrix", frozen_matrix)
        if len(self.matrix) != self.input_dim or any(len(row) != self.projection_dim for row in self.matrix):
            raise ValueError("projection matrix shape mismatch")
        values = [v for row in self.matrix for v in row]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("projection contains non-finite values")
        expected = projection_sha256(self.matrix)
        if self.sha256 != expected:
            raise ValueError("projection hash mismatch")

    def to_dict(self) -> dict:
        return {"input_dim": self.input_dim, "seed": self.seed, "projection_dim": self.projection_dim,
                "matrix": [list(row) for row in self.matrix], "sha256": self.sha256}

    @classmethod
    def from_dict(cls, data: Mapping) -> "ProjectionArtifact":
        _strict_keys(data, {"input_dim", "seed", "projection_dim", "matrix", "sha256"}, "projection")
        return cls(int(data["input_dim"]), int(data["seed"]), tuple(tuple(float(x) for x in r) for r in data["matrix"]),
                   str(data["sha256"]), int(data["projection_dim"]))


def projection_sha256(matrix: Sequence[Sequence[float]]) -> str:
    np = _np()
    arr = np.asarray(matrix, dtype="<f8", order="C")
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def make_projection(input_dim: int, seed: int) -> ProjectionArtifact:
    """Create the frozen ±1/sqrt(64) projection; persist its returned matrix/hash."""
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")
    rng = random.Random(int(seed))
    scale = 1.0 / math.sqrt(PROJECTION_DIM)
    matrix = tuple(tuple(scale if rng.getrandbits(1) else -scale for _ in range(PROJECTION_DIM))
                   for _ in range(input_dim))
    return ProjectionArtifact(input_dim, int(seed), matrix, projection_sha256(matrix))


def _project(vector: Sequence[float], projection: ProjectionArtifact):
    np = _np()
    v = np.asarray(vector, dtype=float)
    if v.ndim != 1 or v.shape[0] != projection.input_dim:
        raise ValueError("vector dimension does not match projection artifact")
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains non-finite values")
    norm = float(np.linalg.norm(v))
    if norm > 0:
        v = v / norm
    # Explicit contractions avoid vendor-BLAS stale FP flags on macOS/numpy 2.
    # Actual nonfinite arithmetic is still checked by the surrounding APIs.
    return np.einsum('i,ij->j', v, np.asarray(projection.matrix, dtype=float))


def project_vector(vector: Sequence[float], projection: ProjectionArtifact) -> tuple[float, ...]:
    """L2-normalize one raw frozen vector and apply its persisted projection."""
    return tuple(float(v) for v in _project(vector, projection))


@dataclass(frozen=True)
class Standardizer:
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "mean", _finite_tuple(self.mean, "mean"))
        object.__setattr__(self, "scale", _finite_tuple(self.scale, "scale"))
        if not self.mean or len(self.mean) != len(self.scale) or any(s <= 0 for s in self.scale):
            raise ValueError("invalid standardizer dimensions or scales")

    @property
    def input_dim(self):
        return len(self.mean)

    @classmethod
    def fit(cls, rows: Sequence[Sequence[float]]) -> "Standardizer":
        np = _np()
        x = np.asarray(rows, dtype=float)
        if x.ndim != 2 or x.shape[0] == 0 or not np.all(np.isfinite(x)):
            raise ValueError("standardizer needs a finite non-empty matrix")
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        return cls(tuple(mean.tolist()), tuple(scale.tolist()))

    def transform(self, rows):
        np = _np()
        x = np.asarray(rows, dtype=float)
        if x.shape[-1] != self.input_dim:
            raise ValueError("standardizer feature dimension mismatch")
        if not np.all(np.isfinite(x)):
            raise ValueError("features contain non-finite values")
        return (x - np.asarray(self.mean)) / np.asarray(self.scale)

    def to_dict(self) -> dict:
        return {"mean": list(self.mean), "scale": list(self.scale)}

    @classmethod
    def from_dict(cls, data: Mapping) -> "Standardizer":
        _strict_keys(data, {"mean", "scale"}, "standardizer")
        return cls(tuple(data["mean"]), tuple(data["scale"]))


def entry_features(view: EntryView, projection: ProjectionArtifact, budget_action: float | None = None):
    """65-dimensional query-only vector, or 66 dimensions with explicit action A."""
    if len(view.query_vector) != projection.input_dim:
        raise ValueError("entry projection input dimension mismatch")
    values = list(_project(view.query_vector, projection)) + [float(view.query_token_count)]
    if budget_action is not None:
        a = float(budget_action)
        if not math.isfinite(a):
            raise ValueError("budget_action must be finite")
        values.append(a)
    return _np().asarray(values, dtype=float)


def _mean_vectors(vectors, ids, id_to_vector):
    np = _np()
    if not ids:
        return np.zeros(PROJECTION_DIM, dtype=float)
    return np.mean(np.stack([id_to_vector[sid] for sid in ids]), axis=0)


def continue_features(view: ContinueView, query_projection: ProjectionArtifact,
                      sentence_projection: ProjectionArtifact):
    """Build the frozen 336D paid-prefix feature vector; k=10 is caller-ineligible."""
    if view.k_valid >= 10:
        raise ValueError("k_valid=10 is terminal and has no continue prediction")
    if query_projection.seed != 139 or sentence_projection.seed != 140:
        raise ValueError("continue projections must use frozen seeds 139 and 140")
    if len(view.query_vector) != query_projection.input_dim or any(len(v) != sentence_projection.input_dim for v in view.paid_sentence_vectors):
        raise ValueError("continue projection input dimension mismatch")
    q = _project(view.query_vector, query_projection)
    sids = view.paid_sentence_ids
    scores = _np().asarray(view.paid_sentence_scores, dtype=float)
    if len(sids):
        projected = [_project(v, sentence_projection) for v in view.paid_sentence_vectors]
        by_id = dict(zip(sids, projected))
    else:
        by_id = {}
    selected = view.selected_ids
    unselected = tuple(sid for sid in sids if sid not in set(selected))
    all_mean = _mean_vectors(projected if sids else (), sids, by_id)
    selected_mean = _mean_vectors(projected if sids else (), selected, by_id)
    unselected_mean = _mean_vectors(projected if sids else (), unselected, by_id)
    latest_mean = _mean_vectors(projected if sids else (), view.latest_batch_ids, by_id)
    n = len(sids)
    if n:
        score_mean, score_std, score_max = float(scores.mean()), float(scores.std()), float(scores.max())
        ranked = sorted((float(v) for v in scores), reverse=True)
        boundary_gap = ranked[7] - ranked[8] if n >= 9 else 0.0
        selected_scores = [view.paid_sentence_scores[sids.index(sid)] for sid in selected]
        latest_scores = [view.paid_sentence_scores[sids.index(sid)] for sid in view.latest_batch_ids]
        selected_mean_score = sum(selected_scores) / len(selected_scores) if selected_scores else 0.0
        latest_mean_score = sum(latest_scores) / len(latest_scores) if latest_scores else 0.0
    else:
        score_mean = score_std = score_max = boundary_gap = selected_mean_score = latest_mean_score = 0.0
    intersection = len(set(selected) & set(view.previous_selected_ids))
    union = len(set(selected) | set(view.previous_selected_ids))
    jaccard = intersection / union if union else 0.0
    stats = [view.k_valid / 10.0, float(n), float(len(selected)), float(len(unselected)),
             float(len(view.latest_batch_ids)), score_mean, score_std, score_max, boundary_gap,
             selected_mean_score, latest_mean_score, view.current_evidence_fee,
             view.next_processing_quote if view.k_valid < 10 else 0.0, jaccard,
             float(view.query_token_count), view.available]
    out = _np().concatenate([q, all_mean, selected_mean, unselected_mean, latest_mean, _np().asarray(stats)])
    if out.shape != (336,):
        raise AssertionError(f"continue feature schema expected 336 dimensions, got {out.shape}")
    return out


def fit_equal_query_state_price_weights(query_ids: Sequence, state_ids: Sequence,
                                        price_ids: Sequence) -> tuple[float, ...]:
    """Weights rows so each query, state within query, and price within state is equal."""
    if not (len(query_ids) == len(state_ids) == len(price_ids)) or not query_ids:
        raise ValueError("group identifiers must have equal nonzero lengths")
    groups = {}
    for i, key in enumerate(zip(query_ids, state_ids)):
        groups.setdefault(key, []).append(i)
    q_to_states = {}
    for q, s in groups:
        q_to_states.setdefault(q, []).append(s)
    q_count = len(q_to_states)
    weights = [0.0] * len(query_ids)
    for (q, s), rows in groups.items():
        prices = {price_ids[i] for i in rows}
        weight = 1.0 / (q_count * len(q_to_states[q]) * len(prices))
        per_price = {}
        for i in rows:
            per_price.setdefault(price_ids[i], []).append(i)
        for price_rows in per_price.values():
            for i in price_rows:
                weights[i] = weight / len(price_rows)
    return tuple(weights)


def _validated_arrays(X, y, prior, delta_cost_true, delta_cost_pred, lambdas, weights):
    np = _np()
    x = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = np.asarray(prior, dtype=float)
    dtrue = np.asarray(delta_cost_true, dtype=float)
    dpred = np.asarray(delta_cost_pred, dtype=float)
    lam = np.asarray(lambdas, dtype=float)
    w = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if x.ndim != 2 or len(y) != x.shape[0] or any(a.shape != y.shape for a in (p, dtrue, dpred, lam, w)):
        raise ValueError("training arrays have inconsistent shapes")
    if len(y) == 0 or not all(np.all(np.isfinite(a)) for a in (x, y, p, dtrue, dpred, lam, w)):
        raise ValueError("training arrays must be non-empty and finite")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    if np.any(lam < 0):
        raise ValueError("prices/lambdas must be nonnegative")
    w = w / w.sum()
    return x, y, p, dtrue, dpred, lam, w


def gain_loss_gradient_hessian(theta, X, y, prior, delta_cost_true, delta_cost_pred,
                               lambdas, beta=0.0, eta=0.01, weights=None,
                               temperature=0.1):
    """Protocol-139 objective and analytic derivatives for [w..., bias]."""
    np = _np()
    x, y, p, dtrue, dpred, lam, sample_w = _validated_arrays(
        X, y, prior, delta_cost_true, delta_cost_pred, lambdas, weights)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (x.shape[1] + 1,) or not np.all(np.isfinite(theta)):
        raise ValueError("theta shape/nonfinite mismatch")
    if (not all(math.isfinite(float(v)) for v in (beta, eta, temperature))
            or beta < 0 or eta < 0 or temperature <= 0):
        raise ValueError("beta/eta must be nonnegative and temperature positive")
    design = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    gain = p + np.einsum('ni,i->n', design, theta)
    residual_net = y - lam * dtrue
    pred_net = gain - lam * dpred
    z = pred_net / temperature
    # Stable softplus and sigmoid, including extreme logits.
    bce = np.logaddexp(0.0, z) - (residual_net > 0).astype(float) * z
    decision_weight = np.abs(residual_net) * float(beta)
    objective = float(np.sum(sample_w * ((gain - y) ** 2 + decision_weight * bce))
                      + float(eta) * float(np.einsum('i,i->', theta[:-1], theta[:-1])))
    sigmoid = np.empty_like(z)
    positive = z >= 0
    sigmoid[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    sigmoid[~positive] = ez / (1.0 + ez)
    bce_grad_scalar = decision_weight * (sigmoid - (residual_net > 0).astype(float)) / temperature
    bce_hess_scalar = decision_weight * sigmoid * (1.0 - sigmoid) / (temperature * temperature)
    grad = np.einsum('ni,n->i', design, sample_w * (2.0 * (gain - y) + bce_grad_scalar))
    hessian = np.einsum('ni,nj,n->ij', design, design, sample_w * (2.0 + bce_hess_scalar))
    grad[:-1] += 2.0 * eta * theta[:-1]
    hessian[:-1, :-1] += 2.0 * eta * np.eye(x.shape[1])
    return objective, grad, hessian


@dataclass(frozen=True)
class FitResult:
    coefficients: tuple[float, ...]
    bias: float
    converged: bool
    iterations: int
    objective: float
    status: str


class LinearGainHead:
    def __init__(self, feature_schema_id: str, model_id: str, alpha: float = 1.0):
        if feature_schema_id not in (ENTRY_SCHEMA, ENTRY_BUDGET_SCHEMA, CONTINUE_SCHEMA):
            raise ValueError("unknown feature schema")
        if not math.isfinite(float(alpha)) or not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be finite and within [0, 1]")
        self.feature_schema_id = feature_schema_id
        self.model_id = str(model_id)
        self.alpha = float(alpha)
        self.coefficients: tuple[float, ...] | None = None
        self.bias = 0.0
        self.converged = False
        self.status = "unfitted"
        self.input_dim = {ENTRY_SCHEMA: 65, ENTRY_BUDGET_SCHEMA: 66, CONTINUE_SCHEMA: 336}[feature_schema_id]

    def fit(self, X, y, prior, delta_cost_true, delta_cost_pred, lambdas,
            beta=0.0, eta=0.01, weights=None, max_iter=200, tol=1e-8):
        np = _np()
        if int(max_iter) <= 0 or not math.isfinite(float(tol)) or tol <= 0:
            raise ValueError("max_iter and tol must be positive")
        x, yy, pp, dt, dp, ll, ww = _validated_arrays(X, y, prior, delta_cost_true,
                                                       delta_cost_pred, lambdas, weights)
        if x.shape[1] != self.input_dim:
            raise ValueError("gain model feature schema dimension mismatch")
        theta = np.zeros(self.input_dim + 1, dtype=float)
        converged = False
        status = "max_iterations"
        objective = math.inf
        for iteration in range(1, int(max_iter) + 1):
            objective, grad, hessian = gain_loss_gradient_hessian(
                theta, x, yy, pp, dt, dp, ll, beta, eta, ww)
            if not np.isfinite(objective) or not np.all(np.isfinite(grad)) or not np.all(np.isfinite(hessian)):
                status = "nonfinite"
                break
            if float(np.linalg.norm(grad, ord=np.inf)) <= tol:
                converged, status = True, "gradient_tolerance"
                break
            try:
                direction = np.linalg.solve(hessian, grad)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(hessian, grad, rcond=None)[0]
            if not np.all(np.isfinite(direction)):
                status = "nonfinite_direction"
                break
            slope = float(np.einsum('i,i->', grad, direction))
            step = 1.0
            accepted = False
            while step >= 2.0 ** -30:
                candidate = theta - step * direction
                candidate_obj, _, _ = gain_loss_gradient_hessian(
                    candidate, x, yy, pp, dt, dp, ll, beta, eta, ww)
                if np.isfinite(candidate_obj) and candidate_obj <= objective - 1e-4 * step * slope:
                    theta = candidate
                    objective = candidate_obj
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                if float(np.linalg.norm(grad, ord=np.inf)) <= max(tol * 10, 1e-7):
                    converged, status = True, "line_search_tolerance"
                else:
                    status = "line_search_failed"
                break
            if float(np.linalg.norm(step * direction, ord=np.inf)) <= tol:
                converged, status = True, "step_tolerance"
                break
        self.coefficients = tuple(float(v) for v in theta[:-1])
        self.bias = float(theta[-1])
        self.converged = converged
        self.status = status
        return FitResult(self.coefficients, self.bias, converged, iteration, float(objective), status)

    def predict(self, features, prior: float, expected_future_cost: float | None = None,
                alpha: float | None = None, fallback_cost: float | None = None) -> GainEstimate:
        np = _np()
        fallback = float(prior)
        a = self.alpha if alpha is None else float(alpha)
        if not math.isfinite(fallback):
            raise ValueError("prior gain is nonfinite; supply a frozen finite stage prior")
        if not math.isfinite(a):
            raise ValueError("alpha must be finite")
        if a < 0 or a > 1:
            raise ValueError("alpha must be between zero and one")
        cost_is_known = expected_future_cost is not None and math.isfinite(float(expected_future_cost))
        if cost_is_known:
            cost = float(expected_future_cost)
            if cost < 0:
                raise ValueError("expected_future_cost must be nonnegative")
        else:
            if fallback_cost is None or not math.isfinite(float(fallback_cost)) or float(fallback_cost) < 0:
                raise ValueError("future cost is unknown; provide an explicit frozen fallback_cost")
            cost = float(fallback_cost)
        x = np.asarray(features, dtype=float)
        if x.shape != (self.input_dim,):
            raise ValueError("prediction feature dimension/schema mismatch")
        if not np.all(np.isfinite(x)) or self.coefficients is None or not self.converged:
            reason = "nonfinite_features" if not np.all(np.isfinite(x)) else "unavailable_or_unconverged_model"
            return GainEstimate(fallback, cost,
                                fallback, 0.0, self.model_id, self.feature_schema_id, "fallback", reason)
        raw = fallback + float(np.einsum('i,i->', x, np.asarray(self.coefficients))) + self.bias
        if not math.isfinite(raw):
            return GainEstimate(fallback, cost, fallback, 0.0, self.model_id,
                                self.feature_schema_id, "fallback", "nonfinite_prediction")
        deployed = fallback + a * (raw - fallback)
        return GainEstimate(deployed, max(0.0, cost), fallback, deployed - fallback,
                            self.model_id, self.feature_schema_id)

    def to_dict(self) -> dict:
        if self.coefficients is None:
            raise ValueError("cannot serialize an unfitted model")
        return {"schema_version": SCHEMA_VERSION, "model_type": "linear_gain", "model_id": self.model_id,
                "feature_schema_id": self.feature_schema_id, "input_dim": self.input_dim,
                "coefficients": list(self.coefficients), "bias": self.bias, "alpha": self.alpha,
                "converged": self.converged, "status": self.status}

    @classmethod
    def from_dict(cls, data: Mapping, expected_feature_schema_id: str):
        required = {"schema_version", "model_type", "model_id", "feature_schema_id", "input_dim",
                    "coefficients", "bias", "alpha", "converged", "status"}
        _strict_keys(data, required, "gain model")
        if data["schema_version"] != SCHEMA_VERSION or data["model_type"] != "linear_gain":
            raise ValueError("gain model artifact version/type mismatch")
        if data["feature_schema_id"] != expected_feature_schema_id:
            raise ValueError("gain model feature schema mismatch")
        model = cls(str(data["feature_schema_id"]), str(data["model_id"]), float(data["alpha"]))
        if int(data["input_dim"]) != model.input_dim or len(data["coefficients"]) != model.input_dim:
            raise ValueError("gain model artifact dimension mismatch")
        coeff = _finite_tuple(data["coefficients"], "coefficients")
        bias = float(data["bias"])
        if not math.isfinite(bias):
            raise ValueError("gain model bias is nonfinite")
        if not 0 <= model.alpha <= 1:
            raise ValueError("gain model alpha out of range")
        model.coefficients, model.bias = coeff, bias
        model.converged, model.status = bool(data["converged"]), str(data["status"])
        return model


class RidgeCostHead:
    """Independent weighted ridge model with an unpenalized intercept."""
    def __init__(self, feature_schema_id: str, model_id: str, ridge: float = 1.0, cost_scale: float = 1.0):
        if feature_schema_id not in (ENTRY_SCHEMA, ENTRY_BUDGET_SCHEMA, CONTINUE_SCHEMA):
            raise ValueError("unknown feature schema")
        if ridge <= 0 or cost_scale <= 0 or not math.isfinite(ridge * cost_scale):
            raise ValueError("ridge and cost_scale must be positive finite values")
        self.feature_schema_id, self.model_id = feature_schema_id, str(model_id)
        self.input_dim = {ENTRY_SCHEMA: 65, ENTRY_BUDGET_SCHEMA: 66, CONTINUE_SCHEMA: 336}[feature_schema_id]
        self.ridge, self.cost_scale = float(ridge), float(cost_scale)
        self.coefficients: tuple[float, ...] | None = None
        self.bias = 0.0

    def fit(self, X, costs, weights=None):
        np = _np()
        x, y = np.asarray(X, dtype=float), np.asarray(costs, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.input_dim or y.shape != (len(x),) or not len(y):
            raise ValueError("cost model feature schema or target shape mismatch")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("cost training values must be finite and nonnegative")
        w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != y.shape or np.any(w < 0) or w.sum() <= 0 or not np.all(np.isfinite(w)):
            raise ValueError("invalid cost weights")
        w = w / w.sum()
        design = np.concatenate([x, np.ones((len(x), 1))], axis=1)
        reg = np.eye(design.shape[1]) * self.ridge
        reg[-1, -1] = 0.0
        # einsum avoids unstable vendor-BLAS paths for very wide, tiny samples.
        lhs = np.einsum("ni,nj,n->ij", design, design, w) + reg
        rhs = np.einsum("ni,n,n->i", design, w, y / self.cost_scale)
        coef = np.linalg.solve(lhs, rhs)
        self.coefficients, self.bias = tuple(coef[:-1].tolist()), float(coef[-1])
        return self

    def predict(self, features) -> float:
        np = _np()
        if self.coefficients is None:
            raise ValueError("cost model is unfitted")
        x = np.asarray(features, dtype=float)
        if x.shape != (self.input_dim,):
            raise ValueError("cost model feature dimension/schema mismatch")
        if not np.all(np.isfinite(x)):
            raise ValueError("cost features are nonfinite; cost is unknown")
        value = (float(np.einsum('i,i->', x, np.asarray(self.coefficients))) + self.bias) * self.cost_scale
        if not math.isfinite(value):
            raise ValueError("predicted cost is nonfinite; cost is unknown")
        return max(0.0, value)


def _strict_keys(data: Mapping, required: set[str], label: str):
    if not isinstance(data, Mapping) or set(data) != required:
        missing = sorted(required - set(data)) if isinstance(data, Mapping) else sorted(required)
        extra = sorted(set(data) - required) if isinstance(data, Mapping) else []
        raise ValueError(f"{label} artifact schema mismatch (missing={missing}, extra={extra})")


def artifact_source_sha256(source: str | bytes) -> str:
    raw = source.encode("utf-8") if isinstance(source, str) else source
    return hashlib.sha256(raw).hexdigest()


def gain_objective(params, X, y, delta_cost_true, delta_cost_pred, prices,
                   query_ids, priors, beta=0.0, eta=0.01, state_ids=None,
                   price_ids=None, temperature=0.1):
    """Protocol-shaped objective; derives equal query/state/price row weights."""
    n = len(y)
    if len(query_ids) != n or len(priors) != n:
        raise ValueError("query_ids and priors must align with targets")
    states = tuple(state_ids) if state_ids is not None else tuple(0 for _ in range(n))
    pids = tuple(price_ids) if price_ids is not None else tuple(float(v) for v in prices)
    weights = fit_equal_query_state_price_weights(query_ids, states, pids)
    return gain_loss_gradient_hessian(params, X, y, priors, delta_cost_true,
                                      delta_cost_pred, prices, beta, eta, weights,
                                      temperature)


def fit_linear_gain(feature_schema_id: str, model_id: str, X, y, prior,
                    delta_cost_true, delta_cost_pred, lambdas, query_ids,
                    state_ids, price_ids, beta=0.0, eta=0.01, alpha=1.0,
                    max_iter=200, tol=1e-8) -> tuple[LinearGainHead, FitResult]:
    """Fit one query/state/price-balanced head and return model plus diagnostics."""
    weights = fit_equal_query_state_price_weights(query_ids, state_ids, price_ids)
    head = LinearGainHead(feature_schema_id, model_id, alpha)
    result = head.fit(X, y, prior, delta_cost_true, delta_cost_pred, lambdas,
                      beta=beta, eta=eta, weights=weights, max_iter=max_iter, tol=tol)
    return head, result
