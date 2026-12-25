"""Offline grouped training, cross-fitted entry calibration and cached streams."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import math
import random
import numpy as np
from .prefix_menu import fingerprint, prefix_features, SCHEMAS
from .prefix_gain import PrefixGainArtifact, ETA_GRID, ALPHA_GRID, choose_prefix
from .prefix_policy import (Clock, EntryCalibrationArtifact, BALANCE_MULTIPLIERS,
                            PrefixPolicy, CachedPrefixBackend,policy_binding)
from .prefix_data import grouped_folds,GROUP_DEFINITION,EXPERIMENT_SCOPE
from .runtime import BudgetLedger, amount

BETAS = (.1,.2,.4,.8,1.6)
PRICE_FACTORS = (.25,.5,1.,2.,4.)
SCALES = (.25,.5,1.,2.,4.)


@dataclass(frozen=True)
class TrainingSettings:
    outer: int = 5
    inner: int = 4
    min_support: int = 20
    etas: tuple = ETA_GRID
    alphas: tuple = ALPHA_GRID
    scales: tuple = SCALES
    synthetic: bool = False

    def __post_init__(self):
        if not self.synthetic and (self.outer,self.inner,self.min_support,self.etas,self.alphas,self.scales) != (5,4,20,ETA_GRID,ALPHA_GRID,SCALES):
            raise ValueError('formal settings cannot silently change the frozen grids')


def attach_features(rows):
    for r in rows:
        r['features']={v:prefix_features(r['view'],v) for v in ('B','C','D')}


def price_bounds(rows, prior, tariff, minimum=20):
    densities=[]
    for m,mu in prior.means.items():
        valid=[r for r in rows if m in r['gains']]
        if mu>0 and len(valid)>=minimum:
            costs=[r['startup_fee']+tariff.scoring_fee(r['pair_lengths'])+r['view'].contexts[m].evidence_fee for r in valid]
            mean=float(np.mean(costs))
            if mean>0:densities.append(mu/mean)
    return (min(densities),max(densities)) if densities else (0.,0.)


def make_clock(bounds, scale):
    return Clock(bounds[0],bounds[1],scale,bool(bounds[0]>0))


def reference_cost(rows,tariff):
    fees=[]
    for r in rows:
        evidence=[c.evidence_fee for c in r['view'].contexts[1:] if c.feasible]
        fees.append(r['startup_fee']+tariff.scoring_fee(r['pair_lengths'])+(float(np.mean(evidence)) if evidence else 0.))
    value=float(np.mean(fees))
    if not value>0:raise ValueError('positive reference cost required')
    return value


def prediction(r,model):
    cache=r.setdefault('_prediction_cache',{})
    key=model.sha256
    if key not in cache:
        fs=r.get('features',{}).get(model.variant)
        cache[key]=model.predict(r['view'],fs)
    return cache[key]


def head_actual(r,model,tariff):
    count=sum(c.feasible and c.m in model.prior.means for c in r['view'].contexts[1:])
    return tariff.head_fee(len(r['pair_lengths']),r['marker_dim'],count,model.variant,model.alpha) if count else 0.


def backend(r,model,tariff):
    return CachedPrefixBackend(r['view'],r['pair_lengths'],r['startup_fee'],tariff,
                               r['marker_dim'],precomputed=lambda:prediction(r,model),
                               cost_cache=r.setdefault('_cost_cache',{}))


def run_stream(rows, model, clock, table, tariff, budget, order=None, *, allowed=None,
               fixed_m=None, always=False, direct=False,diagnostic_entry_override=False,keep_traces=True):
    ledger=BudgetLedger(budget)
    policy=PrefixPolicy(model,clock,None if direct else table,
                        allowed=allowed,fixed_m=fixed_m,always=always,
                        diagnostic_entry_override=diagnostic_entry_override)
    traces=[];qualities=[];count=0
    for i,j in enumerate(range(len(rows)) if order is None else order):
        r=rows[j]
        trace=policy.run_query(r['question'],r['startup_fee'],backend(r,model,tariff),ledger,f'instance_{i}',compact=not keep_traces)
        qualities.append(r['f1'][trace['m']]);count+=1
        if not keep_traces:continue
        trace.update(qid=r['qid'],group=r['group'],dataset=r['dataset'],f1=r['f1'][trace['m']])
        trace['selected_prediction']=trace.pop('diagnostics').get(trace['m'],{})
        if r.get('em'):
            trace['em']=r['em'][str(trace['m'])]
        traces.append(trace)
    if not ledger.valid or ledger.pending or ledger.spent>ledger.budget:
        raise ValueError('invalid or unsettled replay ledger')
    return dict(f1=float(np.mean(qualities)),spent=float(ledger.spent),
                budget=float(ledger.budget),reserved=0.,n=count,traces=traces,
                logical_finalizations=count,actual_qa_calls=0)


def calibrate_entry(rows, model, clock, tariff, cref, *, crossfit_models=None,
                    allowed=None,fixed_m=None):
    """crossfit_models maps each calibration qid to a head excluding its source group."""
    models=[crossfit_models[r['qid']] if crossfit_models else model for r in rows]
    if crossfit_models:
        for r,m in zip(rows,models):
            if r['group'] in m.training_groups or r['qid'] in m.training_qids:
                raise ValueError('entry cross-fit leakage')
    prices=clock.grid()
    saturation=max(tariff.quote(r['pair_lengths'],r['marker_dim'],m.variant,m.alpha)+
                   max(c.evidence_fee for c in r['view'].contexts if c.feasible)
                   for r,m in zip(rows,models))
    balances=tuple(sorted({0.,saturation,*[v*cref for v in BALANCE_MULTIPLIERS]}))
    gains=[];costs=[]
    for pi,price in enumerate(prices):
        grow=[];crow=[]
        for ai,a in enumerate(balances):
            gs=[];cs=[]
            for qi,(r,m) in enumerate(zip(rows,models)):
                p=PrefixPolicy(m,clock,allowed=allowed,fixed_m=fixed_m)
                ledger=BudgetLedger(amount(a)+amount(r['startup_fee']))
                trace=p.run_query(r['question'],r['startup_fee'],backend(r,m,tariff),ledger,
                                   f'cal_{pi}_{ai}_{qi}',force_start=True,price_override=price,compact=True)
                gs.append(r['f1'][trace['m']]-r['f1'][0])
                cs.append(trace['spent_delta']-r['startup_fee'])
            grow.append(float(np.mean(gs)));crow.append(max(0.,float(np.mean(cs))))
        gains.append(tuple(grow));costs.append(tuple(crow))
    table=EntryCalibrationArtifact(prices,balances,tuple(gains),tuple(costs),len(rows),saturation,
                                   policy_binding(model,allowed,fixed_m),fingerprint(asdict(tariff)))
    table.validate_clock(clock)
    return table


def crossfit(rows,variant,settings, *, tune=True):
    models={}; records=[]
    folds=grouped_folds(rows,settings.inner,143)
    for i,valid in enumerate(folds):
        vs=set(valid);train=[r for j,r in enumerate(rows) if j not in vs]
        validation=[rows[j] for j in valid]
        if variant=='A' or not tune:
            eta,alpha=.1,0. if variant=='A' else 1.
        else:
            # Used only when explicitly requested; callers constructing outer entry use A.
            raise ValueError('nested tuning requires tariff; use select_head')
        model=PrefixGainArtifact.fit(train,variant,eta,alpha)
        for r in validation:models[r['qid']]=model
        records.append(dict(fold=i,training_groups=list(model.training_groups),validation_qids=[r['qid'] for r in validation]))
    return models,records


def select_head(rows,variant,tariff,settings):
    if variant=='A':
        return PrefixGainArtifact.fit(rows,'A',.1,0.),[]
    folds=grouped_folds(rows,settings.inner,143)
    losses={(eta,alpha):[] for eta in settings.etas for alpha in settings.alphas}
    audit=[]
    for fi,valid in enumerate(folds):
        vset=set(valid);train=[r for i,r in enumerate(rows) if i not in vset]
        val=[rows[i] for i in valid]
        prior_model=PrefixGainArtifact.fit(train,'A',.1,0.)
        bounds=price_bounds(train,prior_model.prior,tariff,settings.min_support)
        prices=[math.sqrt(bounds[0]*bounds[1])*f for f in PRICE_FACTORS]
        audit.append(dict(fold=fi,train_qids=[r['qid'] for r in train],
                          validation_qids=[r['qid'] for r in val],prices=prices,
                          prior=prior_model.prior.to_dict()))
        for eta in settings.etas:
            trained=PrefixGainArtifact.fit(train,variant,eta,1.)
            for alpha in settings.alphas:
                model=replace(trained,alpha=alpha)
                for r in val:
                    pred,_=model.predict(r['view'],r.get('features',{}).get(variant))
                    h=head_actual(r,model,tariff)
                    regrets=[]
                    for price in prices:
                        c=choose_prefix(r['view'],pred,price,1e100)
                        oracle=max((0. if q.m==0 else r['gains'][q.m])-price*q.evidence_fee
                                   for q in r['view'].contexts if q.feasible)
                        actual=(0. if c.m==0 else r['gains'][c.m])-price*(c.evidence_fee+h)
                        regrets.append(oracle-actual)
                    losses[eta,alpha].append(float(np.mean(regrets)))
    scores=[dict(eta=eta,alpha=alpha,regret=float(np.mean(values))) for (eta,alpha),values in losses.items()]
    best=min(scores,key=lambda r:(r['regret'],r['alpha'],-r['eta']))
    return PrefixGainArtifact.fit(rows,variant,best['eta'],best['alpha']),dict(candidates=scores,folds=audit)


def fit_nested(rows,tariff,settings=TrainingSettings(),progress=None):
    attach_features(rows)
    folds=grouped_folds(rows,settings.outer,143)
    scale_scores={s:[] for s in settings.scales}; outer=[]
    for fi,valid in enumerate(folds):
        vset=set(valid);train=[r for i,r in enumerate(rows) if i not in vset]
        val=[rows[i] for i in valid]
        mean=PrefixGainArtifact.fit(train,'A',.1,0.)
        bounds=price_bounds(train,mean.prior,tariff,settings.min_support)
        cref=reference_cost(train,tariff)
        inner_models,inner_audit=crossfit(train,'A',settings)
        fitted={};tuning={}
        for variant in ('B','C','D'):
            fitted[variant],tuning[variant]=select_head(train,variant,tariff,settings)
        outer.append(dict(fold=fi,validation_qids=[r['qid'] for r in val],
                          A=mean.to_dict(),models={v:m.to_dict() for v,m in fitted.items()},
                          tuning=tuning,entry_crossfit=inner_audit))
        for scale in settings.scales:
            clock=make_clock(bounds,scale)
            table=calibrate_entry(train,mean,clock,tariff,cref,crossfit_models=inner_models)
            for beta in BETAS:
                budget=len(val)*cref*beta
                for seed in range(5):
                    order=list(range(len(val)));random.Random(seed).shuffle(order)
                    score=run_stream(val,mean,clock,table,tariff,budget,order)['f1']
                    scale_scores[scale].append((score,len(val)))
        if progress:progress(f'outer fold {fi+1}/{len(folds)} complete')
    scale_means={s:float(np.average([v for v,n in values],weights=[n for v,n in values]))
                 for s,values in scale_scores.items()}
    scale=min(settings.scales,key=lambda s:(-scale_means[s],s))
    final={};tuning={}
    for v in ('A','B','C','D'):
        final[v],tuning[v]=select_head(rows,v,tariff,settings)
    bounds=price_bounds(rows,final['A'].prior,tariff,settings.min_support)
    clock=make_clock(bounds,scale)
    return final,clock,dict(outer=outer,final_tuning=tuning,
        group_definition=GROUP_DEFINITION,experiment_scope=EXPERIMENT_SCOPE,
        scale_candidates={str(s):v for s,v in scale_means.items()},
        cref=reference_cost(rows,tariff),settings=asdict(settings))
