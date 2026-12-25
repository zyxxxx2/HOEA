"""209 continuous paid-probe K routing with the original frozen C selector."""
import math
import numpy as np
from . import frozen_c_depth_learning as cl, adaptive_depth_diagnostic as ad
from .adaptive_depth_stream import Grid, increment_actual
from .prefix_policy import EntryCalibrationArtifact, Clock
from .prefix_menu import REFERENCE, fingerprint
from .runtime import amount

METHODS=('mean1','ridge1','mean2','ridge2',*('fixed%d'%k for k in cl.DEPTHS))
BETAS=(.1,.2,.4,.8,1.)
BALANCES=(0.,.1,.25,.5,1.,2.,4.,8.,16.,64.,512.)
ENTRY_BALANCES=(0.,.1,.25,.5,.75,1.,1.5,2.,4.,8.,16.,400.)


def specification(method):
    if method not in METHODS:raise ValueError('unknown method')
    if method.startswith('fixed'):return 'fixed',int(method[5:])
    return method[:-1],int(method[-1])


def make_grid(clock,cref):
    old=ad.grid(clock,cref)
    return Grid(tuple(sorted({0.,clock['scale']*clock['lower'],clock['scale']*clock['upper'],*[s['price'] for s in old]})),
                tuple(cref*a for a in BALANCES))


def states(grid,cref,center):
    return [dict(price=s['price'],allowance=s['allowance'],
                 price_factor=(s['price'] or grid.prices[1])/center,allowance_factor=s['allowance']/cref) for s in grid.states()]


def operations(probe,mode,n,empty):
    return cl.operations(probe,mode,n,empty)+12*(len(cl.actions(probe))-1)


def outcomes(paid,probe,state,mode):
    """Offline labels only. The runtime never enumerates future outcomes."""
    base=paid[probe];targets=cl.actions(probe);a=amount(state['allowance']);price=state['price']
    first=ad.forced(base,probe,price,a);mask=np.zeros(len(targets),bool);mask[0]=True
    if not first.ready:return [first]*len(targets),mask,False,0,first.m
    if mode=='ridge' and base.projection<=0:raise ValueError('unpaid shallow projection')
    ops=operations(probe,mode,base.n,first.m==0);fee=amount(ops/REFERENCE)
    spent=base.startup+base.processing
    if fee>a-spent:return [first]*len(targets),mask,False,0,first.m
    spent+=fee;remaining=a-spent;c=ad.prefix(base,price,remaining)
    result=[ad.Outcome(probe,c[0],spent+c[1],True,'stop')]*len(targets)
    for j,k in enumerate(targets[1:],1):
        if cl.quotes(paid,probe)[k]>remaining:continue
        actual=increment_actual(base,paid[k]);c=ad.prefix(paid[k],price,remaining-actual)
        result[j]=ad.Outcome(k,c[0],spent+actual+c[1],True,'expanded');mask[j]=True
    return result,mask,True,ops,first.m


def materialize(records,node_states,probe,mode,cref):
    n,s,a=len(records),len(node_states),len(cl.actions(probe))
    p=dict(x=np.zeros((n,s,cl.DIM)),mask=np.zeros((n,s,a),bool),ready=np.zeros((n,s),bool),
           y=np.zeros((n,s,a-1)),probe_m=np.zeros((n,s),np.int16))
    for i,r in enumerate(records):
        paid=cl.restore_paid(r)
        for si,state in enumerate(node_states):
            obs,mask,ready,_,m=outcomes(paid,probe,state,mode)
            p['mask'][i,si]=mask;p['ready'][i,si]=ready;p['probe_m'][i,si]=m
            if ready and mode=='ridge':p['x'][i,si]=cl.vector(r['probe_features'][str(probe)][str(m)],state,cref,cl.quotes(paid,probe),probe)
            utility=[r['paid'][str(o.k)]['labels'][str(o.m)]-state['price']*float(o.cost) for o in obs]
            p['y'][i,si]=np.asarray(utility[1:])-utility[0]
    return p


class Router:
    def __init__(self,model,grid,probe,cref,clock):
        self.model,self.grid,self.probe,self.cref=model,grid,probe,cref
        self.center=math.sqrt(clock['lower']*clock['upper']);self.family=model['family']
        self.means=np.asarray(model['means']);self.counts=np.asarray(model['counts'])
        self.center_x=np.asarray(model['center']);self.scale=np.asarray(model['scale'])
        self.theta=np.asarray(model.get('coefficients',[]))
        if self.means.shape!=(len(grid.prices)*len(grid.balances),len(cl.actions(probe))-1):raise ValueError('router grid mismatch')
        if self.counts.shape!=self.means.shape or (self.scale<=0).any():raise ValueError('invalid model shape/scale')
        if not all(np.isfinite(x).all() for x in (self.means,self.counts,self.center_x,self.scale,self.theta)):raise ValueError('nonfinite model')
        self.sha256=fingerprint(dict(model=model,grid=grid.to_dict(),probe=probe,cref=cref,clock=clock))

    def predict(self,price,allowance,incremental,features,mask):
        cells=self.grid.cells(price,allowance);value=np.zeros(self.means.shape[1])
        support=np.ones(len(value),bool);rich=np.ones(len(value),bool)
        for i,w in cells:
            value+=w*self.means[i];support&=self.counts[i]>0;rich&=self.counts[i]>=cl.MIN_SUPPORT
        if self.family=='ridge':
            state=dict(price_factor=(price or self.grid.prices[1])/self.center,allowance_factor=float(allowance)/self.cref)
            x=cl.vector(features,state,self.cref,incremental,self.probe)
            value+=(np.einsum('d,dj->j',(x-self.center_x)/self.scale,self.theta[:-1])+self.theta[-1])*rich
        estimates=np.r_[0.,value];valid=np.asarray(mask,bool)&np.r_[True,support];chosen=0
        for j in range(1,len(estimates)):
            if valid[j] and estimates[j]>estimates[chosen]+cl.EPS:chosen=j
        return chosen,estimates,valid,cells


class ReplayBackend:
    """No QA quality/answer/source fields; future semantics require payment."""
    def __init__(self,paid,features,contexts,probe):
        self._paid,self._features,self._contexts=paid,features,contexts;self.probe=probe
        self.startup=paid[probe].startup;self.started=False;self.read=[];self.feature_reads=0
        if any(p.startup!=self.startup for p in paid.values()):raise ValueError('inconsistent startup')

    def start(self,ledger,action):
        if self.started or ledger.pending.get(action)!=self.startup:raise ValueError('unreserved startup')
        ledger.settle(action,self.startup);self.started=True

    def quote(self,k,incremental=False):
        if not self.started:raise ValueError('metadata before startup')
        if incremental and self.read!=[self.probe]:raise ValueError('increment before paid probe')
        return self._paid[k].quote-self._paid[self.probe].score-self._paid[self.probe].projection if incremental else self._paid[k].quote

    def process(self,k,ledger,action,incremental=False):
        quote=self.quote(k,incremental)
        if ledger.pending.get(action)!=quote or self.read!=( [self.probe] if incremental else []):raise ValueError('unreserved or repeated semantic reveal')
        paid=self._paid[k];actual=increment_actual(self._paid[self.probe],paid) if incremental else paid.processing
        ledger.settle(action,actual);self.read.append(k);return paid

    def features(self,m,ledger,action,fee):
        if self.read!=[self.probe] or ledger.pending.get(action)!=fee:raise ValueError('unreserved semantic features')
        self.feature_reads+=1;return self._features[str(self.probe)][str(m)]

    def context(self,k,m):
        if not self.read or self.read[-1]!=k:raise ValueError('unpaid context')
        return self._contexts[k][m]


def backend(record,probe):
    # Labels and raw future features never enter the backend.
    contexts={int(k):{c['m']:{f:c[f] for f in ('ids','prompt_hash','qa_ref')} for c in p['contexts']} for k,p in record['paid'].items()}
    features={str(probe):record['probe_features'].get(str(probe),{})}
    return ReplayBackend(cl.restore_paid(record),features,contexts,probe)


def binding(method,router,cost_sha,heads,clock):
    return fingerprint(dict(protocol=209,method=method,router=router.sha256 if router else None,cost=cost_sha,heads=heads,clock=clock))


def execute(method,b,ledger,price,router=None,entry=None,policy_sha=None,cost_sha=None,token='q',finalizer=None):
    mode,probe=specification(method)
    if b.probe!=probe:raise ValueError('backend probe mismatch')
    if not math.isfinite(price) or price<0:raise ValueError('invalid price')
    before=ledger.spent;a=ledger.available;event_start=len(ledger.events)
    t=dict(k=0,m=0,ids=[],started=False,reason='direct',price=price,allowance=str(a),controller_ops=0,
           feature_reads=0,logical_finalizations=1,actual_qa_calls=0,old_domain_outside=False,new_domain_outside=False)
    def pay(name,fee):
        aid=token+':'+name;ledger.reserve(aid,fee);ledger.settle(aid,fee)
    def finish(paid=None):
        if paid is not None:
            c=ad.prefix(paid,price,ledger.available) if finalizer is None else finalizer(paid,price,ledger,b,token,t)
            pay('evidence',c[1]);t['m']=c[0]
            t.update(b.context(t['k'],c[0]))
        if ledger.pending or not ledger.valid or ledger.spent>ledger.budget:raise ValueError('invalid shared ledger')
        t.update(before=str(before),spent_delta=str(ledger.spent-before),spent=str(ledger.spent),available=str(ledger.available),
                 read=list(b.read),feature_reads=b.feature_reads,events=ledger.events[event_start:])
        return t
    if entry:
        if entry.policy_sha256!=policy_sha or entry.cost_sha256!=cost_sha:raise ValueError('entry binding mismatch')
        if ledger.budget>amount(entry.saturation):raise ValueError('budget outside entry coverage')
        start,reason,value=entry.decide(price,float(a),float(b.startup));t.update(reason=reason,entry_value=value)
        if not start:return finish()
    if b.startup>ledger.available:t['reason']='startup_unaffordable';return finish()
    aid=token+':startup';ledger.reserve(aid,b.startup);b.start(ledger,aid);t['started']=True
    quote=b.quote(probe)
    if quote>ledger.available:t['reason']='processing_unaffordable';return finish()
    aid=token+':process';ledger.reserve(aid,quote);paid=b.process(probe,ledger,aid);t['k']=probe
    if mode=='fixed':t['reason']='fixed';return finish(paid)
    if router is None or router.family!=mode or router.probe!=probe:raise ValueError('missing/mismatched router')
    router.grid.cells(price,a)  # Explicit domain rejection before judging.
    m=ad.prefix(paid,price,ledger.available)[0]
    # Optional cost hook for later frozen-C routing heads. The 209 branch is unchanged.
    ops=router.controller_operations(paid.n,m==0) if hasattr(router,'controller_operations') else operations(probe,mode,paid.n,m==0)
    fee=amount(ops/REFERENCE)
    if fee>ledger.available:t['reason']='controller_unaffordable';return finish(paid)
    aid=token+':controller';ledger.reserve(aid,fee)
    features=b.features(m,ledger,aid,fee) if mode=='ridge' else None
    ledger.settle(aid,fee);t.update(controller_ops=ops,probe_m=m)
    targets=cl.actions(probe);incremental={probe:amount(0),**{k:b.quote(k,True) for k in targets[1:]}}
    mask=[True]+[incremental[k]<=ledger.available for k in targets[1:]]
    action,pred,valid,cells=router.predict(price,a,incremental,features,mask)
    t.update(action=action,predicted=pred.tolist(),valid=valid.tolist(),cells=[list(c) for c in cells],
             old_domain_outside=not(.25<=price/router.center<=4 and .1<=float(a)/router.cref<=4))
    if action:
        k=targets[action];aid=token+':expand';ledger.reserve(aid,b.quote(k,True));paid=b.process(k,ledger,aid,True);t['k']=k
    t['reason']='expanded' if action else 'stop'+str(probe)
    return finish(paid)


def quality(record,trace):
    if not trace['m']:return record['direct']
    p=record['paid'][str(trace['k'])];c=next(c for c in p['contexts'] if c['m']==trace['m'])
    if any(trace[f]!=c[f] for f in ('ids','prompt_hash','qa_ref')):raise ValueError('QA set mismatch')
    return p['labels'][str(trace['m'])]


def offline_choice(record,method,price,allowance,router=None,paid=None):
    """Independent from runtime payment sequence; calibration-only labels."""
    mode,probe=specification(method);paid=cl.restore_paid(record) if paid is None else paid
    if mode=='fixed':return ad.forced(paid[probe],probe,price,allowance),False
    obs,mask,ready,_,m=outcomes(paid,probe,dict(price=price,allowance=allowance),mode);action=0
    if ready:
        action,_,_,_=router.predict(price,allowance,cl.quotes(paid,probe),record['probe_features'][str(probe)][str(m)] if mode=='ridge' else None,mask)
    return obs[action],ready


def calibrate(records,routers,clock,cref,bindings,cost_sha):
    prices=clock.grid();balances=tuple(cref*a for a in ENTRY_BALANCES);tables={};arrays={}
    for method in METHODS:
        shape=(len(records),len(prices),len(balances));g=np.zeros(shape);c=np.zeros(shape);ks=np.zeros(shape,np.int16);ms=np.zeros(shape,np.int16);rd=np.zeros(shape,bool)
        for i,r in enumerate(records):
            startup=amount(r['paid']['1']['startup'])
            paid=cl.restore_paid(r)
            for pi,price in enumerate(prices):
                for ai,balance in enumerate(balances):
                    o,ready=offline_choice(r,method,price,amount(balance)+startup,routers.get(method),paid)
                    g[i,pi,ai]=r['paid'][str(o.k)]['labels'][str(o.m)]-r['direct'];c[i,pi,ai]=float(o.cost-startup)
                    ks[i,pi,ai]=o.k if o.ready else 0;ms[i,pi,ai]=o.m;rd[i,pi,ai]=ready
        table=EntryCalibrationArtifact(prices,balances,tuple(map(tuple,g.mean(axis=0))),tuple(map(tuple,c.mean(axis=0))),len(records),balances[-1],bindings[method],cost_sha)
        table.validate_clock(clock);tables[method]=table
        arrays.update({method+'_gain':g,method+'_cost':c,method+'_k':ks,method+'_m':ms,method+'_ready':rd})
    return tables,arrays
