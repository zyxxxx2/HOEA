"""207 paid-probe routing to a frozen C count selector; local learning only."""
from collections import Counter
import math
import numpy as np
from . import adaptive_depth_diagnostic as ad
from .runtime import amount
from .prefix_menu import REFERENCE

DEPTHS=(1,2,4,6,8,10)
ETAS=(.001,.01,.1)
DIM=279
MIN_SUPPORT=20
EPS=1e-12


def actions(probe):
    if probe not in (1,2):raise ValueError('unsupported probe')
    return tuple(k for k in DEPTHS if k>=probe)


def operations(probe,mode,n,empty):
    outputs=len(actions(probe))-1
    if mode=='fixed':return 0
    if mode=='mean':return 2*outputs
    if mode!='ridge':raise ValueError('unsupported family')
    return 2*DIM+outputs*(2*DIM+1)+2*outputs+20+(2*n*64 if empty else 0)


def restore_paid(record):
    return {int(k):ad.PaidDepth(amount(v['startup']),amount(v['quote']),amount(v['processing']),
        amount(v['score']),amount(v['projection']),tuple((c['m'],amount(c['fee']),float(c['fee']),c['prediction']) for c in v['contexts']),v['n'],v['input_dim']) for k,v in record['paid'].items()}


def quotes(paid,probe):
    base=paid[probe]
    result={probe:amount(0)}
    for k in actions(probe)[1:]:
        # Quote metadata, independent of future validity/actual C execution.
        q=paid[k].quote-base.score-base.projection
        if q<0:raise ValueError('negative incremental quote')
        result[k]=q
    return result


def vector(features,state,cref,incremental,probe):
    # No future semantic outcome or labels are accepted by this interface.
    q=[0. if k==probe else float(incremental[k])/cref for k in (2,4,6,8,10)]
    x=np.r_[features,math.log(state['price_factor']),math.log1p(state['allowance_factor']),q]
    if x.shape!=(DIM,) or not np.isfinite(x).all():raise ValueError('bad legal feature vector')
    return x


def outcomes(paid,probe,state,mode):
    base=paid[probe];targets=actions(probe);a=amount(state['allowance']);price=state['price']
    first=ad.forced(base,probe,price,a)
    mask=np.zeros(len(targets),bool);mask[0]=True
    if not first.ready:return [first]*len(targets),mask,False,0,first.m
    if mode=='ridge' and base.projection<=0:raise ValueError('C did not pay for shallow semantic projection')
    ops=operations(probe,mode,base.n,first.m==0);fee=amount(ops/REFERENCE)
    spent=base.startup+base.processing
    if fee>a-spent:return [first]*len(targets),mask,False,0,first.m
    spent+=fee;remaining=a-spent;c=ad.prefix(base,price,remaining)
    stop=ad.Outcome(probe,c[0],spent+c[1],True,'stop')
    result=[stop]*len(targets);incremental=quotes(paid,probe)
    for j,k in enumerate(targets[1:],1):
        if incremental[k]>remaining:continue
        dest=paid[k];reuse=base.projection if dest.projection>0 else amount(0)
        actual=dest.processing-base.score-reuse
        if actual<0 or actual>incremental[k]:raise ValueError('invalid incremental receipt')
        c=ad.prefix(dest,price,remaining-actual)
        result[j]=ad.Outcome(k,c[0],spent+actual+c[1],True,'expanded');mask[j]=True
    if any(o.cost>a for o in result):raise ValueError('overspent counterfactual')
    return result,mask,True,ops,first.m


def materialize(records,states,probe,mode,cref):
    n,s,a=len(records),len(states),len(actions(probe))
    panel=dict(x=np.zeros((n,s,DIM)),mask=np.zeros((n,s,a),bool),ready=np.zeros((n,s),bool),
        f1=np.zeros((n,s,a)),cost=np.zeros((n,s,a)),utility=np.zeros((n,s,a)),m=np.zeros((n,s,a),np.int32),
        cost_decimal=np.empty((n,s,a),dtype='U64'),ops=np.zeros((n,s),np.int64),probe_m=np.zeros((n,s),np.int32),completed_k=np.zeros((n,s,a),np.int16))
    for i,r in enumerate(records):
        paid=restore_paid(r)
        for si,state in enumerate(states):
            obs,mask,ready,ops,m=outcomes(paid,probe,state,mode)
            panel['mask'][i,si]=mask;panel['ready'][i,si]=ready;panel['ops'][i,si]=ops;panel['probe_m'][i,si]=m
            if ready and mode=='ridge':panel['x'][i,si]=vector(r['probe_features'][str(probe)][str(m)],state,cref,quotes(paid,probe),probe)
            for j,o in enumerate(obs):
                f1=r['paid'][str(o.k)]['labels'][str(o.m)]
                panel['f1'][i,si,j]=f1;panel['cost'][i,si,j]=float(o.cost);panel['m'][i,si,j]=o.m
                panel['completed_k'][i,si,j]=o.k if o.ready else 0
                panel['cost_decimal'][i,si,j]=str(o.cost)
                panel['utility'][i,si,j]=f1-r['direct']-state['price']*float(o.cost)
    panel['y']=panel['utility'][...,1:]-panel['utility'][...,0,None]
    return panel


def prepare(panel):
    mask=panel['mask'][...,1:]&panel['ready'][...,None]
    counts=mask.sum(axis=0)
    means=np.divide((panel['y']*mask).sum(axis=0),counts,out=np.zeros(counts.shape),where=counts>0)
    ready=panel['ready'];perquery=ready.sum(axis=1)
    w=np.divide(ready,perquery[:,None],out=np.zeros(ready.shape,float),where=perquery[:,None]>0)
    w/=max(1,int((perquery>0).sum()))
    x=panel['x'];center=np.einsum('ns,nsd->d',w,x);diff=x-center
    scale=np.sqrt(np.einsum('ns,nsd,nsd->d',w,diff,diff));scale[scale==0]=1.
    return means,counts,center,scale


def fit(panel,mode,eta=None):
    means,counts,center,scale=prepare(panel)
    result=dict(family=mode,eta=eta,means=means.tolist(),counts=counts.tolist(),center=center.tolist(),scale=scale.tolist())
    if mode=='mean':return result
    if mode!='ridge' or eta is None or eta<=0:raise ValueError('invalid ridge specification')
    z=(panel['x']-center)/scale
    design=np.concatenate((z,np.ones((*z.shape[:2],1))),axis=-1).reshape(-1,DIM+1)
    coefficients=[]
    for j in range(means.shape[1]):
        valid=panel['mask'][...,j+1]&panel['ready']&(counts[None,:,j]>=MIN_SUPPORT)
        denominator=valid.sum(axis=1);weights=np.divide(valid,denominator[:,None],out=np.zeros(valid.shape,float),where=denominator[:,None]>0)
        weights/=max(1,int((denominator>0).sum()))
        residual=(panel['y'][...,j]-means[None,:,j]).ravel();w=weights.ravel()
        lhs=np.einsum('ni,n,nj->ij',design,w,design);rhs=np.einsum('ni,n,n->i',design,w,residual)
        lhs+=np.diag([eta]*DIM+[0.])
        if not np.any(valid):theta=np.zeros(DIM+1)
        else:theta=np.linalg.solve(lhs,rhs)
        if not np.isfinite(theta).all():raise ValueError('nonfinite ridge coefficients')
        coefficients.append(theta.tolist())
    result['coefficients']=np.asarray(coefficients).T.tolist()
    return result


def predict(model,x,mask):
    """Legal features/mask plus frozen parameters only; no QA labels."""
    means=np.asarray(model['means']);counts=np.asarray(model['counts']);values=np.broadcast_to(means,(len(x),*means.shape)).copy()
    if model['family']=='ridge':
        z=(x-np.asarray(model['center']))/np.asarray(model['scale']);theta=np.asarray(model['coefficients'])
        correction=np.einsum('nsd,dj->nsj',z,theta[:-1])+theta[-1]
        values+=correction*(counts[None,...]>=MIN_SUPPORT)
    estimates=np.concatenate((np.zeros((*values.shape[:2],1)),values),axis=-1)
    supported=np.concatenate((np.ones((len(means),1),bool),counts>0),axis=-1)
    valid=mask&supported[None,...];chosen=np.zeros(estimates.shape[:2],np.int16)
    for j in range(1,estimates.shape[-1]):
        current=np.take_along_axis(estimates,chosen[...,None],axis=-1)[...,0]
        chosen=np.where(valid[...,j]&(estimates[...,j]>current+EPS),j,chosen)
    return chosen,estimates,valid


def selected(panel,choice,field):
    return np.take_along_axis(panel[field],choice[...,None],axis=-1)[...,0]


def choose_candidate(models,calpanel):
    scores=[]
    for model in models:
        action,_,_=predict(model,calpanel['x'],calpanel['mask'])
        scores.append(dict(eta=model['eta'],utility=float(selected(calpanel,action,'utility').mean()),
            f1=float(selected(calpanel,action,'f1').mean()),cost=float(selected(calpanel,action,'cost').mean())))
    best=max(x['utility'] for x in scores)
    selection=max((x for x in scores if x['utility']>=best-EPS),key=lambda x:x['eta'])
    return next(m for m in models if m['eta']==selection['eta']),dict(selected=selection,candidates=scores)


def metrics(panel,choice,records,probe,ceiling):
    arrays={k:selected(panel,choice,k) for k in ('utility','f1','cost','m')};arrays['k']=selected(panel,choice,'completed_k')
    result={}
    for ds in ('all',*sorted({r['dataset'] for r in records})):
        keep=[i for i,r in enumerate(records) if ds=='all' or r['dataset']==ds]
        result[ds]=dict(n=len(keep),**{f:float(arrays[f][keep].mean()) for f in ('utility','f1','cost')},
            regret=float((ceiling[keep]-arrays['utility'][keep]).mean()),k_counts=dict(Counter(str(int(x)) for x in arrays['k'][keep].ravel())),
            m_counts=dict(Counter(str(int(x)) for x in arrays['m'][keep].ravel())),
            stop_fraction=float((choice[keep]==0).mean()),judge_ready=float(panel['ready'][keep].mean()))
    return result,arrays
