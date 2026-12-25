from dataclasses import replace
import unittest
import numpy as np
from hoea.online import frozen_c_depth_stream as st,frozen_c_depth_learning as cl
from hoea.online.adaptive_depth_stream import Grid
from hoea.online.prefix_policy import EntryCalibrationArtifact
from hoea.online.runtime import BudgetLedger,amount


def record():
    paid={}
    for k in cl.DEPTHS:
        process=amount(k)+amount('.11')
        paid[str(k)]=dict(startup='.2',quote=str(process),processing=str(process),score=str(k),projection='.1',n=2,input_dim=1024,
            contexts=[dict(m=0,fee='0',prediction=0.,ids=[],prompt_hash='empty',qa_ref='d'),
                      dict(m=1,fee='1',prediction=.5,ids=['s'+str(k)],prompt_hash='p'+str(k),qa_ref='a'+str(k))],
            labels={'0':.2,'1':.3+.04*k})
    return dict(paid=paid,direct=.2,probe_features={str(k):{str(m):np.zeros(272).tolist() for m in (0,1)} for k in (1,2)})


def router(mode='ridge',probe=1):
    grid=Grid((0.,.001,.1),(0.,20.));outputs=len(cl.actions(probe))-1
    model=dict(family=mode,means=np.full((6,outputs),.1).tolist(),counts=np.full((6,outputs),30).tolist(),
               center=np.zeros(279).tolist(),scale=np.ones(279).tolist(),coefficients=np.zeros((280,outputs)).tolist())
    return st.Router(model,grid,probe,1.,dict(lower=.001,upper=.1,scale=1.))


class FrozenCDepthStreamTests(unittest.TestCase):
    def test_continuous_interpolation_and_no_extrapolation(self):
        r=router('mean');r.means[2,:]=.2;r.means[3,:]=.4;r.means[4,:]=.6;r.means[5,:]=.8
        _,p,_,cells=r.predict(.01,10.,{},None,[True]*6)
        np.testing.assert_allclose(p[1:],.5,atol=1e-14);self.assertEqual(len(cells),4)
        with self.assertRaises(ValueError):r.predict(.0001,10.,{},None,[True]*6)
        with self.assertRaises(ValueError):r.predict(.01,21.,{},None,[True]*6)

    def test_unknown_corner_closes_extension_low_support_uses_mean(self):
        r=router();r.counts[2,0]=0;r.counts[2,1]=1;r.theta[-1]=10
        _,p,v,_=r.predict(.01,10.,{k:amount(0) for k in cl.actions(1)},np.zeros(272),[True]*6)
        self.assertFalse(v[1]);self.assertAlmostEqual(p[2],.1)

    def test_offline_counterfactual_equals_reserved_runtime(self):
        rec=record()
        for method in st.METHODS:
            mode,probe=st.specification(method);r=None if mode=='fixed' else router(mode,probe)
            for a in (.1,.3,2.,5.,15.):
                o,_=st.offline_choice(rec,method,.01,a,r)
                ledger=BudgetLedger(a);t=st.execute(method,st.backend(rec,probe),ledger,.01,r)
                self.assertEqual(t['m'],o.m);self.assertEqual(t['k'],o.k if o.ready else 0)
                self.assertEqual(ledger.spent,o.cost);self.assertFalse(ledger.pending)
                self.assertEqual(st.quality(rec,t),rec['paid'][str(o.k)]['labels'][str(o.m)])

    def test_no_unpaid_metadata_or_feature_access(self):
        b=st.backend(record(),1);ledger=BudgetLedger(15)
        with self.assertRaisesRegex(ValueError,'metadata'):b.quote(10)
        with self.assertRaisesRegex(ValueError,'unreserved'):b.features(0,ledger,'bad',amount(1))
        with self.assertRaisesRegex(ValueError,'unpaid'):b.context(10,1)

    def test_backend_has_no_qa_labels_or_dataset(self):
        b=st.backend(record(),1)
        self.assertFalse(hasattr(b,'direct'));self.assertFalse(hasattr(b,'dataset'))
        self.assertTrue(all(set(c)=={'ids','prompt_hash','qa_ref'} for v in b._contexts.values() for c in v.values()))
        self.assertFalse(hasattr(b._paid[10],'labels'))

    def test_future_actual_semantics_do_not_change_quote(self):
        b=st.backend(record(),1);b.started=True;b.read=[1];q=b.quote(10,True)
        b._paid[10]=replace(b._paid[10],choices=(),processing=amount(0),projection=amount(0))
        self.assertEqual(q,b.quote(10,True))

    def test_k2_has_no_k1_rollback_and_fees_are_paid(self):
        rec=record();ledger=BudgetLedger(15);t=st.execute('ridge2',st.backend(rec,2),ledger,.01,router('ridge',2))
        self.assertEqual(t['read'][0],2);self.assertNotIn(1,t['read']);self.assertGreater(t['controller_ops'],0)
        self.assertEqual(t['feature_reads'],1);self.assertEqual(t['logical_finalizations'],1)
        self.assertEqual(t['actual_qa_calls'],0)

    def test_wrong_entry_binding_rejected(self):
        table=EntryCalibrationArtifact((0.,.1),(0.,20.),((1.,1.),(1.,1.)),((0.,0.),(0.,0.)),200,20.,'policy','cost')
        with self.assertRaisesRegex(ValueError,'binding'):st.execute('fixed6',st.backend(record(),6),BudgetLedger(15),.01,entry=table,policy_sha='wrong',cost_sha='cost')

    def test_exact_qa_binding_required(self):
        rec=record();t=st.execute('fixed2',st.backend(rec,2),BudgetLedger(15),.01)
        t['ids']=['different']
        with self.assertRaisesRegex(ValueError,'QA set'):st.quality(rec,t)


if __name__=='__main__':unittest.main()
