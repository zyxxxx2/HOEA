from dataclasses import replace
import unittest
import numpy as np
from hoea.online import frozen_c_depth_learning as cl,adaptive_depth_diagnostic as ad


def paid(score,projection=.1,prediction=.5):
    process=ad.amount(score)+ad.amount(projection)+ad.amount('.01')
    return ad.PaidDepth(ad.amount('.2'),process,process,ad.amount(score),ad.amount(projection),
        ((0,ad.amount(0),0.,0.),(1,ad.amount(1),1.,prediction)),2,1024)


def panel():
    rng=np.random.default_rng(207);x=rng.normal(size=(24,2,cl.DIM));mask=np.ones((24,2,3),bool)
    y=np.stack((.2*x[...,0]+.1,-.1*x[...,1]-.1),axis=-1)
    return dict(x=x,mask=mask,ready=np.ones((24,2),bool),y=y)


class FrozenCDepthLearningTests(unittest.TestCase):
    def test_quote_does_not_read_future_context_or_actual_processing(self):
        base=paid(1);future=paid(3);bank={k:future for k in cl.DEPTHS};bank[1]=base
        a=cl.quotes(bank,1)
        for k in (2,4,6,8,10):bank[k]=replace(bank[k],choices=(),processing=ad.amount(0),projection=ad.amount(0))
        self.assertEqual(a,cl.quotes(bank,1))

    def test_controller_fee_paid_and_unaffordable_expansion_masked(self):
        bank={k:paid(k) for k in cl.DEPTHS};state=dict(price=.01,allowance=4)
        out,mask,ready,ops,_=cl.outcomes(bank,1,state,'ridge')
        self.assertTrue(ready);self.assertGreater(ops,0)
        self.assertFalse(mask[2:].any())
        self.assertGreater(out[0].cost,ad.forced(bank[1],1,.01,4).cost)

    def test_unaffordable_judge_falls_back_without_charging_it(self):
        bank={k:paid(k) for k in cl.DEPTHS};base=bank[1]
        state=dict(price=.01,allowance=base.startup+base.processing)
        out,mask,ready,ops,_=cl.outcomes(bank,1,state,'ridge')
        self.assertFalse(ready);self.assertEqual(ops,0);self.assertFalse(mask[1:].any())
        self.assertEqual(out[0].cost,base.startup+base.processing)

    def test_missing_paid_projection_cannot_be_used_for_free(self):
        bank={k:paid(k,projection=0) for k in cl.DEPTHS}
        with self.assertRaisesRegex(ValueError,'projection'):cl.outcomes(bank,1,dict(price=.01,allowance=10),'ridge')

    def test_linear_coefficients_match_weighted_primal_equations(self):
        p=panel();m=cl.fit(p,'ridge',.1);means,counts,center,scale=cl.prepare(p)
        z=(p['x']-center)/scale;design=np.c_[z.reshape(-1,cl.DIM),np.ones(48)]
        for j in range(2):
            lhs=np.einsum('ni,nj->ij',design,design)/48+np.diag([.1]*cl.DIM+[0.]);rhs=np.einsum('ni,n->i',design,(p['y'][...,j]-means[None,:,j]).ravel())/48
            theta=np.linalg.solve(lhs,rhs)
            np.testing.assert_allclose(np.array(m['coefficients'])[:,j],theta,atol=1e-10,rtol=0)

    def test_fit_only_moments_not_changed_by_prediction_data(self):
        p=panel();m=cl.fit(p,'ridge',.1);center=list(m['center'])
        cl.predict(m,p['x']+100,p['mask']);self.assertEqual(center,m['center'])

    def test_stop_ties_and_no_support(self):
        p=panel();p['y'][:]=0.;p['mask'][...,2]=False
        m=cl.fit(p,'mean');a,_,valid=cl.predict(m,p['x'],np.ones_like(p['mask']))
        self.assertFalse(a.any());self.assertFalse(valid[...,2].any())

    def test_k2_has_four_extensions_and_279_dimensional_input(self):
        self.assertEqual(cl.actions(2),(2,4,6,8,10))
        x=cl.vector(np.zeros(272),dict(price_factor=1.,allowance_factor=1.),100,{2:0,4:2,6:3,8:4,10:5},2)
        self.assertEqual(x.shape,(279,));self.assertEqual(x[-5],0.)


if __name__=='__main__':unittest.main()
