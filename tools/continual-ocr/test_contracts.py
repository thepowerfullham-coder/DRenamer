"""Small numerical checks; no applications, private drawings or production datasets."""
import itertools, unittest
from types import SimpleNamespace
import numpy as np
import paddle
from data import feasible,decode
from model import ctc,distil,anchor
from selection import choose,metrics
from experiment import schedules

class CTCContracts(unittest.TestCase):
    def test_repeat_and_blank(self):
        x=np.array([[[.2,1,-1.],[.3,.1,-.2],[1,1.3,-1.]]],dtype='float32')
        t=paddle.to_tensor(x,stop_gradient=False); y=paddle.to_tensor([[1,1]],dtype='int32')
        got=ctc(t,y,paddle.to_tensor([3]),paddle.to_tensor([2])); got.backward()
        p=np.exp(x-x.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True);gold=p.copy();gold[0,[0,1,2],[1,0,1]]-=1
        self.assertAlmostEqual(float(got.item()),float(-np.log(p[0,[0,1,2],[1,0,1]]).sum()/2),places=6)
        np.testing.assert_allclose(t.grad.numpy(),gold/2,atol=2e-6)
        self.assertTrue(feasible(3,(1,1)));self.assertFalse(feasible(2,(1,1)))
    def test_gradient_and_padding(self):
        rng=np.random.default_rng(42); raw=rng.normal(size=(2,4,5)).astype('float32'); teacher=rng.normal(size=raw.shape).astype('float32')
        tl=paddle.to_tensor([3,4]); flags=paddle.to_tensor([True,False]);a=paddle.to_tensor(raw,stop_gradient=False);b=paddle.to_tensor(teacher,stop_gradient=False)
        loss=distil(a,b,tl,flags,2.);loss.backward();grad=a.grad.numpy();self.assertIsNone(b.grad);self.assertGreater(loss.item(),0)
        self.assertTrue(np.all(grad[1]==0));self.assertTrue(np.all(grad[0,3:]==0));self.assertGreater(np.abs(grad[0,:3]).sum(),0)
        def soft(z):q=np.exp(z-z.max(-1,keepdims=True));return q/q.sum(-1,keepdims=True)
        q,p=soft(teacher[0,:3]/2),soft(raw[0,:3]/2)
        self.assertAlmostEqual(loss.item(),float(4*(q*(np.log(q)-np.log(p))).sum(-1).mean()),places=5)
        np.testing.assert_allclose(grad[0,:3],2*(p-q)/3,atol=2e-6)
        a.clear_gradient();z=distil(a,b,tl,paddle.to_tensor([False,False]));z.backward();self.assertEqual(z.item(),0);self.assertTrue(np.all(a.grad.numpy()==0))
    def test_anchor(self):
        x=paddle.to_tensor([[1.,-2]],stop_gradient=False);b=paddle.to_tensor([.5],stop_gradient=False);z=anchor(x,b);z.backward()
        self.assertEqual(z.item(),2.625);np.testing.assert_equal(x.grad.numpy(),x.numpy());np.testing.assert_equal(b.grad.numpy(),b.numpy())
    def test_literal_and_space(self):
        a=['','А',' '];self.assertEqual(decode([2,1,2],a),' А ');self.assertNotEqual(decode([2,1,2],a),'А');self.assertEqual(decode([1,1,0,1],a),'АА')
    def test_selector_old_flips_and_epoch0(self):
        a,b=SimpleNamespace(label='А',critical=True),SimpleNamespace(label='Б',critical=True);o=[a,b]
        ref=['А','!']; base={k:metrics(o,ref,ref) for k in ('old_general','old_cad','new_tech')}; both=metrics(o,['А','Б'],ref)
        # Equal old exact total can hide a critical flip. It must not be promoted.
        flip=base|{'old_cad':metrics(o,['?','Б'],ref),'new_tech':both}
        r={'step':24,'arm':'RK','dev':flip};c=choose([r],base,['N','R','RK','RKL']);self.assertFalse(c['meets_all_dev_gates']);self.assertEqual(c['official_dev_winner'],'A0@0')
        safe={'step':48,'arm':'R','dev':base|{'new_tech':both}};c=choose([r,safe],base,['N','R','RK','RKL']);self.assertTrue(c['meets_all_dev_gates']);self.assertEqual(c['comparison_candidate'],'R@48')

if __name__=='__main__':unittest.main()
