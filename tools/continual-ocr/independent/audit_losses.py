"""Compares the candidate's actual Paddle functions against independent explicit path/occupancy & closed form.
Only seeded public math fixtures; no run, heldout, 50 PDFs, weights or training data opened."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import sys,json,hashlib
from oracle import ctc_exact,kd_exact
import paddle
src=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(src))
import model
D=lambda x,grad=False:paddle.to_tensor(x,stop_gradient=not grad)
digest=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
comp={}
def chk(x,o,k,atol=2e-6,rtol=3e-6):
    x=np.asarray(x);o=np.asarray(o);np.testing.assert_allclose(x,o,atol=atol,rtol=rtol)
    comp[k]=float(np.max(np.abs(x-o)))
rng=np.random.default_rng(8642023); y=np.array([[518,518],[3,0],[1,2]],np.int32)
Tvec=[4,3,5]; Lvec=[2,1,2];N,T,C=3,5,519
Dts,Dls=D(np.array(Tvec,np.int64)),D(np.array(Lvec,np.int64))
raw=rng.normal(.45,1.3,(N,T,C)).astype('float32'); teacher=rng.normal(.1,1.25,raw.shape).astype('float32')
zs=D(raw,True);val=model.ctc(zs,D(y),Dts,Dls);val.backward();ref,grad=ctc_exact(raw,y,Tvec,Lvec)
chk(val,ref,'ctc_519_value');chk(zs.grad.numpy(),grad,'ctc_519_grad');assert np.max(np.abs(grad))>.1
for i,K in enumerate(Tvec):assert np.all(zs.grad.numpy()[i,K:]==0)
eligible=np.array([True,False,True]); es=eligible.nonzero()[0]; eraw=raw[es];eref=teacher[es]
z,t=D(raw,True),D(teacher,True);actual=model.distil(z,t,Dts,D(eligible));actual.backward()
kr,kg=kd_exact(eraw,eref,[Tvec[k] for k in es],2);kg0=np.zeros_like(raw);kg0[es]=kg
chk(actual,kr,'kd_T2_value');chk(z.grad.numpy(),kg0,'kd_T2_grad',atol=1.5e-8,rtol=5e-5);assert t.grad is None
a=raw.copy();a[1,:,:]=231; a[0,4:,:]=-17
b=teacher.copy();b[1,:,:]=65;b[0,4:,:]=70
p=D(a,True);q=D(b,True);test=model.distil(p,q,Dts,D(eligible));test.backward()
chk(test,actual,'kd_ignores_invalid');chk(p.grad,z.grad.numpy(),'kd_padding_gradient');assert q.grad is None
for mode in ('none','identical'):
    p=D(raw,True);q=D(raw.copy() if mode=='identical' else teacher,True)
    loss=model.distil(p,q,Dts,D(eligible if mode=='identical' else np.zeros(N,bool)));loss.backward()
    chk(loss,0,'kd_'+mode,5e-8);chk(p.grad,np.zeros_like(raw),'kd_'+mode+'_grad',0 if mode=='none' else 5e-9);assert q.grad is None
# student works in DELTAS from a fixed, nonzero arbitrary original, as in experiment.py.
F=120;x=rng.normal(0,.35,(N,T,F)).astype('float32'); old_x=rng.normal(0,.35,(N,T,F)).astype('float32')
w0=rng.normal(0,.09,(F,C)).astype('float32');b0=rng.normal(.1,.2,C).astype('float32')
dw=rng.normal(0,.015,(F,C)).astype('float32');db=rng.normal(.015,.03,C).astype('float32')
Pw,Pb=D(dw,True),D(db,True);ow,ob=D(w0),D(b0)
# Index mask true for exact prior predictions only; fixture supplies flags deliberately.
w=ow+Pw;b=ob+Pb
znew=D(x)@w+b; zold=D(old_x)@w+b;zold0=D(old_x)@ow+ob
f=model.ctc(znew,D(y),Dts,Dls)+model.ctc(zold,D(y),Dts,Dls)+model.distil(zold,zold0,Dts,D(eligible))+.1*model.anchor(Pw,Pb)
f.backward()
l1,g1=ctc_exact(znew.numpy(),y,Tvec,Lvec); l2,g2=ctc_exact(zold.numpy(),y,Tvec,Lvec)
kl,gk=kd_exact(zold.numpy()[es],zold0.numpy()[es],[Tvec[k] for k in es],2);g2[es]+=gk
sp=.5*(np.square(dw,dtype='float64').sum()+np.square(db,dtype='float64').sum())
expected_w=np.einsum('ntf,ntc->fc',x,g1)+np.einsum('ntf,ntc->fc',old_x,g2)+.1*dw
expected_b=g1.sum((0,1))+g2.sum((0,1))+.1*db
chk(f,l1+l2+kl+.1*sp,'mixed_full_RKL_value',2e-5);chk(Pw.grad,expected_w,'mixed_full_RKL_dW',4e-6,1e-5);chk(Pb.grad,expected_b,'mixed_full_RKL_db',4e-6,1e-5)
assert ow.grad is None and ob.grad is None
for k in ('zero','nonzero'):
    x0=np.zeros_like(dw) if k=='zero' else dw; y0=np.zeros_like(db) if k=='zero' else db
    pw,pb=D(x0,True),D(y0,True);v=model.anchor(pw,pb);v.backward()
    chk(v,0 if k=='zero' else sp,'anchor_value_'+k,3e-5);chk(pw.grad,x0,'anchor_dW_'+k);chk(pb.grad,y0,'anchor_db_'+k)
# make_batch guard wiring checks, incl blank as label, OOV, repeated char without blank frame and two allowed adjacent spaces class 518.
rows=[SimpleNamespace(ids=(518,518),f=x[0,:3]),SimpleNamespace(ids=(1,),f=x[1,:2])]
xx,yy,tt,ll=model.make_batch(rows)
assert np.array_equal(tt.numpy(),[3,2]) and np.array_equal(ll.numpy(),[2,1])
assert np.array_equal(yy.numpy(),[[518,518],[1,0]]) and np.all(xx.numpy()[1,2:]==0)
for ids,t in [((),3),((0,),3),((-1,),3),((519,),3),((3,3),2)]:
    try:model.make_batch([SimpleNamespace(ids=ids,f=x[0,:t])])
    except ValueError:pass
    else:raise AssertionError(('accepted invalid label or duration',ids,t))
print(json.dumps(dict(model_py_sha256=digest(model.__file__),paddle=paddle.__version__,fixture='N=3, T=5, F=120, C=519; raw logits; repeated 518; extra batch padding; mixed eligible'),sort_keys=True))
print(json.dumps(comp,sort_keys=True))
