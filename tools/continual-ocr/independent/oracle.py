"""Independent tiny CTC/KD/SP oracle; brute CTC paths & posterior occupancy (no DP/framework)."""
import itertools
from pathlib import Path
import numpy as np

def logsm(z,axis=-1):
    m=np.max(z,axis=axis,keepdims=True)
    return z-m-np.log(np.exp(z-m).sum(axis=axis,keepdims=True))
def ctc_exact(z,labels,Ts,Ls):
    z=np.asarray(z,dtype='float64'); B,T,C=z.shape; grad=np.zeros_like(z); per=np.zeros(B)
    for i,(ti,li) in enumerate(zip(Ts,Ls)):
        yt=tuple(labels[i,:li]); logits=z[i,:ti]; lp=logsm(logits); paths=[]
        if li<=0 or 0 in yt or any(c<0 or c>=C for c in yt):raise ValueError('invalid transcript')
        for seq in itertools.product(sorted(set(yt)|{0}),repeat=ti):
            if tuple(c for k,c in enumerate(seq) if c and (k==0 or c!=seq[k-1]))==yt: paths.append(seq)
        if not paths:raise ValueError('infeasible alignment')
        arr=np.array(paths,dtype=np.int64)
        weights=lp[np.arange(ti)[None,:],arr].sum(axis=-1)
        lognorm=np.logaddexp.reduce(weights); path_p=np.exp(weights-lognorm); expect=np.zeros((ti,C))
        for t in range(ti): np.add.at(expect[t],arr[:,t],path_p)
        per[i]=-lognorm; grad[i,:ti]=(np.exp(lp)-expect)/(li*B)
    return float((per/np.asarray(Ls)).mean()),grad

def kd_exact(z,z0,Ts,temp):
    z=np.asarray(z,dtype='float64'); z0=np.asarray(z0,dtype='float64')
    n=len(z); grad=np.zeros_like(z); kd=0.
    for i,L in enumerate(Ts):
        v0,v1=logsm(z0[i,:L]/temp),logsm(z[i,:L]/temp)
        p0,p1=np.exp(v0),np.exp(v1)
        kd+=np.sum(p0*(v0-v1)) * (temp**2)/(L*n)
        grad[i,:L]=(p1-p0)*temp/(L*n)
    return float(kd),grad

def central_check(fun,x,g):
    x=x.copy().astype(np.float64); est=np.empty_like(x); eps=1e-5
    for ix in np.ndindex(*x.shape):
        x[ix]+=eps; a=fun(x); x[ix]-=2*eps; b=fun(x); x[ix]+=eps;est[ix]=(a-b)/(2*eps)
    np.testing.assert_allclose(est,g,atol=2e-8,rtol=3e-7)
    return float(np.max(np.abs(est-g)))
def fixtures():
    seed=np.random.default_rng(763311)
    z=seed.normal(0,1.3,(3,5,4)); y=np.array([[1,1],[3,0],[1,2]],dtype=np.int32);ts=[4,3,5];ls=[2,1,2]
    # same temporal lengths are passed to teacher and student; rows vary, incl repeated char.
    t=seed.normal(0,1.4,z.shape); z[:,4,:]+=np.array([3,-2.,-.75,1.2])
    return z,y,ts,ls,t

if __name__=='__main__':
    import json
    z,y,ts,ls,t=fixtures();l,g=ctc_exact(z,y,ts,ls); k,gk=kd_exact(z,t,ts,2.)
    a,b=central_check(lambda zz:ctc_exact(zz,y,ts,ls)[0],z,g),central_check(lambda zz:kd_exact(zz,t,ts,2.)[0],z,gk)
    assert np.count_nonzero(g[0,4:])==np.count_nonzero(g[1,3:])==0
    assert np.count_nonzero(gk[0,4:])==np.count_nonzero(gk[1,3:])==0
    gk0=kd_exact(t,t.copy(),ts,2.)
    assert abs(gk0[0])<1e-14 and np.all(gk0[1]==0)
    print(json.dumps(dict(raw_ctc=l,ctc_central_diff_max=a,kd=k,kd_central_diff_max=b,kd_at_w0=gk0[0],items=len(z)),sort_keys=True))
