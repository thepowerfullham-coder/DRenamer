"""Deployment control independent of the author bridge. Distinct from existing PP OCR probes.
Synthetic, no training or real DUT data. CPU ORT from original feature graph + numpy/shipped full ONNX.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import onnxruntime as rt
from export_oracle import graph_info,EXPECTED,W,B
def prepare(width, n, seed):
    rng=np.random.default_rng(seed+width);x=np.ones((n,3,48,width),np.float32)
    for i in range(n):
        cap=int(np.floor(.85*width))
        for _ in range(max(4,cap//7)):
            start=int(rng.integers(0,cap-8));r=int(rng.integers(2,30));dd=int(rng.integers(1,6));h=int(rng.integers(1,14))
            x[i,:,r:r+h,start:start+dd]=rng.uniform(-1,-.2,3)[:,None,None].astype(np.float32)
        x[i,:,0,:cap]=0. # row at border
        x[i,:,:,cap:]=0. # runtime zero padding, part of input, not batch-only padding
    return x
def test(enc,model):
    assert hashlib.sha256(Path(enc).read_bytes()).hexdigest()=='aa71eb9f6c46b0ef41b3caaa40b21ec33e0ee16c0fe90830e09a4bedb3e37cc9'
    raw=Path(model).read_bytes();idx,_,meta=graph_info(raw);heads=[]
    for k in (W,B):
        a,b=idx[k];heads.append(np.frombuffer(raw[a:b],dtype='<f4'))
    Wq,bq=heads[0].reshape(120,519),heads[1]
    so=rt.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
    e,s=[rt.InferenceSession(str(p),so,providers=['CPUExecutionProvider']) for p in (enc,model)]
    f=e.get_inputs()[0].name;g=s.get_inputs()[0].name
    probes=[(320,2),(321,1),(639,1),(893,2),(1280,1)];nframes=0.; peak=peak_sum=peak_elem=0.;mismatch=0; shapes=[]
    for width,n in probes:
        x=prepare(width,n,183717); h=e.run(None,{f:x})[0]; p=s.run(None,{g:x})[0]
        z=h@Wq+bq;q=np.exp(z-z.max(axis=-1,keepdims=True));q/=q.sum(axis=-1,keepdims=True)
        assert np.isfinite(p).all() and (p>=0).all() and np.isfinite(q).all()
        shapes.append(h.shape[:2]);nframes+=p.size//519; peak=max(peak,float(np.max(np.abs(p-q))));peak_sum=max(peak_sum,float(np.max(np.abs(p.sum(axis=-1)-1))));peak_elem=max(peak_elem,float(p.max()))
        mismatch+=int(np.sum(p.argmax(axis=-1)!=q.argmax(axis=-1)))
    assert peak<2e-5 and peak_sum<2e-5 and peak_elem<=1+2**-22 and mismatch==0
    return {'model_sha256':hashlib.sha256(raw).hexdigest(),'ORT':rt.__version__,'frames':int(nframes),'shapes_NT':shapes,'max_abs_probability_error':peak,'max_sum_deviation':peak_sum,'peak_probability':peak_elem,'argmax_mismatches':mismatch,'scope':'five synthetic tensors, not OCR accuracy; all graph bytes outside head established separately'}
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('encoder');q.add_argument('model');a=q.parse_args();print(json.dumps(test(a.encoder,a.model),sort_keys=True))
