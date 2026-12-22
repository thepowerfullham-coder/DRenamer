"""Frozen ONNX encoder features, raw CTC supervised heads, replay KL and L2-SP."""
import numpy as np
import paddle
import paddle.nn.functional as F


def make_batch(rows):
    n=len(rows); T=max(len(r.f) for r in rows); L=max(len(r.ids) for r in rows)
    x=np.zeros((n,T,120),dtype=np.float32); y=np.zeros((n,L),dtype=np.int32)
    ts=[];ls=[]
    for i,r in enumerate(rows):
        t,l=len(r.f),len(r.ids)
        if l<=0 or 0 in r.ids or min(r.ids)<1 or max(r.ids)>=519 or t<l+sum(j==k for j,k in zip(r.ids,r.ids[1:])): raise ValueError('not CTC feasible')
        x[i,:t]=r.f;y[i,:l]=r.ids;ts.append(t);ls.append(l)
    return paddle.to_tensor(x),paddle.to_tensor(y),paddle.to_tensor(ts,dtype='int64'),paddle.to_tensor(ls,dtype='int64')


def ctc(raw,y,tl,yl):
    # Paddle warpctc normalises raw logits internally. Unlike reduction='sum',
    # this weights each labelled sequence equally after division by target length.
    per=F.ctc_loss(raw.transpose([1,0,2]),y,tl,yl,blank=0,reduction='none').reshape([-1])
    return paddle.mean(per/yl.astype(raw.dtype))


def distil(raw, teacher_raw, tl, eligible, T=2.0):
    """Teacher→student KL over all classes, all valid times, only eligible old rows."""
    lg0=F.log_softmax(teacher_raw.detach()/T,axis=-1); lg=F.log_softmax(raw/T,axis=-1)
    frame=(lg0.exp()*(lg0-lg)).sum(-1)
    valid=(paddle.arange(raw.shape[1],dtype='int64').reshape([1,-1])<tl.reshape([-1,1])).astype(raw.dtype)
    mask=eligible.astype(raw.dtype)
    return ((((frame*valid).sum(1)/tl.astype(raw.dtype))*mask).sum()/paddle.clip(mask.sum(),min=1.0))*T*T


def anchor(dw,db): return .5*(paddle.sum(dw*dw)+paddle.sum(db*db))
