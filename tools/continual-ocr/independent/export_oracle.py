"""Audit exactly two ONNX raw float blobs without the ONNX library or exporter code."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
EXPECTED='6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1'
W='linear_8.w_0'; B='linear_8.b_0'
def vi(buf,i,end):
    n=0; s=0
    while i<end and s<70:
        x=buf[i];i+=1;n|=(x&127)<<s
        if not (x&128):return n,i
        s+=7
    raise ValueError('bad varint')
def fields(buf,lo,hi):
    i=lo
    while i<hi:
        tag,i=vi(buf,i,hi);n=tag>>3;wire=tag&7
        if wire==2:
            l,i=vi(buf,i,hi);start=i;i+=l
        elif wire in (1,5):
            start=i;i+=8 if wire==1 else 4
        elif wire==0:
            start=i;_,i=vi(buf,i,hi)
        else: raise ValueError('protobuf wire '+str(wire))
        if i>hi or n==0:raise ValueError('bad field')
        yield n,wire,start,i
def graph_info(buf):
    envelope=list(fields(buf,0,len(buf)));gr=next((lo,hi) for n,w,lo,hi in envelope if n==7 and w==2)
    fs=list(fields(buf,*gr)); nodes=[(lo,hi) for n,w,lo,hi in fs if n==1 and w==2]
    op_types=[]
    for lo,hi in nodes:
        op_types.append(next(buf[a:b].decode() for n,w,a,b in fields(buf,lo,hi) if n==4 and w==2))
    ts={}
    for n,w,lo,hi in fs:
        if n!=5 or w!=2:continue
        raw_fields=list(fields(buf,lo,hi)); key=next(buf[a:b].decode() for n,w,a,b in raw_fields if n==8 and w==2)
        assert key not in ts
        raw=[(a,b) for n,w,a,b in raw_fields if n==9 and w==2]; ts[key]=(raw[0] if raw else None)
    metas={}
    for n,w,lo,hi in envelope:
        if n!=14 or w!=2:continue
        kv={n:buf[a:b] for n,w,a,b in fields(buf,lo,hi) if w==2}
        metas[kv[1].decode()]=kv[2]
    assert len(ts)==297 and len(nodes)==550 and op_types[-4:]==['MatMul','Add','Identity','Softmax']
    chars=metas['character'].decode().rstrip('\r\n').splitlines(); alphabet=['']+chars+[' '];assert len(set(alphabet))==len(alphabet)==519
    assert (ts[W][1]-ts[W][0],ts[B][1]-ts[B][0])==(120*519*4,519*4)
    return ts,op_types,metas
def audit(base,cand,expect_changed=False):
    assert hashlib.sha256(base).hexdigest()==EXPECTED
    assert len(base)==len(cand)
    ai,op0,m0=graph_info(base);bi,op1,m1=graph_info(cand)
    assert ai.keys()==bi.keys() and op0==op1 and m0==m1
    restored=bytearray(cand);head={};deltas=[]
    for k in (W,B):
        off,end=ai[k];assert (off,end)==bi[k];restored[off:end]=base[off:end]
        v0=np.frombuffer(base[off:end],dtype='<f4');v1=np.frombuffer(cand[off:end],dtype='<f4')
        assert v0.shape==v1.shape and np.isfinite(v1).all()
        delta=v1.astype(np.float64)-v0.astype(np.float64);deltas.append(delta)
        head[k]={'n':len(v0),'changed':int((v0!=v1).sum()),'max_abs':float(np.max(np.abs(delta))),'rms':float(np.sqrt(np.mean(delta**2))),'unchanged_cols':int(np.count_nonzero(np.all(delta.reshape(-1,519)==0,axis=0)))}
    assert bytes(restored)==base,'candidate differs elsewhere, not just head blobs'
    if expect_changed: assert all(h['changed']>0 for h in head.values())
    return {'baseline_sha256':EXPECTED,'candidate_sha256':hashlib.sha256(cand).hexdigest(),'bytes':len(cand),'initializers':len(ai),'nodes':len(op0),'alphabet_size':519,'restore_head_byte_identical':True,'unchanged_nonhead_tensors':len(ai)-2,'alphabet_sha256':hashlib.sha256(m0['character']).hexdigest(),'head':head,'L2_distance':float(np.linalg.norm(np.concatenate(deltas)))}
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('baseline');q.add_argument('candidate',nargs='?');q.add_argument('--require-changed',action='store_true');q.add_argument('--selected-head',type=Path);q.add_argument('--decision',type=Path);q.add_argument('--selftest',action='store_true');a=q.parse_args()
    base=Path(a.baseline).read_bytes();cand=Path(a.candidate).read_bytes() if a.candidate else base
    rep=audit(base,cand,a.require_changed)
    if a.selected_head:
        cuts=graph_info(cand)[0]
        with np.load(a.selected_head,allow_pickle=False) as hh:
            assert set(hh.files)=={'W','b'}
            for (filekey,nm,sh) in [('W',W,(120,519)),('b',B,(519,))]:
                arr=hh[filekey];off,end=cuts[nm]
                assert arr.dtype==np.dtype('<f4') and arr.shape==sh and arr.tobytes(order='C')==cand[off:end]
        rep['matches_selected_npz_bytes']=True;rep['selected_npz_sha256']=hashlib.sha256(a.selected_head.read_bytes()).hexdigest()
    if a.decision:
        d=json.loads(a.decision.read_text())
        assert d['candidate_sha256']==rep['candidate_sha256']
        if a.selected_head:assert d['head_npz_sha256']==rep['selected_npz_sha256']
        rep['decision_sha256']=hashlib.sha256(a.decision.read_bytes()).hexdigest()
    if a.selftest:
        cut=graph_info(base)[0]; mutated=bytearray(base)
        for k in (W,B):mutated[cut[k][0]]^=1
        check=audit(base,bytes(mutated),True)
        assert all(v['changed']==1 for v in check['head'].values())
        another=next(v for k,v in cut.items() if k not in (W,B) and v);mutated[another[0]]^=1
        try:audit(base,bytes(mutated),True)
        except AssertionError: pass
        else:raise ValueError('accepted nonhead change')
        rep['negative_nonhead_control']='rejected'
    print(json.dumps(rep,sort_keys=True))
