"""Execute a preregistered experiment; no final corpus argument and no holdout I/O.
Only public/synthesised TRAIN and DEV manifests supplied by the data custodian.
"""
from pathlib import Path
import argparse, json, os, platform, sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import paddle
import onnxruntime as ort
from data import DOMAINS,DEV,sha,decode,gather,save,digest,canonical
from model import ctc,make_batch,distil,anchor
from model_bridge import SHA,patch,load_checked,get,W_NAME,B_NAME
from selection import choose,metrics


def schedules(records,protocol):
    rng=np.random.SeedSequence(protocol['seed']).spawn(len(DOMAINS)); streams={}
    for d,ss in zip(DOMAINS,rng):
        gen=np.random.default_rng(ss); n=len(records[d+'_train']); size=(protocol['new_train_batch']|protocol['old_train_batch'])[d]
        stream=[]
        while len(stream)<size*protocol['steps']:stream.extend(gen.permutation(n).tolist())
        streams[d]=[stream[i*size:(i+1)*size] for i in range(protocol['steps'])]
    return streams

def pred(rows,W,b,alpha):return [decode((r.f@W+b).argmax(-1),alpha) for r in rows]

def check_finite(arrays):
    if not all(np.isfinite(a).all() for a in arrays):raise ValueError('nonfinite parameter or loss')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bridge','splits','cache','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--expected-preflight',help='SHA of preregistered prepare-only preflight; mandatory for fitting');p.add_argument('--workers',type=int,default=3);p.add_argument('--prepare-only',action='store_true'); a=p.parse_args()
    root=Path(__file__).resolve().parent; cfg=json.loads((root/'protocol.json').read_text(encoding='utf-8'));seed=cfg['seed']
    if sha(a.bridge/'baseline.onnx')!=SHA: raise ValueError('wrong baseline')
    if a.out.exists(): raise ValueError('use empty NEW output directory (prior decisions are immutable)')
    a.out.mkdir(parents=True,exist_ok=False)
    paddle.set_device('cpu');paddle.seed(seed)
    records,alpha,summary=gather(a.bridge,a.splits,a.cache,a.workers)
    W0,b0=(np.load(a.bridge/'head.npz',allow_pickle=False)[k] for k in ('W','b'))
    baseline_blob,baseline_model,baseline_alpha=load_checked(a.bridge/'baseline.onnx')
    if list(alpha)!=baseline_alpha or W0.tobytes()!=get(baseline_model,W_NAME).raw_data or b0.tobytes()!=get(baseline_model,B_NAME).raw_data or sha(a.bridge/'encoder.onnx')!='aa71eb9f6c46b0ef41b3caaa40b21ec33e0ee16c0fe90830e09a4bedb3e37cc9':raise ValueError('bridge no longer matches pinned SHX W0,b0, dictionary or encoder')
    if W0.shape!=(120,519) or b0.shape!=(519,) or W0.dtype!=np.float32 or b0.dtype!=np.float32:raise ValueError('head mismatch')
    streams=schedules(records,cfg)
    streamids={d:[[records[d+'_train'][i].key for i in idx] for idx in seq] for d,seq in streams.items()}
    locked=dict(protocol_sha256=sha(root/'protocol.json'),baseline_sha256=SHA,encoder_sha256=sha(a.bridge/'encoder.onnx'),
        code_sha256={f:sha(root/f) for f in ('model.py','data.py','selection.py','experiment.py','features.py','model_bridge.py')},
        schedule_sha256={d:digest(canonical(seq)) for d,seq in streamids.items()},dataset=summary,
        python=platform.python_version(),paddle=paddle.__version__,ort=ort.__version__,numpy=np.__version__,cpu_threads=1)
    save(a.out/'preflight.json',locked);print('preflight',sha(a.out/'preflight.json'),json.dumps(summary),flush=True)
    if a.prepare_only:return
    if a.expected_preflight!=sha(a.out/'preflight.json'):raise ValueError('fit requires proof that current inputs, method and draws match separately prepared SHA')
    origin={d:pred(records[d+'_dev'],W0,b0,alpha) for d in DEV};base={d:metrics(records[d+'_dev'],origin[d],origin[d]) for d in DEV}
    teacher={r.key:(decode((r.f@W0+b0).argmax(-1),alpha)==r.label) for d in cfg['old_train_batch'] for r in records[d+'_train']}
    if sum(base[k]['critical_n'] for k in DEV)==0:raise ValueError('missing critical rows')
    cov={d:{'n':len(records[d+'_train']),'eligible':sum(teacher[r.key] for r in records[d+'_train'])} for d in cfg['old_train_batch']}
    save(a.out/'baseline-dev.json',base);save(a.out/'teacher-coverage.json',cov)
    # Freeze all source tensors; only increments of original W/b are optimiser parameters.
    w0=paddle.to_tensor(W0,stop_gradient=True);b0=paddle.to_tensor(b0,stop_gradient=True);history=[]
    for arm in cfg['arms']:
        dw=paddle.create_parameter(W0.shape,'float32',default_initializer=paddle.nn.initializer.Constant(0.0))
        db=paddle.create_parameter(b0.shape,'float32',default_initializer=paddle.nn.initializer.Constant(0.0))
        optim=paddle.optimizer.Adam(learning_rate=cfg['lr'],beta1=cfg['beta1'],beta2=cfg['beta2'],epsilon=cfg['epsilon'],weight_decay=None,parameters=[dw,db],grad_clip=paddle.nn.ClipGradByGlobalNorm(cfg['clip_norm']))
        stats=[]
        for i in range(cfg['steps']):
            def batch(domains):
                return [records[d+'_train'][idx] for d in domains for idx in streams[d][i]]
            new=batch(cfg['new_train_batch']); x,y,tl,yl=make_batch(new); W=w0+dw;b=b0+db
            nc=ctc(x@W+b,y,tl,yl);oc=kd=sp=None;eligible=0
            loss=nc
            if arm!='N':
                old=batch(cfg['old_train_batch']);ox,oy,ot,ol=make_batch(old);z=ox@W+b
                oc=ctc(z,oy,ot,ol);loss=loss+oc
                if arm in ('RK','RKL'):
                    mask=np.array([teacher[r.key] for r in old],dtype='bool');eligible=int(mask.sum())
                    kd=distil(z,ox@w0+b0,ot,paddle.to_tensor(mask),T=cfg['temperature']);loss=loss+cfg['kd_coefficient']*kd
                if arm=='RKL':sp=anchor(dw,db);loss=loss+cfg['l2sp_coefficient']*sp
            vals=np.array([float(v.item()) if v is not None else 0. for v in (loss,nc,oc,kd,sp)]+[eligible],dtype=float);check_finite([vals]);stats.append(vals)
            loss.backward();check_finite([dw.grad.numpy(),db.grad.numpy()]);optim.step();optim.clear_grad()
            step=i+1
            if step not in cfg['checkpoints']:continue
            cw=(W0+dw.numpy()).astype(np.float32);cb=(b0.numpy()+db.numpy()).astype(np.float32);check_finite([cw,cb])
            parfile=a.out/f'{arm}-{step}.npz';np.savez(parfile,W=cw,b=cb)
            m={d:metrics(records[d+'_dev'],pred(records[d+'_dev'],cw,cb,alpha),origin[d]) for d in DEV}
            stats_arr=np.array(stats);rec=dict(arm=arm,step=step,dev=m,head_raw_sha256=digest(cw.tobytes()+cb.tobytes()),
               interval_steps=len(stats),mean_components=dict(zip(('L','new_ctc','old_ctc','kd_unweighted','l2sp_unweighted','kd_eligible_rows'),stats_arr.mean(0).tolist())),
               batches_without_kd_eligible=int((stats_arr[:,-1]==0).sum()) if arm in ('RK','RKL') else None)
            stats=[];history.append(rec);save(a.out/'dev-history.json',history);print(arm,step, {d:(v['exact'],v['edits'],v['critical_lost']) for d,v in m.items()},flush=True)
    selected=choose(history,base,cfg['arms']); hp=a.out/f"{selected['arm']}-{selected['step']}.npz"
    selected['candidate_sha256']=patch(a.bridge/'baseline.onnx',hp,a.out/'candidate.onnx')
    selected['head_npz_sha256']=sha(hp);selected['preflight_sha256']=sha(a.out/'preflight.json');selected['protocol_sha256']=sha(root/'protocol.json')
    selected['dev_history_sha256']=sha(a.out/'dev-history.json');selected['status']='frozen for independent evaluation; no blind input has been opened by this program'
    save(a.out/'selected-before-test.json',selected);print(json.dumps(selected),flush=True)

if __name__=='__main__':main()
