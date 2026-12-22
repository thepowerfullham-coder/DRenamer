"""Train only the existing PP-OCRv5 eslav SHX CTC head, using CPU PaddlePaddle.
The encoder and characters outside the synthetic training alphabet remain frozen.
No PDF or private file is used. Absolute paths in the TSV may be rewritten when
copying this recipe to a different machine (identity is the public basename).
"""
import argparse,json,math,sys,subprocess,time,hashlib
from pathlib import Path
import numpy as np
import paddle, paddle.nn.functional as F
from features import session,tensor,sha

SEED=646221; EPOCHS=24; BATCH=24; LR=0.0012; MIN_LR=0.00012; KL=0.025; TEMP=2.
def decode(ids, alphabet):
    return ''.join(alphabet[int(c)] for i,c in enumerate(ids) if c and (i==0 or c!=ids[i-1])).strip()
def edit(a,b):
    if len(b)>len(a):a,b=b,a
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        row=[i]
        for j,d in enumerate(b,1):row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(c!=d)))
        prev=row
    return prev[-1]
def evaluate(rows,pred):
    n=len(rows); n_chars=sum(len(r['label']) for r in rows)
    d=[edit(r['label'],x) for r,x in zip(rows,pred)]; e=sum(x==0 for x in d)
    return dict(n=n,characters=n_chars,edits=sum(d),CER=sum(d)/n_chars,exact=e,line_accuracy=e/n,unique_labels=len(set(r['label'] for r in rows)))
def load_split(file,feat,alphabet,images=None):
    it={c:i for i,c in enumerate(alphabet)};rs=[]
    for l in file.read_text(encoding='utf-8').splitlines():
        p,y=l.split('\t',1);p=Path(p);p=images/p.name if images else p
        f=np.load(feat/(p.name+'.npy'),allow_pickle=False)
        ids=[it.get(c,-1) for c in y]
        rs.append(dict(path=p,label=y,ids=ids,features=f,trainable=bool(ids) and -1 not in ids and f.shape[0]>=len(ids)+sum(i==j for i,j in zip(ids,ids[1:]))))
    return rs
def feature_outputs(rs,W,b,alpha):return [decode((r['features']@W+b).argmax(-1),alpha) for r in rs]
def make_batch(rs):
    # padded feature/logit sequences are explicitly length-masked by CTCLoss.
    N=len(rs); T=max(len(r['features']) for r in rs); F_=rs[0]['features'].shape[1]
    L=max(len(r['ids']) for r in rs); x=np.zeros((N,T,F_),'float32');y=np.zeros((N,L),'int32')
    ts=[];ls=[];valid=np.zeros((N,T),'float32')
    for i,r in enumerate(rs):
        t,l=len(r['features']),len(r['ids']);x[i,:t]=r['features'];y[i,:l]=r['ids'];valid[i,:t]=1
        ts.append(t);ls.append(l)
    return (paddle.to_tensor(x),paddle.to_tensor(y),paddle.to_tensor(ts,dtype='int64'),paddle.to_tensor(ls,dtype='int64'),paddle.to_tensor(valid))
def save_json(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    q=argparse.ArgumentParser()
    for arg in ('bridge','splits','features','out','images'):q.add_argument('--'+arg,type=Path,required=(arg!='images'))
    a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    splitfiles={s:a.splits/(s+'.tsv') for s in ('train','val','test')}
    if (a.out/'report.json').exists():raise RuntimeError('report exists; use fresh output dir')
    paddle.set_device('cpu'); paddle.seed(SEED);rng=np.random.default_rng(SEED)
    alpha=json.loads((a.bridge/'alphabet.json').read_text(encoding='utf-8'))
    h=np.load(a.bridge/'head.npz',allow_pickle=False);W0,b0=h['W'],h['b']
    assert len(set(alpha))==len(alpha)==W0.shape[1]==519 and alpha[0]=='' and alpha[-1]==' '
    # No test labels/predictions are opened by the fitting/selection loop.
    tr=load_split(splitfiles['train'],a.features,alpha,a.images)
    val=load_split(splitfiles['val'],a.features,alpha,a.images)
    # Independently identified missing-glyph rows in synthetic train only.
    cleanfile=a.splits/'train_clean.tsv'
    cleaned=load_split(cleanfile,a.features,alpha,a.images)
    assert {(r['path'].name,r['label']) for r in cleaned} <= {(r['path'].name,r['label']) for r in tr}
    train=[r for r in cleaned if r['trainable']]
    assert not(set(r['label'] for r in tr)&set(r['label'] for r in val))
    base_val=evaluate(val,feature_outputs(val,W0,b0,alpha))
    base_tr=evaluate(tr,feature_outputs(tr,W0,b0,alpha))
    active={0}|{idx for r in train for idx in r['ids']}
    cls_mask=np.zeros(len(alpha),'float32');cls_mask[list(active)]=1
    mask=paddle.to_tensor(cls_mask);W_orig=paddle.to_tensor(W0);b_orig=paddle.to_tensor(b0)
    # Optimize increments rather than overwriting W0 so absent columns remain bit-identical.
    dw=paddle.create_parameter(W0.shape,'float32',default_initializer=paddle.nn.initializer.Constant(0.))
    db=paddle.create_parameter(b0.shape,'float32',default_initializer=paddle.nn.initializer.Constant(0.))
    opt=paddle.optimizer.Adam(learning_rate=LR,parameters=[dw,db],grad_clip=paddle.nn.ClipGradByGlobalNorm(1.0))
    hist=[];best_key=None;best_epoch=None
    config=dict(seed=SEED,epochs=EPOCHS,batch=BATCH,lr=LR,minimum_lr=MIN_LR,optimizer='Paddle Adam + global grad clip 1',loss='Paddle warp-CTC (raw logits, reduction mean, blank=0) + KL(original||candidate)',KL=KL,temperature=TEMP,selection='minimum validation character edit total, then max exact lines, then earliest trained epoch; test never used for selection',class_training='only blank and classes occurring in eligible training labels; frozen rest',baseline_sha256=sha(a.bridge/'baseline.onnx'),encoder_sha256=sha(a.bridge/'encoder.onnx'),paddle=paddle.__version__,numpy=np.__version__,preprocess_sha256=sha(Path(__file__).with_name('features.py')))
    save_json(a.out/'config.json',config)
    print('predeclared config:',json.dumps(config),'baseline train:',base_tr,'baseline val:',base_val,'trainable:',len(train),'/',len(tr),'active_classes',len(active),flush=True)
    for epoch in range(1,EPOCHS+1):
        lr=MIN_LR+(LR-MIN_LR)*.5*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)));opt.set_lr(lr);order=rng.permutation(len(train));batch_loss=[]
        for start in range(0,len(order),BATCH):
            rows=[train[i] for i in order[start:start+BATCH]];x,y,ts,ls,valid=make_batch(rows)
            raw=x@(W_orig+dw*mask)+b_orig+db*mask
            # Paddle's warpctc includes softmax; direct raw logits, time-major.
            ctc=F.ctc_loss(raw.transpose([1,0,2]),y,ts,ls,blank=0,reduction='mean')
            src=(x@W_orig+b_orig)/TEMP; logtau=F.log_softmax(src,axis=2); orig_p=paddle.exp(logtau)
            kls=paddle.sum(orig_p*(logtau-F.log_softmax(raw/TEMP,axis=2)),axis=2)
            kl=paddle.sum(kls*valid)/paddle.sum(valid)*(TEMP**2)
            loss=ctc+KL*kl
            if not np.isfinite(loss.item()):raise RuntimeError('nonfinite loss')
            loss.backward();opt.step();opt.clear_grad();batch_loss.append(loss.item())
        W=(W0+dw.numpy()*cls_mask).astype('float32');b=(b0+db.numpy()*cls_mask).astype('float32')
        assert np.array_equal(W[:,cls_mask==0],W0[:,cls_mask==0]) and np.array_equal(b[cls_mask==0],b0[cls_mask==0])
        metric=evaluate(val,feature_outputs(val,W,b,alpha))
        hist.append(dict(epoch=epoch,lr=lr,mean_train_loss=float(np.mean(batch_loss)),validation=metric))
        key=(metric['edits'],-metric['exact'],epoch)
        if best_key is None or key<best_key:
            best_key=key;best_epoch=epoch
            np.savez(a.out/'best-head.npz',W=W,b=b)
            # freeze validation-selected model checkpoints for reproducible inspection.
            np.savez(a.out/f'new-best-epoch-{epoch:02d}.npz',W=W,b=b)
        print(f'epoch {epoch:2d}/{EPOCHS} loss={np.mean(batch_loss):.4f} validation edits={metric["edits"]}/{metric["characters"]} exact={metric["exact"]}/{metric["n"]}; best={best_epoch}',flush=True)
        save_json(a.out/'history.json',hist)
    hh=np.load(a.out/'best-head.npz',allow_pickle=False);bw,bb=hh['W'],hh['b']
    subprocess.run([sys.executable,str(a.bridge/'model_bridge.py'),'patch','--source',str(a.bridge/'baseline.onnx'),'--head',str(a.out/'best-head.npz'),'--out',str(a.out/'candidate.onnx')],check=True)
    lock={'epoch':best_epoch,'head_sha256':sha(a.out/'best-head.npz'),'candidate_sha256':sha(a.out/'candidate.onnx'),'criterion':config['selection']}
    save_json(a.out/'selected-before-test.json',lock)
    # Unblind final test only now; one pass through actual ONNX for both models.
    test=load_split(splitfiles['test'],a.features,alpha,a.images)
    assert not (set(r['label'] for r in test)&{r['label'] for r in tr+val})
    sessions=[session(a.bridge/'baseline.onnx'),session(a.out/'candidate.onnx')]
    results={};pred_rows=[]
    for name,rs in [('val',val),('test',test)]:
        models=[[],[]]
        for r in rs:
            x=tensor(r['path'])
            for i,s in enumerate(sessions):
                prob=s.run(None,{s.get_inputs()[0].name:x})[0][0]
                assert np.isfinite(prob).all() and np.max(np.abs(prob.sum(axis=-1)-1))<2e-5
                models[i].append(decode(prob.argmax(-1),alpha))
        recovered=[feature_outputs(rs,W0,b0,alpha),feature_outputs(rs,bw,bb,alpha)]
        diff=[sum(x!=y for x,y in zip(o,f)) for o,f in zip(models,recovered)]
        results[name]={'baseline_onnx':evaluate(rs,models[0]),'candidate_onnx':evaluate(rs,models[1]),'feature_vs_onnx_text_mismatches':diff,'ctc_infeasible_at_runtime_width':sum(not r['trainable'] for r in rs),'gained_exact':sum(a!=r['label'] and b==r['label'] for r,a,b in zip(rs,*models)),'lost_exact':sum(a==r['label'] and b!=r['label'] for r,a,b in zip(rs,*models))}
        if any(diff):raise ValueError(f'validation-selected classifier and exported file disagree: {name} {diff}')
        for r,a0,a1 in zip(rs,*models):pred_rows.append({'split':name,'file':r['path'].name,'truth':r['label'],'baseline':a0,'candidate':a1})
    report=dict(configuration=config,training_images=len(tr),clean_training_images=len(cleaned),eligible_training_images=len(train),clean_tsv_sha256=sha(cleanfile),visual_QC_excluded_train=sorted(set(r['path'].name for r in tr)-set(r['path'].name for r in cleaned)),infeasible_CTC_after_QC=[r['path'].name for r in cleaned if not r['trainable']],infeasible_CTC_before_QC=[r['path'].name for r in tr if not r['trainable']],active_classes=len(active),head_scalars=W0.size+b0.size,changed_scalars=int(np.count_nonzero(W0!=bw)+np.count_nonzero(b0!=bb)),baseline_train=base_tr,final_train=evaluate(tr,feature_outputs(tr,bw,bb,alpha)),selected=lock,results=results,split_files_sha256={k:sha(p) for k,p in splitfiles.items()},num_private_documents_read_by_training=0,accuracy_unit='exact raw Unicode text of one supplied line image; no Cyrillic/Latin folding')
    save_json(a.out/'report.json',report);save_json(a.out/'synthetic-evaluation.json',pred_rows)
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
