"""Independent custodian entry point. Run only AFTER the pre-declared SHA freeze.
Runs both full public ORT graphs; writes aggregates, never transcripts or paths.
"""
from pathlib import Path
import argparse,json
from types import SimpleNamespace
import numpy as np
from features import session,tensor,sha
from model_bridge import SHA,load_checked,get,W_NAME,B_NAME
from data import read_tsv,decode,save,digest,canonical
from selection import metrics
import onnx

def evaluate(baseline,candidate,decision,tsv,critical=None):
    frozen=json.loads(decision.read_text(encoding='utf-8')); actual=sha(candidate)
    if sha(baseline)!=SHA or frozen['candidate_sha256']!=actual:raise ValueError('not the frozen A/B pair')
    base,m0,alpha=load_checked(baseline);m=onnx.load(candidate)
    for key in (W_NAME,B_NAME):get(m,key).raw_data=get(m0,key).raw_data
    if m.SerializeToString()!=base:raise ValueError('non-head candidate')
    pairs=read_tsv(tsv);crit=set(read_tsv(critical)) if critical else set()
    if not crit<=set(pairs):raise ValueError('invalid critical flags')
    rows=[SimpleNamespace(label=y,critical=(p,y) in crit) for p,y in pairs]; ss=[session(p) for p in (baseline,candidate)]
    pred=[[],[]];proba=[[],[]];counts=[0,0]; frame=0;ident=[]
    for p,y in pairs:
        inp=tensor(p); ident.append([sha(p),y,(p,y) in crit]);out=[s.run(None,{s.get_inputs()[0].name:inp})[0][0] for s in ss]
        if out[0].shape!=out[1].shape:raise ValueError('structural output mismatch')
        frame+=len(out[0]);
        for k,raw in enumerate(out):
            if raw.shape[1]!=519 or not np.isfinite(raw).all() or abs(raw.sum(-1)-1).max()>=2e-5:raise ValueError('invalid probability output')
            ids=raw.argmax(-1);pred[k].append(decode(ids,alpha));keep=(ids!=0)&(ids!=np.concatenate(([0],ids[:-1])))
            proba[k].append(float(raw[np.arange(len(ids)),ids][keep].mean()) if keep.any() else 0.)
    def confidence(k):
        correct=[s for r,x,s in zip(rows,pred[k],proba[k]) if r.label==x];wrong=[s for r,x,s in zip(rows,pred[k],proba[k]) if r.label!=x]
        return {'definition':'mean over emitted nonblank/nonrepeat token probabilities; not a calibrated sequence probability or a GUI status', 'right_mean':float(np.mean(correct)) if correct else None,'wrong_mean':float(np.mean(wrong)) if wrong else None,'wrong_at_p97':sum(x>=.97 for x in wrong),'right_at_p97':sum(x>=.97 for x in correct)}
    return dict(model_A_sha256=SHA,model_B_sha256=actual,decision_sha256=sha(decision),corpus_sha256=digest(canonical(ident)),
       baseline=metrics(rows,pred[0],pred[0]),candidate=metrics(rows,pred[1],pred[0]),confidence_A=confidence(0),confidence_B=confidence(1),
       changed_text=sum(x!=y for x,y in zip(*pred)),total_frames=frame,unit='literal CTC greedy Unicode supplied single-line crops, before app Trim / language preferences, not application field accuracy')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('baseline','candidate','decision','tsv','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--critical',type=Path);a=p.parse_args()
    if a.out.exists():raise ValueError('do not overwrite recorded results')
    r=evaluate(a.baseline,a.candidate,a.decision,a.tsv,a.critical);save(a.out,r);print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':main()
