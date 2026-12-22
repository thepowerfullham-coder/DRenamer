"""One fixed comparator: full ORT A0 vs full ORT B on the ALREADY OPEN three DEV strata only.
Use same pinned input preprocessing as experiment, to isolate numerical serialization/backend effects.
No training, ranking, historical 96, independent blind, private PDF or HOME access."""
from pathlib import Path
import argparse,hashlib,time,json,sys
import numpy as np
import onnxruntime as rt
from audit_dev import affine,rows_from,distance,sha,j
from export_oracle import EXPECTED

def txt(v,a):
    keep=np.r_[True, v[:-1]!=v[1:]]
    return ''.join(a[i] for i in v[keep] if i)
def main():
    q=argparse.ArgumentParser()
    for k in ('bridge','run','cache','splits','out','source'):q.add_argument('--'+k,type=Path,required=True)
    arg=q.parse_args();sel=j(arg.run/'selected-before-test.json');hist=j(arg.run/'dev-history.json')
    assert sha(arg.run/'dev-history.json')==sel['dev_history_sha256'] and sha(arg.run/'preflight.json')==sel['preflight_sha256']
    pf=j(arg.run/'preflight.json');assert sha(arg.source/'features.py')==pf['code_sha256']['features.py']; sys.path.insert(0,str(arg.source))
    from features import tensor
    assert not arg.out.exists(),arg.out
    paths=[arg.bridge/'baseline.onnx',arg.run/'candidate.onnx'];assert sha(paths[0])==EXPECTED and sha(paths[1])==sel['candidate_sha256']
    target=next(r for r in hist if (r['step'],r['arm'])==(sel['step'],sel['arm']))['dev'];tbase=j(arg.run/'baseline-dev.json')
    so=rt.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
    ss=[rt.InferenceSession(str(p),so,providers=['CPUExecutionProvider']) for p in paths];heads=[];alphas=[]
    for path in paths:
        h,a=affine(path);heads.append(h);alphas.append(a)
    assert alphas[0]==alphas[1];alpha=alphas[0]
    crit=set(rows_from(arg.splits/'old_cad_designations_dev.tsv'))
    report={};nframes=0;ti=time.monotonic();disagreement=[]
    for g in ('old_cad','old_general','new_tech'):
        agg=[dict(exact=0,edits=0,gained=0,lost=0,critical_n=0,critical_lost=0,n=0,changes_in_argmax_frames_vs_np=0,range_checked=True,changed_lines_vs_np=0,max_abs_error_vs_np=0.,max_prob=0.,max_row_sum_err=0.) for _ in ss]
        for p,y in rows_from(arg.splits/(g+'_dev.tsv')):
            key=sha(p);matches=list(arg.cache.glob('*/'+key+'.npy'));assert len(matches)==1
            X=tensor(p);f=np.load(matches[0],allow_pickle=False);FP=[];NP=[]
            for jx,(s,h,M) in enumerate(zip(ss,heads,agg)):
                pp=s.run(None,{s.get_inputs()[0].name:X})[0][0]; assert pp.shape==(len(f),519) and np.isfinite(pp).all() and (pp>=0).all() and (pp<=1.+2.**-22).all()
                pred=pp.argmax(-1);z=f@h[0]+h[1];npred=z.argmax(-1);cls=np.exp(z-z.max(axis=-1,keepdims=True));cls/=cls.sum(axis=-1,keepdims=True)
                M['max_abs_error_vs_np']=max(M['max_abs_error_vs_np'],float(np.abs(pp-cls).max()))
                M['max_row_sum_err']=max(M['max_row_sum_err'],float(np.abs(pp.sum(axis=-1)-1.).max()));M['max_prob']=max(M['max_prob'],float(pp.max()))
                assert M['max_row_sum_err']<3e-5
                diff=np.flatnonzero(pred!=npred);M['changes_in_argmax_frames_vs_np']+=len(diff);FP.append(txt(pred,alpha));NP.append(txt(npred,alpha))
                M['changed_lines_vs_np']+=int(FP[-1]!=NP[-1]);M['exact']+=int(FP[-1]==y);M['edits']+=distance(FP[-1],y);M['n']+=1
                if len(diff):disagreement.append(dict(group=g,model=('A0','B')[jx],image_sha256=key,frame_indices=diff.tolist(),full_vs_np_literal_changed=FP[-1]!=NP[-1],top2_margin_at_disagreement=[float(np.sort(pp[k])[-1]-np.sort(pp[k])[-2]) for k in diff]))
            nframes+=len(f)
            for fp,M in zip(FP,agg):
                M['gained']+=int(FP[0]!=y and fp==y);M['lost']+=int(FP[0]==y and fp!=y);M['critical_n']+=int((p,y)in crit);M['critical_lost']+=int((p,y)in crit and FP[0]==y and fp!=y)
        target_ms=[tbase[g],target[g]]
        for M,X in zip(agg,target_ms):
            M['published_exact']=X['exact'];M['published_edits']=X['edits']; M['matches_all_reported_metrics']=all(M[k]==X[k] for k in ('exact','edits','gained','lost','n','critical_n','critical_lost'))
        report[g]={'A0':agg[0],'B':agg[1]}
    rep=dict(candidate_sha256=sel['candidate_sha256'],arm=sel['arm'],step=sel['step'],ORT=rt.__version__,CPU_threads=2,frames_per_model=nframes,all_652_lines=sum(r['A0']['n'] for r in report.values()),seconds_diagnostic=time.monotonic()-ti,dev=report,argmax_disagreement=disagreement,scope='same 3 training-era public proxy DEV strata using same frozen production-mirrored input tensors; not blind or complete app; timing is not app throughput')
    arg.out.write_text(json.dumps(rep,indent=2,ensure_ascii=False)+'\n');print(json.dumps(rep,ensure_ascii=False))
if __name__=='__main__':main()
