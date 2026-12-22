"""Recompute published teacher TRAIN coverage and DEV, verbatim Unicode, independently, only after lock.
Never opens independent heldout sets, legacy 96, private 50, official app output, or inputs for optimization.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from export_oracle import graph_info,EXPECTED,W,B
def j(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def affine(model):
    rb=model.read_bytes(); idx,_,meta=graph_info(rb);out=[]
    for tag in (W,B):
        off,e=idx[tag];out.append(np.frombuffer(rb[off:e],dtype='<f4'))
    return (out[0].reshape(120,519),out[1]),['']+meta['character'].decode().rstrip('\r\n').splitlines()+[' ']
def unroll(f,w,a):
    seq=np.argmax(f@w[0]+w[1],axis=1); keep=np.r_[True,seq[:-1]!=seq[1:]]
    return ''.join(a[q] for q in seq[keep] if q)
def rows_from(tsv):
    for line in tsv.read_text(encoding='utf-8').splitlines():
        p,s=line.split('\t');p=Path(p);yield (p if p.is_absolute() else tsv.parent/p,s)
def distance(x,y):
    last=np.arange(len(y)+1,dtype='int32').tolist()
    for i,c in enumerate(x):
        row=[i+1]
        for j,d in enumerate(y,1):row.append(min(last[j]+1,row[-1]+1,last[j-1]+int(c!=d)))
        last=row
    return last[-1]
def main():
    q=argparse.ArgumentParser()
    for s in ('baseline','run','cache','splits','out'):q.add_argument('--'+s,type=Path,required=True)
    args=q.parse_args();sel=j(args.run/'selected-before-test.json');hist=j(args.run/'dev-history.json')
    assert sha(args.baseline)==EXPECTED and sha(args.run/'candidate.onnx')==sel['candidate_sha256']
    assert sha(args.run/'dev-history.json')==sel['dev_history_sha256'] and sha(args.run/'preflight.json')==sel['preflight_sha256']
    assert not args.out.exists(),args.out
    rc=next(r for r in hist if r['arm']==sel['arm'] and r['step']==sel['step'])
    metrics=rc['dev'];coverage=j(args.run/'teacher-coverage.json');a,alpha=affine(args.baseline);b,alpha1=affine(args.run/'candidate.onnx');assert alpha==alpha1
    crit=set(rows_from(args.splits/'old_cad_designations_dev.tsv'))
    def features(p):
        key=sha(p); c=list(args.cache.glob('*/'+key+'.npy'));assert len(c)==1,(len(c),key)
        return np.load(c[0],allow_pickle=False)
    derived={}
    for group in ('old_cad','old_general','new_tech'):
        tot=ce=ed=cl=cn=lost=gained=oldexact=oldedits=chars=0
        for p,s in rows_from(args.splits/(group+'_dev.tsv')):
            f=features(p);u=unroll(f,a,alpha);v=unroll(f,b,alpha)
            tot+=1;chars+=len(s);ed+=distance(s,v);oldedits+=distance(s,u);oldexact+=int(s==u);ce+=int(s==v);loss=(s==u and s!=v);lost+=loss;gained+=(s!=u and s==v)
            if (p,s) in crit:cn+=1;cl+=loss
        m={'n':tot,'characters':chars,'edits':ed,'exact':ce,'lost':lost,'gained':gained,'critical_n':cn,'critical_lost':cl}
        assert all(m[k]==metrics[group][k] for k in m),(group,m,metrics[group]);m['baseline_exact']=oldexact;m['baseline_edits']=oldedits;derived[group]=m
    cov={}
    for group in ('old_cad','old_general'):
        n=accepted=0
        for p,s in rows_from(args.splits/(group+'_train.tsv')):
            f=features(p)
            if len(f)<len(s)+sum(i==j for i,j in zip(s,s[1:])):continue
            n+=1;accepted+=s==unroll(f,a,alpha)
        assert coverage[group]['eligible']==accepted and coverage[group]['n']==n,(group,n,accepted,coverage); cov[group]={'n':n,'eligible':accepted}
    result=dict(sha=sel['candidate_sha256'],arm=sel['arm'],step=sel['step'],dev_and_training_log_independently_reproduced=True,dev=derived,teacher_coverage=cov)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
