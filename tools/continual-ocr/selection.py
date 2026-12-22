"""Pure dev-only selector. No external files or application lookups."""

def edit(a,b):
    if len(b)>len(a):a,b=b,a
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        row=[i]
        for j,d in enumerate(b,1):row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(c!=d)))
        prev=row
    return prev[-1]

def metrics(rows,pred,reference):
    if not len(rows)==len(pred)==len(reference): raise ValueError('unaligned rows')
    labels=[r.label for r in rows]; n=len(rows); nch=sum(map(len,labels)); e=sum(edit(y,x) for y,x in zip(labels,pred))
    flips=[a==r.label and b!=r.label for r,a,b in zip(rows,reference,pred)]
    return dict(n=n,characters=nch,edits=e,cer=e/nch,exact=sum(y==x for y,x in zip(labels,pred)),
                lost=sum(flips),gained=sum(a!=r.label and b==r.label for r,a,b in zip(rows,reference,pred)),
                critical_n=sum(r.critical for r in rows),critical_baseline_correct=sum(r.critical and a==r.label for r,a in zip(rows,reference)),critical_lost=sum(f and r.critical for r,f in zip(rows,flips)))

OLD=('old_cad','old_general')

def assess(m,base,step,ordinal):
    new=m['new_tech']; n0=base['new_tech']; E=sum(m[k]['edits']-base[k]['edits'] for k in OLD)
    deficits=[max(0,base[k]['exact']-m[k]['exact']) for k in OLD]
    flips=m['old_cad']['critical_lost']; old_exact=sum(m[k]['exact'] for k in OLD)
    ok=(base['old_cad']['critical_baseline_correct']>0 and flips==0 and not any(deficits) and E<=0 and new['exact']>n0['exact'] and new['edits']<=n0['edits'])
    promote=(-new['exact'],new['edits'],-old_exact,step,ordinal)
    shadow=(flips,sum(d>0 for d in deficits),sum(deficits),max(0,E),-new['exact'],new['edits'],step,ordinal)
    return ok,promote,shadow

def choose(history,base,arms):
    options=[]
    for r in history:
        if r['step']<=0: continue
        ok,k,s=assess(r['dev'],base,r['step'],arms.index(r['arm']))
        options.append((r,ok,k,s))
    if not options: raise RuntimeError('no valid trained checkpoint; baseline remains, no diagnostic export')
    passed=[x for x in options if x[1]]
    winner=min(passed,key=lambda x:x[2]) if passed else min(options,key=lambda x:x[3])
    ret=winner[0]
    return dict(official_dev_winner=(f"{ret['arm']}@{ret['step']}" if passed else 'A0@0'),
                comparison_candidate=f"{ret['arm']}@{ret['step']}",arm=ret['arm'],step=ret['step'],
                meets_all_dev_gates=bool(passed),candidates_passing=len(passed),
                dev_key=list(winner[2] if passed else winner[3]))
