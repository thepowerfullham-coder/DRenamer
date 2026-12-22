"""Encode only explicitly enumerated train/dev files, with no globbing of holdouts.
Paths are private and rewriteable. Corpus/feature identities hash ordered content.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, os, threading
import numpy as np
import onnxruntime as ort
from features import tensor, sha

DOMAINS=('old_cad','old_general','new_tech','gost')
DEV=('old_cad','old_general','new_tech')
CRIT='old_cad_designations_dev'

def digest(x): return hashlib.sha256(x).hexdigest()
def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def read_tsv(p):
    out=[]
    for number,s in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
        fields=s.split('\t')
        if len(fields)!=2 or not all(fields) or fields[1]!=fields[1].strip():
            raise ValueError(f'{p.name}:{number}: expected path TAB exact nonempty label without edge whitespace')
        path,y=fields; path=Path(path); path=path if path.is_absolute() else p.parent/path
        if path.suffix.casefold() not in {'.png','.jpg','.jpeg'}: raise ValueError('only authorized static line images')
        out.append((path,y))
    if not out: raise ValueError(f'{p.name}: empty manifest')
    return out

def ids_for(label,vocab):
    ids=tuple(vocab[c] for c in label)
    if not ids or any(i==0 for i in ids): raise ValueError('blank/empty target')
    return ids

def feasible(T,ids): return T>=len(ids)+sum(i==j for i,j in zip(ids,ids[1:]))

@dataclass(frozen=True)
class Row:
    key:str
    label:str
    ids:tuple
    f:np.ndarray
    critical:bool

def decode(v,alphabet):
    return ''.join(alphabet[int(c)] for i,c in enumerate(v) if c and (i==0 or c!=v[i-1]))

def encode(bridge,cache,assets,workers=3):
    ext_hash=digest((sha(bridge/'encoder.onnx')+sha(Path(__file__).with_name('features.py'))+ort.__version__).encode()); cache=cache/ext_hash;cache.mkdir(parents=True,exist_ok=True)
    thread=threading.local()
    def extract(path):
        h=sha(path); fpath=cache/(h+'.npy')
        if not fpath.is_file():
            if not hasattr(thread,'s'):
                so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
                thread.s=ort.InferenceSession(str(bridge/'encoder.onnx'),so,providers=['CPUExecutionProvider'])
                thread.name=thread.s.get_inputs()[0].name
            result=thread.s.run(None,{thread.name:tensor(path)})[0][0]
            # Atomic publication (also safe for repeated pixel files under distinct paths).
            tmp=fpath.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
            with tmp.open('wb') as f: np.save(f,result,allow_pickle=False)
            tmp.replace(fpath)
        f=np.load(fpath,allow_pickle=False)
        if f.dtype!=np.float32 or f.ndim!=2 or f.shape[1]!=120 or f.shape[0]<=0 or not np.isfinite(f).all(): raise ValueError(f'bad feature: {h}')
        return path,(h,f)
    features={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(p,item) in enumerate(pool.map(extract,assets),1):
            features[p]=item
            if i%500==0:print(f'encoder {i}/{len(assets)}',flush=True)
    return features

def gather(bridge,splits,cache,workers=3):
    alphabet=json.loads((bridge/'alphabet.json').read_text(encoding='utf-8')); vocab={c:i for i,c in enumerate(alphabet)}
    if len(vocab)!=519 or alphabet[0]!='' or alphabet[-1]!=' ': raise ValueError('unexpected alphabet')
    files=[f'{d}_train' for d in DOMAINS]+[f'{d}_dev' for d in DEV]
    manifests={n:read_tsv(splits/(n+'.tsv')) for n in files}; crit=set(read_tsv(splits/(CRIT+'.tsv')))
    if not crit or not crit<=set(manifests['old_cad_dev']): raise ValueError('invalid critical tag list')
    assets=sorted({p for rows in manifests.values() for p,y in rows},key=str)
    features=encode(bridge,cache,assets,workers)
    records={};summary={};seen={}
    for n,raw in manifests.items():
        rows=[]; keys=set(); content=[]; rejected=[]
        for path,label in raw:
            h,f=features[path]; ids=ids_for(label,vocab)
            if h in keys: raise ValueError('duplicate within stratum: '+n)
            keys.add(h); prev=seen.setdefault(h,(label,n))
            if prev!=(label,n): raise ValueError(f'cross stratum duplicate image {prev[1]}, {n}')
            incl=n.endswith('_dev') or feasible(len(f),ids); content.append((h,label,len(f),digest(f.tobytes()),incl,(path,label) in crit))
            if not incl: rejected.append(h);continue
            rows.append(Row(h,label,ids,f,(path,label) in crit))
        if not rows: raise ValueError(n+' empty after feasibility gate')
        records[n]=rows; summary[n]={'read':len(raw),'used':len(rows),'ctc_infeasible':sum(not feasible(k[2],ids_for(k[1],vocab)) for k in content),'dropped_train':len(rejected),'ordered_content_sha256':digest(canonical(content)), 'unique_labels':len({r.label for r in rows}),'critical':sum(r.critical for r in rows)}
    train_labels={r.label for n,rows in records.items() if n.endswith('_train') for r in rows}
    dev_labels={r.label for n,rows in records.items() if n.endswith('_dev') for r in rows}
    if train_labels&dev_labels: raise ValueError(f'{len(train_labels&dev_labels)} exact train/dev label collisions; resolve data provenance before fitting')
    return records,alphabet,summary
