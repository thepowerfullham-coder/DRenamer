#!/usr/bin/env python3
"""Rebuild the previously locked public GOST partition, verify every original split's byte-identifying digest, then allow only clean eligible non-overlapping *train* examples. Immutable historical test not used for selection."""
from pathlib import Path
import sys,hashlib,zipfile,io,json,contextlib,importlib.util,re,unicodedata
from PIL import Image
B=Path(__file__).resolve().parents[1]; I=B/'inputs'; sys.path.insert(0,str(I/'reader')); import pyarrow.parquet as pq
H=lambda b:hashlib.sha256(b).hexdigest()
import os
model=os.environ['DR_BASE_ONNX']; wt=Path(model).read_bytes(); assert H(wt)=='6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1', 'expected original, not previously rejected candidate'
key=b'\n\tcharacter\x12';i=wt.rindex(key)+len(key);n=sh=0
while True:
 a=wt[i];i+=1;n|=(a&127)<<sh;sh+=7
 if a<128:break
ab=wt[i:i+n]; assert H(ab)=='3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb'; chars=ab.decode().rstrip('\r\n').split('\n')+[' '];assert len(chars)==len(set(chars))==518; (B/'alphabet.json').write_text(json.dumps(['']+chars,ensure_ascii=False))
I2=B/'gost_history';O=I2/'membership';D=I2/'original'/'ocr_dataset';D.mkdir(exist_ok=True,parents=True);O.mkdir(exist_ok=True,parents=True); (D/'labels.csv').write_bytes((I/'gost-labels.csv').read_bytes()); tab=pq.read_table(I/'gost.parquet').to_pylist();assert len(tab)==1000
for r in tab:
 im=r['image']; name=Path(im['path']).name; assert re.fullmatch(r'image_\d{4}.jpg',name);(D/name).write_bytes(im['bytes'])
p=B/'src'/'historical_gost_split.py';assert H(p.read_bytes())=='29a9aedcdec93ca31d6a370b6ef99cb0a59f6362a3a551b8eb366fc685c42ea6';sp=importlib.util.spec_from_file_location('prevprep',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m); vocab=I2/'character.txt';vocab.write_text('\n'.join(chars));
with contextlib.redirect_stdout(io.StringIO()):m.run(D.parent,O,vocab)
prev=json.loads((B/'src'/'historical_gost_reference.json').read_text()); new=json.loads((O/'audit.json').read_text()); assert all(new['splits'][n]['file_sha_label_sha256']==prev['splits'][n]['file_sha_label_sha256'] for n in ('train','val','test'))
rpt=prev;bad=set(rpt['infeasible_CTC_after_QC']); rows=lambda q:[tuple(x.split('\t',1))for x in q.read_text().splitlines()];clean=rows(O/'train_clean.tsv');good=[(p,t)for p,t in clean if Path(p).name not in bad]; assert(len(clean),len(good))==(790,768)
# One distinctive validation identifier occurs embedded in a prior training phrase. Decontamination only, not tuning.
held={t for n in ('val','test') for _,t in rows(O/(n+'.tsv'))}; keycodes={t for t in held if len(t)>=9 and any(c.isdigit()for c in t) and any(c.isalpha()for c in t)}; safe=[(p,t)for p,t in good if not any(k in t for k in keycodes)]; assert 0< len(safe)<=768
S=B/'splits';S.mkdir(exist_ok=True); (S/'gost_train.tsv').write_text(''.join(f'{p}\t{t}\n'for p,t in safe));(S/'gost_dev.tsv').write_bytes((O/'val.tsv').read_bytes());
manifest={'revision':m.REV,'source_csv_sha256':prev['csv_sha256'],'historical_ids':{n:prev['splits'][n]['file_sha_label_sha256'] for n in ('train','val','test')},'full':802,'after_visual':len(clean),'after_ctc':len(good),'after_embedded_identifier_exclusion':len(safe),'extra_excluded_ids':sorted(set(Path(p).name for p,t in good)-set(Path(p).name for p,t in safe)),'all_features_selection':'Only original train enters optimisation. Historic validation/test are regression sets, not fresh dev/test. No private files.'};(B/'gost_provenance.json').write_text(json.dumps(manifest,indent=2));print(manifest)
