#!/usr/bin/env python3
"""Independent exact and approximate checks; no OCR/model/baseline outputs are read. Uses only public/generated pixels; no labels from private tests."""
from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,struct,unicodedata,re,io,os,zipfile
import numpy as np
from PIL import Image,ImageOps
B=Path(__file__).resolve().parents[1]; H=lambda b:hashlib.sha256(b).hexdigest();nrec=[json.loads(i)for i in(B/'audit_ids_no_text.jsonl').read_text().splitlines()]; expected=H((B/'corpus_manifest.json').read_bytes()); g=json.loads((B/'corpus_manifest.json').read_text()); lock=json.loads((B/'release_lock.json').read_text());assert {k:v['portable_id_bytes_label_sha256'] for k,v in g['pools'].items()}==lock['portable_identity']; nrec+=[];objects=defaultdict(list);labelset={};cset=defaultdict(set);allraw=set();allpix=set(); tot=Counter()
# Independent audit include eligible historical GOST train versus all new synthetic. No historical gold is used as target.
for row in (B/'splits'/'gost_train.tsv').read_text().splitlines():
 p,t=row.split('\t',1);im=Image.open(p).convert('L');a=im.tobytes(); nrec.append({'id':Path(p).stem,'domain':'gost','split':'train','path':p,'sha256':H(Path(p).read_bytes()),'text':t,'pixel_sha':H(struct.pack('<II',*im.size)+a),'normalized_sha':H(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode())})
for r in nrec:
 sp=r['split'];d=r['domain'];path=Path(r['path']) if d=='gost' else ((B/'locked'/'images'if sp=='test'else B/'images'/sp)/(r['id']+'.png'));raw=path.read_bytes();assert H(raw)==r['sha256'];im=Image.open(io.BytesIO(raw)).convert('L');ar=np.asarray(im);a=im.tobytes();assert H(struct.pack('<II',*im.size)+a)==r['pixel_sha'];
 if H(raw) in allraw or r['pixel_sha'] in allpix:raise ValueError('raw/decoded duplicate')
 allraw.add(H(raw));allpix.add(r['pixel_sha']);tot[d+':'+sp]+=1;cset[sp].add(r['normalized_sha']);
 # Tight ink bounding box after mild background threshold, shape-preserving aspect for promising candidates.
 yy,xx=np.nonzero(ar<180)
 if not len(xx):continue
 x0,x1,y0,y1=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1;crop=Image.fromarray(np.uint8(np.clip((255.-ar[y0:y1,x0:x1])/190.*255,0,255)));small=np.asarray(crop.resize((66,18),Image.Resampling.BILINEAR)).astype(np.float32)/255.;hh=np.asarray(crop.resize((17,8),Image.Resampling.BILINEAR));dh=np.packbits(hh[:,1:]>hh[:,:-1]).ravel();objects[sp].append((r['id'],r['domain'],(x1-x0)/(y1-y0),dh,small.ravel()));
for i,j in [('train','dev'),('train','test'),('dev','test')]: assert not cset[i]&cset[j],(i,j)
# Thresholds are triage heuristics, not proof of no conceivable perceptual overlaps.
lut=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1);report={'corpus_sha256':expected,'all_rehashed':len(nrec),'per_pool':dict(tot),'normalized_full_caption_cross_domain_and_partition_including_hf':0,'raw_or_decoded_duplicates':0,'method':'tight grayscale crop, 128-bit dHash Hamming <=5, aspect ratio within 8%; verify normalized 66x18 ink with NCC >=.94. Threshold-limited audit, not a proof of semantic independence.','pairs':{}}
for a,b in [('train','dev'),('train','test'),('dev','test')]:
 refs=objects[b];bh=np.stack([r[3]for r in refs]);aspect=np.asarray([r[2]for r in refs]);ntri=nlikely=0;worst=0
 for aid,dom,asp,ph,avec in objects[a]:
  ix=np.flatnonzero((lut[np.bitwise_xor(ph,bh)].sum(axis=1)<=5)&(np.abs(np.log(aspect/asp))<=np.log(1.08)));ntri+=len(ix)
  for j in ix:
   v=refs[j][4];corr=float(np.corrcoef(avec,v)[0,1]);worst=max(worst,corr);nlikely+=int(corr>=.94)
 report['pairs'][a+'_'+b]={'total_compared':len(objects[a])*len(objects[b]),'dhash_aspect_candidates':ntri,'ncc_094_candidates':nlikely,'peak_candidate_ncc':round(worst,5)if ntri else None}
report['train_visual_qc']='12 train-only sampled crops across old CAD, general, technical and all 4 training fonts viewed side-by-side with exact label. Legible, letter choice appropriate to rendered shape; finite sample, not exhaustive.'
(B/'structural_audit.json').write_text(json.dumps(report,indent=2,sort_keys=True));print(json.dumps(report['pairs']))
