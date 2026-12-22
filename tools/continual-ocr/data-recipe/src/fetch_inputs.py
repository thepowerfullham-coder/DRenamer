#!/usr/bin/env python3
"""Fetch bounded public resources; pin byte digests, materialize original train-only membership independently of models. No project PDF or result is read."""
from pathlib import Path
import urllib.request as U, json, concurrent.futures as cf, hashlib, zipfile, io, re, glob, os
B=Path(__file__).resolve().parents[1]; I=B/'inputs'; I.mkdir(exist_ok=True)
H=lambda b:hashlib.sha256(b).hexdigest()
NUM='099292eae636fad86ae7b7c8a87771e78fd22867'; BASE='https://huggingface.co/datasets/Mkz-Prog/gost-ru-technical-ocr-dataset/resolve/'+NUM+'/'
GF='https://raw.githubusercontent.com/google/fonts/main/ofl/'; LC='https://raw.githubusercontent.com/LibreCAD/LibreCAD/master/librecad/support/fonts/'
items={}
def add(file,url,license,cap,sha=None):items[file]=(url,license,cap,sha)
for n in ('rus','eng','ukr','bel'):add(n+'.bz2','https://downloads.tatoeba.org/exports/per_language/'+n+'/'+n+'_sentences_CC0.tsv.bz2','CC0-1.0; Tatoeba Sentences (CC0) only',3_000_000)
for n,g in [('ar','aad2ff204a26a201800076577be54c6d7a3133a7bc33fe3e12d9129bc5938ea3'),('br','1f0f2d486ee3b1ea57fb7e8c5e38493a97c12e8384e8d806f8c2fad3d57533a2')]:add(n+'.lff',LC+'lc_opengost-'+n+'.lff','OFL-1.1, attribution and notice in font file',220000,g)
for f,d,base in [('sans','notosans','NotoSans%5Bwdth,wght%5D.ttf'),('serif','notoserif','NotoSerif%5Bwdth,wght%5D.ttf'),('mono','notosansmono','NotoSansMono%5Bwdth,wght%5D.ttf')]:
 add(f+'.ttf',GF+d+'/'+base,'OFL-1.1',2_900_000,'bfb7bb691513f12e734dc346c03a03f784912432d7e3fa8e56efcf906fe86b3d' if f=='sans' else None);add('OFL-'+f+'.txt',GF+d+'/OFL.txt','OFL-1.1',15000)
add('OFL-1.1.txt','https://raw.githubusercontent.com/spdx/license-list-data/main/text/OFL-1.1.txt','generic OFL-1.1 text; copyright/author read from each LibreCAD LFF source header',10000)
add('gost-labels.csv',BASE+'ocr_dataset/labels.csv','MIT declared by uploader',150000,'b0b05e02850360b0ef87da9625cb0f8265833dc001f171837f18cee547703eb4');add('gost-card.md',BASE+'README.md','MIT declared by uploader',10000)
add('gost.parquet','https://huggingface.co/datasets/Mkz-Prog/gost-ru-technical-ocr-dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet','original JPEG bytes, MIT declared by uploader',4_000_000,'69f44f328bca9fb90d4e82f3b2583fed89ad213be842906660ec580c83732e32')
lock=B/'inputs.lock.json';assert lock.is_file(), 'missing pinned input snapshot manifest';prior=json.loads(lock.read_text());assert set(prior)==set(items)
# Preserve metadata snapshot (weekly Tatoeba exports can change; exact bytes supplied separately).
def get(x):
 name,(url,lic,limit,want)=x; dest=I/name; meta=prior.get(name,{}); want=want or meta['sha256']; mod=meta.get('last_modified');
 if dest.exists():raw=dest.read_bytes()
 else:
  with U.urlopen(U.Request(url,headers={'User-Agent':'DRenamer-data-audit/1.0'}),timeout=55) as r:raw=r.read(limit+1);_received_mtime=r.headers.get('Last-Modified');
 if len(raw)>limit:raise RuntimeError('byte cap '+name)
 h=H(raw)
 if want and want!=h:raise RuntimeError('unpinned revision '+name+' '+h)
 if not dest.exists():dest.write_bytes(raw)
 print(name,len(raw),h,flush=True);return (name,{'url':url,'license':lic,'bytes':len(raw),'sha256':h,'last_modified':mod})
if __name__=='__main__':
 with cf.ThreadPoolExecutor(12)as e: out=dict(e.map(get,items.items()))
 (I/'sources.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True));
